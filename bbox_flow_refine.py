#!/usr/bin/env python3
"""Training-free 2D BBOX outlier compensation, gap inpainting, and 5fps->30fps smoothing.

Implements two 0-training mathematical pipelines grounded in:
  1. Flower (ICLR 2026, Sec 3 & Sec 6): 3-step destination estimation -> anisotropic
     proximal / nonlinear IRLS refinement (gamma=0) -> annealing progression.
  2. LFlow (NeurIPS 2025, Sec 4.1): Anisotropic propagated covariance
     S_m = R_m + J_h Sigma J_h^T, PSD regularization, and consensus warm-start.
  3. Divergence is Uncertainty (2026, Sec 3.3-3.5 & Sec 4.2-4.4): Exact closed-form
     3x3 Jacobian trace Cov(z_1|z_t) = ((1-t)^2/t)[I + (1-t)J_{v*}] across local
     multi-cue mixture hypotheses {FAH/SAM, YOLO, body_prior, kinematic prior} with
     zero Hutchinson overhead.

Usage:
    python bbox_flow_refine.py CLIP_DIR [CLIP_DIR ...] [--method flower_lflow_global] [--max-frames 240] [--apply] [--fps-out 30]
    python bbox_flow_refine.py SESSION_DIR [--clips-dir clips_10fps] [--apply]  # per-clip <= 240f by default; pass --stitch-session to bridge clips
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.linalg import cho_factor, cho_solve, cholesky_banded, cho_solve_banded

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import settings  # noqa: E402


SIDES = (0, 1)


def xyxy_to_cxs(boxes: np.ndarray) -> np.ndarray:
    """Convert (..., 4) xyxy boxes -> (..., 3) [cx, cy, log(L)] with L >= 20 px."""
    b = np.asarray(boxes, dtype=np.float64)
    out = np.full(b.shape[:-1] + (3,), np.nan, dtype=np.float64)
    ok = np.isfinite(b).all(axis=-1)
    if np.any(ok):
        w = np.maximum(b[ok, 2] - b[ok, 0], 1.0)
        h = np.maximum(b[ok, 3] - b[ok, 1], 1.0)
        sz = np.maximum(np.maximum(w, h), 20.0)
        out[ok, 0] = 0.5 * (b[ok, 0] + b[ok, 2])
        out[ok, 1] = 0.5 * (b[ok, 1] + b[ok, 3])
        out[ok, 2] = np.log(sz)
    return out


def cxs_to_xyxy(cxs: np.ndarray, pad_frac: Optional[np.ndarray] = None,
                frame_wh: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Convert (..., 3) [cx, cy, log(L)] -> (..., 4) xyxy square boxes."""
    z = np.asarray(cxs, dtype=np.float64)
    out = np.full(z.shape[:-1] + (4,), np.nan, dtype=np.float32)
    ok = np.isfinite(z).all(axis=-1)
    if np.any(ok):
        L = np.clip(np.exp(np.clip(z[ok, 2], np.log(20.0), np.log(1600.0))), 20.0, 1600.0)
        if pad_frac is not None:
            pf = np.asarray(pad_frac, dtype=np.float64)[ok]
            L = L * (1.0 + np.clip(pf, 0.0, 0.35))
        half = 0.5 * L
        cx, cy = z[ok, 0], z[ok, 1]
        if frame_wh is not None:
            W, H = float(frame_wh[0]), float(frame_wh[1])
            x1 = np.clip(cx - half, 0.0, W - 4.0)
            y1 = np.clip(cy - half, 0.0, H - 4.0)
            x2 = np.clip(cx + half, x1 + 20.0, W)
            y2 = np.clip(cy + half, y1 + 20.0, H)
        else:
            x1, y1, x2, y2 = cx - half, cy - half, cx + half, cy + half
        out[ok] = np.stack([x1, y1, x2, y2], axis=-1).astype(np.float32)
    return out


def box_iou_vec(a: np.ndarray, b: np.ndarray) -> float:
    """Compute scalar IoU of two finite [x1, y1, x2, y2] boxes."""
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return 0.0
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1])) + \
         max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1])) - inter
    return float(inter / ua) if ua > 1e-6 else 0.0


def extract_clean_mask_boxes_clip(
    masks_lr: np.ndarray,
    frame_wh: Tuple[int, int],
    ref_xy: Optional[np.ndarray] = None,
    min_cc_px: int = 12,
    min_cc_frac: float = 0.04,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Optional CC-cleaned extraction from (n, 2, Ht, Wt) SAM masks.

    Returns (boxes (n, 2, 4), valid (n, 2), cc_counts (n, 2)).
    """
    n, _, Ht, Wt = masks_lr.shape
    sx, sy = float(frame_wh[0]) / float(Wt), float(frame_wh[1]) / float(Ht)
    boxes = np.full((n, 2, 4), np.nan, np.float32)
    valid = np.zeros((n, 2), bool)
    cc_counts = np.zeros((n, 2), np.int32)

    for s in SIDES:
        prev_c = None
        for f in range(n):
            m = masks_lr[f, s].astype(np.uint8)
            if int(m.sum()) < 40:
                continue
            n_cc, _, stats, cents = cv2.connectedComponentsWithStats(m)
            cands = []
            max_a = 0
            for cid in range(1, n_cc):
                a = int(stats[cid, cv2.CC_STAT_AREA])
                max_a = max(max_a, a)
                cands.append((a, cid))
            if max_a < 30:
                continue
            cc_counts[f, s] = n_cc - 1
            thr = max(min_cc_px, int(min_cc_frac * max_a))
            kept = [cid for a, cid in cands if a >= thr]
            if not kept:
                continue

            anchor = None
            if ref_xy is not None and np.isfinite(ref_xy[f, s]).all():
                anchor = ref_xy[f, s]
            elif prev_c is not None:
                anchor = prev_c

            best_cid = kept[0]
            if len(kept) > 1:
                best_score = -1e18
                for cid in kept:
                    a = float(stats[cid, cv2.CC_STAT_AREA])
                    cx = float(cents[cid, 0]) * sx
                    cy = float(cents[cid, 1]) * sy
                    dist_pen = ((cx - anchor[0]) ** 2 + (cy - anchor[1]) ** 2) / (300.0 ** 2) if anchor is not None else 0.0
                    sc = np.log(max(a, 1.0)) - 1.5 * dist_pen
                    if sc > best_score:
                        best_score = sc
                        best_cid = cid

            bx = float(stats[best_cid, cv2.CC_STAT_LEFT]) * sx
            by = float(stats[best_cid, cv2.CC_STAT_TOP]) * sy
            bw = float(stats[best_cid, cv2.CC_STAT_WIDTH]) * sx
            bh = float(stats[best_cid, cv2.CC_STAT_HEIGHT]) * sy
            x1, y1, x2, y2 = bx, by, bx + bw, by + bh
            L_best = max(bw, bh, 40.0)
            a_best = float(stats[best_cid, cv2.CC_STAT_AREA])

            # Only merge nearby finger/part blobs (e.g., split fingers), never distant specks/ghosts.
            for cid in kept:
                if cid == best_cid:
                    continue
                if float(stats[cid, cv2.CC_STAT_AREA]) < max(25.0, 0.08 * a_best):
                    continue
                ox1 = float(stats[cid, cv2.CC_STAT_LEFT]) * sx
                oy1 = float(stats[cid, cv2.CC_STAT_TOP]) * sy
                ox2 = ox1 + float(stats[cid, cv2.CC_STAT_WIDTH]) * sx
                oy2 = oy1 + float(stats[cid, cv2.CC_STAT_HEIGHT]) * sy
                dx = max(0.0, max(x1 - ox2, ox1 - x2))
                dy = max(0.0, max(y1 - oy2, oy1 - y2))
                if np.hypot(dx, dy) <= 0.25 * L_best:
                    x1, y1 = min(x1, ox1), min(y1, oy1)
                    x2, y2 = max(x2, ox2), max(y2, oy2)

            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            L = max(x2 - x1, y2 - y1, 20.0)
            boxes[f, s] = [cx - 0.5 * L, cy - 0.5 * L, cx + 0.5 * L, cy + 0.5 * L]
            valid[f, s] = True
            prev_c = np.array([cx, cy], dtype=np.float64)
    return boxes, valid, cc_counts


@dataclass
class SessionCues:
    """Multi-cue BBOX observations stitched across all clips of a session."""

    n_frames: int
    clip_dirs: List[Path]
    clip_lengths: List[int]
    frame_wh: Tuple[int, int]
    fah_boxes: np.ndarray        # (T, 2, 4) from fah_boxes[_orig].npz
    fah_valid: np.ndarray        # (T, 2)
    fah_scores: np.ndarray       # (T, 2)
    yolo_boxes: np.ndarray       # (T, 2, 4) from fah_prompts.npz
    yolo_valid: np.ndarray       # (T, 2)
    yolo_scores: np.ndarray      # (T, 2)
    bp_centre: np.ndarray        # (T, 2, 2) from body_prior.npz
    bp_size: np.ndarray          # (T, 2)
    bp_valid: np.ndarray         # (T, 2)
    wr_conf: np.ndarray          # (T, 2) from rtm_body.npz conf[:, 9:11]
    anchors_list: List[np.ndarray]
    mode_str: str
    sam_cc_boxes: Optional[np.ndarray] = None
    sam_cc_valid: Optional[np.ndarray] = None
    sam_cc_counts: Optional[np.ndarray] = None


def _clip_sort_key(cd: Path):
    f0 = cd / "f0.txt"
    if f0.is_file():
        try:
            return (0, int(f0.read_text().strip()), cd.name)
        except Exception:
            pass
    if cd.name.isdigit():
        return (0, int(cd.name), cd.name)
    return (1, 0, cd.name)


def _discover_clips_dir(session_dir: Path, clips_dir: Optional[Path] = None) -> Tuple[Path, float]:
    if clips_dir is not None:
        cdir = Path(clips_dir)
    else:
        cdir = next(
            (session_dir / sub for sub in ("clips_10fps", "arm2d/clips", "clips_5fps") if (session_dir / sub).is_dir()),
            session_dir / "clips_5fps",
        )
    fps_est = 10.0 if "10fps" in cdir.name else 5.0
    man = cdir / "manifest.json"
    if man.is_file():
        try:
            fps_est = float(json.loads(man.read_text()).get("fps", fps_est))
        except Exception:
            pass
    return cdir, fps_est


def load_session_cues(
    session_dir: Path,
    load_masks: bool = False,
    clips_dir: Optional[Path] = None,
    clip_list: Optional[List[Path]] = None,
) -> SessionCues:
    """Load stitched multi-cue data across clips_10fps / arm2d/clips / clips_5fps in chronological order."""
    if clip_list:
        clip_dirs = sorted([Path(c) for c in clip_list if (Path(c) / "fah_boxes.npz").is_file() or (Path(c) / "fah_boxes_orig.npz").is_file()], key=_clip_sort_key)
    else:
        cdir, _ = _discover_clips_dir(session_dir, clips_dir)
        clip_dirs = sorted(
            [d for d in cdir.iterdir() if d.is_dir() and ((d / "fah_boxes.npz").is_file() or (d / "fah_boxes_orig.npz").is_file())],
            key=_clip_sort_key,
        )
    if not clip_dirs:
        raise FileNotFoundError(f"No clips with fah_boxes.npz found under {clips_dir or session_dir}")

    # Determine video resolution if available, fallback to clip.mp4 then 1920x1440.
    W, H = 1920, 1440
    vid = session_dir / "video.mp4"
    probe_vid = vid if vid.is_file() else next((d / "clip.mp4" for d in clip_dirs if (d / "clip.mp4").is_file()), None)
    if probe_vid is not None and probe_vid.is_file():
        cap = cv2.VideoCapture(str(probe_vid))
        if cap.isOpened():
            wc = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            hc = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if wc > 0 and hc > 0:
                W, H = wc, hc
        cap.release()

    fah_b, fah_v, fah_s, anchors_l, clip_lens = [], [], [], [], []
    yolo_b, yolo_v, yolo_s = [], [], []
    bp_c, bp_sz, bp_v, wrc = [], [], [], []
    sam_b, sam_v, sam_cnt = [], [], []
    mode_str = "fasam"

    for cd in clip_dirs:
        orig = cd / "fah_boxes_orig.npz"
        fb_path = orig if orig.is_file() else (cd / "fah_boxes.npz")
        fb = np.load(fb_path)
        n = len(fb["boxes"])
        clip_lens.append(n)
        fah_b.append(fb["boxes"].astype(np.float64))
        rv = fb["raw_valid"].astype(bool) if "raw_valid" in fb else np.isfinite(fb["boxes"][..., 0])
        fah_v.append(rv)
        sc = fb["scores"].astype(np.float64) if "scores" in fb else np.where(rv, 1.0, np.nan)
        fah_s.append(sc)
        anchors_l.append(fb["anchors"].astype(np.int32) if "anchors" in fb else np.zeros((0,), np.int32))
        if "mode" in fb:
            mode_str = str(fb["mode"])

        fp_path = cd / "fah_prompts.npz"
        if fp_path.is_file():
            fp = np.load(fp_path)
            yolo_b.append(fp["raw_boxes"][:n].astype(np.float64))
            yv_c = fp["raw_valid"][:n].astype(bool)
            yolo_v.append(yv_c)
            yolo_s.append(fp["scores"][:n].astype(np.float64))
        else:
            yolo_b.append(np.full((n, 2, 4), np.nan, np.float64))
            yolo_v.append(np.zeros((n, 2), bool))
            yolo_s.append(np.full((n, 2), np.nan, np.float64))

        bp_path = cd / "body_prior.npz"
        if bp_path.is_file():
            bp = np.load(bp_path)
            bp_c.append(bp["centre"][:n].astype(np.float64))
            bp_sz.append(bp["size"][:n].astype(np.float64))
            bp_v.append(bp["valid"][:n].astype(bool))
        else:
            bp_c.append(np.full((n, 2, 2), np.nan, np.float64))
            bp_sz.append(np.full((n, 2), np.nan, np.float64))
            bp_v.append(np.zeros((n, 2), bool))

        rtm_path = cd / "rtm_body.npz"
        if rtm_path.is_file():
            rtm = np.load(rtm_path)
            wrc.append(rtm["conf"][:n, 9:11].astype(np.float64))
        else:
            wrc.append(np.zeros((n, 2), np.float64))

        if load_masks and (cd / "masks.npz").is_file():
            mz = np.load(cd / "masks.npz")
            m_lr = mz["hand_lr"][:n]
            ref_xy = 0.5 * (yolo_b[-1][..., :2] + yolo_b[-1][..., 2:])
            sb, sv, scnt = extract_clean_mask_boxes_clip(m_lr, (W, H), ref_xy=ref_xy)
            sam_b.append(sb)
            sam_v.append(sv)
            sam_cnt.append(scnt)

    return SessionCues(
        n_frames=int(sum(clip_lens)),
        clip_dirs=clip_dirs,
        clip_lengths=clip_lens,
        frame_wh=(W, H),
        fah_boxes=np.concatenate(fah_b, axis=0),
        fah_valid=np.concatenate(fah_v, axis=0),
        fah_scores=np.concatenate(fah_s, axis=0),
        yolo_boxes=np.concatenate(yolo_b, axis=0),
        yolo_valid=np.concatenate(yolo_v, axis=0),
        yolo_scores=np.concatenate(yolo_s, axis=0),
        bp_centre=np.concatenate(bp_c, axis=0),
        bp_size=np.concatenate(bp_sz, axis=0),
        bp_valid=np.concatenate(bp_v, axis=0),
        wr_conf=np.concatenate(wrc, axis=0),
        anchors_list=anchors_l,
        mode_str=mode_str,
        sam_cc_boxes=np.concatenate(sam_b, axis=0) if sam_b else None,
        sam_cc_valid=np.concatenate(sam_v, axis=0) if sam_v else None,
        sam_cc_counts=np.concatenate(sam_cnt, axis=0) if sam_cnt else None,
    )


def _calibrate_and_gate_cues(cues: SessionCues, use_masks_cc: bool = False) -> Dict[str, np.ndarray]:
    """Build calibrated (T, 2, 3) observations and pre-filter cross-hand swaps & obvious FPs."""
    T = cues.n_frames
    if use_masks_cc and cues.sam_cc_boxes is not None:
        prim_boxes = cues.sam_cc_boxes.copy()
        prim_valid = cues.sam_cc_valid.copy()
    else:
        prim_boxes = cues.fah_boxes.copy()
        prim_valid = cues.fah_valid.copy()

    yolo_boxes = cues.yolo_boxes.copy()
    yolo_valid = cues.yolo_valid.copy()
    z_prim = xyxy_to_cxs(prim_boxes)
    z_yolo = xyxy_to_cxs(yolo_boxes)

    # Anti cross-hand swap gate (catches e.g. f=1,2 s=0 & f=2732 s=0 where L grabs R hand).
    for f in range(T):
        for s in SIDES:
            o = 1 - s
            if cues.wr_conf[f, s] >= 0.35:
                continue
            other_box = prim_boxes[f, o] if prim_valid[f, o] else (yolo_boxes[f, o] if yolo_valid[f, o] else None)
            if other_box is None or not np.isfinite(other_box).all():
                continue
            ocx, ocy = 0.5 * (other_box[0] + other_box[2]), 0.5 * (other_box[1] + other_box[3])
            if yolo_valid[f, s]:
                iou_yo = box_iou_vec(yolo_boxes[f, s], other_box)
                d_yo = np.hypot(z_yolo[f, s, 0] - ocx, z_yolo[f, s, 1] - ocy)
                if iou_yo > 0.30 or d_yo < 90.0:
                    yolo_valid[f, s] = False
                    z_yolo[f, s] = np.nan
            if prim_valid[f, s]:
                iou_po = box_iou_vec(prim_boxes[f, s], other_box)
                d_po = np.hypot(z_prim[f, s, 0] - ocx, z_prim[f, s, 1] - ocy)
                if iou_po > 0.45 or d_po < 70.0:
                    prim_valid[f, s] = False
                    z_prim[f, s] = np.nan

    # Estimate training-free log-scale offset and bias for body_prior per side from consensus frames.
    z_bp = np.full((T, 2, 3), np.nan, dtype=np.float64)
    bp_valid = cues.bp_valid.copy()
    for s in SIDES:
        agree = np.zeros(T, dtype=bool)
        for f in range(T):
            if prim_valid[f, s] and yolo_valid[f, s]:
                if box_iou_vec(prim_boxes[f, s], yolo_boxes[f, s]) >= 0.60 and cues.wr_conf[f, s] >= 0.65:
                    agree[f] = True
        idx_ag = np.flatnonzero(agree & bp_valid[:, s] & (cues.bp_size[:, s] > 20.0))
        if len(idx_ag) >= 10:
            ds_med = float(np.median(z_prim[idx_ag, s, 2] - np.log(cues.bp_size[idx_ag, s])))
            dx_med = float(np.median(z_prim[idx_ag, s, 0] - cues.bp_centre[idx_ag, s, 0]))
            dy_med = float(np.median(z_prim[idx_ag, s, 1] - cues.bp_centre[idx_ag, s, 1]))
            # Shrink noisy center offset to avoid overfitting arm pose orientation.
            dx_med = float(np.clip(0.5 * dx_med, -60.0, 60.0))
            dy_med = float(np.clip(0.5 * dy_med, -60.0, 60.0))
        else:
            ds_med, dx_med, dy_med = -0.15, 0.0, 0.0

        ok_bp = bp_valid[:, s] & np.isfinite(cues.bp_centre[:, s, 0]) & (cues.bp_size[:, s] > 20.0)
        z_bp[ok_bp, s, 0] = cues.bp_centre[ok_bp, s, 0] + dx_med
        z_bp[ok_bp, s, 1] = cues.bp_centre[ok_bp, s, 1] + dy_med
        z_bp[ok_bp, s, 2] = np.clip(np.log(cues.bp_size[ok_bp, s]) + ds_med, np.log(40.0), np.log(900.0))
        bp_valid[:, s] = ok_bp

    return {
        "z_prim": z_prim,
        "prim_valid": prim_valid,
        "prim_boxes": prim_boxes,
        "z_yolo": z_yolo,
        "yolo_valid": yolo_valid,
        "yolo_boxes": yolo_boxes,
        "z_bp": z_bp,
        "bp_valid": bp_valid,
    }


def _estimate_anisotropic_scales(z_prim: np.ndarray, prim_valid: np.ndarray,
                                 z_yolo: np.ndarray, yolo_valid: np.ndarray,
                                 prim_boxes: np.ndarray, yolo_boxes: np.ndarray, s: int) -> Tuple[np.ndarray, np.ndarray]:
    """Training-free MAD estimates for 1st and 2nd temporal differences on clean consensus pairs."""
    T = len(z_prim)
    clean = np.zeros(T, dtype=bool)
    for f in range(T):
        if prim_valid[f, s] and yolo_valid[f, s]:
            if box_iou_vec(prim_boxes[f, s], yolo_boxes[f, s]) >= 0.55:
                clean[f] = True
    z_clean = 0.5 * (z_prim[:, s] + z_yolo[:, s])

    d1_list = []
    d2_list = []
    for f in range(1, T):
        if clean[f] and clean[f - 1]:
            d1_list.append(np.abs(z_clean[f] - z_clean[f - 1]))
    for f in range(1, T - 1):
        if clean[f - 1] and clean[f] and clean[f + 1]:
            d2_list.append(np.abs(z_clean[f + 1] - 2.0 * z_clean[f] + z_clean[f - 1]))

    if len(d1_list) >= 15:
        d1 = np.array(d1_list)
        mad1 = 1.4826 * np.median(d1, axis=0)
    else:
        mad1 = np.array([32.0, 32.0, 0.055], dtype=np.float64)

    if len(d2_list) >= 15:
        d2 = np.array(d2_list)
        mad2 = 1.4826 * np.median(d2, axis=0)
    else:
        mad2 = np.array([22.0, 22.0, 0.050], dtype=np.float64)

    mad1 = np.maximum(mad1, [18.0, 18.0, 0.035])
    mad2 = np.maximum(mad2, [16.0, 16.0, 0.035])
    # Clamp upper tail so outliers don't inflate kinematic scale.
    mad1 = np.minimum(mad1, [75.0, 75.0, 0.14])
    mad2 = np.minimum(mad2, [60.0, 60.0, 0.12])
    return mad1, mad2


def _compute_active_mask(prim_valid: np.ndarray, yolo_valid: np.ndarray, bp_valid: np.ndarray,
                         wr_conf: np.ndarray, fill_edges: bool = False) -> np.ndarray:
    """Determine where a hand is genuinely active vs completely absent at session start/end."""
    T = len(prim_valid)
    has_strong = prim_valid | yolo_valid | (bp_valid & (wr_conf >= 0.45))
    if fill_edges:
        return np.ones(T, dtype=bool)
    idx = np.flatnonzero(has_strong)
    if len(idx) == 0:
        return np.zeros(T, dtype=bool)
    active = np.zeros(T, dtype=bool)
    first_i, last_i = int(idx[0]), int(idx[-1])
    # Start right at first observed active frame (avoid inventing leading phantom frame before entry)
    # and allow at most 1 trailing frame inside clip/session boundary.
    lo = first_i
    hi = min(T - 1, last_i)
    active[lo:hi + 1] = True
    return active


def _build_consensus_anchor(cals: Dict[str, np.ndarray], cues: SessionCues, s: int,
                            mad1: np.ndarray) -> np.ndarray:
    """Initialize trajectory baseline via multi-cue consensus + local Hampel rejection."""
    T = cues.n_frames
    z_init = np.full((T, 3), np.nan, dtype=np.float64)
    zp, pv = cals["z_prim"][:, s], cals["prim_valid"][:, s]
    zy, yv = cals["z_yolo"][:, s], cals["yolo_valid"][:, s]
    zb, bv = cals["z_bp"][:, s], cals["bp_valid"][:, s]

    # Step A: point-wise robust estimate per frame.
    for f in range(T):
        cands = []
        ws = []
        if pv[f]:
            cands.append(zp[f])
            ws.append(2.0)
        if yv[f]:
            cands.append(zy[f])
            ws.append(1.6 if cues.wr_conf[f, s] >= 0.3 else 0.9)
        if bv[f]:
            cands.append(zb[f])
            ws.append(0.35 if cues.wr_conf[f, s] >= 0.5 else 0.18)
        if not cands:
            continue
        arr = np.asarray(cands, dtype=np.float64)
        warr = np.asarray(ws, dtype=np.float64)
        if len(arr) == 1:
            z_init[f] = arr[0]
        elif len(arr) == 2:
            dxy = np.hypot(arr[0, 0] - arr[1, 0], arr[0, 1] - arr[1, 1])
            ds = abs(arr[0, 2] - arr[1, 2])
            if dxy < 140.0 and ds < 0.35:
                z_init[f] = (warr[:, None] * arr).sum(axis=0) / warr.sum()
            else:
                z_init[f] = arr[int(np.argmax(warr))]
        else:
            # 3 cues: pairwise agreements pick consensus pair.
            d01 = np.hypot(arr[0, 0] - arr[1, 0], arr[0, 1] - arr[1, 1]) + 200.0 * abs(arr[0, 2] - arr[1, 2])
            d02 = np.hypot(arr[0, 0] - arr[2, 0], arr[0, 1] - arr[2, 1]) + 200.0 * abs(arr[0, 2] - arr[2, 2])
            d12 = np.hypot(arr[1, 0] - arr[2, 0], arr[1, 1] - arr[2, 1]) + 200.0 * abs(arr[1, 2] - arr[2, 2])
            if d01 <= 150.0:
                z_init[f] = (warr[0] * arr[0] + warr[1] * arr[1]) / (warr[0] + warr[1])
            elif d12 <= 180.0:
                z_init[f] = (warr[1] * arr[1] + warr[2] * arr[2]) / (warr[1] + warr[2])
            elif d02 <= 180.0:
                z_init[f] = (warr[0] * arr[0] + warr[2] * arr[2]) / (warr[0] + warr[2])
            else:
                # Total disagreement: prefer calibrated BP if wc moderate, else spatial median.
                z_init[f] = np.median(arr, axis=0)

    # Step B: sliding median (Hampel) suppressor for short 1-4 frame spikes when isolated.
    z_hampel = z_init.copy()
    step_lim = np.array([max(140.0, 4.0 * mad1[0]), max(140.0, 4.0 * mad1[1]), 0.38])
    half_w = 4
    for f in range(T):
        lo, hi = max(0, f - half_w), min(T, f + half_w + 1)
        win_pts = z_init[lo:hi]
        ok_w = np.isfinite(win_pts[:, 0])
        if ok_w.sum() >= 3 and np.isfinite(z_init[f, 0]):
            med = np.median(win_pts[ok_w], axis=0)
            if (np.hypot(z_init[f, 0] - med[0], z_init[f, 1] - med[1]) > 1.8 * step_lim[0] or
                    abs(z_init[f, 2] - med[2]) > step_lim[2]):
                z_hampel[f] = med

    # Step C: linearly fill remaining interior gaps as warm-start initialization (LFlow Eq. 20).
    ok = np.isfinite(z_hampel[:, 0])
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return np.zeros((T, 3), dtype=np.float64)
    for d in range(3):
        z_hampel[:, d] = np.interp(np.arange(T), idx, z_hampel[idx, d])
    return z_hampel


def compute_exact_divunc_3d(
    z_eval: np.ndarray,
    cals: Dict[str, np.ndarray],
    cues: SessionCues,
    z_kin_prior: np.ndarray,
    prior_std: np.ndarray,
    s: int,
    t_eval: float = 0.55,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact 3x3 closed-form Divergence is Uncertainty (DivUnc Eq. 10-11, 0 probes).

    For a local empirical Gaussian mixture prior at each frame (x_1 ~ sum_k pi_k N(mu_k, Sigma_k))
    under straight Flow Matching bridge Z_t = (1-t) Z_0 + t Z_1, Z_0 ~ N(0, diag(scale_norm^2)):
        Cov(Z_1 | Z_t) = ((1-t)^2 / t) [I + (1-t) J_{v*}(Z_t, t)] (in standardized units)
    equals exact Bayesian conditional covariance E[Cov_k] + Cov_k(E[Z_1|Z_t, k]), clamped >= 0.

    Returns (U_trace (T,), sigma_diag (T, 3) in [px, px, logL], analytic_div_v (T,)).
    """
    T = cues.n_frames
    scale_norm = np.array([100.0, 100.0, 0.30], dtype=np.float64)
    var_z0 = scale_norm ** 2

    zp, pv = cals["z_prim"][:, s], cals["prim_valid"][:, s]
    zy, yv = cals["z_yolo"][:, s], cals["yolo_valid"][:, s]
    zb, bv = cals["z_bp"][:, s], cals["bp_valid"][:, s]

    inv_t = max(float(t_eval), 1e-3)
    one_m_t = max(1.0 - float(t_eval), 1e-3)

    # Fixed M=4 hypotheses: [0: kinematic, 1: prim, 2: yolo, 3: body_prior], shape (T, 4, 3).
    mus = np.zeros((T, 4, 3), dtype=np.float64)
    vars_1 = np.ones((T, 4, 3), dtype=np.float64)
    pis = np.zeros((T, 4), dtype=np.float64)
    valid_m = np.zeros((T, 4), dtype=bool)

    valid_m[:, 0] = True
    mus[:, 0, :] = np.nan_to_num(z_kin_prior, 0.0)
    vars_1[:, 0, :] = np.maximum(prior_std ** 2, 1e-6)
    pis[:, 0] = np.where(pv | yv, 0.25, np.where(bv, 0.55, 1.0))

    sc_p = np.where(np.isfinite(cues.fah_scores[:, s]), cues.fah_scores[:, s], 0.75)
    valid_m[:, 1] = pv
    mus[pv, 1, :] = zp[pv]
    v_pxy = (18.0 + 30.0 * np.maximum(0.0, 0.9 - sc_p)) ** 2
    v_ps = (0.065 + 0.08 * np.maximum(0.0, 0.9 - sc_p)) ** 2
    vars_1[:, 1, :] = np.stack([v_pxy, v_pxy, v_ps], axis=1)
    pis[:, 1] = np.where(pv, 0.45 * np.maximum(0.25, sc_p), 0.0)

    sc_y = np.where(np.isfinite(cues.yolo_scores[:, s]), cues.yolo_scores[:, s], 0.70)
    valid_m[:, 2] = yv
    mus[yv, 2, :] = zy[yv]
    v_yxy = (22.0 + 35.0 * np.maximum(0.0, 0.9 - sc_y)) ** 2
    v_ys = (0.075 + 0.09 * np.maximum(0.0, 0.9 - sc_y)) ** 2
    vars_1[:, 2, :] = np.stack([v_yxy, v_yxy, v_ys], axis=1)
    pis[:, 2] = np.where(yv, 0.35 * np.maximum(0.25, sc_y), 0.0)

    wc = cues.wr_conf[:, s]
    valid_m[:, 3] = bv
    mus[bv, 3, :] = zb[bv]
    v_bxy = (95.0 + 130.0 * np.maximum(0.0, 0.8 - wc)) ** 2
    v_bs = (0.28 + 0.25 * np.maximum(0.0, 0.8 - wc)) ** 2
    vars_1[:, 3, :] = np.stack([v_bxy, v_bxy, v_bs], axis=1)
    pis[:, 3] = np.where(bv, np.where(pv | yv, 0.18, 0.45), 0.0)

    pis /= np.maximum(pis.sum(axis=1, keepdims=True), 1e-12)
    zt = inv_t * np.nan_to_num(z_eval, 0.0)[:, None, :]  # (T, 1, 3)
    sig_zt = (one_m_t ** 2) * var_z0[None, None, :] + (inv_t ** 2) * vars_1  # (T, 4, 3)
    diff_zt = zt - inv_t * mus  # (T, 4, 3)

    log_lik = -0.5 * np.sum((diff_zt ** 2) / sig_zt + np.log(sig_zt), axis=2) + np.log(pis + 1e-12)
    log_lik = np.where(valid_m, log_lik, -1e9)
    log_lik -= log_lik.max(axis=1, keepdims=True)
    gamma = np.where(valid_m, np.exp(log_lik), 0.0)
    gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-12)

    gain_k = (inv_t * vars_1) / sig_zt  # (T, 4, 3)
    m_k = mus + gain_k * diff_zt
    cov_within = vars_1 * (1.0 - inv_t * gain_k)

    m_bar = np.sum(gamma[:, :, None] * m_k, axis=1, keepdims=True)
    cov_between = np.sum(gamma[:, :, None] * ((m_k - m_bar) ** 2), axis=1)
    cov_total = np.maximum(np.sum(gamma[:, :, None] * cov_within, axis=1) + cov_between, 0.0)

    cov_norm = cov_total / var_z0[None, :]
    pref = (one_m_t ** 2) / inv_t
    j_diag = (cov_norm / pref - 1.0) / one_m_t
    div_v = np.sum(j_diag, axis=1)
    U_trace = np.maximum(np.sum(cov_norm, axis=1), 0.0)
    sig_diag = np.sqrt(cov_total)
    return U_trace, sig_diag, div_v


def _solve_banded_spd_1d(diag_0: np.ndarray, diag_1: np.ndarray, diag_2: np.ndarray,
                         rhs: np.ndarray) -> np.ndarray:
    """Solve pentadiagonal SPD system via scipy cholesky_banded in O(T)."""
    T = len(diag_0)
    d0_safe = np.maximum(diag_0, 1e-8)
    if T <= 2:
        A = np.diag(d0_safe)
        if T == 2:
            A[0, 1] = A[1, 0] = diag_1[0]
        return np.linalg.solve(A, rhs)
    ab = np.zeros((3, T), dtype=np.float64)
    # Upper banded format: row 0 = 2nd superdiag, row 1 = 1st superdiag, row 2 = main diag.
    ab[0, 2:] = diag_2
    ab[1, 1:] = diag_1
    ab[2, :] = d0_safe
    cb = cholesky_banded(ab, lower=False)
    return cho_solve_banded((cb, False), rhs)


def _assemble_kinematic_bands(T: int, w_d1: float, w_d2: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build upper banded diagonals (d0, d1, d2) for w_d1 * D1^T D1 + w_d2 * D2^T D2."""
    d0 = np.zeros(T, dtype=np.float64)
    d1 = np.zeros(max(T - 1, 0), dtype=np.float64)
    d2 = np.zeros(max(T - 2, 0), dtype=np.float64)
    if T >= 2 and w_d1 > 0.0:
        d0[:-1] += w_d1
        d0[1:] += w_d1
        d1 -= w_d1
    if T >= 3 and w_d2 > 0.0:
        d0[:-2] += w_d2
        d0[1:-1] += 4.0 * w_d2
        d0[2:] += w_d2
        d1[:-1] -= 2.0 * w_d2
        d1[1:] -= 2.0 * w_d2
        d2 += w_d2
    return d0, d1, d2


def solve_flower_lflow_global(
    cues: SessionCues,
    cals: Dict[str, np.ndarray],
    s: int,
    active: np.ndarray,
    n_steps: int = 8,
    t_start: float = 0.65,
) -> Dict[str, np.ndarray]:
    """Direction 1: Global Bi-Directional Flower (Sec 3 & 6) + LFlow (Sec 4.1) + DivUnc solver."""
    T = cues.n_frames
    mad1, mad2 = _estimate_anisotropic_scales(
        cals["z_prim"], cals["prim_valid"], cals["z_yolo"], cals["yolo_valid"],
        cals["prim_boxes"], cals["yolo_boxes"], s
    )

    # Prior kinematic smoothness parameters (anisotropic per axis: xy vs log L).
    # In log-L we smooth slightly stronger than center xy to suppress scale flicker.
    sig_acc = np.array([mad2[0], mad2[1], mad2[2]], dtype=np.float64)
    sig_vel = np.array([2.5 * mad1[0], 2.5 * mad1[1], 2.5 * mad1[2]], dtype=np.float64)
    w_d2_axis = 1.0 / (sig_acc ** 2)
    w_d1_axis = 1.0 / (sig_vel ** 2)

    # Warm start (LFlow Eq. 20) from cross-cue consensus.
    z_warm = _build_consensus_anchor(cals, cues, s, mad1)
    # Initialize trajectory state at t_s with noise-free warm start (gamma=0 per Flower App).
    z_t = t_start * z_warm.copy()
    z_hat = z_warm.copy()

    zp, pv = cals["z_prim"][:, s], cals["prim_valid"][:, s]
    zy, yv = cals["z_yolo"][:, s], cals["yolo_valid"][:, s]
    zb, bv = cals["z_bp"][:, s], cals["bp_valid"][:, s]

    ts = np.linspace(t_start, 0.985, n_steps)
    huber_thr = np.array([2.4, 2.4, 2.2], dtype=np.float64)  # normalized residual threshold (Sec 6 IRLS)

    for k, tk in enumerate(ts):
        nu_t = max((1.0 - tk) / np.hypot(tk, 1.0 - tk), 0.04)
        # Step 1 (Flower Eq. 3): Flow-consistent Gaussian kinematic destination z_hat_1(z_t)
        # Closed-form linear-Gaussian flow velocity toward smoothed kinematic manifold.
        b0, b1, b2 = np.zeros((3, T)), np.zeros((3, max(T - 1, 0))), np.zeros((3, max(T - 2, 0)))
        z_smooth_dest = np.empty_like(z_hat)
        # Estimate global kinematic velocity regularization strength annealed with t.
        kin_pull = 1.0 / max(nu_t ** 2, 1e-3) * np.array([mad1[0] ** 2, mad1[1] ** 2, mad1[2] ** 2]) * 0.08
        for d in range(3):
            kd0, kd1, kd2 = _assemble_kinematic_bands(T, w_d1_axis[d], w_d2_axis[d])
            pull_d = 1.0 / ((nu_t * mad1[d] * 1.4) ** 2 + 1e-6)
            z_smooth_dest[:, d] = _solve_banded_spd_1d(kd0 + pull_d, kd1, kd2, pull_d * z_hat[:, d])
            b0[d], b1[d], b2[d] = kd0, kd1, kd2

        # Destination estimate convexly blends current flow state & kinematic prediction.
        z_pred_1 = (1.0 - tk) * z_smooth_dest + tk * z_hat

        # Step 2 (Flower Eq. 4-5 + Sec 6 Nonlinear Huber/IRLS + LFlow Eq. 12 covariance):
        # Propagated prior uncertainty variance diag(Sigma_t) along trajectory scales with nu_t.
        # In interior gaps where observations are missing, Sigma_t remains wide.
        sigma_prior_step = (nu_t * np.array([2.2 * mad1[0], 2.2 * mad1[1], 2.0 * mad1[2]])) ** 2

        total_prec = np.zeros((T, 3), dtype=np.float64)
        total_rhs = np.zeros((T, 3), dtype=np.float64)

        # Measurement likelihood terms per cue with LFlow Eq. (12) S = R_m + J_h Sigma_t J_h^T
        # Linearized in log-scale using J_h(z) = diag(1, 1, L) -> in z-space effective R_m,s = (sig_L/L)^2 + sig_z_prior^2.
        L_cur = np.exp(np.clip(z_pred_1[:, 2], np.log(20.0), np.log(1200.0)))
        # Approximate propagated variance in measurement space transformed back to z-space precision:
        sig_t_eff = sigma_prior_step[None, :]  # (T, 3)

        # Anchor softly to Step 1 destination z_pred_1 (proximal term nu_t^-2).
        prox_prec = 1.0 / np.maximum(sigma_prior_step, 1e-6)
        total_prec += 0.20 * prox_prec[None, :]
        total_rhs += (0.20 * prox_prec[None, :]) * z_pred_1

        # Boost reliability on frames where primary & YOLO tightly agree (fast clean turns follow tightly).
        agree_mask = pv & yv & (np.hypot(zp[:, 0] - zy[:, 0], zp[:, 1] - zy[:, 1]) < 45.0) & (np.abs(zp[:, 2] - zy[:, 2]) < 0.16)
        agree_boost = np.where(agree_mask[:, None], 1.5, 1.0)

        cue_specs = []
        # Cue 1: FAH/SAM primary
        sc_p = np.where(np.isfinite(cues.fah_scores[:, s]), np.clip(cues.fah_scores[:, s], 0.25, 1.0), 0.72)
        sig_p_xy = 14.0 + 36.0 * (1.0 - sc_p)
        sig_p_s = 0.055 + 0.14 * (1.0 - sc_p)
        R_p = np.stack([sig_p_xy ** 2, sig_p_xy ** 2, sig_p_s ** 2], axis=1)
        cue_specs.append(("prim", zp, pv, R_p, agree_boost))

        # Cue 2: YOLO
        sc_y = np.where(np.isfinite(cues.yolo_scores[:, s]), np.clip(cues.yolo_scores[:, s], 0.25, 1.0), 0.65)
        sig_y_xy = 18.0 + 44.0 * (1.0 - sc_y)
        sig_y_s = 0.065 + 0.16 * (1.0 - sc_y)
        R_y = np.stack([sig_y_xy ** 2, sig_y_xy ** 2, sig_y_s ** 2], axis=1)
        cue_specs.append(("yolo", zy, yv, R_y, 0.85 * agree_boost))

        # Cue 3: calibrated Body Prior (wide variance, low confidence weight, crucial in dropouts!)
        wc = np.clip(cues.wr_conf[:, s], 0.08, 1.0)
        sig_b_xy = 95.0 + 135.0 * (1.0 - wc)
        sig_b_s = 0.30 + 0.28 * (1.0 - wc)
        R_b = np.stack([sig_b_xy ** 2, sig_b_xy ** 2, sig_b_s ** 2], axis=1)
        cue_specs.append(("bp", zb, bv, R_b, np.full((T, 1), 0.75, dtype=np.float64)))

        for cname, y_c, v_c, R_c, base_w in cue_specs:
            # Propagated variance in (cx, cy, log L) space (LFlow Eq. 12 diagonal Woodbury approx):
            # Transform pixel-scale variance in Jacobian J_h = diag(1, 1, L): already in z-space for xy & logL.
            S_c = R_c + 0.5 * sig_t_eff
            res = y_c - z_pred_1
            std_c = np.sqrt(np.maximum(S_c, 1e-6))
            z_res = np.abs(res) / std_c  # (T, 3)

            # Spatial Euclidean Mahalanobis check for outlier gating (Problem 2!).
            sp_mahal = np.sqrt(z_res[:, 0] ** 2 + z_res[:, 1] ** 2)
            sc_mahal = z_res[:, 2]

            w_robust = np.ones((T, 3), dtype=np.float64)
            # Tukey/Huber hybrid: downweight smoothly, hard-suppress extreme FPs (> 4.2 sigma).
            if cname in ("prim", "yolo"):
                # Coupled xy gating: if xy jumps together, downweight both x and y + s gently.
                mask_mild_xy = sp_mahal > huber_thr[0]
                sp_safe = np.maximum(sp_mahal, 1e-6)
                w_xy = np.where(mask_mild_xy, huber_thr[0] / sp_safe, 1.0)
                w_xy = np.where(sp_mahal > 4.2, (huber_thr[0] / sp_safe) ** 3 * 0.15, w_xy)
                sc_safe = np.maximum(sc_mahal, 1e-6)
                w_s = np.where(sc_mahal > huber_thr[2], huber_thr[2] / sc_safe, 1.0)
                w_s = np.where(sc_mahal > 3.8, (huber_thr[2] / sc_safe) ** 3 * 0.10, w_s)
                # Suppress isolated primary scale explosions when YOLO disagrees strongly (e.g. f=1683!).
                w_robust[:, 0] = w_xy
                w_robust[:, 1] = w_xy
                w_robust[:, 2] = w_s * np.minimum(1.0, w_xy * 1.5)
            else:
                # For BP: downweight only very gross anomalies (> 3.5 sigma) with softer Huber.
                w_xy = np.where(sp_mahal > 2.8, 2.8 / np.maximum(sp_mahal, 1e-6), 1.0)
                w_robust[:, 0] = w_xy
                w_robust[:, 1] = w_xy
                w_robust[:, 2] = np.where(sc_mahal > 2.5, 2.5 / np.maximum(sc_mahal, 1e-6), 1.0)

            valid_mask = v_c[:, None] & np.isfinite(y_c)
            prec_c = np.where(valid_mask, (base_w * w_robust) / np.maximum(S_c, 1e-6), 0.0)
            total_prec += prec_c
            total_rhs += prec_c * np.where(valid_mask, y_c, 0.0)

        # Solve banded MAP update (Flower Step 2, gamma = 0) across all 2,733 frames per axis!
        mu_t = np.empty_like(z_pred_1)
        for d in range(3):
            # Mildly relax temporal smoothness on high-agreement fast motion while keeping strong
            # smoothing across gaps & outliers where observation precision is low.
            mu_t[:, d] = _solve_banded_spd_1d(b0[d] + total_prec[:, d], b1[d], b2[d], total_rhs[:, d])

        # Step 3 (Flower gamma=0 deterministic progression along interpolant):
        z_hat = mu_t
        t_next = ts[min(k + 1, n_steps - 1)]
        z_t = t_next * mu_t

    # Compute kinematic prior curve and gap-aware std for DivUnc evaluation.
    obs_prec = np.where(pv | yv, 1.0 / (mad1[0] ** 2), np.where(bv, 0.15 / (mad1[0] ** 2), 0.0))
    prior_std = np.empty((T, 3), dtype=np.float64)
    # Track distance to nearest strong FAH/YOLO observation to reflect growing gap uncertainty.
    dist_gap = np.zeros(T, dtype=np.float64)
    last_good = -999
    strong = pv | yv
    fwd = np.full(T, 999.0)
    bwd = np.full(T, 999.0)
    for f in range(T):
        if strong[f]:
            last_good = f
        if last_good >= 0:
            fwd[f] = float(f - last_good)
    next_good = 10 ** 9
    for f in range(T - 1, -1, -1):
        if strong[f]:
            next_good = f
        if next_good < 10 ** 8:
            bwd[f] = float(next_good - f)
    dist_gap = np.minimum(fwd, bwd)
    for d, m1 in enumerate(mad1):
        prior_std[:, d] = np.clip((0.7 + 0.55 * dist_gap) * m1, m1 * 0.7, m1 * 4.5)

    # Evaluate local DivUnc using neighbor average as kinematic reference.
    z_kin_ref = z_hat.copy()
    if T >= 3:
        z_kin_ref[1:-1] = 0.5 * (z_hat[:-2] + z_hat[2:])
    U_trace, sig_diag, div_v = compute_exact_divunc_3d(z_hat, cals, cues, z_kin_ref, prior_std, s, t_eval=0.55)

    # Mask out genuine off-frame head/tail frames if fill_edges is False.
    z_out = z_hat.copy()
    z_out[~active] = np.nan
    return {
        "z": z_out,
        "boxes": cxs_to_xyxy(z_out, frame_wh=cues.frame_wh),
        "valid": active.copy(),
        "U": U_trace,
        "sig_diag": sig_diag,
        "div_v": div_v,
        "mad1": mad1,
    }


def solve_causal_lflow_flower(
    cues: SessionCues,
    cals: Dict[str, np.ndarray],
    s: int,
    active: np.ndarray,
    use_rts: bool = False,
    flower_inner_steps: int = 4,
) -> Dict[str, np.ndarray]:
    """Direction 2: Causal (0-lookahead) LFlow-Kalman + Local Flower Sec 6 Stepwise Refinement.

    Optionally applies RTS backward smoother when `use_rts=True`.
    """
    T = cues.n_frames
    mad1, mad2 = _estimate_anisotropic_scales(
        cals["z_prim"], cals["prim_valid"], cals["z_yolo"], cals["yolo_valid"],
        cals["prim_boxes"], cals["yolo_boxes"], s
    )

    dt = 1.0
    # 6D state: [cx, cy, s, vx, vy, vs]
    F = np.eye(6, dtype=np.float64)
    F[0, 3] = F[1, 4] = F[2, 5] = dt
    # Damped velocity decay (0.88) prevents runaway drift in long blind extrapolations.
    F[3, 3] = F[4, 4] = 0.88
    F[5, 5] = 0.85

    q_acc = np.array([mad2[0], mad2[1], mad2[2]], dtype=np.float64) ** 2
    Q = np.zeros((6, 6), dtype=np.float64)
    for d in range(3):
        Q[d, d] = 0.35 * q_acc[d]
        Q[d, d + 3] = Q[d + 3, d] = 0.55 * q_acc[d]
        Q[d + 3, d + 3] = 1.15 * q_acc[d]

    H = np.zeros((3, 6), dtype=np.float64)
    H[0, 0] = H[1, 1] = H[2, 2] = 1.0

    zp, pv = cals["z_prim"][:, s], cals["prim_valid"][:, s]
    zy, yv = cals["z_yolo"][:, s], cals["yolo_valid"][:, s]
    zb, bv = cals["z_bp"][:, s], cals["bp_valid"][:, s]

    xs_filt = np.full((T, 6), np.nan, dtype=np.float64)
    Ps_filt = np.zeros((T, 6, 6), dtype=np.float64)
    xs_pred = np.full((T, 6), np.nan, dtype=np.float64)
    Ps_pred = np.zeros((T, 6, 6), dtype=np.float64)
    U_arr = np.zeros(T, dtype=np.float64)
    sig_arr = np.zeros((T, 3), dtype=np.float64)
    div_arr = np.zeros(T, dtype=np.float64)

    initialized = False
    x = np.zeros(6, dtype=np.float64)
    P = np.diag([400.0, 400.0, 0.25, 900.0, 900.0, 0.09])
    miss_streak = 0

    for f in range(T):
        if not active[f]:
            continue
        has_any = pv[f] or yv[f] or bv[f]
        if not initialized:
            if not has_any:
                continue
            # Require either two cues or non-extreme initial cue before locking causal tracker.
            if pv[f] and yv[f] and box_iou_vec(cals["prim_boxes"][f, s], cals["yolo_boxes"][f, s]) > 0.4:
                x[:3] = 0.55 * zp[f] + 0.45 * zy[f]
            elif yv[f]:
                x[:3] = zy[f]
            elif bv[f]:
                x[:3] = zb[f]
            elif pv[f]:
                # Avoid starting directly on a single wild low-conf FAH speck if next frame disagrees.
                if (f + 1 < T and yv[f + 1] and
                        np.hypot(zp[f, 0] - zy[f + 1, 0], zp[f, 1] - zy[f + 1, 1]) > 420.0 and
                        cues.wr_conf[f, s] < 0.35):
                    continue
                x[:3] = zp[f]
            x[3:] = 0.0
            P = np.diag([900.0, 900.0, 0.16, mad1[0] ** 2, mad1[1] ** 2, mad1[2] ** 2])
            xs_pred[f] = x.copy()
            Ps_pred[f] = P.copy()
            xs_filt[f] = x.copy()
            Ps_filt[f] = P.copy()
            initialized = True
            miss_streak = 0
            continue

        # Predict (LFlow anisotropic state propagation)
        x_p = F @ x
        P_p = F @ P @ F.T + Q
        xs_pred[f] = x_p
        Ps_pred[f] = P_p

        # Build local 3-cue observation list (diagonal variances stored as (3,) vectors for speed)
        cands = []
        if pv[f]:
            sc = float(cues.fah_scores[f, s]) if np.isfinite(cues.fah_scores[f, s]) else 0.72
            r_p = np.array([(15.0 + 35.0 * (1.0 - sc)) ** 2] * 2 + [(0.055 + 0.14 * (1.0 - sc)) ** 2])
            cands.append(("prim", zp[f], r_p, 1.0))
        if yv[f]:
            sc = float(cues.yolo_scores[f, s]) if np.isfinite(cues.yolo_scores[f, s]) else 0.65
            r_y = np.array([(20.0 + 42.0 * (1.0 - sc)) ** 2] * 2 + [(0.065 + 0.16 * (1.0 - sc)) ** 2])
            cands.append(("yolo", zy[f], r_y, 0.85))
        if bv[f]:
            wc = float(cues.wr_conf[f, s])
            r_b = np.array([(100.0 + 130.0 * (1.0 - wc)) ** 2] * 2 + [(0.30 + 0.25 * (1.0 - wc)) ** 2])
            cands.append(("bp", zb[f], r_b, 0.75))

        prim_yolo_agree = False
        if pv[f] and yv[f]:
            if box_iou_vec(cals["prim_boxes"][f, s], cals["yolo_boxes"][f, s]) >= 0.45:
                prim_yolo_agree = True

        P_prior_diag = np.maximum(np.diag(P_p[:3, :3]), 1e-6)
        P_prior_inv = np.linalg.inv(P_p[:3, :3] + 1e-6 * np.eye(3))
        accepted_obs = []

        for cname, y_c, r_vec, bw in cands:
            s_vec = r_vec + P_prior_diag
            d_v = y_c - x_p[:3]
            d_mahal_xy = np.hypot(d_v[0] / np.sqrt(s_vec[0]), d_v[1] / np.sqrt(s_vec[1]))
            d_mahal_s = abs(d_v[2]) / np.sqrt(s_vec[2])
            gate_xy = 4.5 + 0.6 * min(miss_streak, 5)
            # When FAH & YOLO agree cleanly with high RTMPose conf, trust re-lock immediately.
            relock_ok = prim_yolo_agree and cname in ("prim", "yolo") and cues.wr_conf[f, s] >= 0.50
            if relock_ok:
                gate_xy = max(gate_xy, 12.0)
            if d_mahal_xy > gate_xy and cname != "bp":
                continue
            if d_mahal_s > 4.0 and cname == "prim" and yv[f] and abs(zy[f, 2] - x_p[2]) < 0.25:
                r_mod = r_vec.copy()
                r_mod[2] = 1e4
                accepted_obs.append((cname, y_c, r_mod, bw * (1.5 if relock_ok else 1.0)))
            else:
                accepted_obs.append((cname, y_c, r_vec, bw * (1.5 if relock_ok else 1.0)))

        if accepted_obs:
            miss_streak = 0
            z_flower = x_p[:3].copy()
            for tk in (0.65, 0.76, 0.87, 0.98):
                nu_t = max((1.0 - tk) / np.hypot(tk, 1.0 - tk), 0.05)
                Prec = P_prior_inv / max(nu_t ** 2 * 2.5, 0.35)
                rhs = Prec @ x_p[:3]
                for _, y_c, r_vec, bw in accepted_obs:
                    s_vec = r_vec + (nu_t ** 2) * 0.4 * P_prior_diag
                    res = y_c - z_flower
                    d_xy = np.hypot(res[0] / np.sqrt(s_vec[0]), res[1] / np.sqrt(s_vec[1]))
                    d_s = abs(res[2]) / np.sqrt(s_vec[2])
                    w_vec = np.array([bw * min(1.0, 2.4 / max(d_xy, 1e-6)),
                                      bw * min(1.0, 2.4 / max(d_xy, 1e-6)),
                                      bw * min(1.0, 2.2 / max(d_s, 1e-6))]) / np.maximum(s_vec, 1e-6)
                    Prec[0, 0] += w_vec[0]; Prec[1, 1] += w_vec[1]; Prec[2, 2] += w_vec[2]
                    rhs += w_vec * y_c
                z_flower = np.linalg.solve(Prec, rhs)

            r_eff_inv = np.zeros(3, dtype=np.float64)
            z_rhs = np.zeros(3, dtype=np.float64)
            for _, y_c, r_vec, bw in accepted_obs:
                res = y_c - z_flower
                s_vec = r_vec + P_prior_diag
                d_xy = np.hypot(res[0] / np.sqrt(s_vec[0]), res[1] / np.sqrt(s_vec[1]))
                d_s = abs(res[2]) / np.sqrt(s_vec[2])
                w_vec = np.array([bw * min(1.0, 2.4 / max(d_xy, 1e-6)),
                                  bw * min(1.0, 2.4 / max(d_xy, 1e-6)),
                                  bw * min(1.0, 2.2 / max(d_s, 1e-6))]) / np.maximum(r_vec, 1e-6)
                r_eff_inv += w_vec
                z_rhs += w_vec * y_c
            r_eff_diag = 1.0 / np.maximum(r_eff_inv, 1e-6)
            y_comb = r_eff_diag * z_rhs
            S_k = P_p[:3, :3] + np.diag(r_eff_diag)
            K_g = np.linalg.solve(S_k.T, P_p[:3, :]).T
            x = x_p + K_g @ (y_comb - x_p[:3])
            I_KH = np.eye(6) - K_g @ H
            P = I_KH @ P_p @ I_KH.T + (K_g * r_eff_diag[None, :]) @ K_g.T
        else:
            miss_streak += 1
            x, P = x_p, P_p

        xs_filt[f] = x.copy()
        Ps_filt[f] = P.copy()

    # Backfill leading active frames skipped before first clean initialization (e.g. f=3 speck before f=4)
    init_idx = np.flatnonzero(np.isfinite(xs_filt[:, 0]))
    if len(init_idx) > 0:
        first_valid = int(init_idx[0])
        for f in range(first_valid - 1, -1, -1):
            if active[f]:
                xs_filt[f] = xs_filt[f + 1]
                Ps_filt[f] = Ps_filt[f + 1]
                xs_pred[f] = xs_filt[f + 1]
                Ps_pred[f] = Ps_filt[f + 1]

    # Optional Rauch-Tung-Striebel backward smoothing (if use_rts=True)
    xs_out = xs_filt.copy()
    Ps_out = Ps_filt.copy()
    act_idx = np.flatnonzero(active)
    if use_rts and len(act_idx) >= 2:
        f_last = int(act_idx[-1])
        f_first = int(act_idx[0])
        for f in range(f_last - 1, f_first - 1, -1):
            if not (active[f] and active[f + 1] and np.isfinite(xs_pred[f + 1, 0])):
                continue
            G = np.linalg.solve(Ps_pred[f + 1].T + 1e-8 * np.eye(6), (Ps_filt[f] @ F.T).T).T
            xs_out[f] = xs_filt[f] + G @ (xs_out[f + 1] - xs_pred[f + 1])
            Ps_out[f] = Ps_filt[f] + G @ (Ps_out[f + 1] - Ps_pred[f + 1]) @ G.T

    # Compute exact 3x3 DivUnc alongside causal/RTS states.
    z_out = xs_out[:, :3].copy()
    prior_std = np.sqrt(np.maximum(np.diagonal(Ps_pred[:, :3, :3], axis1=1, axis2=2), 1e-6))
    prior_std = np.clip(prior_std, mad1[None, :] * 0.6, mad1[None, :] * 5.0)
    z_kin_ref = np.where(np.isfinite(xs_pred[:, :3]), xs_pred[:, :3], np.nan_to_num(z_out))
    z_eval_clean = np.nan_to_num(z_out, nan=0.0)
    U_arr, sig_arr, div_arr = compute_exact_divunc_3d(z_eval_clean, cals, cues, z_kin_ref, prior_std, s, t_eval=0.55)

    z_out[~active] = np.nan
    return {
        "z": z_out,
        "vel": xs_out[:, 3:].copy(),
        "boxes": cxs_to_xyxy(z_out, frame_wh=cues.frame_wh),
        "valid": active.copy(),
        "U": U_arr,
        "sig_diag": sig_arr,
        "div_v": div_arr,
        "mad1": mad1,
    }


def _simulate_ffmpeg_vf_fps(pts: np.ndarray, fps: float) -> np.ndarray:
    """Replicate FFmpeg vf_fps round=near packet selection rule on monotonic raw pts_time."""
    n_out = int(np.rint(float(pts[-1]) * fps)) + 1
    picked = np.empty(n_out, dtype=np.int32)
    cur = 0
    n_raw = len(pts)
    for k in range(n_out):
        t_cut = (k + 0.5) / fps
        while cur + 1 < n_raw and pts[cur + 1] < t_cut:
            cur += 1
        picked[k] = cur
    return picked


def _resolve_ffprobe() -> str:
    ff = getattr(settings, "FFMPEG", "ffmpeg")
    p = Path(ff)
    if p.name.startswith("ffmpeg"):
        cand = p.with_name(p.name.replace("ffmpeg", "ffprobe", 1))
        if cand.is_file():
            return str(cand)
    return shutil.which("ffprobe") or "ffprobe"


def _probe_pts_sec(vid: Path) -> Optional[np.ndarray]:
    if not vid.is_file():
        return None
    fp = _resolve_ffprobe()
    try:
        out = subprocess.check_output(
            [fp, "-v", "error", "-select_streams", "v", "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(vid)],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        vals = [float(line.lstrip("\ufeff").strip()) for line in out.splitlines() if line.strip()]
        if vals:
            return np.sort(np.asarray(vals, dtype=np.float64))
    except Exception:
        pass
    return None


def extract_clip_pts_sync(
    clip_dir: Path,
    T_in: int,
    fps_in: float = 10.0,
    fps_out: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly local timestamps (t_in, t_out, idx_in_to_out) for a single <=240-frame sub-video."""
    ratio = float(fps_out) / max(float(fps_in), 1e-6)
    pts = _probe_pts_sec(clip_dir / "clip.mp4")
    if pts is not None and len(pts) >= 2:
        t_in = pts[:T_in] if len(pts) >= T_in else np.concatenate(
            [pts, pts[-1] + np.arange(1, T_in - len(pts) + 1, dtype=np.float64) / max(fps_in, 1e-6)]
        )
    else:
        t_in = np.arange(T_in, dtype=np.float64) / max(float(fps_in), 1e-6)
    T_out = max(T_in, int(round(T_in * ratio)))
    t_out = np.arange(T_out, dtype=np.float64) / max(float(fps_out), 1e-6) + t_in[0]
    for arr, step in ((t_in, 1.0 / max(fps_in, 1.0)), (t_out, 1.0 / max(fps_out, 1.0))):
        for k in range(1, len(arr)):
            if arr[k] <= arr[k - 1]:
                arr[k] = arr[k - 1] + 0.5 * step
    idx_in = np.searchsorted(t_out, t_in - 1e-6).clip(0, len(t_out) - 1).astype(np.int32)
    return t_in, t_out, idx_in


def extract_video_pts_sync(
    session_dir: Path,
    T5: int,
    fps_in: float = 5.0,
    fps_out: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exact (t5_sec (T5,), t30_sec (T30,), idx_5_in_30 (T5,)) aligned to FFmpeg vf_fps."""
    cache = session_dir / "video_pts_sync.npz"
    if cache.is_file():
        z = np.load(cache)
        if int(z["t5"].shape[0]) == T5 and abs(float(z["fps_out"]) - fps_out) < 1e-3:
            return z["t5"].astype(np.float64), z["t30"].astype(np.float64), z["idx_5_in_30"].astype(np.int32)

    pts = _probe_pts_sec(session_dir / "video.mp4")
    if pts is not None and len(pts) > 10 and len(pts) >= T5:
        p5 = _simulate_ffmpeg_vf_fps(pts, fps_in)
        p30 = _simulate_ffmpeg_vf_fps(pts, fps_out)
        t5 = pts[p5]
        if len(t5) > T5:
            t5 = t5[:T5]
        elif len(t5) < T5:
            extra = t5[-1] + np.arange(1, T5 - len(t5) + 1, dtype=np.float64) / max(fps_in, 1e-6)
            t5 = np.concatenate([t5, extra])
        t30 = pts[p30]
        for arr, dt_step in ((t5, 1.0 / max(fps_in, 1.0)), (t30, 1.0 / max(fps_out, 1.0))):
            for idx_k in range(1, len(arr)):
                if arr[idx_k] <= arr[idx_k - 1]:
                    arr[idx_k] = arr[idx_k - 1] + 0.5 * dt_step
        idx_5_in_30 = np.searchsorted(t30, t5 - 1e-6).clip(0, len(t30) - 1).astype(np.int32)
        np.savez_compressed(cache, t5=t5, t30=t30, idx_5_in_30=idx_5_in_30, fps_out=np.array(fps_out, np.float32))
        return t5, t30, idx_5_in_30

    ratio = float(fps_out) / max(float(fps_in), 1e-6)
    T30 = int(round(T5 * ratio))
    t5 = (np.arange(T5, dtype=np.float64) * ratio + 0.5 * ratio) / max(float(fps_out), 1e-6)
    t30 = np.arange(T30, dtype=np.float64) / max(float(fps_out), 1e-6)
    idx_5_in_30 = np.rint(t5 * float(fps_out)).clip(0, max(T30 - 1, 0)).astype(np.int32)
    return t5, t30, idx_5_in_30


def upsample_to_30fps(
    z_5fps: np.ndarray,
    valid_5fps: np.ndarray,
    U_5fps: np.ndarray,
    frame_wh: Tuple[int, int],
    ratio: int = 6,
    method: str = "flower_lflow_global",
    vel_5fps: Optional[np.ndarray] = None,
    pad_u_gain: float = 0.04,
    t5_pts: Optional[np.ndarray] = None,
    t30_pts: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replace static zero-order hold forward fill with continuous timestamp-aligned reconstruction."""
    T5 = len(z_5fps)
    if t5_pts is not None and t30_pts is not None:
        t5 = np.asarray(t5_pts, dtype=np.float64)
        t30 = np.asarray(t30_pts, dtype=np.float64)
        T30 = len(t30)
        dt_5 = float(np.median(np.diff(t5))) if T5 > 1 else (1.0 / 5.0)
    else:
        T30 = T5 * ratio
        t5 = np.arange(T5, dtype=np.float64) * float(ratio)
        t30 = np.arange(T30, dtype=np.float64)
        dt_5 = float(ratio)

    z_30 = np.full((T30, 2, 3), np.nan, dtype=np.float64)
    v_30 = np.zeros((T30, 2), dtype=bool)
    u_30 = np.zeros((T30, 2), dtype=np.float64)

    for s in SIDES:
        ok = valid_5fps[:, s] & np.isfinite(z_5fps[:, s, 0])
        if ok.sum() < 2:
            continue

        if method == "causal_lflow_flower" and vel_5fps is not None:
            # Causal velocity forward projection driven by actual time delta (vel is per-5fps-step).
            gamma = 0.25
            for f30 in range(T30):
                b = int(np.searchsorted(t5, t30[f30], side="right")) - 1
                if b < 0:
                    if not ok[0]:
                        continue
                    b = 0
                if not ok[b]:
                    continue
                delta = float(t30[f30] - t5[b]) / max(dt_5, 1e-6)
                scale_dt = (1.0 - np.exp(-gamma * abs(delta))) / gamma * (1.0 if delta >= 0 else -0.5)
                vel = np.nan_to_num(vel_5fps[b, s], 0.0)
                z_30[f30, s] = z_5fps[b, s] + vel * scale_dt
                v_30[f30, s] = True
                u_30[f30, s] = U_5fps[b, s] * (1.0 + 0.35 * abs(delta))
        else:
            # Global/RTS continuous shape-preserving PCHIP C1 spline aligned to exact PTS seconds.
            f_idx = 0
            while f_idx < T5:
                if not ok[f_idx]:
                    f_idx += 1
                    continue
                j_idx = f_idx
                while j_idx < T5 and ok[j_idx]:
                    j_idx += 1
                sub_t = t5[f_idx:j_idx]
                sub_z = z_5fps[f_idx:j_idx, s]
                sub_u = U_5fps[f_idx:j_idx, s]
                inc = np.r_[True, np.diff(sub_t) > 1e-7]
                if not np.all(inc):
                    sub_t, sub_z, sub_u = sub_t[inc], sub_z[inc], sub_u[inc]

                t30_lo = 0 if f_idx == 0 else int(np.searchsorted(t30, sub_t[0] - 1e-6))
                t30_hi = T30 if j_idx == T5 else min(T30, int(np.searchsorted(t30, sub_t[-1] + dt_5 * 0.5)))
                if t30_hi <= t30_lo:
                    f_idx = j_idx
                    continue
                q_t = t30[t30_lo:t30_hi]

                if len(sub_t) >= 4:
                    for d in range(3):
                        itp = PchipInterpolator(sub_t, sub_z[:, d], extrapolate=False)
                        vals = itp(np.clip(q_t, sub_t[0], sub_t[-1]))
                        head_mask = q_t < sub_t[0]
                        if np.any(head_mask):
                            start_v = (sub_z[1, d] - sub_z[0, d]) / max(sub_t[1] - sub_t[0], 1e-6)
                            vals[head_mask] = sub_z[0, d] + 0.5 * start_v * (q_t[head_mask] - sub_t[0])
                        tail_mask = q_t > sub_t[-1]
                        if np.any(tail_mask):
                            end_v = (sub_z[-1, d] - sub_z[-2, d]) / max(sub_t[-1] - sub_t[-2], 1e-6)
                            vals[tail_mask] = sub_z[-1, d] + 0.5 * end_v * (q_t[tail_mask] - sub_t[-1])
                        z_30[t30_lo:t30_hi, s, d] = vals
                else:
                    for d in range(3):
                        z_30[t30_lo:t30_hi, s, d] = np.interp(q_t, sub_t, sub_z[:, d])

                u_30[t30_lo:t30_hi, s] = np.interp(q_t, sub_t, sub_u)
                v_30[t30_lo:t30_hi, s] = True
                f_idx = j_idx

    # Slight DivUnc safety pad on crop scale (never shrinks, protects fast gaps).
    pad_frac = np.where(v_30, np.clip(pad_u_gain * np.sqrt(np.maximum(u_30, 0.0)), 0.0, 0.18), 0.0)
    boxes_30 = cxs_to_xyxy(z_30, pad_frac=pad_frac, frame_wh=frame_wh)
    return boxes_30, v_30, u_30


def _slice_cues(cues: SessionCues, a: int, b: int) -> SessionCues:
    """Slice cues strictly to [a:b] so refinement never crosses a sub-video window."""
    return SessionCues(
        n_frames=b - a,
        clip_dirs=list(cues.clip_dirs),
        clip_lengths=[b - a],
        frame_wh=cues.frame_wh,
        fah_boxes=cues.fah_boxes[a:b],
        fah_valid=cues.fah_valid[a:b],
        fah_scores=cues.fah_scores[a:b],
        yolo_boxes=cues.yolo_boxes[a:b],
        yolo_valid=cues.yolo_valid[a:b],
        yolo_scores=cues.yolo_scores[a:b],
        bp_centre=cues.bp_centre[a:b],
        bp_size=cues.bp_size[a:b],
        bp_valid=cues.bp_valid[a:b],
        wr_conf=cues.wr_conf[a:b],
        anchors_list=list(cues.anchors_list),
        mode_str=cues.mode_str,
        sam_cc_boxes=None if cues.sam_cc_boxes is None else cues.sam_cc_boxes[a:b],
        sam_cc_valid=None if cues.sam_cc_valid is None else cues.sam_cc_valid[a:b],
        sam_cc_counts=None if cues.sam_cc_counts is None else cues.sam_cc_counts[a:b],
    )


def _solve_cues_block(
    cues: SessionCues,
    method: str,
    use_masks_cc: bool,
    fill_edges: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Run selected training-free solver on a single SessionCues block."""
    cals = _calibrate_and_gate_cues(cues, use_masks_cc=use_masks_cc)
    T = cues.n_frames
    z_out = np.full((T, 2, 3), np.nan, dtype=np.float64)
    vel_out = np.zeros((T, 2, 3), dtype=np.float64)
    boxes_out = np.full((T, 2, 4), np.nan, dtype=np.float32)
    valid_out = np.zeros((T, 2), dtype=bool)
    U_out = np.zeros((T, 2), dtype=np.float64)
    sig_out = np.zeros((T, 2, 3), dtype=np.float64)
    div_out = np.zeros((T, 2), dtype=np.float64)

    for s in SIDES:
        active = _compute_active_mask(
            cals["prim_valid"][:, s], cals["yolo_valid"][:, s],
            cals["bp_valid"][:, s], cues.wr_conf[:, s], fill_edges=fill_edges,
        )
        if method == "flower_lflow_global":
            res = solve_flower_lflow_global(cues, cals, s, active)
        elif method == "causal_lflow_flower":
            res = solve_causal_lflow_flower(cues, cals, s, active, use_rts=False)
        elif method == "causal_rts":
            res = solve_causal_lflow_flower(cues, cals, s, active, use_rts=True)
        else:
            raise ValueError(f"Unknown method: {method}")

        z_out[:, s] = res["z"]
        if "vel" in res:
            vel_out[:, s] = res["vel"]
        boxes_out[:, s] = res["boxes"]
        valid_out[:, s] = res["valid"]
        U_out[:, s] = res["U"]
        sig_out[:, s] = res["sig_diag"]
        div_out[:, s] = res["div_v"]

    return z_out, vel_out, boxes_out, valid_out, U_out, sig_out, div_out, cals


def _clip_fps_detect(cd: Path, fallback: float = 10.0) -> float:
    for mp in (cd / "manifest.json", cd.parent / "manifest.json"):
        if mp.is_file():
            try:
                v = float(json.loads(mp.read_text()).get("fps", 0.0))
                if np.isfinite(v) and v > 0.0:
                    return v
            except Exception:
                pass
    vid = cd / "clip.mp4"
    if vid.is_file():
        cap = cv2.VideoCapture(str(vid))
        v = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        cap.release()
        if np.isfinite(v) and 0.5 < v <= 240.0:
            return v
    return fallback


def refine_clip(
    clip_dir: Path,
    method: str = "flower_lflow_global",
    use_masks_cc: bool = False,
    fill_edges: bool = False,
    fps_in: Optional[float] = None,
    fps_out: float = 30.0,
    max_frames: int = 240,
    emit_30fps: bool = True,
) -> Dict[str, object]:
    """Refine a single sub-video clip strictly within max_frames (240) window boundaries."""
    t0 = time.perf_counter()
    cues = load_session_cues(clip_dir.parent, load_masks=use_masks_cc, clip_list=[clip_dir])
    fps_val = float(fps_in) if fps_in is not None else _clip_fps_detect(clip_dir)
    T = cues.n_frames
    if emit_30fps:
        t_in, t_out, idx_in = extract_clip_pts_sync(clip_dir, T, fps_in=fps_val, fps_out=float(fps_out))
    else:
        t_in = np.arange(T, dtype=np.float64) / max(fps_val, 1e-6)
        t_out = np.zeros((0,), dtype=np.float64)
        idx_in = np.zeros((0,), dtype=np.int32)
    t_io = time.perf_counter() - t0

    t_alg0 = time.perf_counter()
    step = max(1, int(max_frames))
    z_out = np.full((T, 2, 3), np.nan, dtype=np.float64)
    vel_out = np.zeros((T, 2, 3), dtype=np.float64)
    boxes_out = np.full((T, 2, 4), np.nan, dtype=np.float32)
    valid_out = np.zeros((T, 2), dtype=bool)
    U_out = np.zeros((T, 2), dtype=np.float64)
    sig_out = np.zeros((T, 2, 3), dtype=np.float64)
    div_out = np.zeros((T, 2), dtype=np.float64)

    for a in range(0, T, step):
        b = min(T, a + step)
        sub_cues = cues if (a == 0 and b == T) else _slice_cues(cues, a, b)
        sz, sv, sb, svl, su, ssg, sdv, cals = _solve_cues_block(sub_cues, method, use_masks_cc, fill_edges)
        z_out[a:b], vel_out[a:b], boxes_out[a:b], valid_out[a:b] = sz, sv, sb, svl
        U_out[a:b], sig_out[a:b], div_out[a:b] = su, ssg, sdv

    if emit_30fps and T > 0:
        ratio = max(1, int(round(float(fps_out) / max(fps_val, 1e-6))))
        boxes_30, valid_30, u_30 = upsample_to_30fps(
            z_out, valid_out, U_out, cues.frame_wh, ratio=ratio,
            method=method, vel_5fps=vel_out if "causal" in method else None,
            t5_pts=t_in, t30_pts=t_out,
        )
    else:
        boxes_30 = np.zeros((0, 2, 4), dtype=np.float32)
        valid_30 = np.zeros((0, 2), dtype=bool)
        u_30 = np.zeros((0, 2), dtype=np.float64)
    t_alg = time.perf_counter() - t_alg0

    return {
        "cues": cues,
        "cals": cals,
        "t5_pts": t_in,
        "t30_pts": t_out,
        "idx_5_in_30": idx_in,
        "z_5fps": z_out,
        "boxes_5fps": boxes_out,
        "valid_5fps": valid_out,
        "U_5fps": U_out,
        "sig_diag_5fps": sig_out,
        "div_v_5fps": div_out,
        "boxes_30fps": boxes_30,
        "valid_30fps": valid_30,
        "U_30fps": u_30,
        "time_io_ms": t_io * 1000.0,
        "time_alg_ms": t_alg * 1000.0,
    }


def refine_session(
    session_dir: Path,
    method: str = "flower_lflow_global",
    use_masks_cc: bool = False,
    fill_edges: bool = False,
    fps_in: Optional[float] = None,
    fps_out: int = 30,
    clips_dir: Optional[Path] = None,
    clip_list: Optional[List[Path]] = None,
    emit_30fps: bool = True,
) -> Dict[str, object]:
    """Run selected training-free refinement method stitched across a full session."""
    t0 = time.perf_counter()
    cues = load_session_cues(session_dir, load_masks=use_masks_cc, clips_dir=clips_dir, clip_list=clip_list)
    if fps_in is None:
        _, fps_in = _discover_clips_dir(session_dir, clips_dir)
    if emit_30fps:
        t5_pts, t30_pts, idx_5_in_30 = extract_video_pts_sync(session_dir, cues.n_frames, fps_in=float(fps_in), fps_out=float(fps_out))
    else:
        t5_pts = np.arange(cues.n_frames, dtype=np.float64) / float(fps_in)
        t30_pts = np.zeros((0,), dtype=np.float64)
        idx_5_in_30 = np.zeros((0,), dtype=np.int32)
    t_io = time.perf_counter() - t0

    t_alg0 = time.perf_counter()
    z_out, vel_out, boxes_out, valid_out, U_out, sig_out, div_out, cals = _solve_cues_block(
        cues, method, use_masks_cc, fill_edges
    )

    if emit_30fps:
        ratio = max(1, int(round(fps_out / float(fps_in))))
        boxes_30, valid_30, u_30 = upsample_to_30fps(
            z_out, valid_out, U_out, cues.frame_wh, ratio=ratio,
            method=method, vel_5fps=vel_out if "causal" in method else None,
            t5_pts=t5_pts, t30_pts=t30_pts,
        )
    else:
        boxes_30 = np.zeros((0, 2, 4), dtype=np.float32)
        valid_30 = np.zeros((0, 2), dtype=bool)
        u_30 = np.zeros((0, 2), dtype=np.float64)
    t_alg = time.perf_counter() - t_alg0

    return {
        "cues": cues,
        "cals": cals,
        "t5_pts": t5_pts,
        "t30_pts": t30_pts,
        "idx_5_in_30": idx_5_in_30,
        "z_5fps": z_out,
        "boxes_5fps": boxes_out,
        "valid_5fps": valid_out,
        "U_5fps": U_out,
        "sig_diag_5fps": sig_out,
        "div_v_5fps": div_out,
        "boxes_30fps": boxes_30,
        "valid_30fps": valid_30,
        "U_30fps": u_30,
        "time_io_ms": t_io * 1000.0,
        "time_alg_ms": t_alg * 1000.0,
    }


def save_refined_outputs(session_dir: Path, res: Dict[str, object], overwrite_clips: bool = True) -> None:
    """Save refined fah_boxes.npz (backing up original) and fah_boxes_30fps.npz."""
    cues: SessionCues = res["cues"]
    boxes_5 = res["boxes_5fps"]
    valid_5 = res["valid_5fps"]
    U_5 = res["U_5fps"]
    sig_5 = res["sig_diag_5fps"]

    # Convert U into normalized confidence proxy scores in (0.1, 1.0] when missing/uncertain.
    u_conf = np.clip(1.0 / (1.0 + 0.8 * U_5), 0.15, 1.0).astype(np.float32)
    scores_out = np.where(
        valid_5,
        np.where(np.isfinite(cues.fah_scores), np.minimum(cues.fah_scores.astype(np.float32), u_conf + 0.25), u_conf),
        np.float32(np.nan),
    )

    if overwrite_clips:
        offset = 0
        for idx, (cd, n) in enumerate(zip(cues.clip_dirs, cues.clip_lengths)):
            fb_path = cd / "fah_boxes.npz"
            orig_path = cd / "fah_boxes_orig.npz"
            if fb_path.is_file() and not orig_path.is_file():
                shutil.copy2(fb_path, orig_path)

            sl = slice(offset, offset + n)
            np.savez_compressed(
                fb_path,
                boxes=boxes_5[sl].astype(np.float32),
                raw_valid=cues.fah_valid[sl].astype(bool),
                fill_valid=valid_5[sl].astype(bool),
                scores=scores_out[sl].astype(np.float32),
                anchors=cues.anchors_list[idx],
                mode=np.array(cues.mode_str),
                uncertainty_u=U_5[sl].astype(np.float32),
                uncertainty_std=sig_5[sl].astype(np.float32),
            )
            offset += n

    if res["boxes_30fps"].shape[0] > 0:
        scores_30 = np.where(res["valid_30fps"], np.clip(1.0 / (1.0 + 0.8 * res["U_30fps"]), 0.15, 1.0), np.nan).astype(np.float32)
        np.savez_compressed(
            session_dir / "fah_boxes_30fps.npz",
            boxes=res["boxes_30fps"].astype(np.float32),
            fill_valid=res["valid_30fps"].astype(bool),
            scores=scores_30,
            uncertainty_u=res["U_30fps"].astype(np.float32),
            frame_wh=np.array(cues.frame_wh, dtype=np.int32),
            t30_pts=res["t30_pts"].astype(np.float64),
            t5_pts=res["t5_pts"].astype(np.float64),
            idx_5_in_30=res["idx_5_in_30"].astype(np.int32),
        )


def _is_clip_dir(p: Path) -> bool:
    return p.is_dir() and ((p / "fah_boxes.npz").is_file() or (p / "fah_boxes_orig.npz").is_file())


def _expand_clip_targets(paths: List[Path], clips_dir: Optional[Path] = None) -> List[Path]:
    """Resolve CLI path arguments (clip dirs, clips root, or session dir) to ordered sub-video clip dirs."""
    clips: List[Path] = []
    if clips_dir is not None:
        cdir = Path(clips_dir)
        clips.extend(sorted([d for d in cdir.iterdir() if _is_clip_dir(d)], key=_clip_sort_key))
        return clips
    for p in paths:
        if _is_clip_dir(p):
            clips.append(p)
        elif p.is_dir():
            sub_clips = [d for d in p.iterdir() if _is_clip_dir(d)]
            if sub_clips:
                clips.extend(sorted(sub_clips, key=_clip_sort_key))
            else:
                cdir, _ = _discover_clips_dir(p)
                if cdir.is_dir():
                    clips.extend(sorted([d for d in cdir.iterdir() if _is_clip_dir(d)], key=_clip_sort_key))
    return clips


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+", type=Path, help="CLIP_DIR [CLIP_DIR ...] or SESSION_DIR (per-clip <= max_frames by default)")
    ap.add_argument("--clips-dir", type=Path, default=None, help="Explicit clip root dir (e.g. clips_10fps)")
    ap.add_argument("--clips", nargs="*", type=Path, default=None, help="Explicit list of clip directories")
    ap.add_argument("--fps-in", type=float, default=None, help="Input clip FPS (auto-detected from manifest.json / clip.mp4)")
    ap.add_argument("--fps-out", type=float, default=30.0, help="Target upsampled output FPS per clip (default: 30)")
    ap.add_argument("--max-frames", type=int, default=240, help="Strict per-sub-video frame cap for Flower windowing (default: 240)")
    ap.add_argument("--method", choices=["flower_lflow_global", "causal_lflow_flower", "causal_rts"],
                    default="flower_lflow_global")
    ap.add_argument("--use-masks-cc", action="store_true",
                    help="Extract CC-cleaned SAM boxes directly from masks.npz")
    ap.add_argument("--fill-edges", action="store_true",
                    help="Extrapolate missing hand edges at start/end of sub-video")
    ap.add_argument("--no-30fps", action="store_true", help="Skip fah_boxes_30fps.npz upsampling output")
    ap.add_argument("--apply", action="store_true",
                    help="Backup fah_boxes.npz -> fah_boxes_orig.npz and write refined outputs")
    ap.add_argument("--stitch-session", action="store_true",
                    help="Legacy mode: stitch all clips of SESSION_DIR into one global trajectory")
    args = ap.parse_args()

    if args.stitch_session:
        sd = args.paths[0]
        res = refine_session(
            sd,
            method=args.method,
            use_masks_cc=args.use_masks_cc,
            fill_edges=args.fill_edges,
            fps_in=args.fps_in,
            fps_out=int(round(args.fps_out)),
            clips_dir=args.clips_dir,
            clip_list=args.clips,
            emit_30fps=not args.no_30fps,
        )
        print(
            f"[{args.method} stitch] T={res['cues'].n_frames}f -> {len(res['boxes_30fps'])}f ({args.fps_out:g}fps) | "
            f"I/O={res['time_io_ms']:.1f}ms Alg+DivUnc={res['time_alg_ms']:.2f}ms | "
            f"valid L={res['valid_5fps'][:,0].sum()}/{res['cues'].n_frames} "
            f"R={res['valid_5fps'][:,1].sum()}/{res['cues'].n_frames}",
            flush=True,
        )
        if args.apply:
            save_refined_outputs(sd, res, overwrite_clips=True)
            print(f"Saved stitched refined clips fah_boxes.npz (orig backed up) under {sd}")
        return

    targets = [Path(c) for c in args.clips] if args.clips else _expand_clip_targets(args.paths, args.clips_dir)
    if not targets:
        raise FileNotFoundError(f"No clip dirs with fah_boxes.npz found in {args.paths}")

    for cd in targets:
        res = refine_clip(
            cd,
            method=args.method,
            use_masks_cc=args.use_masks_cc,
            fill_edges=args.fill_edges,
            fps_in=args.fps_in,
            fps_out=args.fps_out,
            max_frames=args.max_frames,
            emit_30fps=not args.no_30fps,
        )
        n = res["cues"].n_frames
        print(
            f"[{args.method}] {cd.name}: T={n}f (<= {args.max_frames}f) -> {len(res['boxes_30fps'])}f ({args.fps_out:g}fps) | "
            f"Alg+DivUnc={res['time_alg_ms']:.2f}ms | valid L={res['valid_5fps'][:,0].sum()}/{n} R={res['valid_5fps'][:,1].sum()}/{n}",
            flush=True,
        )
        if args.apply:
            save_refined_outputs(cd, res, overwrite_clips=True)


if __name__ == "__main__":
    main()
