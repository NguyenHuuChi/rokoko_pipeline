#!/usr/bin/env python3
"""Last stage of the arm labels: drop the frames where Rokoko is wrong beyond what the small arm correction
(arm2d_fit.py) can fix (the fitted skeleton still disagrees with the detections), then light smoothing of the arms.

    python arm2d_filter.py FIT_DIR CLIP_DIR [CLIP_DIR ...] [--wrist wilor|hand5]          (~/envs/handseg, CPU)

Per frame, only where hand5 sees a wrist (frames without one hold the last detected offsets and are kept):
  any hand seen     a confident hand5 wrist and the fitted wrist more than RES_PX apart (the fit cannot bring the arm
                    onto the real hand: Rokoko wrong beyond the allowed correction)
  both hands seen   also: hand-to-hand vector (left -> right wrist) of the fitted skeleton vs the detected one, off > MIS_PX
                    (a camera shift moves both hands alike and cancels; what is left is arm pose)
A bad run of >= MIN_BAD_S is dropped, widened by PAD_S on both sides; shorter blips are kept, except frames where a
confident wrist is missed by more than BIG_PX (dropped on their own, no widening).  Also dropped: every frame
clean_mocap.py marked valid = 0 (freeze, short sub-session, or at >= 31 fps a video frame without its own Rokoko sample),
so the keep mask is the one place that decides which frames become labels.
Smoothing (always): the fitted arm joints (upper arm, forearm, hand, fingers) are smoothed as directions from their
parent (Savitzky-Golay over ARM_SMOOTH_S, order 2), then rebuilt from the shoulder with their own bone lengths
(unchanged); each kept run on its own, never across a dropped stretch; the body stays as clean_mocap left it.
Writes FIT_DIR/<clip>_labels.npz (the labels: joints (names), xyz (n, J, 3) corrected camera frame m, uv (n, J, 2) video
pixels, keep, frame = video frame ids), <clip>_keep.npy, <clip>_filtered.mp4 (fit video, dropped frames marked),
filter_summary.csv (+ wrist jitter / wrist error before -> after smoothing), plus post-YOLO (fah_prompts.npz) and
post-SAM (fah_boxes.npz / masks.npz) BBOX anomaly flagging outputs: bbox_flags.npz, bbox_flag_summary.csv,
bbox_flag_events.csv, and bbox_flags_line.png (supports kitting mode with --bbox-only / auto-detect without Rokoko).
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings                                                                # noqa: E402
from clean_mocap import FINGER, depth_of, odd, parent_of                       # noqa: E402
from scipy.signal import savgol_filter                                         # noqa: E402

FF = settings.FFMPEG

MIS_PX, RES_PX, MIN_BAD_S, PAD_S, FPS = 100.0, 40.0, 0.5, 0.2, 30.0
BIG_PX = 150.0           # a confident wrist missed by more than this: frame dropped however short (never a usable label)
ARM_SMOOTH_S = 0.13      # 5 frames at 30 fps: shorter than the cleaner's 0.23 s, a fast swing must not lag the hand


def runs(b):
    """(start, end) of True runs, end exclusive."""
    e = np.diff(np.r_[0, b.astype(int), 0])
    return list(zip(np.where(e == 1)[0], np.where(e == -1)[0]))


def smooth_arms(X, keep, fps):
    """X: joint -> (n, 3).  Arm joints smoothed as directions from their parent inside each kept run, lengths kept."""
    arm = [j for j in X if j.startswith(("left", "right")) and (j.endswith(("UpperArm", "LowerArm", "Hand")) or FINGER.search(j))]
    sw = odd(ARM_SMOOTH_S * fps)
    Y = {j: v.copy() for j, v in X.items()}
    for a, b in runs(keep):
        if b - a <= sw:
            continue
        for j in sorted(arm, key=lambda j: depth_of(j, X)):                   # parents first
            p = parent_of(j, X)
            if p is None:
                continue
            v = X[j][a:b] - X[p][a:b]
            L = np.linalg.norm(v, axis=1, keepdims=True)
            u = savgol_filter(v / np.maximum(L, 1e-9), sw, 2, axis=0)
            Y[j][a:b] = Y[p][a:b] + L * u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
    return Y


def jitter(uv, keep):
    """Mean |second difference| (px / frame^2) of a projected track over kept frames with kept neighbours."""
    acc = np.linalg.norm(uv[2:] - 2 * uv[1:-1] + uv[:-2], axis=1)
    ok = keep[2:] & keep[1:-1] & keep[:-2] & np.isfinite(acc)
    return float(acc[ok].mean()) if ok.any() else np.nan


def keep_mask(fit, z, w, conf):
    import torch
    from arm2d_fit import Proj
    P = Proj(z)
    pj = lambda X: P(torch.tensor(X)).cpu().numpy()
    hw = np.stack([pj(fit["seg_leftHand"]), pj(fit["seg_rightHand"])], 1)       # (n, 2, 2) fitted wrists, pixels
    seen = np.isfinite(w).all(-1)
    both = seen.all(1)
    mis = np.linalg.norm((hw[:, 0] - hw[:, 1]) - (w[:, 0] - w[:, 1]), axis=1)
    res = np.linalg.norm(hw - w, axis=2)
    wrist_off = np.where(seen & conf, res, 0).max(1) > RES_PX                     # any confident wrist the fit misses
    bad = (both & (mis > MIS_PX)) | wrist_off
    keep = np.ones(len(w), bool)
    pad = int(PAD_S * FPS)
    for a, b in runs(bad):
        if b - a >= MIN_BAD_S * FPS:
            keep[max(a - pad, 0):b + pad] = False
    keep &= ~(np.where(seen & conf, res, 0).max(1) > BIG_PX)                    # big miss: dropped however short
    return keep, bad, mis, both


def _clip_tag(sd: Path, cd: Path, f0: int, rokoko_mode: bool) -> str:
    """Stable clip identifier: preserves FAH-feat YYYYMMDD_HHMMSS_f0 in Rokoko mode; avoids short-name slicing in kitting."""
    if rokoko_mode and len(sd.name) >= 23:
        return f"{sd.name[8:23]}_{f0}"
    return f"{sd.name}_{cd.name}" if cd.name.startswith("clip_") else f"{sd.name}_{f0}"


def _detect_fps(clips: list[Path], default_fps: float = 10.0) -> float:
    """Resolve clip FPS from manifest.json or clip.mp4 header, falling back cleanly."""
    for cd in clips:
        for man_path in (cd / "manifest.json", cd.parent / "manifest.json"):
            if man_path.is_file():
                try:
                    import json
                    val = float(json.loads(man_path.read_text()).get("fps", 0.0))
                    if np.isfinite(val) and val > 0.0:
                        return val
                except Exception:
                    pass
        vid = cd / "clip.mp4"
        if vid.is_file():
            cap = cv2.VideoCapture(str(vid))
            val = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            cap.release()
            if np.isfinite(val) and 0.5 < val <= 240.0:
                return val
    return default_fps


def _clip_img_wh(clips: list[Path]) -> tuple[int, int]:
    """Read frame (width, height) from the first readable clip video."""
    for cd in clips:
        vid = cd / "clip.mp4"
        if vid.is_file():
            cap = cv2.VideoCapture(str(vid))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            cap.release()
            if w > 0 and h > 0:
                return w, h
    return 1920, 1440


def _bbox_geom(boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(N, 2, 4) xyxy -> center (cx, cy) and square-equivalent side L = max(w, h)."""
    cx = 0.5 * (boxes[..., 0] + boxes[..., 2])
    cy = 0.5 * (boxes[..., 1] + boxes[..., 3])
    w = np.maximum(0.0, boxes[..., 2] - boxes[..., 0])
    h = np.maximum(0.0, boxes[..., 3] - boxes[..., 1])
    L = np.maximum(w, h)
    invalid = ~np.isfinite(boxes).all(axis=-1) | (w <= 0.0) | (h <= 0.0)
    cx = np.where(invalid, np.nan, cx)
    cy = np.where(invalid, np.nan, cy)
    L = np.where(invalid, np.nan, L)
    return cx.astype(np.float64), cy.astype(np.float64), L.astype(np.float64)


def _forward_fill_series(
    boxes: np.ndarray,
    raw_valid: np.ndarray,
    fill_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build continuous curve mirrored from plot_fah_boxes_line (carrying forward gaps, flagging filled points)."""
    n = len(boxes)
    cx_raw, cy_raw, L_raw = _bbox_geom(boxes)
    obs_ok = raw_valid.astype(bool) & np.isfinite(L_raw)
    explicit_ff = fill_valid.astype(bool) & (~obs_ok) & np.isfinite(L_raw)

    cx_ff = np.full((n, 2), np.nan, np.float64)
    cy_ff = np.full((n, 2), np.nan, np.float64)
    L_ff = np.full((n, 2), np.nan, np.float64)
    plot_ff = np.zeros((n, 2), dtype=bool)
    leading_miss = np.zeros((n, 2), dtype=bool)

    for s in (0, 1):
        last = None
        for t in range(n):
            if obs_ok[t, s]:
                val = (float(cx_raw[t, s]), float(cy_raw[t, s]), float(L_raw[t, s]))
                cx_ff[t, s], cy_ff[t, s], L_ff[t, s] = val
                last = val
            elif explicit_ff[t, s]:
                val = (float(cx_raw[t, s]), float(cy_raw[t, s]), float(L_raw[t, s]))
                cx_ff[t, s], cy_ff[t, s], L_ff[t, s] = val
                last = val
                plot_ff[t, s] = True
            elif last is not None:
                cx_ff[t, s], cy_ff[t, s], L_ff[t, s] = last
                plot_ff[t, s] = True
            else:
                leading_miss[t, s] = True
    return cx_ff, cy_ff, L_ff, plot_ff, leading_miss


def _rolling_med_mad(val: np.ndarray, valid: np.ndarray, half_win: int) -> tuple[np.ndarray, np.ndarray]:
    """Centered sliding median and MAD over finite valid samples, with global fallback on sparse edges."""
    n = len(val)
    med = np.full(n, np.nan, np.float64)
    mad = np.full(n, np.nan, np.float64)
    ok = valid & np.isfinite(val)
    if not ok.any():
        return med, mad
    g_med = float(np.median(val[ok]))
    g_mad = float(np.median(np.abs(val[ok] - g_med)))
    for t in range(n):
        lo, hi = max(0, t - half_win), min(n, t + half_win + 1)
        sub_ok = ok[lo:hi]
        if sub_ok.sum() >= 3:
            v = val[lo:hi][sub_ok]
            m = float(np.median(v))
            med[t] = m
            mad[t] = float(np.median(np.abs(v - m)))
        else:
            med[t] = g_med
            mad[t] = g_mad
    return med, mad


def _box_iou_vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Elementwise IoU between (N, 4) and (N, 4) xyxy boxes."""
    ix1 = np.maximum(a[:, 0], b[:, 0])
    iy1 = np.maximum(a[:, 1], b[:, 1])
    ix2 = np.minimum(a[:, 2], b[:, 2])
    iy2 = np.minimum(a[:, 3], b[:, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    aa = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    bb = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    ua = aa + bb - inter
    valid = np.isfinite(a).all(-1) & np.isfinite(b).all(-1) & (ua > 1e-6)
    out = np.zeros(len(a), dtype=np.float64)
    out[valid] = inter[valid] / ua[valid]
    return out


def _mask_cc_flags(masks_lr: np.ndarray, img_wh: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Detect SAM masks with >= 2 separated blobs inflating union bbox (diagnostic flag only)."""
    n = len(masks_lr)
    multi_cc = np.zeros((n, 2), dtype=bool)
    inflate = np.ones((n, 2), dtype=np.float32)
    if n == 0:
        return multi_cc, inflate
    Wc, Hc = img_wh
    Hq, Wq = masks_lr.shape[2], masks_lr.shape[3]
    sx, sy = float(Wc) / max(Wq, 1), float(Hc) / max(Hq, 1)
    for t in range(n):
        for s in (0, 1):
            m = masks_lr[t, s].astype(np.uint8)
            n_cc, _, stats, _ = cv2.connectedComponentsWithStats(m)
            if n_cc <= 2:
                continue
            areas = stats[1:, cv2.CC_STAT_AREA]
            prim = int(np.argmax(areas))
            p_area = int(areas[prim])
            if p_area <= 0:
                continue
            pw = float(stats[1 + prim, cv2.CC_STAT_WIDTH]) * sx
            ph = float(stats[1 + prim, cv2.CC_STAT_HEIGHT]) * sy
            p_side = max(pw, ph, 1.0)
            ys, xs = np.nonzero(m)
            uw = float(xs.max() - xs.min() + 1) * sx
            uh = float(ys.max() - ys.min() + 1) * sy
            u_side = max(uw, uh)
            ratio = u_side / p_side
            inflate[t, s] = float(ratio)
            sec_ok = (np.delete(areas, prim) >= max(8, 0.03 * p_area)).any()
            if sec_ok and (ratio >= 1.25 or (u_side - p_side) >= 60.0):
                multi_cc[t, s] = True
    return multi_cc, inflate


def flag_bbox_series(
    boxes: np.ndarray,
    raw_valid: np.ndarray,
    fill_valid: np.ndarray,
    scores: np.ndarray,
    bounds: list[int],
    fps: float,
    masks_cc: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Flag BBOX anomalies on a stitched timeseries: opening spikes, size/center spikes, crossover forward-fill, and jumps."""
    n = len(boxes)
    fps = float(fps) if np.isfinite(fps) and fps > 0.0 else 10.0
    cx, cy, L, plot_ff, leading_miss = _forward_fill_series(boxes, raw_valid, fill_valid)
    cont_valid = np.isfinite(L)
    raw_ok = raw_valid.astype(bool) & np.isfinite(boxes).all(axis=-1)
    missing = ~raw_ok

    half_win = max(3, int(np.clip(round(1.25 * fps), 4, 15)))
    head_win = max(4, min(n, int(round(0.8 * fps))))
    cross_pad = max(4, int(round(0.8 * fps)))

    head_spike = np.zeros((n, 2), dtype=bool)
    size_spike = np.zeros((n, 2), dtype=bool)
    center_jump = np.zeros((n, 2), dtype=bool)
    boundary_jump = np.zeros((n, 2), dtype=bool)
    L_base = np.full((n, 2), np.nan, np.float64)

    for s in (0, 1):
        ok_s = raw_ok[:, s] if raw_ok[:, s].sum() >= 5 else cont_valid[:, s]
        if not cont_valid[:, s].any():
            continue
        med_L, mad_L = _rolling_med_mad(L[:, s], ok_s, half_win)
        L_base[:, s] = med_L
        sig_L = np.maximum(1.4826 * mad_L, 22.0)
        g_med_L = float(np.nanmedian(L[ok_s, s])) if ok_s.any() else float(np.nanmedian(L[:, s]))

        # 1) Opening bloat (e.g., frame 0..3 starting around L~750 px then dropping to ~300-350 px)
        post_lo, post_hi = min(head_win, n), min(n, head_win * 4)
        post_mask = cont_valid[post_lo:post_hi, s]
        if post_mask.any():
            post_med = float(np.median(L[post_lo:post_hi, s][post_mask]))
            post_min = float(np.min(L[post_lo:post_hi, s][post_mask]))
        else:
            post_med, post_min = g_med_L, g_med_L
        for t in range(min(head_win, n)):
            if cont_valid[t, s]:
                big_vs_post = L[t, s] > max(1.50 * post_med, post_med + 120.0)
                sharp_drop = (L[t, s] > max(1.35 * post_med, post_med + 90.0)) and ((L[t, s] - post_min) > 100.0)
                if big_vs_post or sharp_drop:
                    head_spike[t, s] = True

        # 2) Size spikes / collapses (e.g., L > 700 px from ~380-420 px baseline)
        diff_L = np.abs(L[:, s] - med_L)
        z_L = diff_L / sig_L
        hi_loc = cont_valid[:, s] & (L[:, s] > np.maximum(1.45 * med_L, med_L + 130.0)) & (z_L > 4.0)
        lo_loc = cont_valid[:, s] & (L[:, s] < np.minimum(0.55 * med_L, med_L - 110.0)) & (z_L > 4.0)
        hi_glob = cont_valid[:, s] & (L[:, s] > max(1.60 * g_med_L, g_med_L + 160.0))
        dL_step = np.zeros(n, dtype=np.float64)
        dL_acc = np.zeros(n, dtype=np.float64)
        if n >= 2:
            d1 = np.abs(np.diff(L[:, s], prepend=L[0, s]))
            d2 = np.abs(np.diff(L[:, s], append=L[-1, s]))
            dL_step = np.nan_to_num(np.fmax(d1, d2), nan=0.0)
        if n >= 3:
            mid = 0.5 * (L[:-2, s] + L[2:, s])
            dL_acc[1:-1] = np.nan_to_num(np.abs(L[1:-1, s] - mid), nan=0.0)
        step_spk = cont_valid[:, s] & (dL_step > np.maximum(0.40 * med_L, 120.0)) & (
            (dL_acc > 110.0) & (diff_L > np.maximum(0.30 * med_L, 95.0))
        )
        size_spike[:, s] = head_spike[:, s] | hi_loc | lo_loc | hi_glob | step_spk

        # 3) Center jumps / drift teleports
        med_x, mad_x = _rolling_med_mad(cx[:, s], ok_s, half_win)
        med_y, mad_y = _rolling_med_mad(cy[:, s], ok_s, half_win)
        dist_loc = np.hypot(cx[:, s] - med_x, cy[:, s] - med_y)
        sig_xy = np.maximum(np.maximum(1.4826 * np.hypot(mad_x, mad_y), 0.08 * med_L), 18.0)
        acc_xy = np.zeros(n, dtype=np.float64)
        if n >= 3:
            ax = cx[2:, s] - 2.0 * cx[1:-1, s] + cx[:-2, s]
            ay = cy[2:, s] - 2.0 * cy[1:-1, s] + cy[:-2, s]
            acc_xy[1:-1] = np.nan_to_num(np.hypot(ax, ay), nan=0.0)
        step_xy = np.zeros(n, dtype=np.float64)
        if n >= 2:
            sp1 = np.hypot(np.diff(cx[:, s], prepend=cx[0, s]), np.diff(cy[:, s], prepend=cy[0, s]))
            sp2 = np.hypot(np.diff(cx[:, s], append=cx[-1, s]), np.diff(cy[:, s], append=cy[-1, s]))
            step_xy = np.nan_to_num(np.fmax(sp1, sp2), nan=0.0)
        center_jump[:, s] = cont_valid[:, s] & (
            ((dist_loc > np.maximum(0.55 * med_L, 120.0)) & ((dist_loc / sig_xy) > 4.5))
            | (acc_xy > np.maximum(0.50 * med_L, 120.0))
            | (step_xy > np.maximum(0.65 * med_L, 150.0))
        )

        # 4) Jumps right across 240-frame clip boundaries
        for b in bounds:
            if 0 < b < n and cont_valid[b - 1, s] and cont_valid[b, s]:
                dL_b = abs(L[b, s] - L[b - 1, s])
                dxy_b = float(np.hypot(cx[b, s] - cx[b - 1, s], cy[b, s] - cy[b - 1, s]))
                if dL_b > max(0.30 * med_L[b], 90.0) or dxy_b > max(0.35 * med_L[b], 100.0):
                    boundary_jump[b - 1, s] = True
                    boundary_jump[b, s] = True

    # 5) L/R interaction crossover zone & missing/forward-fill near crossover (e.g., frame 1081..1083)
    both_ok = cont_valid[:, 0] & cont_valid[:, 1]
    hand_crossover = np.zeros(n, dtype=bool)
    if both_ok.any():
        bL = np.stack([cx[:, 0] - 0.5 * L[:, 0], cy[:, 0] - 0.5 * L[:, 0], cx[:, 0] + 0.5 * L[:, 0], cy[:, 0] + 0.5 * L[:, 0]], axis=1)
        bR = np.stack([cx[:, 1] - 0.5 * L[:, 1], cy[:, 1] - 0.5 * L[:, 1], cx[:, 1] + 0.5 * L[:, 1], cy[:, 1] + 0.5 * L[:, 1]], axis=1)
        iou_lr = _box_iou_vec(bL, bR)
        dist_lr = np.hypot(cx[:, 0] - cx[:, 1], cy[:, 0] - cy[:, 1])
        avg_L = np.maximum(0.5 * (L[:, 0] + L[:, 1]), 1.0)
        dx_lr = cx[:, 1] - cx[:, 0]
        dom_sign = float(np.sign(np.median(dx_lr[both_ok]))) or 1.0
        phase_swap = both_ok & ((dx_lr * dom_sign) <= (0.15 * avg_L))
        close_lr = both_ok & ((iou_lr > 0.05) | (dist_lr < 1.35 * avg_L))
        hand_crossover = phase_swap | close_lr

    near_cross = np.zeros(n, dtype=bool)
    for idx in np.flatnonzero(hand_crossover):
        near_cross[max(0, idx - cross_pad):min(n, idx + cross_pad + 1)] = True
    ff_near_crossover = (missing | plot_ff) & near_cross[:, None]

    multi_cc = masks_cc if masks_cc is not None else np.zeros((n, 2), dtype=bool)
    hard_anomaly = head_spike | size_spike | center_jump | boundary_jump | ff_near_crossover | multi_cc
    any_flag = hard_anomaly | missing

    return dict(
        cx=cx, cy=cy, L=L, L_base=L_base, scores=scores.astype(np.float32),
        raw_valid=raw_ok, fill_valid=fill_valid.astype(bool), missing=missing, plot_ff=plot_ff, leading_miss=leading_miss,
        head_spike=head_spike, size_spike=size_spike, center_jump=center_jump, boundary_jump=boundary_jump,
        hand_crossover=hand_crossover, near_crossover=near_cross, ff_near_crossover=ff_near_crossover,
        mask_multi_cc=multi_cc, hard_anomaly=hard_anomaly, any_flag=any_flag,
    )


def _flag_reason_strings(res: dict[str, np.ndarray], disagree: np.ndarray, t: int, s: int) -> str:
    tags = []
    if res["head_spike"][t, s]:
        tags.append("head_spike")
    if res["size_spike"][t, s] and not res["head_spike"][t, s]:
        tags.append("size_spike")
    if res["center_jump"][t, s]:
        tags.append("center_jump")
    if res["boundary_jump"][t, s]:
        tags.append("boundary_jump")
    if res["ff_near_crossover"][t, s]:
        tags.append("ff_near_crossover")
    elif res["plot_ff"][t, s]:
        tags.append("forward_fill")
    elif res["missing"][t, s]:
        tags.append("missing")
    if res["mask_multi_cc"][t, s]:
        tags.append("mask_multi_cc")
    if disagree[t, s]:
        tags.append("yolo_sam_disagree")
    return "+".join(tags)


def _render_bbox_plot_cv2(
    out_png: Path,
    stages: dict[str, dict[str, np.ndarray]],
    bounds: list[int],
    img_wh: tuple[int, int],
    fps: float,
) -> None:
    """Dependency-free OpenCV fallback plot when matplotlib is absent in minimal envs."""
    Wc, Hc = img_wh
    main_key = "sam" if "sam" in stages else next(iter(stages))
    res = stages[main_key]
    N = len(res["L"])
    if N == 0:
        return
    W_img, H_img = 1600, 980
    pad_l, pad_r, row_h, gap, top_pad = 90, 30, 270, 34, 62
    canvas = np.full((H_img, W_img, 3), 255, dtype=np.uint8)
    pw = W_img - pad_l - pad_r
    max_L = float(np.nanmax(res["L"])) if np.isfinite(res["L"]).any() else 600.0
    L_ylim = (0.0, max(500.0, max_L * 1.1))
    specs = [("X center (px)", "cx", (0.0, float(Wc))), ("Y center (px)", "cy", (0.0, float(Hc))), ("BBox side L (px)", "L", L_ylim)]
    cv2.putText(canvas, f"BBOX Flagging ({main_key.upper()}, {fps:g}fps, N={N})", (pad_l, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2, cv2.LINE_AA)
    x_px = lambda f: pad_l + int(round(f / max(N - 1, 1) * pw))

    for ri, (title, key, (ylo, yhi)) in enumerate(specs):
        y0 = top_pad + ri * (row_h + gap)
        y1 = y0 + row_h
        cv2.rectangle(canvas, (pad_l, y0), (pad_l + pw, y1), (200, 205, 212), 1)
        cv2.putText(canvas, title, (pad_l + 6, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40, 40, 40), 1, cv2.LINE_AA)
        for b in bounds:
            if 0 < b < N:
                bx = x_px(b)
                cv2.line(canvas, (bx, y0), (bx, y1), (215, 220, 226), 1)
        arr = res[key]
        cols = [(0, 100, 235), (195, 115, 2)]  # BGR for L (orange-red), R (blue)
        for s in (0, 1):
            pts = []
            for t in range(N):
                v = arr[t, s]
                if not np.isfinite(v):
                    if len(pts) >= 2:
                        cv2.polylines(canvas, [np.array(pts, np.int32)], False, cols[s], 1, cv2.LINE_AA)
                    pts = []
                    continue
                yy = int(np.clip(y1 - (v - ylo) / max(yhi - ylo, 1e-6) * row_h, y0, y1))
                pts.append((x_px(t), yy))
            if len(pts) >= 2:
                cv2.polylines(canvas, [np.array(pts, np.int32)], False, cols[s], 1, cv2.LINE_AA)
            for t in np.flatnonzero(res["hard_anomaly"][:, s] & np.isfinite(arr[:, s])):
                yy = int(np.clip(y1 - (arr[t, s] - ylo) / max(yhi - ylo, 1e-6) * row_h, y0, y1))
                cv2.drawMarker(canvas, (x_px(t), yy), (0, 0, 200), cv2.MARKER_DIAMOND, 9, 2)
    cv2.imwrite(str(out_png), canvas)


def render_bbox_flags_plot(
    out_png: Path,
    stages: dict[str, dict[str, np.ndarray]],
    bounds: list[int],
    img_wh: tuple[int, int],
    fps: float,
) -> None:
    """Plot X/Y/L curves matching plot_fah_boxes_line with spike, forward-fill, and crossover markers."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        _render_bbox_plot_cv2(out_png, stages, bounds, img_wh, fps)
        return

    main_key = "sam" if "sam" in stages else next(iter(stages))
    res = stages[main_key]
    N = len(res["L"])
    if N == 0:
        return
    frames = np.arange(N)
    Wc, Hc = img_wh
    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True, dpi=140)
    fig.patch.set_facecolor("#ffffff")
    specs = [("Tọa độ X tâm bbox (px)", "cx", (0, Wc)), ("Tọa độ Y tâm bbox (px)", "cy", (0, Hc)), ("Độ dài cạnh bbox L (px)", "L", None)]
    cross_runs = runs(res["hand_crossover"])

    for ax, (ylabel, key, ylim) in zip(axes, specs):
        for b in bounds:
            if 0 < b < N:
                ax.axvline(b, color="#d0d7de", linestyle="--", linewidth=0.8, zorder=1)
        for ca, cb in cross_runs:
            ax.axvspan(ca, max(ca + 1, cb), color="#fff3cd", alpha=0.55, zorder=0)
        if "yolo" in stages and main_key == "sam":
            y_arr = stages["yolo"][key]
            ax.plot(frames, y_arr[:, 0], color="#f5a673", linestyle=":", linewidth=0.75, alpha=0.75, label="YOLO L" if key == "cx" else None, zorder=1)
            ax.plot(frames, y_arr[:, 1], color="#7cc4e8", linestyle=":", linewidth=0.75, alpha=0.75, label="YOLO R" if key == "cx" else None, zorder=1)
        arr = res[key]
        ax.plot(frames, arr[:, 0], color="#e65100", linewidth=0.95, alpha=0.9, label=f"{main_key.upper()} L", zorder=2)
        ax.plot(frames, arr[:, 1], color="#0277bd", linewidth=0.95, alpha=0.9, label=f"{main_key.upper()} R", zorder=2)
        for s, col, mk, tag in ((0, "#b71c1c", "x", "L forward-fill"), (1, "#01579b", "^", "R forward-fill")):
            m = res["plot_ff"][:, s] & np.isfinite(arr[:, s])
            if m.any():
                ax.scatter(frames[m], arr[m, s], s=34, marker=mk, color=col, linewidths=1.2, label=f"{tag} ({int(m.sum())}f)" if key == "cx" else None, zorder=4)
        spk = res["hard_anomaly"] & np.isfinite(arr)
        for s, tag in ((0, "L flagged spike/crossover"), (1, "R flagged spike/crossover")):
            if spk[:, s].any():
                ax.scatter(frames[spk[:, s]], arr[spk[:, s], s], s=44, marker="D", facecolors="none", edgecolors="#d50000" if s == 0 else "#6a1b9a", linewidths=1.3, label=f"{tag} ({int(spk[:, s].sum())})" if key == "cx" else None, zorder=5)
        ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(True, linestyle=":", alpha=0.45)

    axes[0].legend(loc="upper right", ncol=4, fontsize=8, framealpha=0.92)
    axes[0].set_title(f"BBOX Flagging Check ({main_key.upper()}, {fps:g} fps, N={N}) — post-YOLO & post-SAM", fontsize=12, fontweight="bold", pad=10)
    axes[-1].set_xlabel("Frame index (vạch đứt = ranh giới clip; nền vàng = giao thoa L/R)", fontsize=10, fontweight="bold")
    axes[-1].set_xlim(0, max(N - 1, 1))
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def run_bbox_flagging(
    out_dir: Path,
    clips: list[Path],
    fps: float,
    wrist_src: str = "fah",
    make_plot: bool = True,
    rokoko_mode: bool = False,
) -> pd.DataFrame:
    """Inspect post-YOLO (fah_prompts.npz) and post-SAM (fah_boxes.npz + masks.npz) BBOX stability and save flags."""
    out_dir.mkdir(parents=True, exist_ok=True)
    img_wh = _clip_img_wh(clips)
    clip_recs = []
    offset = 0
    bounds = [0]

    for ci, cd in enumerate(clips):
        sd = Path((cd / "session.txt").read_text().strip()) if (cd / "session.txt").is_file() else cd.parent
        f0 = int((cd / "f0.txt").read_text()) if (cd / "f0.txt").is_file() else offset
        tag = _clip_tag(sd, cd, f0, rokoko_mode)

        n_c = 0
        pz = np.load(cd / "fah_prompts.npz") if (cd / "fah_prompts.npz").is_file() else None
        fz = np.load(cd / "fah_boxes.npz") if (cd / "fah_boxes.npz").is_file() else None
        mz = np.load(cd / "masks.npz") if (cd / "masks.npz").is_file() else None
        if fz is not None:
            n_c = len(fz["boxes"])
        elif pz is not None:
            n_c = len(pz["raw_boxes"])
        else:
            continue

        wp = cd / ("wilor_wrists.npz" if wrist_src == "wilor" and (cd / "wilor_wrists.npz").is_file() else "fah_wrists.npz")
        if not wp.is_file() and (cd / "wilor_wrists.npz").is_file():
            wp = cd / "wilor_wrists.npz"
        wz = np.load(wp) if wp.is_file() else None

        rec = dict(
            cd=cd, sd=sd, tag=tag, f0=f0, n=n_c, offset=offset, clip_idx=ci,
            yolo=None if pz is None else (
                pz["raw_boxes"][:n_c].astype(np.float32),
                pz["raw_valid"][:n_c].astype(bool),
                pz["raw_valid"][:n_c].astype(bool),
                pz["scores"][:n_c].astype(np.float32) if "scores" in pz else np.full((n_c, 2), np.nan, np.float32),
            ),
            sam=None if fz is None else (
                fz["boxes"][:n_c].astype(np.float32),
                (fz["raw_valid"][:n_c] if "raw_valid" in fz else np.isfinite(fz["boxes"][:n_c, ..., 0])).astype(bool),
                (fz["fill_valid"][:n_c] if "fill_valid" in fz else np.isfinite(fz["boxes"][:n_c, ..., 0])).astype(bool),
                fz["scores"][:n_c].astype(np.float32) if "scores" in fz else np.full((n_c, 2), np.nan, np.float32),
            ),
            sam_cc=_mask_cc_flags(mz["hand_lr"][:n_c], img_wh)[0] if (mz is not None and "hand_lr" in mz) else None,
            wrists=None if wz is None else (
                wz["wrist"][:n_c].astype(np.float32),
                wz["pose_valid"][:n_c].astype(bool) if "pose_valid" in wz else np.isfinite(wz["wrist"][:n_c, ..., 0]),
            ),
        )
        clip_recs.append(rec)
        offset += n_c
        bounds.append(offset)

    if not clip_recs or offset == 0:
        return pd.DataFrame()

    stages = {}
    for st_name in ("yolo", "sam"):
        if all(r[st_name] is not None for r in clip_recs):
            boxes = np.concatenate([r[st_name][0] for r in clip_recs], axis=0)
            rval = np.concatenate([r[st_name][1] for r in clip_recs], axis=0)
            fval = np.concatenate([r[st_name][2] for r in clip_recs], axis=0)
            sc = np.concatenate([r[st_name][3] for r in clip_recs], axis=0)
            cc = (np.concatenate([r["sam_cc"] for r in clip_recs], axis=0)
                  if st_name == "sam" and all(r["sam_cc"] is not None for r in clip_recs) else None)
            stages[st_name] = flag_bbox_series(boxes, rval, fval, sc, bounds, fps=fps, masks_cc=cc)

    disagree = np.zeros((offset, 2), dtype=bool)
    if "yolo" in stages and "sam" in stages:
        y_res, s_res = stages["yolo"], stages["sam"]
        both_raw = y_res["raw_valid"] & s_res["raw_valid"]
        for s in (0, 1):
            m = both_raw[:, s]
            if not m.any():
                continue
            by = np.stack([y_res["cx"][:, s] - 0.5 * y_res["L"][:, s], y_res["cy"][:, s] - 0.5 * y_res["L"][:, s],
                           y_res["cx"][:, s] + 0.5 * y_res["L"][:, s], y_res["cy"][:, s] + 0.5 * y_res["L"][:, s]], axis=1)
            bs = np.stack([s_res["cx"][:, s] - 0.5 * s_res["L"][:, s], s_res["cy"][:, s] - 0.5 * s_res["L"][:, s],
                           s_res["cx"][:, s] + 0.5 * s_res["L"][:, s], s_res["cy"][:, s] + 0.5 * s_res["L"][:, s]], axis=1)
            ious = _box_iou_vec(by, bs)
            cdist = np.hypot(y_res["cx"][:, s] - s_res["cx"][:, s], y_res["cy"][:, s] - s_res["cy"][:, s])
            disagree[:, s] = m & ((ious < 0.45) | (cdist > np.maximum(0.45 * s_res["L"][:, s], 100.0)))

    # Build event table & clip summaries
    clip_of_t = np.zeros(offset, dtype=np.int32)
    local_of_t = np.zeros(offset, dtype=np.int32)
    for rec in clip_recs:
        a, b = rec["offset"], rec["offset"] + rec["n"]
        clip_of_t[a:b] = rec["clip_idx"]
        local_of_t[a:b] = np.arange(rec["n"], dtype=np.int32)

    events = []
    no_disagree = np.zeros_like(disagree)
    for st_name, res in stages.items():
        st_dis = disagree if st_name == "sam" else no_disagree
        ev_mask = res["hard_anomaly"] | res["plot_ff"] | st_dis
        for s, sname in ((0, "L"), (1, "R")):
            for a, b in runs(ev_mask[:, s]):
                reasons = set()
                for t in range(a, b):
                    txt = _flag_reason_strings(res, st_dis, t, s)
                    if txt:
                        reasons.update(txt.split("+"))
                ci = int(clip_of_t[a])
                events.append(dict(
                    stage=st_name, side=sname, global_start=int(a), global_end=int(b - 1),
                    frames=int(b - a), clip=clip_recs[ci]["cd"].name,
                    local_start=int(local_of_t[a]), local_end=int(local_of_t[b - 1]),
                    reasons="+".join(sorted(reasons)),
                    max_L=round(float(np.nanmax(res["L"][a:b, s])), 1) if np.isfinite(res["L"][a:b, s]).any() else np.nan,
                    base_L=round(float(np.nanmedian(res["L_base"][a:b, s])), 1) if np.isfinite(res["L_base"][a:b, s]).any() else np.nan,
                ))

    sum_rows = []
    npz_payload = {"frame": np.arange(offset, dtype=np.int32), "bounds": np.array(bounds, dtype=np.int32),
                   "clip_idx": clip_of_t, "local_frame": local_of_t, "yolo_sam_disagree": disagree}
    for st_name, res in stages.items():
        for k, v in res.items():
            npz_payload[f"{st_name}_{k}"] = v

    for rec in clip_recs:
        a, b = rec["offset"], rec["offset"] + rec["n"]
        row = dict(clip=rec["cd"].name, tag=rec["tag"], frames=rec["n"], has_masks=int(rec["sam_cc"] is not None))
        clip_save = {"local_frame": np.arange(rec["n"], dtype=np.int32), "global_f0": np.int32(a), "yolo_sam_disagree": disagree[a:b]}
        for st_name, res in stages.items():
            prefix = f"{st_name}_"
            row[prefix + "raw_valid_pct"] = round(100.0 * float(res["raw_valid"][a:b].mean()), 1)
            row[prefix + "head_spike"] = int(res["head_spike"][a:b].sum())
            row[prefix + "size_spike"] = int(res["size_spike"][a:b].sum())
            row[prefix + "center_jump"] = int(res["center_jump"][a:b].sum())
            row[prefix + "ff_or_miss"] = int(res["missing"][a:b].sum())
            row[prefix + "ff_near_cross"] = int(res["ff_near_crossover"][a:b].sum())
            row[prefix + "boundary_jump"] = int(res["boundary_jump"][a:b].sum())
            if st_name == "sam":
                row["sam_multi_cc"] = int(res["mask_multi_cc"][a:b].sum())
                row["yolo_sam_disagree"] = int(disagree[a:b].sum())
            row[prefix + "flagged_any"] = int(res["hard_anomaly"][a:b].any(axis=1).sum())
            for k, v in res.items():
                clip_save[f"{st_name}_{k}"] = v[a:b]
        main_res = stages.get("sam", stages.get("yolo"))
        keep_bbox = (~main_res["hard_anomaly"][a:b]) & (~main_res["leading_miss"][a:b]) & np.isfinite(main_res["L"][a:b])
        clip_save["keep_bbox"] = keep_bbox
        np.save(out_dir / f"{rec['tag']}_keep_bbox.npy", keep_bbox)
        np.savez_compressed(out_dir / f"{rec['tag']}_bbox_flags.npz", **clip_save)

        if rec["wrists"] is not None and "sam" in stages:
            wr_xy, pval = rec["wrists"]
            sam_boxes = rec["sam"][0]
            pad_bx = np.stack([
                sam_boxes[..., 0] - 0.15 * np.maximum(0.0, sam_boxes[..., 2] - sam_boxes[..., 0]),
                sam_boxes[..., 1] - 0.15 * np.maximum(0.0, sam_boxes[..., 3] - sam_boxes[..., 1]),
                sam_boxes[..., 2] + 0.15 * np.maximum(0.0, sam_boxes[..., 2] - sam_boxes[..., 0]),
                sam_boxes[..., 3] + 0.15 * np.maximum(0.0, sam_boxes[..., 3] - sam_boxes[..., 1]),
            ], axis=-1)
            ok_wp = pval & stages["sam"]["fill_valid"][a:b] & np.isfinite(wr_xy).all(-1) & np.isfinite(pad_bx).all(-1)
            inside = (
                (wr_xy[..., 0] >= pad_bx[..., 0]) & (wr_xy[..., 0] <= pad_bx[..., 2])
                & (wr_xy[..., 1] >= pad_bx[..., 1]) & (wr_xy[..., 1] <= pad_bx[..., 3])
            )
            row["pose_valid_pct"] = round(100.0 * float(pval.mean()), 1)
            row["wrist_outside_box"] = int((ok_wp & ~inside).sum())
            jit_vals = [jitter(wr_xy[:, s], pval[:, s]) for s in (0, 1)]
            row["wrist_jitter_px"] = round(float(np.nanmean(jit_vals)), 2) if np.isfinite(jit_vals).any() else np.nan
        sum_rows.append(row)

    np.savez_compressed(out_dir / "bbox_flags.npz", **npz_payload)
    evt_cols = ["stage", "side", "global_start", "global_end", "frames", "clip", "local_start", "local_end", "reasons", "max_L", "base_L"]
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(out_dir / "bbox_flag_summary.csv", index=False)
    df_evt = pd.DataFrame(events, columns=evt_cols)
    df_evt.to_csv(out_dir / "bbox_flag_events.csv", index=False)
    if make_plot and stages:
        render_bbox_flags_plot(out_dir / "bbox_flags_line.png", stages, bounds, img_wh, fps=fps)
    print(f"[BBOX FLAG] {len(clip_recs)} clips, {offset} frames, {len(events)} events -> {out_dir}", flush=True)
    if not df_sum.empty:
        print(df_sum.to_string(index=False), flush=True)
    return df_sum


def _has_rokoko_inputs(out: Path, clips: list[Path]) -> bool:
    """Return True only when every clip has Rokoko fit npz, rokoko_cam.npz, and cleaned CSV."""
    if not clips:
        return False
    for cd in clips:
        st = cd / "session.txt"
        f0_p = cd / "f0.txt"
        if not st.is_file() or not f0_p.is_file():
            return False
        sd = Path(st.read_text().strip())
        f0 = int(f0_p.read_text())
        if len(sd.name) < 23:
            return False
        name = f"{sd.name[8:23]}_{f0}"
        if not (out / f"{name}.npz").is_file():
            return False
        if not (sd / "camera/rokoko_cam.npz").is_file():
            return False
        if not any(sd.glob("*_perframe_clean.csv")):
            return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("clips", nargs="+", type=Path)
    ap.add_argument("--wrist", default="wilor")
    ap.add_argument("--fps", type=float, default=None, help="Frame rate for Rokoko smoothing and BBOX flagging windows")
    ap.add_argument("--bbox-only", action="store_true", help="Skip Rokoko arm filtering and run BBOX + pose flagging only")
    ap.add_argument("--no-plot", action="store_true", help="Do not write bbox_flags_line.png")
    a = ap.parse_args()

    out, clips, src = a.out_dir, a.clips, a.wrist
    rokoko_mode = (not a.bbox_only) and _has_rokoko_inputs(out, clips)
    fps = float(a.fps) if a.fps is not None else _detect_fps(clips, default_fps=FPS if rokoko_mode else 10.0)

    if rokoko_mode:
        import torch
        from arm2d_fit import Proj, wrists

        rows = []
        for cd in clips:
            sd = Path((cd / "session.txt").read_text().strip())
            f0 = int((cd / "f0.txt").read_text())
            name = f"{sd.name[8:23]}_{f0}"
            fit, z = np.load(out / f"{name}.npz"), np.load(sd / "camera/rokoko_cam.npz")
            n = len(fit["seg_leftHand"])
            w, conf, _, _ = wrists(cd, n, src)
            keep, bad, mis, both = keep_mask(fit, z, w, conf)
            valid = pd.read_csv(next(sd.glob("*_perframe_clean.csv")), usecols=["valid"], skiprows=range(1, f0 + 1), nrows=n)["valid"]
            keep &= valid.to_numpy() == 1
            np.save(out / f"{name}_keep.npy", keep)
            names = [k[4:] for k in fit.files if k.startswith("seg_") and fit[k].ndim == 2 and fit[k].shape[1] == 3 and k[4:] in z.files]
            X = {j: fit[f"seg_{j}"].astype(float) for j in names}
            Y = smooth_arms(X, keep, fps)
            P = Proj(z)
            pj = lambda A: P(torch.tensor(A)).cpu().numpy()
            xyz = np.stack([Y[j] for j in names], 1)
            uv = pj(xyz)
            np.savez_compressed(out / f"{name}_labels.npz", joints=np.array(names), xyz=xyz.astype(np.float32), uv=uv.astype(np.float32),
                                keep=keep, frame=np.arange(f0, f0 + n))
            sm = {}
            for tag, S in (("before", X), ("after", Y)):
                wu = np.stack([pj(S[f"{s}Hand"]) for s in ("left", "right")], 1)
                sm[f"wrist_jitter_{tag}"] = round(np.nanmean([jitter(wu[:, i], keep) for i in range(2)]), 2)
                e = np.linalg.norm(wu - w, axis=2)[conf & keep[:, None]]
                sm[f"wrist_px_{tag}"] = round(float(np.median(e)), 2) if len(e) else np.nan
            rows.append(dict(clip=name, frames=n, both_hands=int(both.sum()), no_hand=int((~np.isfinite(w).all(-1)).all(1).sum()),
                             bad_frames=int(bad.sum()), invalid=int((valid != 1).sum()), dropped=int((~keep).sum()), dropped_pct=round(100 * (~keep).mean(), 1),
                             mismatch_med_px=round(float(np.median(mis[both])), 1) if both.any() else np.nan, **sm))
            print(rows[-1], flush=True)
            cap = cv2.VideoCapture(str(out / f"{name}.mp4"))
            Wv, Hv = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            enc = subprocess.Popen([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{Wv}x{Hv}", "-r", f"{fps:g}", "-i", "-",
                                    "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", str(out / f"{name}_filtered.mp4")], stdin=subprocess.PIPE)
            for k in range(n):
                ok, im = cap.read()
                if not ok:
                    break
                if not keep[k]:
                    cv2.rectangle(im, (0, 0), (Wv - 1, Hv - 1), (0, 0, 255), 12)
                    why = ("no Rokoko data (clean_mocap valid = 0)" if valid.iloc[k] != 1 else
                           f"Rokoko wrong (hand-to-hand off {mis[k]:.0f} px)" if both[k] else "Rokoko wrong")
                    cv2.putText(im, "DROPPED: " + why,
                                (20, Hv // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3, cv2.LINE_AA)
                enc.stdin.write(im.tobytes())
            enc.stdin.close(); enc.wait()
        df = pd.DataFrame(rows)
        df.to_csv(out / "filter_summary.csv", index=False)
        print(df.to_string(index=False))

    run_bbox_flagging(out, clips, fps=fps, wrist_src=src, make_plot=not a.no_plot, rokoko_mode=rokoko_mode)


if __name__ == "__main__":
    main()
