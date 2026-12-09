#!/usr/bin/env python3
"""Wearer arm / hand masks on a cut clip with the fine-tuned SAM 2.1 base+ (handseg_model/sam2_ft.py), prompted only
from the clip's detections (hand5 + RTMPose, hung5_detect.py) or FAH YOLO-seg (`--mode fasam`, default) - no SAM 3.

    python sam2_clipmask.py CLIP_DIR [CLIP_DIR ...] [--mode fasam|hand5] [--ckpt BEST.pth]  (~/envs/handseg, GPU)

Modes:
  fasam  (default, M3b) SAM 2.1 base+ (same 640x480 / bfloat16 / init_state config) prompted by FAH YOLO-seg apart L/R
         masks (fah_prompts.npz) with 2 IDs (L=1, R=2) -> masks.npz (hand, hand_lr, empty wearer) + smoothed fah_boxes.npz
  hand5  original main behavior: fine-tuned SAM 2.1 base+ prompted from hands.npz + RTMPose (WEARER/HAND 2-pass)
"""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sam2.build_sam import build_sam2_video_predictor
from scipy.signal import savgol_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings                                                             # noqa: E402

torch.set_default_dtype(torch.float32)
torch.set_default_device("cpu")

CFG = "configs/sam2.1/sam2.1_hiera_b+.yaml"
CKPT = settings.SAM2_FT
W, H = 640, 480                                                             # tracker frames (as sam2_ft training)
AGREE_PX, GAP, BACK, MIN_SEP = 40, 15, 15, 10
STOP, KEY_TRIES, GROW, ROKOKO_PX = 5, 8, 15, 250
WEARER, HAND = 0, 1


def model(ckpt):
    p = build_sam2_video_predictor(CFG, settings.SAM2_BASE)
    sd = torch.load(ckpt, map_location="cuda")
    p.type_emb, p.typ = sd.pop("type_emb").cuda(), WEARER
    p.load_state_dict(sd)

    def hook(mod, inp, out):                                                # type token on every frame, as in training
        sp, de = out
        return torch.cat([sp, p.type_emb[p.typ].expand(sp.shape[0], 1, -1).to(sp.dtype)], 1), de
    p.sam_prompt_encoder.register_forward_hook(hook)
    return p


def prompts(cd, n):
    """Per frame None or (wearer points, hand points), (P, 2) in tracker pixels."""
    from arm2d_fit import observations
    w, conf, e, _ = observations(cd, n)
    h = np.load(cd / "hands.npz")
    p2 = h["pass"] == 2
    palm = np.full((n, 2, 2), np.nan)
    palm[h["frame"][p2].astype(int), h["hand"][p2].astype(int)] = h["kp2d"].reshape(len(h["pass"]), 21, 2)[p2][:, 9]
    s = W / 1920
    out = []
    for f in range(n):
        hp, wp = [], []
        for i in np.flatnonzero(conf[f]):
            hp += [w[f, i] * s, palm[f, i] * s]
            wp += [w[f, i] * s, palm[f, i] * s] + ([e[f, i] * s, (w[f, i] + e[f, i]) * s / 2] if np.isfinite(e[f, i]).all() else [])
        ok = lambda q: np.array([x for x in q if np.isfinite(x).all()])
        out.append((ok(wp), ok(hp)) if len(ok(hp)) else None)
    return out, w * s, conf


def track(p, st, f, pts, ahead, d, back=BACK):
    """Both objects prompted on frame f, tracked `ahead` frames in direction d and `back` frames the other way."""
    res = {}
    for typ in (WEARER, HAND):
        p.typ = typ
        p.reset_state(st)
        p.add_new_points_or_box(st, frame_idx=f, obj_id=1, points=pts[typ], labels=np.ones(len(pts[typ]), np.int32))
        for rev, m in ((d < 0, ahead), (d > 0, back)):
            for k, _, lg in p.propagate_in_video(st, start_frame_idx=f, max_frame_num_to_track=m, reverse=rev):
                res.setdefault(k, [None, None])[typ] = (lg[0, 0] > 0).cpu().numpy()
    return res


def rokoko_wrists(cd, n):
    """(n, 2, 2) projected raw Rokoko left / right wrist in tracker px; nan without <session>/camera/rokoko_cam.npz."""
    out = np.full((n, 2, 2), np.nan)
    try:
        sd, f0 = Path((cd / "session.txt").read_text().strip()), int((cd / "f0.txt").read_text())
        z = np.load(sd / "camera/rokoko_cam.npz")
    except (FileNotFoundError, ValueError):
        return out
    R, t, K = (np.asarray(z[k], float) for k in ("Ruw", "tuw", "Ku"))
    for s, j in enumerate(("leftHand", "rightHand")):
        q = (z[j][f0:f0 + n].astype(float) - t) @ R
        out[:len(q), s] = (q[:, :2] / np.maximum(q[:, 2:], 0.05) * np.diag(K)[:2] + K[:2, 2]) * W / 1920
    return out


def validate(f, a, b, wr, conf, rk):
    """Prompt check (v6): the pieces of the prompt-frame masks (a, b) holding a confident hand5 wrist that is the
    wearer's: its piece touches the bottom edge OR the wrist is within ROKOKO_PX of the Rokoko wrist of that side.
    -> bool mask of those pieces, or None (prompt rejected)."""
    _, cc = cv2.connectedComponents(cv2.dilate((a | b).astype(np.uint8), np.ones((7, 7), np.uint8)))
    bottom = set(np.unique(cc[-1, :])) - {0}
    ok = set()
    for s in np.flatnonzero(conf[f]):
        x, y = wr[f, s]
        if not (0 <= x < W and 0 <= y < H):
            continue
        labs = set(np.unique(cc[max(0, int(y) - 10):int(y) + 11, max(0, int(x) - 10):int(x) + 11])) - {0}
        near = np.isfinite(rk[f, s]).all() and np.linalg.norm(wr[f, s] - rk[f, s]) < ROKOKO_PX * W / 1920
        ok |= {l for l in labs if l in bottom or near}
    return np.isin(cc, list(ok)) if ok else None


def temporal_wearer(M, anchors):
    """v6 wearer check over time: a piece is kept if it holds a validated prompt (anchors), continues a kept piece of
    the neighbouring frame (within GROW px), or comes in through the bottom edge; swept forward and backward, a piece
    kept in either sweep stays.  A piece appearing from nowhere (the mask jumping onto a bystander) is dropped."""
    n = len(M)
    cc = [cv2.connectedComponents(cv2.dilate((M[t, 0] | M[t, 1]).astype(np.uint8), np.ones((7, 7), np.uint8)))[1] for t in range(n)]
    ker = np.ones((2 * GROW + 1, 2 * GROW + 1), np.uint8)
    keep = np.zeros((n, H, W), bool)
    for order in (range(n), range(n - 1, -1, -1)):
        prev = None
        for t in order:
            ls = set(np.unique(cc[t][-1, :])) - {0}
            if prev is not None and prev.any():
                ls |= set(np.unique(cc[t][cv2.dilate(prev.astype(np.uint8), ker) > 0])) - {0}
            k = np.isin(cc[t], list(ls)) if ls else np.zeros((H, W), bool)
            if t in anchors:
                k |= anchors[t]
            keep[t] |= k
            prev = k
    M[:, 0] &= keep
    M[:, 1] &= keep
    return M


def clip_masks(p, cd, wd):
    cap = cv2.VideoCapture(str(cd / "clip.mp4"))
    shutil.rmtree(wd, ignore_errors=True)
    wd.mkdir(parents=True)
    n = 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        cv2.imwrite(str(wd / f"{n:05d}.jpg"), cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA))
        n += 1
    P, wr, conf = prompts(cd, n)
    rk = rokoko_wrists(cd, n)
    cand = sorted([f for f in range(n) if P[f] is not None], key=lambda f: (-conf[f].sum(), f))
    M = np.zeros((n, 2, H, W), bool)
    log, anchors = dict(tried=0, accepted=0, rejected=0), {}
    if not cand:
        shutil.rmtree(wd)
        return M, log
    st = p.init_state(video_path=str(wd))
    k0 = None
    for f in cand[:KEY_TRIES]:
        log["tried"] += 1
        R = track(p, st, f, P[f], n, 1, back=n)
        kp = validate(f, *R[f], wr, conf, rk)
        if kp is None:
            log["rejected"] += 1
            continue
        k0, anchors[f] = f, kp
        for k, (a, b) in R.items():
            M[k] = a, b
        log["accepted"] += 1
        break
    if k0 is None:
        p.reset_state(st)
        shutil.rmtree(wd)
        return M, log
    for d in (1, -1):
        last = k0
        for f in (range(k0 + 1, n) if d > 0 else range(k0 - 1, -1, -1)):
            if P[f] is None or abs(f - last) < MIN_SEP:
                continue
            dt = cv2.distanceTransform((~M[f, HAND]).astype(np.uint8), cv2.DIST_L2, 3)
            far = any(dt[min(int(y), H - 1), min(int(x), W - 1)] > AGREE_PX for x, y in wr[f][conf[f]] if 0 <= x < W and 0 <= y < H)
            prev = [f - d * j for j in range(1, GAP + 1) if 0 <= f - d * j < n]
            back = len(prev) == GAP and not M[prev, HAND].any()
            if not (far or back):
                continue
            log["tried"] += 1
            R = track(p, st, f, P[f], n, d, back=n)
            kp = validate(f, *R[f], wr, conf, rk)
            if kp is None:
                log["rejected"] += 1
                continue
            anchors[f] = kp
            for k in (range(f, n) if d > 0 else range(f, -1, -1)):
                if k in R:
                    M[k] = R[k]
            empty = 0
            for k in (range(f - 1, -1, -1) if d > 0 else range(f + 1, n)):
                if k not in R:
                    break
                a, b = R[k]
                empty = 0 if b.any() else empty + 1
                if empty >= STOP:
                    break
                M[k, WEARER] |= a
                M[k, HAND] |= b
            last = f
            log["accepted"] += 1
    p.reset_state(st)
    shutil.rmtree(wd)
    return temporal_wearer(M, anchors), log


def select_anchors(apart_idx, min_step=15):
    """Choose clean apart anchor frames covering contiguous segment boundaries and spaced by min_step."""
    if not len(apart_idx):
        return []
    anchors = [int(apart_idx[0])]
    for i in range(1, len(apart_idx)):
        cur, prev = int(apart_idx[i]), int(apart_idx[i - 1])
        if (cur - prev > 1) or (cur - anchors[-1] >= min_step):
            if prev not in anchors and cur - prev > 1:
                anchors.append(prev)
            if cur not in anchors:
                anchors.append(cur)
    if int(apart_idx[-1]) not in anchors:
        anchors.append(int(apart_idx[-1]))
    return sorted(set(anchors))


def _frac_in_box(pk_xy, box):
    """Fraction of pixels (xs, ys) inside xyxy box; nan when the box is missing."""
    if box is None or not np.isfinite(box).all():
        return float("nan")
    xs, ys = pk_xy
    return float(((xs >= box[0]) & (xs < box[2]) & (ys >= box[1]) & (ys < box[3])).mean())


def resolve_lr_overlap(M, seed=0, ref_boxes=None):
    """Deduplicate SAM 2 L/R masks where one hand overlaps >= 50% of a connected component; modifies M in-place -> lost (n, 2).
    Winner per overlap piece: adjacent-frame ownership, else YOLO box evidence (ref_boxes (n, 2, 4) tracker px), else area."""
    n, _, Ht, Wt = M.shape
    lost = np.zeros((n, 2), bool)
    if n == 0:
        return lost

    seed = max(0, min(int(seed), n - 1))
    order = [(f, f - 1 if f > 0 else None) for f in range(seed, n)] + [
        (f, f + 1 if f + 1 < n else None) for f in range(seed - 1, -1, -1)
    ]

    for f, adj in order:
        ov = M[f, 0] & M[f, 1]
        if not ov.any():
            continue
        _, ccL = cv2.connectedComponents(M[f, 0].astype(np.uint8))
        _, ccR = cv2.connectedComponents(M[f, 1].astype(np.uint8))
        nOv, ccOv = cv2.connectedComponents(ov.astype(np.uint8))

        for k in range(1, nOv):
            pk = ccOv == k
            aOv = int(pk.sum())
            if aOv == 0:
                continue

            l_labs = [int(x) for x in np.unique(ccL[pk]) if x > 0]
            r_labs = [int(x) for x in np.unique(ccR[pk]) if x > 0]
            if not l_labs or not r_labs:
                continue

            cL_mask = np.isin(ccL, l_labs)
            cR_mask = np.isin(ccR, r_labs)
            aL, aR = int(cL_mask.sum()), int(cR_mask.sum())
            if aOv < 0.50 * aL and aOv < 0.50 * aR:
                continue

            winner = None
            ref_f = adj
            if ref_f is None and n > 1:
                ref_f = f + 1 if f == 0 else f - 1
            if ref_f is not None:
                hL = int((M[ref_f, 0] & ~M[ref_f, 1] & pk).sum())
                hR = int((M[ref_f, 1] & ~M[ref_f, 0] & pk).sum())
                if max(hL, hR) > 0:
                    if hL > 1.2 * hR:
                        winner = 0
                    elif hR > 1.2 * hL:
                        winner = 1

            if winner is None and ref_boxes is not None:
                ys, xs = np.nonzero(pk)
                fL = _frac_in_box((xs, ys), ref_boxes[f, 0])
                fR = _frac_in_box((xs, ys), ref_boxes[f, 1])
                # A side with a YOLO box that holds this piece beats a side with no box / a box that misses it
                if np.isfinite(fL) and fL >= 0.5 and not (np.isfinite(fR) and fR >= 0.5):
                    winner = 0
                elif np.isfinite(fR) and fR >= 0.5 and not (np.isfinite(fL) and fL >= 0.5):
                    winner = 1

            if winner is None:
                if aL >= 1.2 * aR:
                    winner = 0
                elif aR >= 1.2 * aL:
                    winner = 1

            if winner == 0:
                drop_mask = cR_mask if aOv >= 0.85 * aR else pk
                M[f, 1, drop_mask] = False
                lost[f, 1] = True
            elif winner == 1:
                drop_mask = cL_mask if aOv >= 0.85 * aL else pk
                M[f, 0, drop_mask] = False
                lost[f, 0] = True
            else:
                M[f, 0, cL_mask if aOv >= 0.85 * aL else pk] = False
                M[f, 1, cR_mask if aOv >= 0.85 * aR else pk] = False
                lost[f, 0] = True
                lost[f, 1] = True

    return lost


def drop_stray_pieces(m, ref=None):
    """Drop distant stray blobs while keeping nearby occluded finger/palm pieces.
    ref: this side's YOLO box this frame (tracker px, xyxy) or None. When it agrees with the main piece (overlap >= 50%
    of the smaller box), a secondary piece must also lie >= 50% inside ref grown by 10% (drops cuff/forearm/other-glove
    bleed next to the hand that widens the box)."""
    if not m.any():
        return m.copy(), False
    num, cc, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if num <= 2:
        return m.copy(), False
    areas = stats[1:, cv2.CC_STAT_AREA]
    main_lbl = int(np.argmax(areas)) + 1
    main_span = max(int(stats[main_lbl, cv2.CC_STAT_WIDTH]), int(stats[main_lbl, cv2.CC_STAT_HEIGHT]))
    dist = cv2.distanceTransform((cc != main_lbl).astype(np.uint8), cv2.DIST_L2, 5)
    max_gap = max(70.0, 0.70 * float(main_span))
    rb = None
    if ref is not None and np.isfinite(ref).all():
        x, y, w, h = (float(v) for v in stats[main_lbl, :4])
        iw = max(0.0, min(x + w, float(ref[2])) - max(x, float(ref[0])))
        ih = max(0.0, min(y + h, float(ref[3])) - max(y, float(ref[1])))
        small = min(w * h, max(0.0, float(ref[2] - ref[0])) * max(0.0, float(ref[3] - ref[1])))
        if small > 0 and iw * ih / small >= 0.5:
            pad = 0.10 * max(float(ref[2] - ref[0]), float(ref[3] - ref[1]))
            rb = (float(ref[0]) - pad, float(ref[1]) - pad, float(ref[2]) + pad, float(ref[3]) + pad)
    out = m.copy()
    dropped = False
    for k in range(1, num):
        if k == main_lbl:
            continue
        piece = cc == k
        drop = float(dist[piece].min()) > max_gap
        if not drop and rb is not None:
            ys, xs = np.nonzero(piece)
            inside = (xs >= rb[0]) & (xs < rb[2]) & (ys >= rb[1]) & (ys < rb[3])
            drop = float(inside.mean()) < 0.5
        if drop:
            out[piece] = False
            dropped = True
    return out, dropped


def clean_fasam_masks(M, seed=0, ref_boxes=None):
    """Clean L/R duplicate overlap and stray pieces on M (n, 2, H, W) in-place -> (lr_fixed, stray_dropped).
    ref_boxes: (n, 2, 4) YOLO boxes per side in tracker px (nan where none), see drop_stray_pieces."""
    lf = resolve_lr_overlap(M, seed=seed, ref_boxes=ref_boxes)
    n = len(M)
    sd = np.zeros((n, 2), bool)
    for f in range(n):
        for s in (0, 1):
            if M[f, s].any():
                m2, dr = drop_stray_pieces(M[f, s], None if ref_boxes is None else ref_boxes[f, s])
                if dr:
                    M[f, s] = m2
                    sd[f, s] = True
    return lf, sd


def smooth_boxes_from_masks(M, frame_wh, min_area_trk=40, win=5):
    """M: (n, 2, Ht, Wt) bool -> (n, 2, 4) SavGol-smoothed full-res square boxes, raw_valid (n, 2), guard (n, 2)."""
    n, _, Ht, Wt = M.shape
    Wc, Hc = frame_wh
    sx, sy = float(Wc) / Wt, float(Hc) / Ht
    raw_cxs = np.full((n, 2, 3), np.nan, np.float64)
    raw_rect = np.full((n, 2, 4), np.nan, np.float64)
    raw_valid = np.zeros((n, 2), bool)
    for f in range(n):
        for s in (0, 1):
            ys, xs = np.nonzero(M[f, s])
            if len(xs) < min_area_trk:
                continue
            raw_valid[f, s] = True
            x1, x2 = float(xs.min()) * sx, (float(xs.max()) + 1.0) * sx
            y1, y2 = float(ys.min()) * sy, (float(ys.max()) + 1.0) * sy
            raw_rect[f, s] = [x1, y1, x2, y2]
            raw_cxs[f, s, 0] = 0.5 * (x1 + x2)
            raw_cxs[f, s, 1] = 0.5 * (y1 + y2)
            raw_cxs[f, s, 2] = max(x2 - x1, y2 - y1)

    cxs = raw_cxs.copy()
    for s in (0, 1):
        ok = np.isfinite(cxs[:, s, 0])
        f_idx = 0
        while f_idx < n:
            if not ok[f_idx]:
                f_idx += 1
                continue
            j_idx = f_idx + 1
            while j_idx < n and ok[j_idx]:
                step = float(np.hypot(raw_cxs[j_idx, s, 0] - raw_cxs[j_idx - 1, s, 0], raw_cxs[j_idx, s, 1] - raw_cxs[j_idx - 1, s, 1]))
                ref_sz = max(float(raw_cxs[j_idx - 1, s, 2]), float(raw_cxs[j_idx, s, 2]), 20.0)
                sz_ratio = abs(float(raw_cxs[j_idx, s, 2]) - float(raw_cxs[j_idx - 1, s, 2])) / ref_sz
                if step > 0.50 * ref_sz or sz_ratio > 0.45:
                    break
                j_idx += 1
            seg = j_idx - f_idx
            if seg >= win:
                for d_i in range(3):
                    cxs[f_idx:j_idx, s, d_i] = savgol_filter(cxs[f_idx:j_idx, s, d_i], window_length=win, polyorder=2)
            elif seg >= 3:
                for d_i in range(3):
                    cxs[f_idx:j_idx, s, d_i] = savgol_filter(cxs[f_idx:j_idx, s, d_i], window_length=3, polyorder=1)
            f_idx = j_idx

    raw_boxes = np.full((n, 2, 4), np.nan, np.float32)
    boxes = np.full((n, 2, 4), np.nan, np.float32)
    guard = np.zeros((n, 2), bool)
    for s in (0, 1):
        ok = np.isfinite(cxs[:, s, 0])
        rsz = np.maximum(raw_cxs[ok, s, 2], 20.0)
        raw_boxes[ok, s, 0] = raw_cxs[ok, s, 0] - 0.5 * rsz
        raw_boxes[ok, s, 1] = raw_cxs[ok, s, 1] - 0.5 * rsz
        raw_boxes[ok, s, 2] = raw_cxs[ok, s, 0] + 0.5 * rsz
        raw_boxes[ok, s, 3] = raw_cxs[ok, s, 1] + 0.5 * rsz

        sz = np.maximum(cxs[ok, s, 2], 20.0)
        boxes[ok, s, 0] = cxs[ok, s, 0] - 0.5 * sz
        boxes[ok, s, 1] = cxs[ok, s, 1] - 0.5 * sz
        boxes[ok, s, 2] = cxs[ok, s, 0] + 0.5 * sz
        boxes[ok, s, 3] = cxs[ok, s, 1] + 0.5 * sz

        for f in np.flatnonzero(raw_valid[:, s]):
            rx1, ry1, rx2, ry2 = raw_rect[f, s]
            b = boxes[f, s]
            iw = max(0.0, min(float(b[2]), rx2) - max(float(b[0]), rx1))
            ih = max(0.0, min(float(b[3]), ry2) - max(float(b[1]), ry1))
            cov = (iw * ih) / max((rx2 - rx1) * (ry2 - ry1), 1e-6)
            if cov < 0.90:
                boxes[f, s] = raw_boxes[f, s]
                guard[f, s] = True
    return boxes, raw_valid, guard


def clip_masks_fasam(p, cd, wd):
    """M3b: Track L (obj_id=1) and R (obj_id=2) masks across clip with SAM 2.1 prompted from fah_prompts.npz.

    Supports Fallback 1 (1-hand FAH mask anchors via anchor_valid) and Fallback 2 (RTMPose wrist point prompts
    for a side missed completely by FAH when conf >= 0.5).
    """
    with np.load(cd / "fah_prompts.npz") as pz:
        anchor_frames = pz["anchor_frames"].astype(int)
        anchor_masks = pz["anchor_masks"].copy()
        anchor_valid = pz["anchor_valid"].astype(bool) if "anchor_valid" in pz else (
            anchor_masks.any(axis=(2, 3)) if len(anchor_masks) else np.zeros((0, 2), bool)
        )
        Wt, Ht = (int(x) for x in pz["tracker_wh"]) if "tracker_wh" in pz else (W, H)
        pz_scores = pz["scores"].copy()
        pz_raw_boxes = pz["raw_boxes"].copy() if "raw_boxes" in pz else None
        # Fallback 2: optional RTMPose wrist point prompts for any side missed by FAH
        rtm_pts_selected = []  # list of (frame_idx, side, xy)
        if "rtm_point_frames" in pz and len(pz["rtm_point_frames"]):
            pt_frames = pz["rtm_point_frames"].astype(int)
            pt_sides = pz["rtm_point_sides"].astype(int)
            pt_xy = pz["rtm_point_xy"].astype(np.float32)
            for s in (0, 1):
                idxs = np.flatnonzero(pt_sides == s)
                if not len(idxs):
                    continue
                f_to_pt = {int(pt_frames[i]): pt_xy[i] for i in idxs}
                sel_fs = select_anchors(sorted(f_to_pt.keys()), min_step=15)
                for fp in sel_fs:
                    rtm_pts_selected.append((int(fp), int(s), f_to_pt[int(fp)]))
    frame_to_idx = {int(f): idx for idx, f in enumerate(anchor_frames)}
    anchors = select_anchors(anchor_frames, min_step=15)

    has_prompts = bool(anchors or rtm_pts_selected)

    cap = cv2.VideoCapture(str(cd / "clip.mp4"))
    Hc, Wc = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    shutil.rmtree(wd, ignore_errors=True)
    wd.mkdir(parents=True)
    n = 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        if has_prompts:
            cv2.imwrite(str(wd / f"{n:05d}.jpg"), cv2.resize(im, (Wt, Ht), interpolation=cv2.INTER_AREA))
        n += 1
    cap.release()

    M = np.zeros((n, 2, Ht, Wt), bool)
    if has_prompts and n > 0:
        low_vram = torch.cuda.is_available() and (torch.cuda.get_device_properties(0).total_memory < 10 * 1024**3)
        st = p.init_state(video_path=str(wd), offload_video_to_cpu=low_vram)
        first_by_oid: dict[int, int] = {}
        all_prompt_frames = []

        for fa in anchors:
            idx = frame_to_idx[fa]
            for s in (0, 1):
                if anchor_valid[idx, s] and anchor_masks[idx, s].any():
                    oid = s + 1
                    p.add_new_mask(st, frame_idx=int(fa), obj_id=oid, mask=anchor_masks[idx, s])
                    first_by_oid[oid] = min(first_by_oid.get(oid, int(fa)), int(fa))
                    all_prompt_frames.append(int(fa))

        for fp, s, xy in rtm_pts_selected:
            oid = s + 1
            p.add_new_points_or_box(
                st,
                frame_idx=int(fp),
                obj_id=oid,
                points=np.array([[float(xy[0]), float(xy[1])]], dtype=np.float32),
                labels=np.array([1], dtype=np.int32),
            )
            first_by_oid[oid] = min(first_by_oid.get(oid, int(fp)), int(fp))
            all_prompt_frames.append(int(fp))

        if all_prompt_frames:
            f0 = min(all_prompt_frames)
            for k, obj_ids, logits in p.propagate_in_video(st, start_frame_idx=f0, reverse=False):
                for j, oid in enumerate(obj_ids):
                    M[k, int(oid) - 1] = (logits[j, 0] > 0).cpu().numpy()
            f_rev = max(first_by_oid.values())
            if f_rev > 0:
                for k, obj_ids, logits in p.propagate_in_video(st, start_frame_idx=f_rev, reverse=True):
                    for j, oid in enumerate(obj_ids):
                        oi = int(oid)
                        if k < first_by_oid.get(oi, 0):
                            M[k, oi - 1] = (logits[j, 0] > 0).cpu().numpy()
        p.reset_state(st)
        del st
        torch.cuda.empty_cache()
    shutil.rmtree(wd, ignore_errors=True)
    raw_boxes = pz_raw_boxes[:n] if pz_raw_boxes is not None else np.full((n, 2, 4), np.nan, np.float32)
    return M, (Wc, Hc), anchors, pz_scores[:n], raw_boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+", type=Path)
    ap.add_argument("--mode", choices=["fasam", "hand5"], default="fasam")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--name", default="masks", help="output CLIP_DIR/<name>.npz (keep masks.npz when comparing models)")
    ap.add_argument("--max-cond-frames", type=int, default=int(os.environ.get("SAM2_MAX_COND", 6)),
                    help="fasam: each frame cross-attends only to the N temporally closest anchor (conditioning) frames "
                         "instead of all 20-40 anchors of a clip (SAM2 max_cond_frames_in_attn; -1 = all, as before)")
    a = ap.parse_args()
    major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    amp_dtype = torch.bfloat16 if major >= 8 else torch.float16
    print(f"[SAM2] device_cap={major}.x -> autocast dtype={amp_dtype}", flush=True)
    torch.autocast("cuda", dtype=amp_dtype).__enter__()
    if a.mode == "fasam":
        p = build_sam2_video_predictor(CFG, a.ckpt or settings.SAM2_BASE)
        p.max_cond_frames_in_attn = a.max_cond_frames if a.max_cond_frames < 0 else max(2, a.max_cond_frames)
        print(f"[SAM2] max_cond_frames_in_attn={p.max_cond_frames_in_attn}", flush=True)
        for cd in a.clips:
            t_clip = time.perf_counter()
            M, (Wc, Hc), anchors, raw_scores, rb = clip_masks_fasam(p, cd, cd / "frames_tmp")
            t_clip = time.perf_counter() - t_clip
            seed = int(anchors[0]) if len(anchors) else 0
            n_m, _, Ht_m, Wt_m = M.shape
            ref = np.full((n_m, 2, 4), np.nan, np.float32)
            if n_m > 0 and Wc > 0 and Hc > 0 and len(rb) > 0:
                ref[: len(rb)] = rb * np.array([Wt_m / Wc, Ht_m / Hc, Wt_m / Wc, Ht_m / Hc], np.float32)
            lf, sd = clean_fasam_masks(M, seed=seed, ref_boxes=ref)
            sm_boxes, valid, guard = smooth_boxes_from_masks(M, (Wc, Hc))
            np.savez_compressed(
                cd / "fah_boxes.npz",
                boxes=sm_boxes,
                raw_valid=valid,
                fill_valid=valid,
                scores=np.where(valid, np.where(np.isfinite(raw_scores), raw_scores, np.float32(1.0)), np.float32(np.nan)),
                anchors=np.array(anchors, np.int32),
                lr_fixed=lf,
                stray_dropped=sd,
                box_guard=guard,
                mode=np.array("fasam"),
            )
            q = lambda m: cv2.resize(m.astype(np.uint8), (Wc // 4, Hc // 4), interpolation=cv2.INTER_NEAREST) > 0
            hand_lr = np.stack([np.stack([q(mL), q(mR)], axis=0) for mL, mR in M]) if len(M) else np.zeros((0, 2, Hc // 4, Wc // 4), bool)
            hand = hand_lr.any(1) if len(hand_lr) else np.zeros((0, Hc // 4, Wc // 4), bool)
            wearer = np.zeros_like(hand)
            np.savez_compressed(cd / f"{a.name}.npz", hand=hand, hand_lr=hand_lr, wearer=wearer)
            print(
                cd.name,
                f"[M3b fasam] anchors={len(anchors)} | L={100 * valid[:, 0].mean():.1f}% R={100 * valid[:, 1].mean():.1f}% "
                f"| L/R fixed={int(lf.any(1).sum())} stray dropped={int(sd.any(1).sum())} box guard={int(guard.any(1).sum())} "
                f"| sam {t_clip:.1f}s",
                flush=True,
            )
    else:
        p = model(a.ckpt or CKPT)
        for cd in a.clips:
            M, log = clip_masks(p, cd, cd / "frames_tmp")
            cap = cv2.VideoCapture(str(cd / "clip.mp4"))
            Hc, Wc = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            cap.release()
            q = lambda m: cv2.resize(m.astype(np.uint8), (Wc // 4, Hc // 4), interpolation=cv2.INTER_NEAREST) > 0
            hand = np.stack([q(h & w) for w, h in M])
            np.savez_compressed(cd / f"{a.name}.npz", hand=hand, wearer=np.stack([q(w) for w, _ in M]))
            print(cd.name, f"prompts tried {log['tried']} accepted {log['accepted']} rejected {log['rejected']} | frames with hand {hand.any((1, 2)).mean():.2f}",
                  flush=True)


if __name__ == "__main__":
    main()
