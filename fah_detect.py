#!/usr/bin/env python3
"""FAH hand boxes with left / right for WiLoR (from the FAH-feat branch of rokoko_pipeline, fah_detect.py; raw boxes only).

    python fah_detect.py CLIP_DIR [CLIP_DIR ...] [--weights PATH]          (~/envs/wilor, GPU; FAH = github.com/noahcao/FAH)

Reads CLIP_DIR/{clip.mp4, rtm_body.npz}.  Per frame: FAH YOLOv8-seg hand detector (models/fah/shared/detector.pt, its left /
right class), detections assigned to the left / right track by Hungarian matching on the RTMPose wrist distance, the IoU with
the track's last box (<= 5 frames old) and the detector's side class (match_lr_frame).  No wearer check here: bystander hands
and feet are found too; wilor_wrists.py keeps only boxes on the wearer-checked SAM masks (gate_boxes) and then fills short
gaps + smooths them (lock_and_smooth_boxes).
Writes CLIP_DIR/fah.npz: boxes (n, 2 left / right, 4) x1 y1 x2 y2 full-res px, nan = none; scores (n, 2).
"""
import argparse
import os
import sys
import time
import types
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")  # ultralytics 8.1.34 calls torch.load without weights_only

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import settings  # noqa: E402

def box_iou(a, b):
    """Intersection-over-Union of two [x1, y1, x2, y2] boxes."""
    if a is None or b is None or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return 0.0
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    ua = (
        max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
        + max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
        - inter
    )
    return inter / ua if ua > 1e-6 else 0.0


def load_rtm_wrists(rtm_path: Path, n_frames: int, min_conf: float = 0.3):
    """Return (n_frames, 2, 2) left/right RTMPose wrist px (COCO 9, 10), nan if missing."""
    wr = np.full((n_frames, 2, 2), np.nan, np.float32)
    if not rtm_path.is_file():
        return wr
    z = np.load(rtm_path)
    fr = z["frame"].astype(int)
    k = (fr >= 0) & (fr < n_frames)
    fr = fr[k]
    kp = z["kp"][k][:, 9:11].astype(np.float32)
    cf = z["conf"][k][:, 9:11] >= min_conf
    wr[fr] = np.where(cf[..., None], kp, np.nan)
    return wr


def load_detector(weights: Path, device: str, conf: float, iou: float, imgsz: int):
    """FAH's WiLoRHandDetector (third_party/FAH, download_models.sh)."""
    if not weights.is_file():
        raise FileNotFoundError(f"FAH detector weights not found: {weights} (bash download_models.sh, or set FAH_DET)")
    fah_dir = Path(settings.FAH).resolve()
    fah_pkg = types.ModuleType("fah")
    fah_pkg.__path__ = [str(fah_dir / "fah")]
    sys.modules["fah"] = fah_pkg
    from fah.detector import WiLoRHandDetector  # noqa: E402
    return WiLoRHandDetector(weights=str(weights.resolve()), device=device, conf=conf, iou=iou,
                             fast=(fah_dir / "fah" / "cuda_graph.py").is_file(), half=False, imgsz=imgsz)


def match_lr_frame(boxes, scores, is_right, wr_f, prev_box, prev_age, w1=1.0, w2=1.5, w3=1.0):
    """Assign frame detections to left (0) / right (1) tracks using RTMPose wrist + IoU + side score."""
    m = len(boxes)
    assigned = {}
    if m > 0:
        cost = np.full((m, 2), 1e6, np.float64)
        for i in range(m):
            b = boxes[i]
            cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
            side_i = int(bool(is_right[i]))
            for s in (0, 1):
                has_wr = bool(np.isfinite(wr_f[s]).all())
                d = float(np.hypot(cx - wr_f[s, 0], cy - wr_f[s, 1])) if has_wr else 0.0
                pb = prev_box[s] if prev_age[s] <= 5 else None
                iou = box_iou(b, pb) if pb is not None else 0.0
                if has_wr and d > 350.0 and iou < 0.05:
                    continue
                cost[i, s] = (
                    (w1 * (d / 100.0) if has_wr else 0.0)
                    + (w2 * (1.0 - iou) if pb is not None else 0.0)
                    + (w3 if side_i != s else 0.0)
                )
        ri, ci = linear_sum_assignment(cost)
        for i, s in zip(ri, ci):
            if cost[i, s] < 1e5:
                assigned[int(s)] = (int(i), boxes[i].astype(np.float32), float(scores[i]))
                prev_box[s] = boxes[i].copy()
                prev_age[s] = 0
    for s in (0, 1):
        if s not in assigned:
            prev_age[s] += 1
    return assigned


COVER = 0.25                                                     # share of a box on the wearer | hand mask to keep it


def gate_boxes(boxes, mask):
    """boxes (n, 2, 4) full res, mask (n, H/4, W/4) bool wearer | hand (sam2_clipmask.py, wearer-checked) -> boxes with the
    ones less than COVER on the mask set to nan (bystander hands, feet), kept (n, 2)."""
    n = min(len(boxes), len(mask))
    out, kept = boxes[:n].copy(), np.zeros((n, 2), bool)
    H, W = mask.shape[1:]
    for f in range(n):
        for s in range(2):
            if np.isfinite(out[f, s]).all():
                x0, y0, x1, y1 = np.clip((out[f, s] / 4).round().astype(int), 0, [W, H, W, H])
                kept[f, s] = x1 > x0 and y1 > y0 and mask[f, y0:y1, x0:x1].mean() >= COVER
    out[~kept] = np.nan
    return out, kept


def lock_and_smooth_boxes(matched_boxes, wr, max_gap=3, win=5):
    """Fill gaps <= max_gap frames and SavGol-smooth square (cx, cy, size) trajectories -> (n, 2, 4) xyxy."""
    n = len(matched_boxes)
    cxs = np.full((n, 2, 3), np.nan, np.float64)
    raw_valid = np.isfinite(matched_boxes[..., 0])

    for s in (0, 1):
        ok = raw_valid[:, s]
        cxs[ok, s, 0] = 0.5 * (matched_boxes[ok, s, 0] + matched_boxes[ok, s, 2])
        cxs[ok, s, 1] = 0.5 * (matched_boxes[ok, s, 1] + matched_boxes[ok, s, 3])
        cxs[ok, s, 2] = np.maximum(matched_boxes[ok, s, 2] - matched_boxes[ok, s, 0], matched_boxes[ok, s, 3] - matched_boxes[ok, s, 1])

        idx = np.flatnonzero(np.isfinite(cxs[:, s, 0]))
        for a, b in zip(idx[:-1], idx[1:]):
            gap = b - a - 1
            if 1 <= gap <= max_gap:
                for k in range(1, gap + 1):
                    t = k / (gap + 1.0)
                    cxs[a + k, s] = (1.0 - t) * cxs[a, s] + t * cxs[b, s]

        if len(idx) > 0:
            first = int(idx[0])
            for k in range(1, min(max_gap, first) + 1):
                f_cur = first - k
                if np.isfinite(wr[f_cur, s]).all() and np.isfinite(wr[first, s]).all():
                    cxs[f_cur, s, :2] = cxs[first, s, :2] + (wr[f_cur, s] - wr[first, s])
                    cxs[f_cur, s, 2] = cxs[first, s, 2]
            last = int(idx[-1])
            for k in range(1, min(max_gap, n - 1 - last) + 1):
                f_cur = last + k
                if np.isfinite(wr[f_cur, s]).all() and np.isfinite(wr[last, s]).all():
                    cxs[f_cur, s, :2] = cxs[last, s, :2] + (wr[f_cur, s] - wr[last, s])
                    cxs[f_cur, s, 2] = cxs[last, s, 2]

        ok2 = np.isfinite(cxs[:, s, 0])
        f_idx = 0
        while f_idx < n:
            if not ok2[f_idx]:
                f_idx += 1
                continue
            j_idx = f_idx
            while j_idx < n and ok2[j_idx]:
                j_idx += 1
            seg_len = j_idx - f_idx
            if seg_len >= win:
                for d_i in range(3):
                    cxs[f_idx:j_idx, s, d_i] = savgol_filter(cxs[f_idx:j_idx, s, d_i], window_length=win, polyorder=2)
            elif seg_len >= 3:
                for d_i in range(3):
                    cxs[f_idx:j_idx, s, d_i] = savgol_filter(cxs[f_idx:j_idx, s, d_i], window_length=3, polyorder=1)
            f_idx = j_idx

    out_boxes = np.full((n, 2, 4), np.nan, np.float32)
    for s in (0, 1):
        ok = np.isfinite(cxs[:, s, 0])
        sz = np.maximum(cxs[ok, s, 2], 20.0)
        out_boxes[ok, s, 0] = cxs[ok, s, 0] - 0.5 * sz
        out_boxes[ok, s, 1] = cxs[ok, s, 1] - 0.5 * sz
        out_boxes[ok, s, 2] = cxs[ok, s, 0] + 0.5 * sz
        out_boxes[ok, s, 3] = cxs[ok, s, 1] + 0.5 * sz
    return out_boxes, raw_valid, np.isfinite(out_boxes[..., 0])


def process_clip(det, cd: Path):
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(str(cd / "clip.mp4"))
    boxes_lr, scores_lr = [], []
    prev_box, prev_age, f = [None, None], [999, 999], 0
    wr = load_rtm_wrists(cd / "rtm_body.npz", int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) + 8)   # header count can be short
    while True:
        ok, im = cap.read()
        if not ok:
            break
        boxes, scores, is_right = det(im)
        b, s = np.full((2, 4), np.nan, np.float32), np.full(2, np.nan, np.float32)
        for side, (_, box_s, sc_s) in match_lr_frame(boxes, scores, is_right, wr[f], prev_box, prev_age).items():
            b[side], s[side] = box_s, sc_s
        boxes_lr.append(b)
        scores_lr.append(s)
        f += 1
    cap.release()
    B = np.array(boxes_lr).reshape(-1, 2, 4)
    np.savez_compressed(cd / "fah.npz", boxes=B, scores=np.array(scores_lr).reshape(-1, 2))
    v = np.isfinite(B[..., 0])
    print(f"{cd.name}: {f} frames in {time.perf_counter() - t0:.1f}s | FAH L {100 * v[:, 0].mean():.1f}% R {100 * v[:, 1].mean():.1f}%", flush=True)


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+", type=Path)
    ap.add_argument("--weights", type=Path, default=Path(settings.FAH_DET))
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    det = load_detector(a.weights, device="cuda" if torch.cuda.is_available() else "cpu", conf=a.conf, iou=a.iou, imgsz=a.imgsz)
    for cd in a.clips:
        process_clip(det, cd)


if __name__ == "__main__":
    main()
