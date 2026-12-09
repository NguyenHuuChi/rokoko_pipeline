#!/usr/bin/env python3
"""Hand keypoints + 3D predictions using FAH-L (default) / FAH-S / FAH-H, mirroring wilor_wrists.py schema.

    python fah_wrists.py CLIP_DIR [CLIP_DIR ...] [--model fah-l|fah-s|fah-h] [--mesh none|mano] [--precision auto|bf16|fp32|fp16]

Reads CLIP_DIR/{clip.mp4, fah_boxes.npz} (and optional session/calibration.json for camera intrinsics K).
Writes CLIP_DIR/fah_wrists.npz (plus CLIP_DIR/wilor_wrists.npz alias by default for FAH-feat compatibility):
  kp2d (n, 2, 21, 2) px, wrist (n, 2, 2) px, wrist_only (n, 2) bool, merged (n,) bool,
  kp3d (n, 2, 21, 3) m, cam_t (n, 2, 3) m, det_conf (n, 2), pose_valid (n, 2) bool, model (str).
  kp2d/kp3d/cam_t are offline SavGol-smoothed per hand (raw per-frame values in *_raw; --no-smooth to disable).
  Occluded hands (SAM box < 0.7 x the YOLO hand size, not at the border) are re-cropped once with FAH-L's own decoder
  box (amodal_box / amodal; --no-amodal to disable).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import settings  # noqa: E402

MODEL_ALIASES = {
    "fah-l": "fah",
    "fah": "fah",
    "fah-s": "fah-s",
    "fah-h": "fah-h",
}


def convert_mano_to_numpy(src_pkl: Path, dst_dir: Path) -> None:
    """Strip chumpy objects from MANO_RIGHT.pkl and synthesize pure-numpy MANO_{RIGHT,LEFT}.pkl for FAH."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    if (dst_dir / "MANO_RIGHT.pkl").is_file() and (dst_dir / "MANO_LEFT.pkl").is_file():
        return

    class _Stub:
        def __init__(self, *a, **kw):
            pass

        def __setstate__(self, s):
            self.__dict__.update(s if isinstance(s, dict) else {"x": s})

    ch_names = ["chumpy", "chumpy.ch", "chumpy.reordering", "chumpy.ch_ops", "chumpy.logic"]
    for name in ch_names:
        mod = types.ModuleType(name)
        mod.__getattr__ = lambda attr: _Stub
        sys.modules[name] = mod

    def _to_np(v):
        if isinstance(v, _Stub):
            d = v.__dict__
            if "idxs" in d and "a" in d:
                arr = np.asarray(_to_np(d["a"])).ravel()[d["idxs"]]
                return arr.reshape(d["preferred_shape"]) if d.get("preferred_shape") else arr
            for k in ("x", "a", "_x"):
                if k in d:
                    return np.asarray(_to_np(d[k]))
            raise ValueError(f"Unsupported chumpy stub keys: {list(d)}")
        return v

    try:
        with open(src_pkl, "rb") as f:
            raw = pickle.load(f, encoding="latin1")
        clean = {k: _to_np(v) for k, v in raw.items()}
        with open(dst_dir / "MANO_RIGHT.pkl", "wb") as f:
            pickle.dump(clean, f)
        left = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in clean.items()}
        if "v_template" in left:
            left["v_template"][:, 0] *= -1.0
        if "shapedirs" in left:
            left["shapedirs"][:, 0, :] *= -1.0
        if "f" in left:
            left["f"] = left["f"][:, [0, 2, 1]].copy()
        with open(dst_dir / "MANO_LEFT.pkl", "wb") as f:
            pickle.dump(left, f)
    finally:
        for name in ch_names:
            sys.modules.pop(name, None)


def load_camera_intrinsics(cd: Path, W: int, H: int) -> np.ndarray:
    """Resolve K (3, 3) float32 from session calibration.json or standard pinhole fallback."""
    cands = []
    st = cd / "session.txt"
    if st.is_file():
        sd = Path(st.read_text().strip())
        cands.extend([sd / "calibration.json", sd / "camera/session/calibration.json"])
    cands.extend([cd / "calibration.json", cd.parent / "calibration.json", cd.parents[1] / "calibration.json"])

    for cal_path in cands:
        if not cal_path.is_file():
            continue
        try:
            cal = json.loads(cal_path.read_text())
            K = None
            if "encoded_pixel_k_row_major" in cal:
                K = np.asarray(cal["encoded_pixel_k_row_major"], dtype=np.float32).reshape(3, 3)
            elif "ultrawide_camera" in cal and "K_encoded_row_major" in cal["ultrawide_camera"]:
                K = np.asarray(cal["ultrawide_camera"]["K_encoded_row_major"], dtype=np.float32).reshape(3, 3)
            elif "K" in cal:
                K = np.asarray(cal["K"], dtype=np.float32).reshape(3, 3)
            if K is not None:
                ew = cal.get("encoded_width")
                eh = cal.get("encoded_height")
                if ew and eh and (int(ew) != W or int(eh) != H):
                    K = K.copy()
                    K[0, :] *= float(W) / float(ew)
                    K[1, :] *= float(H) / float(eh)
                return K
        except Exception:
            continue

    f_px = float(max(W, H))
    return np.array([[f_px, 0.0, W / 2.0], [0.0, f_px, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _side(b: np.ndarray) -> np.ndarray:
    return np.maximum(b[..., 2] - b[..., 0], b[..., 3] - b[..., 1])


def occlusion_candidates(boxes: np.ndarray, valid: np.ndarray, cd: Path, W: int, H: int,
                         shrink=0.7, max_gap=15, border=0.02):
    """(n, 2) bool frames whose SAM (modal) box shrank below `shrink` x the YOLO hand size around it, plus that
    reference size (n, 2). The YOLO size at f is the raw YOLO box side when YOLO saw the hand, else the linear
    interpolation of the nearest YOLO sides within `max_gap` frames. Boxes touching the image border are left alone
    (hand leaving the frame: a smaller box is correct there)."""
    n = len(boxes)
    cand = np.zeros((n, 2), bool)
    ref = np.full((n, 2), np.nan, np.float32)
    pz = cd / "fah_prompts.npz"
    if not pz.is_file():
        return cand, ref
    p = np.load(pz)
    rb, rv = p["raw_boxes"].astype(np.float32)[:n], p["raw_valid"].astype(bool)[:n]
    sam_side = _side(boxes)
    for s in (0, 1):
        idx = np.flatnonzero(rv[:, s] & np.isfinite(rb[:, s]).all(-1))
        if len(idx) == 0:
            continue
        ys = _side(rb[idx, s])
        for f in range(n):
            if not valid[f, s] or not np.isfinite(boxes[f, s]).all():
                continue
            k = np.searchsorted(idx, f)
            prv = idx[k - 1] if k > 0 else None
            nxt = idx[k] if k < len(idx) else None
            if nxt is not None and nxt == f:
                r = ys[k]
            else:
                prv = prv if prv is not None and f - prv <= max_gap else None
                nxt = nxt if nxt is not None and nxt - f <= max_gap else None
                if prv is not None and nxt is not None:
                    a = (f - prv) / float(nxt - prv)
                    r = (1 - a) * ys[k - 1] + a * ys[k]
                elif prv is not None:
                    r = ys[k - 1]
                elif nxt is not None:
                    r = ys[k]
                else:
                    continue
            ref[f, s] = r
            x1, y1, x2, y2 = boxes[f, s]
            at_border = x1 < border * W or y1 < border * H or x2 > (1 - border) * W or y2 > (1 - border) * H
            cand[f, s] = (sam_side[f, s] < shrink * r) and not at_border
    return cand, ref


def accept_amodal(pred_box: np.ndarray, sam_box: np.ndarray, ref: float, grow_min=1.15, ref_max=1.3) -> bool:
    """FAH-L's decoder box is a usable amodal crop when it is clearly larger than the visible (SAM) box, not larger
    than the hand size YOLO saw around this frame, and still contains the visible part's centre."""
    if not np.isfinite(pred_box).all():
        return False
    ps, ss = float(_side(pred_box)), float(_side(sam_box))
    cx, cy = 0.5 * (sam_box[0] + sam_box[2]), 0.5 * (sam_box[1] + sam_box[3])
    inside = pred_box[0] <= cx <= pred_box[2] and pred_box[1] <= cy <= pred_box[3]
    return inside and ps >= grow_min * ss and ps <= ref_max * ref


def amodal_track(cand: np.ndarray, ok: np.ndarray, pred: np.ndarray, sam: np.ndarray, ref, min_frac=0.3,
                 max_link=2, ref_max=1.3) -> np.ndarray:
    """One side: (n, 4) amodal crop boxes (NaN = keep the SAM box). Candidate frames are grouped into runs (gaps of up
    to `max_link` frames bridged); a run with >= min_frac of its frames holding an accepted decoder box gets a box on
    EVERY frame: centre and side linearly interpolated between the accepted decoder boxes (held at the run ends),
    SavGol-smoothed, side clamped to [SAM side, ref_max x YOLO side]."""
    from scipy.signal import savgol_filter

    n = len(cand)
    out = np.full((n, 4), np.nan, np.float32)
    idx = np.flatnonzero(cand)
    if len(idx) == 0 or ref is None:
        return out
    runs, a = [], idx[0]
    for p, q in zip(idx[:-1], idx[1:]):
        if q - p > max_link + 1:
            runs.append((a, p + 1)); a = q
    runs.append((a, idx[-1] + 1))
    for a, e in runs:
        fr = np.arange(a, e)
        fr = fr[np.isfinite(sam[fr]).all(-1)]
        acc = fr[ok[fr]]
        if len(acc) == 0 or len(acc) < min_frac * len(fr):
            continue
        c = 0.5 * (pred[acc, :2] + pred[acc, 2:])
        sd = _side(pred[acc])
        cx, cy, ss = (np.interp(fr, acc, c[:, 0]), np.interp(fr, acc, c[:, 1]), np.interp(fr, acc, sd))
        if len(fr) >= 5:
            cx, cy, ss = (savgol_filter(v, 5, 1) for v in (cx, cy, ss))
        ss = np.clip(ss, _side(sam[fr]), ref_max * np.nan_to_num(ref[fr], nan=np.inf))
        out[fr] = np.stack([cx - ss / 2, cy - ss / 2, cx + ss / 2, cy + ss / 2], 1)
    return out


def smooth_keypoints(kp2d: np.ndarray, kp3d: np.ndarray, cam_t: np.ndarray, valid: np.ndarray, boxes: np.ndarray,
                     win=5, jump=0.35):
    """Offline, zero-lag Savitzky-Golay smoothing of the per-frame FAH keypoints, per hand, inside runs of valid frames.
    A run is cut where the wrist moves more than `jump` x the hand box side in one frame (real fast motion / re-entry
    is not blurred across). Runs >= win frames: window win, order 2; runs of 3..win-1 frames: window 3, order 1."""
    from scipy.signal import savgol_filter

    k2, k3, ct = kp2d.copy(), kp3d.copy(), cam_t.copy()
    n = len(kp2d)
    side = _side(boxes)
    for s in (0, 1):
        f = 0
        while f < n:
            if not valid[f, s]:
                f += 1
                continue
            j = f + 1
            while j < n and valid[j, s]:
                sz = side[j, s] if np.isfinite(side[j, s]) else side[j - 1, s]
                if not np.isfinite(sz) or np.linalg.norm(kp2d[j, s, 0] - kp2d[j - 1, s, 0]) > jump * sz:
                    break
                j += 1
            L = j - f
            w, o = (win, 2) if L >= win else (3, 1) if L >= 3 else (0, 0)
            if w:
                k2[f:j, s] = savgol_filter(kp2d[f:j, s], w, o, axis=0)
                k3[f:j, s] = savgol_filter(kp3d[f:j, s], w, o, axis=0)
                ct[f:j, s] = savgol_filter(cam_t[f:j, s], w, o, axis=0)
            f = j
    return k2.astype(np.float32), k3.astype(np.float32), ct.astype(np.float32)


def resmooth_existing(cd: Path) -> None:
    """--smooth-only: re-apply smooth_keypoints to an existing fah_wrists.npz (uses kp2d_raw when present; no GPU)."""
    z = dict(np.load(cd / "fah_wrists.npz", allow_pickle=False))
    bz = np.load(cd / "fah_boxes.npz")
    boxes = bz["boxes"].astype(np.float32)
    if "amodal" in z:
        boxes = np.where(z["amodal"][..., None], z["amodal_box"], boxes)
    raw2, raw3, rawt = (z.get("kp2d_raw", z["kp2d"]), z.get("kp3d_raw", z["kp3d"]), z.get("cam_t_raw", z["cam_t"]))
    k2, k3, ct = smooth_keypoints(raw2, raw3, rawt, z["pose_valid"], boxes)
    z.update(kp2d=k2, kp3d=k3, cam_t=ct, wrist=k2[:, :, 0], kp2d_raw=raw2, kp3d_raw=raw3, cam_t_raw=rawt)
    np.savez_compressed(cd / "fah_wrists.npz", **z)
    if (cd / "wilor_wrists.npz").is_file():
        np.savez_compressed(cd / "wilor_wrists.npz", **z)
    print(f"[smooth-only] {cd.name}: re-smoothed L={int(z['pose_valid'][:, 0].sum())} R={int(z['pose_valid'][:, 1].sum())}", flush=True)


def run_fah_clip(method, est, cd: Path, mesh_mode: str, model_label: str, write_wilor_alias: bool = True,
                 amodal: bool = True, smooth: bool = True) -> None:
    """Run FAH pose estimation on CLIP_DIR/{clip.mp4, fah_boxes.npz}."""
    import cv2
    import torch

    t_start = time.perf_counter()
    bz = np.load(cd / "fah_boxes.npz")
    sm_boxes = bz["boxes"].astype(np.float32)
    valid_boxes = bz["fill_valid"].astype(bool) if "fill_valid" in bz else np.isfinite(sm_boxes[..., 0])
    scores = bz["scores"].astype(np.float32) if "scores" in bz else np.full(sm_boxes.shape[:2], np.nan, np.float32)

    cap = cv2.VideoCapture(str(cd / "clip.mp4"))
    Wc = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    Hc = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1440
    K = load_camera_intrinsics(cd, Wc, Hc)

    n = len(sm_boxes)
    K2 = np.full((n, 2, 21, 2), np.nan, np.float32)
    K3 = np.full((n, 2, 21, 3), np.nan, np.float32)
    T3 = np.full((n, 2, 3), np.nan, np.float32)
    pose_valid = np.zeros((n, 2), dtype=bool)
    lat_ms = []
    occ, occ_ref = occlusion_candidates(sm_boxes, valid_boxes, cd, Wc, Hc) if amodal else (np.zeros((n, 2), bool), None)
    amodal_box = np.full((n, 2, 4), np.nan, np.float32)
    amodal_used = np.zeros((n, 2), bool)

    def _infer(im, box, right):
        hands = est.process_image(im, boxes=box, is_right=right, cam_int=K)
        if mesh_mode == "mano" and getattr(method, "mesh_fit", None) and hands:
            tf_prev = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                method._fit_meshes(hands)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = tf_prev
        return hands

    def _store(f, s, hands):
        if not hands:
            return
        h0 = hands[0]
        if mesh_mode == "mano" and h0.get("keypoints_3d_mano") is not None:
            k3 = np.asarray(h0["keypoints_3d_mano"], dtype=np.float32)
            k2 = np.asarray(h0.get("keypoints_2d_mano", h0["keypoints_2d"]), dtype=np.float32)
        else:
            k3 = np.asarray(h0["keypoints_3d"], dtype=np.float32)
            k2 = np.asarray(h0["keypoints_2d"], dtype=np.float32)
        ct = np.asarray(h0.get("cam_t", k3[0]), dtype=np.float32)
        if np.isfinite(k3).all() and k3.shape == (21, 3) and np.isfinite(k2).all() and k2.shape == (21, 2):
            K2[f, s], K3[f, s], T3[f, s], pose_valid[f, s] = k2, k3, ct, True

    # Pass 1: every hand from its SAM box; for occlusion candidates also keep FAH-L's own (amodal) decoder box.
    pred_box = np.full((n, 2, 4), np.nan, np.float32)
    f = 0
    while f < n:
        good, im = cap.read()
        if not good:
            break
        sides = [s for s in (0, 1)
                 if valid_boxes[f, s] and np.isfinite(sm_boxes[f, s]).all()
                 and sm_boxes[f, s, 2] > sm_boxes[f, s, 0] + 1.0 and sm_boxes[f, s, 3] > sm_boxes[f, s, 1] + 1.0]
        if sides:
            # L and R crops in ONE process_image call (one batched forward instead of two)
            t0 = time.perf_counter()
            with torch.no_grad():
                hands = _infer(im, sm_boxes[f, sides], np.array([bool(s) for s in sides], dtype=bool))
            lat_ms.append((time.perf_counter() - t0) * 1000.0 / len(sides))
            for s in sides:
                hs = [h for h in (hands or []) if bool(h.get("is_right")) == bool(s)][:1]
                if occ[f, s] and hs:
                    pred_box[f, s] = np.asarray(hs[0].get("pred_box", np.full(4, np.nan)), np.float32)
                _store(f, s, hs)
        f += 1
    cap.release()
    n_read = f

    # Occluded runs: one consistent amodal box track per run (no per-frame on/off flicker), then pass 2 re-crops it.
    redo = np.zeros((n, 2), bool)
    n_acc = np.zeros(2, int)
    for s in (0, 1):
        ok = np.array([occ[f, s] and accept_amodal(pred_box[f, s], sm_boxes[f, s], float(occ_ref[f, s]))
                       for f in range(n)])
        n_acc[s] = int(ok.sum())
        amodal_box[:, s] = amodal_track(occ[:, s], ok, pred_box[:, s], sm_boxes[:, s], occ_ref[:, s] if occ_ref is not None else None)
        redo[:, s] = np.isfinite(amodal_box[:, s]).all(-1)
    if redo.any():
        cap = cv2.VideoCapture(str(cd / "clip.mp4"))
        for f in range(n_read):
            good, im = cap.read()
            if not good:
                break
            for s in np.flatnonzero(redo[f]):
                with torch.no_grad():
                    hands = _infer(im, amodal_box[f, s][None], np.array([bool(s)], dtype=bool))
                if hands:
                    _store(f, s, hands)
                    amodal_used[f, s] = True
        cap.release()
    print(f"  [{cd.name}] amodal: candidates L/R={int(occ[:, 0].sum())}/{int(occ[:, 1].sum())} "
          f"decoder box accepted L/R={n_acc[0]}/{n_acc[1]} -> re-cropped run frames L/R={int(amodal_used[:, 0].sum())}/{int(amodal_used[:, 1].sum())}",
          flush=True)
    amodal_box[~amodal_used] = np.nan

    f = n_read
    K2, K3, T3, pose_valid = K2[:f], K3[:f], T3[:f], pose_valid[:f]
    amodal_box, amodal_used, occ = amodal_box[:f], amodal_used[:f], occ[:f]
    final_boxes = np.where(amodal_used[..., None], amodal_box, sm_boxes[:f])
    S2, S3, ST = smooth_keypoints(K2, K3, T3, pose_valid, final_boxes) if smooth else (K2, K3, T3)
    payload = dict(
        kp2d=S2,
        wrist=S2[:, :, 0],
        wrist_only=np.zeros((f, 2), bool),
        merged=np.zeros((f,), bool),
        kp3d=S3,
        cam_t=ST,
        kp2d_raw=K2,  # per-frame FAH output before smooth_keypoints
        kp3d_raw=K3,
        cam_t_raw=T3,
        amodal_box=amodal_box,  # (n, 2, 4) FAH-L decoder box used as the crop of an occluded hand, NaN elsewhere
        amodal=amodal_used,  # (n, 2) frames re-cropped with amodal_box
        occl_cand=occ,  # (n, 2) frames whose SAM box shrank below the YOLO hand size (amodal re-crop considered)
        det_conf=scores[:f],
        pose_valid=pose_valid,
        model=np.array(model_label),
        cam_int=K,
    )
    np.savez_compressed(cd / "fah_wrists.npz", **payload)
    if write_wilor_alias:
        np.savez_compressed(cd / "wilor_wrists.npz", **payload)
    med = float(np.median(lat_ms)) if lat_ms else 0.0
    if lat_ms and int(pose_valid.sum()) == 0:
        print(f"WARNING [{model_label}] {cd.name}: 0/{len(lat_ms)} finite predictions (check --precision / GPU arch)", flush=True)
    print(
        f"[{model_label}] {cd.name}: L={int(pose_valid[:, 0].sum())}/{f} R={int(pose_valid[:, 1].sum())}/{f} "
        f"(med={med:.1f} ms/crop, pass 1) | occluded cand L/R={int(occ[:, 0].sum())}/{int(occ[:, 1].sum())} "
        f"amodal re-crop L/R={int(amodal_used[:, 0].sum())}/{int(amodal_used[:, 1].sum())} | smooth={'on' if smooth else 'off'} | {time.perf_counter() - t_start:.1f}s",
        flush=True,
    )


def _resolve_dtype(precision: str, torch_mod) -> str:
    """Choose numerically safe FAH backbone dtype (`float16` overflows ViT-L on Turing SM < 8)."""
    if precision == "fp32":
        return "float32"
    if precision == "bf16":
        return "bfloat16"
    if precision == "fp16":
        return "float16"
    if torch_mod.cuda.is_available():
        major = torch_mod.cuda.get_device_capability(0)[0]
        return "bfloat16" if major >= 8 else "float32"
    return "float32"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="*", type=Path)
    ap.add_argument("--model", choices=["fah-l", "fah", "fah-s", "fah-h"], default=settings.FAH_MODEL)
    ap.add_argument("--mode", choices=["fasam", "fah"], default="fasam", help="Kept for CLI parity with wilor_wrists.py")
    ap.add_argument("--mesh", choices=["none", "mano"], default="none")
    ap.add_argument("--precision", choices=["auto", "bf16", "fp32", "fp16"], default=settings.FAH_PRECISION)
    ap.add_argument("--fah-repo", type=Path, default=Path(settings.FAH))
    ap.add_argument("--weights", type=Path, default=Path(settings.FAH_WEIGHTS))
    ap.add_argument("--sam3d", type=Path, default=Path(settings.FAH_SAM3D))
    ap.add_argument("--mano", type=Path, default=Path(settings.FAH_MANO))
    ap.add_argument("--no-wilor-alias", action="store_true", help="Do not write wilor_wrists.npz alias next to fah_wrists.npz")
    ap.add_argument("--prepare-mano", type=Path, default=None, help="Convert raw MANO_RIGHT.pkl to pure-numpy dir and exit")
    ap.add_argument("--mano-out", type=Path, default=Path(settings.FAH_MANO))
    ap.add_argument("--no-amodal", action="store_true", help="Do not re-crop occluded hands with FAH-L's decoder box")
    ap.add_argument("--no-smooth", action="store_true", help="Write raw per-frame keypoints (no offline SavGol smoothing)")
    ap.add_argument("--smooth-only", action="store_true", help="Only re-smooth existing fah_wrists.npz (CPU, no FAH run)")
    a = ap.parse_args()

    if a.prepare_mano is not None:
        convert_mano_to_numpy(a.prepare_mano, a.mano_out)
        return
    if not a.clips:
        ap.error("CLIP_DIR [CLIP_DIR ...] is required unless --prepare-mano is set")
    if a.smooth_only:
        for cd in a.clips:
            resmooth_existing(cd)
        return

    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch

    raw_mano = Path(settings.WILOR) / "mano_data/MANO_RIGHT.pkl"
    if not raw_mano.is_file():
        raw_mano = settings.MODELS / "mano/MANO_RIGHT.pkl"
    if raw_mano.is_file():
        convert_mano_to_numpy(raw_mano, a.mano)

    os.environ["MANO_DIR"] = str(a.mano.resolve())
    os.environ["FAH_WEIGHTS"] = str(a.weights.resolve())
    os.environ["FAH_SAM3D"] = str(a.sam3d.resolve())
    sys.path.insert(0, str(a.fah_repo.resolve()))

    import fah.api as fah_api  # noqa: E402
    import bench.methods.fah as fah_method_mod  # noqa: E402

    fah_method_mod.build_hand_detector = lambda *args, **kwargs: None
    upstream_model = MODEL_ALIASES[a.model]
    kwargs = fah_api.method_args(
        model=upstream_model,
        mode="image",
        weights=str(a.weights),
        sam3d=str(a.sam3d),
        device="cuda" if torch.cuda.is_available() else "cpu",
        mesh=a.mesh,
        tips=False,
    )
    kwargs["verify"] = False
    kwargs["cuda_graph"] = False
    kwargs["compile"] = False
    kwargs["dtype"] = _resolve_dtype(a.precision, torch)
    kwargs["tf32"] = False
    major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    print(f"[{a.model}] device_cap={major}.x precision={a.precision} -> dtype={kwargs['dtype']}", flush=True)

    method = fah_method_mod.FAHMethod(**kwargs)
    est = method.est
    for cd in a.clips:
        run_fah_clip(method, est, cd, mesh_mode=a.mesh, model_label=a.model, write_wilor_alias=not a.no_wilor_alias,
                     amodal=not a.no_amodal, smooth=not a.no_smooth)


if __name__ == "__main__":
    main()
