#!/usr/bin/env python3
"""Hand keypoints + 3D predictions using FAH-L (default) / FAH-S / FAH-H, mirroring wilor_wrists.py schema.

    python fah_wrists.py CLIP_DIR [CLIP_DIR ...] [--model fah-l|fah-s|fah-h] [--mesh none|mano] [--precision auto|bf16|fp32|fp16]

Reads CLIP_DIR/{clip.mp4, fah_boxes.npz} (and optional session/calibration.json for camera intrinsics K).
Writes CLIP_DIR/fah_wrists.npz (plus CLIP_DIR/wilor_wrists.npz alias by default for FAH-feat compatibility):
  kp2d (n, 2, 21, 2) px, wrist (n, 2, 2) px, wrist_only (n, 2) bool, merged (n,) bool,
  kp3d (n, 2, 21, 3) m, cam_t (n, 2, 3) m, det_conf (n, 2), pose_valid (n, 2) bool, model (str).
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


def run_fah_clip(method, est, cd: Path, mesh_mode: str, model_label: str, write_wilor_alias: bool = True) -> None:
    """Run FAH pose estimation on CLIP_DIR/{clip.mp4, fah_boxes.npz}."""
    import cv2
    import torch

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

    f = 0
    while f < n:
        good, im = cap.read()
        if not good:
            break
        for s in (0, 1):
            if not valid_boxes[f, s] or not np.isfinite(sm_boxes[f, s]).all():
                continue
            box = sm_boxes[f, s : s + 1]
            if box[0, 2] <= box[0, 0] + 1.0 or box[0, 3] <= box[0, 1] + 1.0:
                continue
            right = np.array([bool(s)], dtype=bool)
            t0 = time.perf_counter()
            with torch.no_grad():
                hands = est.process_image(im, boxes=box, is_right=right, cam_int=K)
                if mesh_mode == "mano" and getattr(method, "mesh_fit", None) and hands:
                    tf_prev = torch.backends.cuda.matmul.allow_tf32
                    torch.backends.cuda.matmul.allow_tf32 = False
                    try:
                        method._fit_meshes(hands)
                    finally:
                        torch.backends.cuda.matmul.allow_tf32 = tf_prev
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            if not hands:
                continue
            h0 = hands[0]
            if mesh_mode == "mano" and h0.get("keypoints_3d_mano") is not None:
                k3 = np.asarray(h0["keypoints_3d_mano"], dtype=np.float32)
                k2 = np.asarray(h0.get("keypoints_2d_mano", h0["keypoints_2d"]), dtype=np.float32)
            else:
                k3 = np.asarray(h0["keypoints_3d"], dtype=np.float32)
                k2 = np.asarray(h0["keypoints_2d"], dtype=np.float32)
            ct = np.asarray(h0.get("cam_t", k3[0]), dtype=np.float32)
            if np.isfinite(k3).all() and k3.shape == (21, 3) and np.isfinite(k2).all() and k2.shape == (21, 2):
                K2[f, s] = k2
                K3[f, s] = k3
                T3[f, s] = ct
                pose_valid[f, s] = True
        f += 1
    cap.release()

    K2, K3, T3, pose_valid = K2[:f], K3[:f], T3[:f], pose_valid[:f]
    payload = dict(
        kp2d=K2,
        wrist=K2[:, :, 0],
        wrist_only=np.zeros((f, 2), bool),
        merged=np.zeros((f,), bool),
        kp3d=K3,
        cam_t=T3,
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
        f"(med={med:.1f} ms/crop)",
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
    a = ap.parse_args()

    if a.prepare_mano is not None:
        convert_mano_to_numpy(a.prepare_mano, a.mano_out)
        return
    if not a.clips:
        ap.error("CLIP_DIR [CLIP_DIR ...] is required unless --prepare-mano is set")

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
        run_fah_clip(method, est, cd, mesh_mode=a.mesh, model_label=a.model, write_wilor_alias=not a.no_wilor_alias)


if __name__ == "__main__":
    main()
