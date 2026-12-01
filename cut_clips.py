#!/usr/bin/env python3
"""Cut 42 evenly spaced 240-frame clips (6 per video) from rokoko_raw_samples,
validate Rokoko GT (rejecting clips with suit drift / freezes / invalid joints),
detect L/R hand bounding boxes, and export cropped hand images + benchmark metadata.

Usage:
    python cut_clips.py /path/to/rokoko_raw_samples /path/to/out_subvideo --evenly-per-rec 6 --workers 4
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import clean_mocap
from hand_fit.common import HAND_JOINTS, M

LEN = 240
MIN_TAIL = 60


def prepare_pts(mp4: Path, pts_file: Path) -> list[float]:
    if not pts_file.is_file() or pts_file.stat().st_size == 0:
        pts_file.parent.mkdir(parents=True, exist_ok=True)
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "v",
                "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(mp4),
            ],
            text=True,
        )
        vals = sorted(float(line.strip()) for line in out.splitlines() if line.strip())
        pts_file.write_text("\n".join(f"{v:.6f}" for v in vals) + "\n")
    return [float(line.strip()) for line in pts_file.read_text().splitlines() if line.strip()]


def synced_span(sync_csv: Path) -> tuple[int, int]:
    first = last = None
    with open(sync_csv, newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if row:
                vf = int(row[0])
                if first is None:
                    first = vf
                last = vf
    if first is None or last is None:
        raise ValueError(f"Empty sync csv: {sync_csv}")
    return first, last


def has_nvenc() -> bool:
    try:
        out = subprocess.check_output(
            ["ffmpeg", "-hide_banner", "-encoders"],
            stderr=subprocess.STDOUT,
            text=True,
        )
        if "h264_nvenc" not in out:
            return False
        rc = subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x64:d=0.1",
             "-c:v", "h264_nvenc", "-f", "null", "-"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return rc.returncode == 0
    except Exception:
        return False


def build_and_clean_mocap(stamp: str, raw_csv: Path, sync_csv: Path, work_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Pair raw Rokoko CSV onto video frames via sync_csv and run clean_mocap.clean()."""
    sess_dir = work_dir / stamp
    sess_dir.mkdir(parents=True, exist_ok=True)
    clean_csv = sess_dir / f"{stamp}_perframe_clean.csv"
    if clean_csv.is_file():
        return pd.read_csv(clean_csv, low_memory=False), {"session": stamp, "cached": True}

    sync_dst = sess_dir / f"{stamp}_sync.csv"
    if not sync_dst.exists():
        shutil.copy2(raw_csv, sync_dst)

    raw_df = pd.read_csv(raw_csv, low_memory=False)
    sync_df = pd.read_csv(sync_csv)

    raw_times = raw_df["time"].to_numpy(dtype=np.float64)
    target_t = sync_df["csv_time_s"].to_numpy(dtype=np.float64)
    idx = np.searchsorted(raw_times, target_t)
    idx_lo = np.clip(idx - 1, 0, len(raw_times) - 1)
    idx_hi = np.clip(idx, 0, len(raw_times) - 1)
    choose_hi = np.abs(raw_times[idx_hi] - target_t) < np.abs(raw_times[idx_lo] - target_t)
    nearest = np.where(choose_hi, idx_hi, idx_lo)

    pf = raw_df.iloc[nearest].reset_index(drop=True)
    pf.insert(0, "frame", sync_df["video_frame"].to_numpy(dtype=np.int32))
    pf.insert(1, "video_time", sync_df["video_time_s"].to_numpy(dtype=np.float64))
    pf.insert(2, "match_error_ms", sync_df["match_error_ms"].to_numpy(dtype=np.float64))
    pf.to_csv(sess_dir / f"{stamp}_perframe.csv", index=False)

    stats = clean_mocap.clean(sess_dir, rokoko_only=False)
    return pd.read_csv(clean_csv, low_memory=False), stats


BODY_23_JOINTS = [
    "hip", "spine", "chest", "neck", "head",
    "leftShoulder", "leftUpperArm", "leftLowerArm", "leftHand",
    "rightShoulder", "rightUpperArm", "rightLowerArm", "rightHand",
    "leftUpLeg", "leftLeg", "leftFoot", "leftToe", "leftToeEnd",
    "rightUpLeg", "rightLeg", "rightFoot", "rightToe", "rightToeEnd",
]


def has_finger_joints(df: pd.DataFrame) -> bool:
    return "leftThumbTip_pos_x" in df.columns and "rightThumbTip_pos_x" in df.columns


def extract_joint_group_3d(df: pd.DataFrame, joints: list[str]) -> np.ndarray:
    """Return (T, J, 3) right-handed Rokoko world coordinates (metres)."""
    cols = [f"{j}_pos_{a}" for j in joints for a in "xyz"]
    arr = df[cols].to_numpy(dtype=np.float32).reshape(len(df), len(joints), 3)
    return (arr @ M.T).astype(np.float32)


def extract_hand_3d(df: pd.DataFrame, side: str) -> np.ndarray | None:
    """Return (T, 21, 3) right-handed Rokoko hand coordinates if Smartgloves present, else None."""
    if not has_finger_joints(df):
        return None
    return extract_joint_group_3d(df, [f"{side}{j}" for j in HAND_JOINTS])


def validate_clip_gt(
    clean_df: pd.DataFrame,
    f_start: int,
    f_end: int,
    min_valid_ratio: float = 1.0,
) -> tuple[bool, str, dict, pd.DataFrame]:
    """Check whether a [f_start, f_end] subvideo has clean, non-drifted Rokoko GT."""
    expected_n = f_end - f_start + 1
    sub = clean_df[(clean_df["frame"] >= f_start) & (clean_df["frame"] <= f_end)].sort_values("frame")
    if len(sub) < expected_n:
        return False, "missing_sync_frames", {"expected": expected_n, "found": len(sub)}, sub

    valid_arr = sub["valid"].to_numpy(dtype=np.int32)
    valid_ratio = float(valid_arr.mean())
    seg_arr = sub["segment"].to_numpy(dtype=np.int32)
    repaired_frames = int((sub["repaired"].to_numpy(dtype=np.int32) > 0).sum())

    body_joints = [j for j in BODY_23_JOINTS if f"{j}_pos_x" in sub.columns]
    body_3d = extract_joint_group_3d(sub, body_joints)
    if not np.isfinite(body_3d).all():
        return False, "nan_body_joints", {
            "valid_ratio": valid_ratio, "repaired_frames": repaired_frames,
        }, sub

    # Check forearm bone length (LowerArm -> Hand) is plausible (>= 0.15 m)
    l_forearm = float(np.median(np.linalg.norm(
        extract_joint_group_3d(sub, ["leftHand"])[:, 0] - extract_joint_group_3d(sub, ["leftLowerArm"])[:, 0], axis=-1
    )))
    r_forearm = float(np.median(np.linalg.norm(
        extract_joint_group_3d(sub, ["rightHand"])[:, 0] - extract_joint_group_3d(sub, ["rightLowerArm"])[:, 0], axis=-1
    )))
    if l_forearm < 0.15 or r_forearm < 0.15:
        return False, "collapsed_arm_skeleton", {
            "valid_ratio": valid_ratio, "l_forearm_m": l_forearm, "r_forearm_m": r_forearm,
        }, sub

    left_3d = extract_hand_3d(sub, "left")
    right_3d = extract_hand_3d(sub, "right")
    if left_3d is not None and right_3d is not None:
        if not (np.isfinite(left_3d).all() and np.isfinite(right_3d).all()):
            return False, "nan_hand_joints", {
                "valid_ratio": valid_ratio, "repaired_frames": repaired_frames,
            }, sub
        l_span = float(np.median(np.linalg.norm(left_3d[:, 12] - left_3d[:, 0], axis=-1)))
        r_span = float(np.median(np.linalg.norm(right_3d[:, 12] - right_3d[:, 0], axis=-1)))
        if l_span < 0.05 or r_span < 0.05:
            return False, "collapsed_hand_skeleton", {
                "valid_ratio": valid_ratio, "l_span": l_span, "r_span": r_span,
            }, sub

    if valid_ratio < min_valid_ratio:
        reason = "rokoko_drift_or_freeze_invalid"
        return False, reason, {
            "valid_ratio": round(valid_ratio, 4),
            "invalid_frames": int((valid_arr == 0).sum()),
            "repaired_frames": repaired_frames,
            "segments": sorted(set(seg_arr.tolist())),
        }, sub

    return True, "ok", {
        "valid_ratio": round(valid_ratio, 4),
        "invalid_frames": int((valid_arr == 0).sum()),
        "repaired_frames": repaired_frames,
        "segments": sorted(set(seg_arr.tolist())),
    }, sub


def cut_one_clip(args):
    mp4, t0, t1, dst, use_nvenc = args
    if dst.is_file() and dst.stat().st_size > 10000:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name("clip.part.mp4")
    ss = max(0.0, t0 - 3.0)
    to = t1 + 0.1
    vf = f"select=between(t\\,{t0 - 0.005:.6f}\\,{t1 + 0.005:.6f}),setpts=PTS-STARTPTS"
    enc = (
        ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "constqp", "-qp", "16"]
        if use_nvenc
        else ["-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p"]
    )
    cmd = [
        "ffmpeg", "-v", "error", "-y", "-ss", f"{ss:.6f}", "-to", f"{to:.6f}",
        "-copyts", "-i", str(mp4), "-vf", vf, "-fps_mode", "passthrough",
        *enc, "-an", str(tmp),
    ]
    subprocess.run(cmd, check=True)
    tmp.replace(dst)


def _get_mediapipe_detector():
    import mediapipe as mp
    if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
        hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        return ("solutions", hands, mp)

    import urllib.request
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    model_path = Path.home() / ".cache" / "mediapipe" / "hand_landmarker.task"
    if not model_path.is_file() or model_path.stat().st_size < 100000:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        urllib.request.urlretrieve(url, model_path)

    opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.4,
        min_hand_presence_confidence=0.4,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(opts)
    return ("tasks", landmarker, mp)


def detect_hands_and_crop(
    clip_mp4: Path,
    clip_dir: Path,
    crops_dir: Path | None,
    crop_size: int = 256,
) -> dict:
    """Detect L/R hand tight bboxes (margin=0) on CPU via MediaPipe Hands and save boxes.npz + optional crops."""
    try:
        mode, detector, mp = _get_mediapipe_detector()
    except ImportError:
        return {"detected_frames_L": 0, "detected_frames_R": 0, "skipped_reason": "mediapipe_not_installed"}

    cap = cv2.VideoCapture(str(clip_mp4))
    frames_bgr = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames_bgr.append(fr)
    cap.release()
    if not frames_bgr:
        return {"detected_frames_L": 0, "detected_frames_R": 0, "skipped_reason": "empty_video"}

    n = len(frames_bgr)
    h, w = frames_bgr[0].shape[:2]
    boxes = np.full((n, 2, 4), np.nan, dtype=np.float32)
    detected = np.zeros((n, 2), dtype=bool)
    score = np.zeros((n, 2), dtype=np.float32)

    try:
        for fi, bgr in enumerate(frames_bgr):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            items = []
            if mode == "solutions":
                res = detector.process(rgb)
                if res.multi_hand_landmarks and res.multi_handedness:
                    for lm, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                        cls = hd.classification[0]
                        items.append((lm.landmark, cls.label, float(cls.score)))
            else:
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                res = detector.detect(mp_img)
                if res.hand_landmarks and res.handedness:
                    for lm, hd in zip(res.hand_landmarks, res.handedness):
                        cls = hd[0]
                        items.append((lm, cls.category_name, float(cls.score)))

            for lm_list, label, conf in items:
                side_idx = 1 if label.lower() == "right" else 0
                if conf <= score[fi, side_idx]:
                    continue
                xs = [p.x * w for p in lm_list]
                ys = [p.y * h for p in lm_list]
                x1 = float(np.clip(min(xs), 0.0, w - 1))
                y1 = float(np.clip(min(ys), 0.0, h - 1))
                x2 = float(np.clip(max(xs), 0.0, w - 1))
                y2 = float(np.clip(max(ys), 0.0, h - 1))
                if (x2 - x1) < 8 or (y2 - y1) < 8:
                    continue
                boxes[fi, side_idx] = [x1, y1, x2, y2]
                detected[fi, side_idx] = True
                score[fi, side_idx] = conf

                if crops_dir is not None:
                    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                    side_len = max(x2 - x1, y2 - y1) * 2.0
                    rx1 = max(0, int(round(cx - side_len / 2)))
                    ry1 = max(0, int(round(cy - side_len / 2)))
                    rx2 = min(w, int(round(cx + side_len / 2)))
                    ry2 = min(h, int(round(cy + side_len / 2)))
                    crop = bgr[ry1:ry2, rx1:rx2]
                    if crop.size > 0:
                        crop_resized = cv2.resize(crop, (crop_size, crop_size), interpolation=cv2.INTER_AREA)
                        tag = "R" if side_idx == 1 else "L"
                        out_crop = crops_dir / f"f{fi:04d}_{tag}.jpg"
                        out_crop.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(out_crop), crop_resized, [cv2.IMWRITE_JPEG_QUALITY, 90])
    finally:
        detector.close()

    np.savez_compressed(
        clip_dir / "boxes.npz",
        bbox_xyxy=boxes,
        detected=detected,
        score=score,
        img_wh=np.array([w, h], dtype=np.int32),
    )
    return {
        "detected_frames_L": int(detected[:, 0].sum()),
        "detected_frames_R": int(detected[:, 1].sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, help="Path to rokoko_raw_samples (containing video/, sync/, raw_csv/)")
    ap.add_argument("out", type=Path, help="Output directory for validated subvideos, GT, and bboxes")
    ap.add_argument("--evenly-per-rec", type=int, default=6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--encoder", choices=["auto", "nvenc", "libx264"], default="auto")
    ap.add_argument("--min-valid-ratio", type=float, default=1.0,
                    help="Minimum fraction of clean Rokoko frames required to keep a subvideo (default 1.0)")
    ap.add_argument("--no-detect", action="store_true", help="Skip MediaPipe hand bbox detection")
    ap.add_argument("--save-crops", action="store_true", help="Also save 256x256 cropped hand JPEGs")
    args = ap.parse_args()

    src = args.src.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    use_nvenc = (args.encoder == "nvenc") or (args.encoder == "auto" and has_nvenc())
    print(f"[cut_clips] encoder={'h264_nvenc' if use_nvenc else 'libx264 (CPU)'}", flush=True)

    videos = sorted((src / "video").glob("*.mp4"))
    if not videos:
        raise FileNotFoundError(f"No .mp4 files found under {src / 'video'}")

    work_mocap = out / "_mocap_clean"
    pts_dir = out / "_pts"
    qc_rows = []
    cut_jobs = []
    kept_meta = []

    for mp4 in videos:
        stamp = mp4.stem
        sync_csv = src / "sync" / f"{stamp}_frames.csv"
        raw_matches = sorted((src / "raw_csv").glob(f"rokoko_recording_{stamp}_*.csv"))
        if not sync_csv.is_file() or not raw_matches:
            raise FileNotFoundError(f"Missing sync or raw_csv for {stamp}")
        raw_csv = raw_matches[0]

        print(f"[clean_mocap] Cleaning {stamp}...", flush=True)
        clean_df, mocap_stats = build_and_clean_mocap(stamp, raw_csv, sync_csv, work_mocap)
        print(f"  -> {mocap_stats}", flush=True)

        first, last = synced_span(sync_csv)
        n_chunks = max(1, (last - first + 1 - MIN_TAIL) // LEN + 1)
        starts = first + np.round(np.linspace(0, n_chunks - 1, args.evenly_per_rec)).astype(int) * LEN
        pts = prepare_pts(mp4, pts_dir / f"{stamp}.pts")

        for s in starts:
            f_start = int(s)
            f_end = min(last, f_start + LEN - 1)
            clip_id = f"{stamp}_{f_start:06d}"
            ok, reason, info, sub_df = validate_clip_gt(clean_df, f_start, f_end, args.min_valid_ratio)

            qc_rows.append({
                "clip_id": clip_id,
                "recording": stamp,
                "frame_start": f_start,
                "frame_end": f_end,
                "num_frames": f_end - f_start + 1,
                "kept": ok,
                "reason": reason,
                **{k: v for k, v in info.items() if k != "segments"},
            })

            if not ok:
                print(f"  [REJECT] {clip_id} ({f_start}..{f_end}): {reason} {info}", flush=True)
                continue

            clip_dir = out / "clips" / clip_id
            clip_dir.mkdir(parents=True, exist_ok=True)
            t0, t1 = pts[f_start], pts[f_end]
            clip_mp4 = clip_dir / "clip.mp4"
            cut_jobs.append((mp4, t0, t1, clip_mp4, use_nvenc))

            body_joints = [j for j in BODY_23_JOINTS if f"{j}_pos_x" in sub_df.columns]
            body_3d = extract_joint_group_3d(sub_df, body_joints)
            left_wrist_3d = extract_joint_group_3d(sub_df, ["leftHand"])[:, 0]
            right_wrist_3d = extract_joint_group_3d(sub_df, ["rightHand"])[:, 0]
            gt_payload = {
                "frame": sub_df["frame"].to_numpy(dtype=np.int32),
                "video_time": sub_df["video_time"].to_numpy(dtype=np.float64),
                "valid": sub_df["valid"].to_numpy(dtype=np.uint8),
                "segment": sub_df["segment"].to_numpy(dtype=np.int32),
                "body_joints_3d": body_3d,
                "body_joint_names": np.array(body_joints),
                "left_wrist_3d": left_wrist_3d,
                "right_wrist_3d": right_wrist_3d,
                "has_finger_gt": np.array(False),
            }
            left_3d = extract_hand_3d(sub_df, "left")
            right_3d = extract_hand_3d(sub_df, "right")
            if left_3d is not None and right_3d is not None:
                gt_payload["left_hand_3d"] = left_3d
                gt_payload["right_hand_3d"] = right_3d
                gt_payload["joint_names"] = np.array(HAND_JOINTS)
                gt_payload["has_finger_gt"] = np.array(True)
            np.savez_compressed(clip_dir / "rokoko_gt.npz", **gt_payload)
            kept_meta.append((clip_id, clip_dir, clip_mp4))

    print(f"\n[cut_clips] Cutting {len(cut_jobs)} valid clips (rejected {len(qc_rows) - len(cut_jobs)} / {len(qc_rows)})...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(cut_one_clip, cut_jobs))

    if not args.no_detect:
        print(f"[detect] Running CPU hand bbox detection on {len(kept_meta)} valid clips...", flush=True)
        for clip_id, clip_dir, clip_mp4 in kept_meta:
            crops_dir = (out / "crops" / clip_id) if args.save_crops else None
            det_stats = detect_hands_and_crop(clip_mp4, clip_dir, crops_dir)
            for r in qc_rows:
                if r["clip_id"] == clip_id:
                    r.update(det_stats)
                    break

    qc_df = pd.DataFrame(qc_rows)
    qc_df.to_csv(out / "clip_qc_report.csv", index=False)

    rejected_df = qc_df[~qc_df["kept"]]
    summary = {
        "total_candidates": int(len(qc_df)),
        "kept_valid": int(qc_df["kept"].sum()),
        "rejected_invalid": int((~qc_df["kept"]).sum()),
        "rejection_reasons": {str(k): int(v) for k, v in rejected_df["reason"].value_counts().items()},
        "rejected_clips": rejected_df[["clip_id", "recording", "frame_start", "frame_end", "reason"]].to_dict(orient="records"),
    }
    (out / "clip_qc_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n=== QC SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
