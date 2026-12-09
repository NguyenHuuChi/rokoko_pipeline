#!/usr/bin/env python3
"""Fixed standard kitting overlay renderer (kitting_01 / early kitting_02 style).

Renders clean, consistent overlay videos from a kitting session folder:
  - Final SAM2 segmentation mask (L orange-red, R sky-blue) with crisp contour
  - Final BBOX (fah_boxes.npz) with clean `L (0.xx)` / `R (0.xx)` badge (no raw YOLO box, no extra debug tags)
  - 21-keypoint FAH-L handpose skeleton (5-color finger chains + wrist marker)
  - Translucent top header bar (session, clip, frame, timestamp, FLAGS from arm2d_filter)

Video source priority:
  1. `<session>/video.mp4` decoded at CFR 30 fps (interpolated 10->30 fps bboxes & handpose)
  2. Auto-matched parent slice `<parent>/video.mp4` when session name ends with `_<start_s>_<end_s>`
  3. Fallback to `<session>/clips_10fps/clip_*/clip.mp4` at native 10 fps

Usage:
    python render_kitting.py data/sessions/kitting_02_test_first2m_72_120 ...
    python render_kitting.py data/sessions/kitting_02_test_first2m --fps 10
"""
import argparse
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

# Fixed visual palette (matches kitting_01 and early kitting_02)
CHAINS = [
    ([0, 1, 2, 3, 4], (60, 210, 255)),      # thumb
    ([0, 5, 6, 7, 8], (80, 255, 110)),      # index
    ([0, 9, 10, 11, 12], (255, 220, 70)),   # middle
    ([0, 13, 14, 15, 16], (255, 130, 190)), # ring
    ([0, 17, 18, 19, 20], (160, 120, 255)), # pinky
]
SIDE_COL = {0: (40, 85, 255), 1: (255, 175, 40)}  # BGR: L orange-red, R sky-blue
MASK_COL = {0: (30, 80, 230), 1: (230, 150, 30)}
SIDE_NAME = {0: "L", 1: "R"}

FFMPEG_FALLBACKS = [
    r"C:\Users\Khanh\Tools\ffmpeg-8.1.2-essentials_build\bin\ffmpeg.EXE",
    r"C:\Users\Khanh\Tools\ffmpeg\bin\ffmpeg.exe",
]


def _find_ffmpeg() -> str:
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    for cand in FFMPEG_FALLBACKS:
        if Path(cand).is_file():
            return cand
    raise FileNotFoundError("ffmpeg not found on PATH or in fallback locations")


def _pick_encoder(ffmpeg: str) -> list[str]:
    r = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True)
    if "h264_nvenc" in r.stdout:
        t = subprocess.run(
            [ffmpeg, "-y", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.1", "-c:v", "h264_nvenc", "-f", "null", "-"],
            capture_output=True,
        )
        if t.returncode == 0:
            return ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "21", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p"]


def _flag_label(fz: dict | None, prefix: str, t: int, s: int) -> str:
    if fz is None or f"{prefix}head_spike" not in fz:
        return ""
    tags = []
    if fz[f"{prefix}head_spike"][t, s]:
        tags.append("head_spike")
    elif fz[f"{prefix}size_spike"][t, s]:
        tags.append("size_spike")
    if fz[f"{prefix}center_jump"][t, s]:
        tags.append("center_jump")
    if fz[f"{prefix}ff_near_crossover"][t, s]:
        tags.append("ff_near_cross")
    elif fz[f"{prefix}plot_ff"][t, s]:
        tags.append("ff")
    if f"{prefix}mask_multi_cc" in fz and fz[f"{prefix}mask_multi_cc"][t, s]:
        tags.append("multi_cc")
    return "+".join(tags)


def _interp_box(boxes: np.ndarray, valid: np.ndarray, scores: np.ndarray, pos10: float, s: int):
    n10 = len(boxes)
    if n10 == 0:
        return False, None, np.nan
    i0 = max(0, min(int(pos10), n10 - 1))
    alpha = pos10 - i0
    i1 = min(i0 + 1, n10 - 1)
    if not valid[i0, s] or not np.isfinite(boxes[i0, s]).all():
        if valid[i1, s] and np.isfinite(boxes[i1, s]).all() and alpha > 0.5:
            return True, boxes[i1, s], float(scores[i1, s])
        return False, None, np.nan
    sc0 = float(scores[i0, s])
    if alpha > 1e-4 and i1 != i0 and valid[i1, s] and np.isfinite(boxes[i1, s]).all():
        c0 = 0.5 * (boxes[i0, s, :2] + boxes[i0, s, 2:])
        c1 = 0.5 * (boxes[i1, s, :2] + boxes[i1, s, 2:])
        if float(np.linalg.norm(c1 - c0)) < 150.0:
            b = (1.0 - alpha) * boxes[i0, s] + alpha * boxes[i1, s]
            sc1 = float(scores[i1, s])
            sc = ((1.0 - alpha) * sc0 + alpha * sc1) if (np.isfinite(sc0) and np.isfinite(sc1)) else sc0
            return True, b, sc
    return True, boxes[i0, s], sc0


def _interp_kp2d(kp2d: np.ndarray, pvalid: np.ndarray, pos10: float, s: int):
    n10 = len(kp2d)
    if n10 == 0:
        return False, None
    i0 = max(0, min(int(pos10), n10 - 1))
    alpha = pos10 - i0
    i1 = min(i0 + 1, n10 - 1)
    if not pvalid[i0, s] or not np.isfinite(kp2d[i0, s]).all():
        if pvalid[i1, s] and np.isfinite(kp2d[i1, s]).all() and alpha > 0.5:
            return True, kp2d[i1, s]
        return False, None
    if alpha > 1e-4 and i1 != i0 and pvalid[i1, s] and np.isfinite(kp2d[i1, s]).all():
        disp = float(np.linalg.norm(kp2d[i1, s, 0] - kp2d[i0, s, 0]))
        if disp < 150.0:
            return True, (1.0 - alpha) * kp2d[i0, s] + alpha * kp2d[i1, s]
    return True, kp2d[i0, s]


def _resolve_video_source(sd: Path, want_fps: int) -> tuple[str, Path | None, float]:
    """Return (mode, video_path, slice_start_s). mode in {'video30', 'parent30', 'clips10'}."""
    if want_fps == 10:
        return "clips10", None, 0.0
    local_vid = sd / "video.mp4"
    if local_vid.is_file():
        return "video30", local_vid, 0.0
    # Match sub-session naming: <parent>_<start_s>_<end_s>
    m = re.match(r"^(.+)_(\d+(?:\.\d+)?)_(\d+(?:\.\d+)?)$", sd.name)
    if m:
        parent_vid = sd.parent / m.group(1) / "video.mp4"
        if parent_vid.is_file():
            return "parent30", parent_vid, float(m.group(2))
    return "clips10", None, 0.0


def _load_clips(sd: Path) -> list[dict]:
    clips_dir = sd / "clips_10fps"
    man_path = clips_dir / "manifest.json"
    if man_path.is_file():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        clip_names = [c["clip"] for c in man["clips"]]
    else:
        clip_names = [p.name for p in sorted(clips_dir.glob("clip_*")) if p.is_dir()]

    clips_data = []
    off10 = 0
    for cname in clip_names:
        cd = clips_dir / cname
        bz = np.load(cd / "fah_boxes.npz")
        mz = np.load(cd / "masks.npz")
        wz = np.load(cd / "fah_wrists.npz")
        n10 = len(bz["boxes"])
        boxes10 = bz["boxes"].astype(np.float32)
        if "amodal" in wz.files:  # occluded hand re-cropped with FAH-L's decoder box (fah_wrists.py): draw that box
            am = wz["amodal"].astype(bool)[:n10]
            boxes10[:len(am)][am] = wz["amodal_box"].astype(np.float32)[:n10][am]
        clips_data.append({
            "name": cname,
            "dir": cd,
            "n10": n10,
            "n30": n10 * 3,
            "off10": off10,
            "boxes10": boxes10,
            "valid10": bz["fill_valid"].astype(bool),
            "scores10": bz["scores"].astype(np.float32),
            "hand_lr": mz["hand_lr"].astype(bool),
            "kp2d": wz["kp2d"].astype(np.float32),
            "pose_valid": wz["pose_valid"].astype(bool),
        })
        off10 += n10
    return clips_data


def _draw_frame(
    im: np.ndarray,
    sd_name: str,
    cd: dict,
    out_fps: int,
    k_clip: int,
    n_clip: int,
    idx10: int,
    pos10: float,
    t_local: float,
    start_sec: float,
    fz: dict | None,
    g10: int,
) -> np.ndarray:
    H, W = im.shape[:2]
    hdr_flags = []

    for s in (0, 1):
        sname = SIDE_NAME[s]
        # 1) Final SAM2 mask tint + contour outline
        mq = cd["hand_lr"][idx10, s]
        if mq.any():
            m = cv2.resize(mq.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
            mb = m > 0
            tint = np.array(MASK_COL[s], np.float32)
            im[mb] = np.clip(0.72 * im[mb] + 0.28 * tint, 0.0, 255.0).astype(np.uint8)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(im, cnts, -1, SIDE_COL[s], 2, cv2.LINE_AA)

        # Collect top-bar QC flags (never cluttering the bbox label)
        if fz is not None and g10 < len(fz["sam_hard_anomaly"]):
            sam_fl = _flag_label(fz, "sam_", g10, s)
            yolo_fl = _flag_label(fz, "yolo_", g10, s)
            if bool(fz["sam_hard_anomaly"][g10, s]) and sam_fl:
                hdr_flags.append(f"SAM-{sname}:{sam_fl}")
            elif yolo_fl:
                hdr_flags.append(f"YOLO-{sname}:{yolo_fl}")

        # 2) Final BBOX + clean `L (0.xx)` / `R (0.xx)` badge
        ok_bx, bx, sc = _interp_box(cd["boxes10"], cd["valid10"], cd["scores10"], pos10, s)
        if ok_bx and bx is not None:
            x1, y1, x2, y2 = [int(round(v)) for v in bx]
            x1c, y1c = max(0, x1), max(0, y1)
            x2c, y2c = min(W - 1, x2), min(H - 1, y2)
            if x2c > x1c and y2c > y1c:
                col = SIDE_COL[s]
                cv2.rectangle(im, (x1c, y1c), (x2c, y2c), col, 3, cv2.LINE_AA)
                tag = f"{sname} ({sc:.2f})" if np.isfinite(sc) else sname
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
                tx = max(4, min(W - tw - 14, x1c))
                ty = max(th + 82, y1c - 6)
                cv2.rectangle(im, (tx, ty - th - 8), (tx + tw + 12, ty + 4), col, -1)
                cv2.putText(im, tag, (tx + 6, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (15, 18, 22), 2, cv2.LINE_AA)

        # 3) 21-keypoint FAH-L handpose skeleton
        ok_kp, kp = _interp_kp2d(cd["kp2d"], cd["pose_valid"], pos10, s)
        if ok_kp and kp is not None:
            pts = np.round(kp).astype(int)
            for ch, c_col in CHAINS:
                for a, b in zip(ch[:-1], ch[1:]):
                    p1 = (int(pts[a, 0]), int(pts[a, 1]))
                    p2 = (int(pts[b, 0]), int(pts[b, 1]))
                    clipped, q1, q2 = cv2.clipLine((0, 0, W, H), p1, p2)
                    if clipped:
                        cv2.line(im, q1, q2, c_col, 3, cv2.LINE_AA)
            for j, (px, py) in enumerate(pts):
                if 0 <= px < W and 0 <= py < H:
                    if j == 0:
                        cv2.circle(im, (int(px), int(py)), 7, SIDE_COL[s], -1, cv2.LINE_AA)
                        cv2.circle(im, (int(px), int(py)), 7, (255, 255, 255), 2, cv2.LINE_AA)
                    else:
                        cv2.circle(im, (int(px), int(py)), 4, (255, 255, 255), -1, cv2.LINE_AA)

    # 4) Translucent top header bar (matches kitting_01 / early kitting_02)
    bar_h = 74
    ov = im[:bar_h].copy()
    cv2.rectangle(ov, (0, 0), (W, bar_h), (16, 18, 24), -1)
    cv2.addWeighted(ov, 0.78, im[:bar_h], 0.22, 0, im[:bar_h])
    if out_fps == 30:
        f_str = f"f30={k_clip:03d}/{n_clip} (10fps={idx10:03d})"
    else:
        f_str = f"f10={idx10:03d}/{n_clip}"
    t_str = f"t={t_local:.2f}s (seg={start_sec + t_local:.2f}s)" if start_sec > 0.0 else f"t={t_local:.2f}s"
    cv2.putText(
        im,
        f"{sd_name} | {cd['name']} {f_str} | {t_str} | fasam+FAH-L",
        (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 248, 255), 2, cv2.LINE_AA,
    )
    if fz is not None:
        fl_txt = "FLAGS: " + (", ".join(hdr_flags) if hdr_flags else "CLEAN")
        fl_col = (90, 120, 255) if any("SAM-" in x for x in hdr_flags) else ((80, 220, 255) if hdr_flags else (90, 220, 130))
        cv2.putText(im, fl_txt, (18, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.58, fl_col, 2, cv2.LINE_AA)
    return im


def render_session(sd: Path, want_fps: int, out_name: str | None, start_sec_override: float | None, save_check: bool) -> Path:
    ffmpeg = _find_ffmpeg()
    enc_args = _pick_encoder(ffmpeg)
    clips_data = _load_clips(sd)
    if not clips_data:
        raise RuntimeError(f"No clips found in {sd / 'clips_10fps'}")

    flt_path = sd / "arm2d_10fps" / "filter" / "bbox_flags.npz"
    fz = None
    if flt_path.is_file():
        fz_raw = np.load(flt_path)
        fz = {k: fz_raw[k] for k in fz_raw.files}

    mode, vid_path, auto_slice_s = _resolve_video_source(sd, want_fps)
    out_fps = 10 if mode == "clips10" else 30
    start_sec = start_sec_override if start_sec_override is not None else auto_slice_s

    if out_name:
        out_mp4 = sd / out_name
    else:
        out_mp4 = sd / f"render_{out_fps}fps_fasam_fah_l.mp4"

    # Determine resolution from source video or first clip
    probe_src = vid_path if vid_path is not None else (clips_data[0]["dir"] / "clip.mp4")
    cap0 = cv2.VideoCapture(str(probe_src))
    W = int(cap0.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    H = int(cap0.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1440
    cap0.release()

    tot_frames = sum(c["n30"] if out_fps == 30 else c["n10"] for c in clips_data)
    cum = []
    off = 0
    for c in clips_data:
        nf = c["n30"] if out_fps == 30 else c["n10"]
        cum.append((off, off + nf))
        off += nf

    # Pick a representative check frame where both hands are visible (prefer near 1/3..1/2)
    check_f = tot_frames // 3
    for ci_c, c in enumerate(clips_data):
        both = np.flatnonzero(c["valid10"][:, 0] & c["valid10"][:, 1] & c["pose_valid"][:, 0] & c["pose_valid"][:, 1])
        if len(both):
            pick10 = int(both[len(both) // 3])
            check_f = cum[ci_c][0] + (pick10 * 3 + 1 if out_fps == 30 else pick10)
            break

    print(
        f"Rendering {sd.name} ({mode}, {tot_frames}f @ {out_fps}fps, {W}x{H}, enc={enc_args[1]}) -> {out_mp4}",
        flush=True,
    )

    enc = subprocess.Popen(
        [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(out_fps), "-i", "-",
            *enc_args, "-movflags", "+faststart", str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )

    frame_bytes = W * H * 3
    t0 = time.time()
    f = 0
    ci = 0

    try:
        if mode in ("video30", "parent30"):
            dec_cmd = [ffmpeg, "-v", "error"]
            if mode == "parent30" and auto_slice_s > 0.0:
                dec_cmd += ["-ss", f"{auto_slice_s:.3f}"]
            dec_cmd += [
                "-i", str(vid_path),
                "-vf", "fps=30",
                "-frames:v", str(tot_frames),
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
            ]
            dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
            try:
                while f < tot_frames:
                    buf = dec.stdout.read(frame_bytes)
                    if not buf or len(buf) < frame_bytes:
                        break
                    while ci + 1 < len(cum) and f >= cum[ci][1]:
                        ci += 1
                    cd = clips_data[ci]
                    k30 = min(f - cum[ci][0], cd["n30"] - 1)
                    idx10 = min(k30 // 3, cd["n10"] - 1)
                    pos10 = max(0.0, min((k30 - 1) / 3.0, float(cd["n10"] - 1)))
                    g10 = cd["off10"] + idx10
                    im = np.frombuffer(buf, dtype=np.uint8).reshape((H, W, 3)).copy()
                    _draw_frame(im, sd.name, cd, 30, k30, cd["n30"], idx10, pos10, f / 30.0, start_sec, fz, g10)
                    if save_check and f == check_f:
                        cv2.imwrite(str(sd / "render_check_preview.jpg"), im)
                    enc.stdin.write(np.ascontiguousarray(im).tobytes())
                    f += 1
                    if f % 600 == 0:
                        dt = time.time() - t0
                        print(f"  [{sd.name}] {f}/{tot_frames} ({100 * f / tot_frames:.0f}%) {f / dt:.1f} fps", flush=True)
            finally:
                dec.stdout.close()
                dec.wait()
        else:
            for ci, cd in enumerate(clips_data):
                clip_mp4 = cd["dir"] / "clip.mp4"
                cap = cv2.VideoCapture(str(clip_mp4))
                for idx10 in range(cd["n10"]):
                    ok, im = cap.read()
                    if not ok:
                        break
                    g10 = cd["off10"] + idx10
                    _draw_frame(im, sd.name, cd, 10, idx10, cd["n10"], idx10, float(idx10), f / 10.0, start_sec, fz, g10)
                    if save_check and f == check_f:
                        cv2.imwrite(str(sd / "render_check_preview.jpg"), im)
                    enc.stdin.write(np.ascontiguousarray(im).tobytes())
                    f += 1
                cap.release()
    finally:
        if enc.stdin:
            enc.stdin.close()
        rc = enc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg encoder failed on {out_mp4} rc={rc}")

    dt = time.time() - t0
    print(f"DONE [{sd.name}] {f}f @ {out_fps}fps in {dt:.1f}s -> {out_mp4} ({out_mp4.stat().st_size / 1e6:.1f} MB)", flush=True)
    return out_mp4


def concat_videos(video_paths: list[Path], out_mp4: Path) -> Path:
    ffmpeg = _find_ffmpeg()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
        for p in video_paths:
            tf.write(f"file '{p.resolve().as_posix()}'\n")
        list_path = Path(tf.name)
    try:
        subprocess.run(
            [
                ffmpeg, "-y", "-loglevel", "error",
                "-f", "concat", "-safe", "0", "-i", str(list_path),
                "-c", "copy", "-movflags", "+faststart", str(out_mp4),
            ],
            check=True,
        )
    finally:
        list_path.unlink(missing_ok=True)
    print(f"MERGED {len(video_paths)} videos -> {out_mp4} ({out_mp4.stat().st_size / 1e6:.1f} MB)", flush=True)
    return out_mp4


def main():
    ap = argparse.ArgumentParser(description="Fixed kitting overlay renderer (kitting_01 / early kitting_02 style).")
    ap.add_argument("sessions", nargs="+", type=Path, help="Session directories under data/sessions/")
    ap.add_argument("--fps", type=int, choices=[10, 30], default=30, help="Target render FPS (default: 30, auto-falls back to 10 if no 30fps source)")
    ap.add_argument("--out-name", default=None, help="Output filename inside each session dir (default: render_{fps}fps_fasam_fah_l.mp4)")
    ap.add_argument("--start-sec", type=float, default=None, help="Override segment start timestamp in header")
    ap.add_argument("--no-check", action="store_true", help="Do not save render_check_preview.jpg")
    ap.add_argument("--concat", type=Path, default=None, help="Optional output MP4 to losslessly concatenate all rendered sessions in order")
    ap.add_argument("--concat-only", action="store_true", help="Skip rendering and concatenate existing rendered MP4s in the listed sessions")
    a = ap.parse_args()

    rendered = []
    for sd in a.sessions:
        if a.concat_only:
            cand = sd / (a.out_name or f"render_{a.fps}fps_fasam_fah_l.mp4")
            if not cand.is_file():
                raise FileNotFoundError(f"Expected rendered video not found: {cand}")
            rendered.append(cand)
        else:
            rendered.append(
                render_session(sd, want_fps=a.fps, out_name=a.out_name, start_sec_override=a.start_sec, save_check=not a.no_check)
            )
    if a.concat:
        concat_videos(rendered, a.concat)


if __name__ == "__main__":
    main()
