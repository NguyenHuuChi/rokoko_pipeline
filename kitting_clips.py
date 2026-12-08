#!/usr/bin/env python3
"""Split a kitting session video into fixed-FPS (default 10 fps) 240-frame clips for run_kitting.sh.

    python kitting_clips.py SESSION_DIR [--fps 10] [--max-frames 240] [--out-dir CLIPS_DIR]

Skips Rokoko / ARKit steps (sync_check, mcap_session, clean_mocap, prepare_mocap, camera_adapter,
session_adapter, fit_rokoko) and writes CLIP_DIR/{clip.mp4, session.txt, f0.txt} + manifest.json.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import settings  # noqa: E402


def _find_video(session_dir: Path) -> Path:
    if session_dir.is_file():
        return session_dir
    vid = session_dir / "video.mp4"
    if vid.is_file():
        return vid
    mp4s = sorted(p for p in session_dir.glob("*.mp4") if "fah_" not in p.name and "filtered" not in p.name)
    if not mp4s:
        raise FileNotFoundError(f"No input video found in {session_dir}")
    return mp4s[0]


def _probe_video(ffprobe_bin: str, video: Path) -> tuple[int, int]:
    out = subprocess.check_output(
        [
            ffprobe_bin, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "json", str(video),
        ],
        text=True,
    )
    st = json.loads(out)["streams"][0]
    return int(st["width"]), int(st["height"])


def _resolve_ffprobe(ffmpeg_bin: str) -> str:
    p = Path(ffmpeg_bin)
    if p.name.startswith("ffmpeg"):
        cand = p.with_name(p.name.replace("ffmpeg", "ffprobe", 1))
        if cand.is_file():
            return str(cand)
    return "ffprobe"


def _open_writer(ffmpeg_bin: str, out_mp4: Path, w: int, h: int, fps: float) -> subprocess.Popen:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen(
        [
            ffmpeg_bin, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )


def cut_kitting_clips(
    session_dir: Path,
    out_dir: Path,
    fps: float = 10.0,
    max_frames: int = 240,
    ffmpeg_bin: str = settings.FFMPEG,
    force: bool = False,
) -> list[Path]:
    """Stream-decode video at target fps and write <= max_frames clip_* directories."""
    sd = session_dir.parent if session_dir.is_file() else session_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    man_path = out_dir / "manifest.json"
    if man_path.is_file() and not force:
        man = json.loads(man_path.read_text())
        if abs(float(man.get("fps", 0.0)) - fps) < 1e-3 and int(man.get("max_frames", 0)) == int(max_frames):
            existing = [out_dir / c["clip"] for c in man.get("clips", [])]
            if existing and all((c / "clip.mp4").is_file() for c in existing):
                print(f"[kitting_clips] reusing {len(existing)} existing {fps:g}fps clips in {out_dir}")
                return existing

    video = _find_video(session_dir)
    ffprobe_bin = _resolve_ffprobe(ffmpeg_bin)
    w, h = _probe_video(ffprobe_bin, video)
    frame_bytes = w * h * 3

    dec = subprocess.Popen(
        [
            ffmpeg_bin, "-v", "error", "-i", str(video),
            "-vf", f"fps={fps:g}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
        ],
        stdout=subprocess.PIPE,
    )

    clips_meta = []
    clip_paths = []
    chunk_idx = 0
    f_in_chunk = 0
    total_frames = 0
    writer = None

    def _finish_chunk():
        nonlocal writer, chunk_idx
        writer.stdin.close()
        rc = writer.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg encoder failed on clip_{chunk_idx:04d} (rc={rc})")
        cname = f"clip_{chunk_idx:04d}"
        clips_meta.append({
            "clip": cname,
            "frames": f_in_chunk,
            "fps": float(fps),
            "f0": total_frames - f_in_chunk,
            "duration_s": round(f_in_chunk / fps, 3),
        })
        print(f"[kitting_clips] {cname}: {f_in_chunk}f @ {fps:g}fps ({f_in_chunk / fps:.1f}s)", flush=True)
        writer = None
        chunk_idx += 1

    try:
        while True:
            buf = dec.stdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                break
            if writer is None:
                cdir = out_dir / f"clip_{chunk_idx:04d}"
                cdir.mkdir(parents=True, exist_ok=True)
                (cdir / "session.txt").write_text(str(sd.resolve()) + "\n")
                (cdir / "f0.txt").write_text(f"{total_frames}\n")
                clip_paths.append(cdir)
                writer = _open_writer(ffmpeg_bin, cdir / "clip.mp4", w, h, fps)
                f_in_chunk = 0
            writer.stdin.write(buf)
            f_in_chunk += 1
            total_frames += 1
            if f_in_chunk >= max_frames:
                _finish_chunk()
        if writer is not None:
            _finish_chunk()
    finally:
        dec.stdout.close()
        rc_dec = dec.wait()
        if rc_dec != 0:
            raise RuntimeError(f"ffmpeg decoder failed on {video} (rc={rc_dec})")

    manifest = {
        "source": str(video.resolve()),
        "session_dir": str(sd.resolve()),
        "width": w,
        "height": h,
        "fps": float(fps),
        "max_frames": int(max_frames),
        "total_frames": total_frames,
        "clips": clips_meta,
    }
    man_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[kitting_clips] total={total_frames}f ({total_frames / fps:.2f}s) across {len(clips_meta)} clips -> {out_dir}", flush=True)
    return clip_paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session_dir", type=Path)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--max-frames", type=int, default=240)
    ap.add_argument("--out-dir", type=Path, default=None, help="Default: SESSION_DIR/clips_<fps>fps")
    ap.add_argument("--ffmpeg", default=os.environ.get("FFMPEG_BIN", settings.FFMPEG))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    sd = a.session_dir.parent if a.session_dir.is_file() else a.session_dir
    out_dir = a.out_dir or (sd / f"clips_{int(round(a.fps))}fps")
    cut_kitting_clips(a.session_dir, out_dir, fps=a.fps, max_frames=a.max_frames, ffmpeg_bin=a.ffmpeg, force=a.force)


if __name__ == "__main__":
    main()
