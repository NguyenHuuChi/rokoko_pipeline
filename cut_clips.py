# run python cut_42_clips.py /path/to/rokoko_raw_samples /path/to/out_clips --evenly-per-rec 6 --workers 4

"""Cut 42 evenly spaced 240-frame clips (6 per video) from rokoko_raw_samples."""
import argparse
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

LEN = 240
MIN_TAIL = 60


def prepare_pts(mp4: Path, pts_file: Path) -> list[float]:
    if not pts_file.is_file() or pts_file.stat().st_size == 0:
        pts_file.parent.mkdir(parents=True, exist_ok=True)
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(mp4)],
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
    return first, last


def cut_one_clip(args):
    mp4, t0, t1, dst = args
    if dst.is_file() and dst.stat().st_size > 10000:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name("clip.part.mp4")
    ss = max(0.0, t0 - 3.0)
    to = t1 + 0.1
    vf = f"select=between(t\\,{t0 - 0.005:.6f}\\,{t1 + 0.005:.6f}),setpts=PTS-STARTPTS"
    nv_cmd = [
        "ffmpeg", "-v", "error", "-y", "-ss", f"{ss:.6f}", "-to", f"{to:.6f}", "-copyts", "-i", str(mp4),
        "-vf", vf, "-fps_mode", "passthrough", "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "constqp", "-qp", "16", "-an", str(tmp),
    ]
