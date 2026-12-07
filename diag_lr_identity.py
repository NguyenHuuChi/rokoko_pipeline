"""Why did one side's track jump to another hand?  Reads a fasam clip dir only (no GPU, no models).

    python diag_lr_identity.py SESSION/clips_10fps/clip_0004 [--side L|R] [--from 200] [--to 239]

Needs CLIP_DIR/{rtm_body.npz, fah_prompts.npz, fah_boxes.npz} (clip.mp4 only for the frame size).  With the
wearer_pose.py version of fah_detect.py, column "dropped" says why a raw RTMPose wrist was not used.
Prints one row per frame: RTMPose wrist of that side (xy, conf), the YOLO box Hungarian gave that side, whether the frame
is a pair anchor (* = selected as SAM prompt) and where its anchor mask sits, the final SAM box and its step.
Then, for every jump of the SAM box, which path put the side there:
  A  a SAM prompt (anchor) sits on the new hand and RTMPose's wrist of that side was on it  -> RTMPose followed someone else
  B  a SAM prompt sits on the new hand but RTMPose had no wrist for that side (conf < 0.3) -> Hungarian gave it for free
  C  no prompt of that side on the new hand                                                -> SAM re-acquired it by itself
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wearer_pose import WHY_NAMES  # noqa: E402


def centre(b):
    return np.array([0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])]) if np.isfinite(b).all() else np.full(2, np.nan)


def side_len(b):
    return max(b[2] - b[0], b[3] - b[1]) if np.isfinite(b).all() else np.nan


def fmt_xy(p):
    return f"({p[0]:5.0f},{p[1]:5.0f})" if np.isfinite(p).all() else "      -      "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip", type=Path)
    ap.add_argument("--side", choices=["L", "R"], default="L")
    ap.add_argument("--from", dest="f0", type=int, default=None)
    ap.add_argument("--to", dest="f1", type=int, default=None)
    a = ap.parse_args()
    s = 0 if a.side == "L" else 1
    cd = a.clip

    with np.load(cd / "fah_prompts.npz") as pz, np.load(cd / "fah_boxes.npz") as fz:
        raw, sam = pz["raw_boxes"].copy(), fz["boxes"].copy()
        n = len(sam)
        Wt, Ht = (int(v) for v in pz["tracker_wh"])
        a_frames = pz["anchor_frames"].astype(int)
        a_valid = pz["anchor_valid"].astype(bool) if len(a_frames) else np.zeros((0, 2), bool)
        a_masks = pz["anchor_masks"].copy()
        selected = set(int(f) for f in fz["anchors"]) if "anchors" in fz else set()
        why = pz["rtm_wrist_why"][:, s].copy() if "rtm_wrist_why" in pz else np.zeros(n, np.uint8)
        pts_raw = (
            list(zip(pz["rtm_point_frames"], pz["rtm_point_sides"], pz["rtm_point_xy"]))
            if "rtm_point_frames" in pz
            else []
        )
    Wc, Hc = 1920, 1440
    try:
        import cv2
        cap = cv2.VideoCapture(str(cd / "clip.mp4"))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if w > 0 and h > 0:
            Wc, Hc = w, h
    except ImportError:
        pass
    sx, sy = Wc / Wt, Hc / Ht

    wr = np.full((n, 2), np.nan)
    wc = np.zeros(n)
    face = np.zeros(n)
    if (cd / "rtm_body.npz").is_file():
        with np.load(cd / "rtm_body.npz") as z:
            fr = z["frame"].astype(int)
            k = (fr >= 0) & (fr < n)
            wr[fr[k]] = z["kp"][k][:, 9 + s]
            wc[fr[k]] = z["conf"][k][:, 9 + s]
            face[fr[k]] = z["conf"][k][:, 0:5].max(1)  # nose / eyes / ears: never the wearer's own

    # anchor mask centre per anchor frame for this side (full-res px)
    a_ctr = {}
    for i, f in enumerate(a_frames):
        if a_valid[i, s] and a_masks[i, s].any():
            ys, xs = np.nonzero(a_masks[i, s])
            a_ctr[int(f)] = np.array([0.5 * (xs.min() + xs.max() + 1) * sx, 0.5 * (ys.min() + ys.max() + 1) * sy])
    pts = {int(f): np.array([xy[0] * sx, xy[1] * sy]) for f, sd, xy in pts_raw if int(sd) == s}

    f0 = max(0, a.f0 if a.f0 is not None else n - 40)
    f1 = min(n - 1, a.f1 if a.f1 is not None else n - 1)
    print(f"{cd.name}  side {a.side}  frames {f0}-{f1}  ({Wc}x{Hc}); anchors of this side: {len(a_ctr)} "
          f"(selected as prompts: {len(selected & set(a_ctr))}); RTMPose point prompts: {len(pts)}")
    print("   f | RTM wrist      conf face dropped | Hungarian box | anchor          | SAM box        step")
    prev = np.full(2, np.nan)
    jumps = []
    last_seen, last_f = np.full(2, np.nan), -1
    for f in range(n):
        c = centre(sam[f, s])
        L = side_len(sam[f, s])
        step = np.hypot(*(c - prev)) if np.isfinite(c).all() and np.isfinite(prev).all() else np.nan
        if np.isfinite(c).all():
            far = np.isfinite(last_seen).all() and np.hypot(*(c - last_seen)) > max(1.0 * L, 200.0)
            if (np.isfinite(step) and step > max(0.65 * L, 150.0)) or (not np.isfinite(step) and far):
                jumps.append(f)
            last_seen, last_f = c, f
        if f0 <= f <= f1:
            anc = ""
            if f in a_ctr:
                anc = ("*" if f in selected else " ") + fmt_xy(a_ctr[f])
            elif f in pts:
                anc = " pt" + fmt_xy(pts[f])
            print(f"{f:4d} | {fmt_xy(wr[f])} {wc[f]:4.2f} {face[f]:4.2f} {WHY_NAMES[int(why[f])]:7s} | {fmt_xy(centre(raw[f, s]))} | {anc:15s} | "
                  f"{fmt_xy(c)} {'' if not np.isfinite(step) else f'{step:5.0f}'}{'  <- JUMP' if f in jumps else ''}")
        prev = c

    print()
    if not jumps:
        print("no jump of the SAM box for this side")
    for j in jumps:
        cj, Lj = centre(sam[j, s]), side_len(sam[j, s])
        near = lambda p: np.isfinite(p).all() and np.hypot(*(p - cj)) < max(0.8 * Lj, 120.0)
        cause = [f for f in sorted(a_ctr) if f >= j - 2 and f in selected and near(a_ctr[f])]
        cause += [f for f in sorted(pts) if f >= j - 2 and near(pts[f])]
        if not cause:
            print(f"jump at f={j}: C  no prompt of this side on the new hand -> SAM 2 re-acquired a similar glove by itself")
            continue
        fa = cause[0]
        kind = "pt" if fa in pts and fa not in a_ctr else "anchor"
        has_wr = wc[fa] >= 0.3 and np.isfinite(wr[fa]).all() and why[fa] == 0
        on_it = has_wr and near(wr[fa])
        if on_it:
            tag = "A  RTMPose's wrist for this side sat on that hand" + (
                f" (face conf {face[fa]:.2f}: RTMPose was fitting another person)" if face[fa] >= 0.5 else "")
        elif not has_wr:
            reason = f"dropped by wearer_pose ({WHY_NAMES[int(why[fa])]})" if why[fa] != 0 else "conf < 0.3"
            tag = f"B  RTMPose had no usable wrist for this side ({reason}), Hungarian gave the box for free"
        else:
            tag = "?  RTMPose wrist elsewhere; continuity with the side's last box (prev_box) carried it"
        print(f"jump at f={j}: {kind} at f={fa} puts {a.side} on the new hand -> {tag}")


if __name__ == "__main__":
    main()
