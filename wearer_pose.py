#!/usr/bin/env python3
"""Filter RTMPose COCO-17 wrists for egocentric wearer consistency.

Drops bystander poses and erratic re-acquisitions based on first-person upper-body geometry and temporal tracking:
  1 torso   : upright person torso in frame (shoulders > hips by > 10% H) -> drops both wrists
  2 arm     : hanging bystander arm (elbow higher than wrist by > 0.35 * forearm length)
  3 jump    : wrist jumped > 0.30 * W from the last kept wrist of the same side within REACQ_GAP frames
  4 forearm : forearm length outside [0.4, 2.5] * clip median forearm length
  5 retake  : side not seen yet or lost > REACQ_GAP frames: accepted only in lower half or near left/right edge,
              and not collapsed onto the other actively tracked wrist

Usage:
    python wearer_pose.py CLIP_DIR/rtm_body.npz [W] [H]
"""
import argparse
from pathlib import Path

import numpy as np

WHY_NAMES = {0: "", 1: "torso", 2: "arm", 3: "jump", 4: "forearm", 5: "retake"}
REACQ_GAP = 10  # frames (1 s at 10 fps)


def _in_frame(pt: np.ndarray, w: int, h: int) -> bool:
    return bool(np.isfinite(pt).all() and 0.0 <= float(pt[0]) < float(w) and 0.0 <= float(pt[1]) < float(h))


def filter_wearer_wrists(
    kp: np.ndarray,
    conf: np.ndarray,
    w: int,
    h: int,
    min_conf: float = 0.3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Filter COCO-17 (n, 17, 2) keypoints + (n, 17) conf -> (wr, wr_conf, why, stats)."""
    n = len(kp)
    wr_out = np.full((n, 2, 2), np.nan, np.float32)
    cf_out = np.zeros((n, 2), np.float32)
    why = np.zeros((n, 2), np.uint8)
    stats = {"torso": 0, "arm": 0, "jump": 0, "forearm": 0, "retake": 0, "swap": 0, "kept_L": 0, "kept_R": 0}
    if n == 0:
        return wr_out, cf_out, why, stats

    raw_ok = np.zeros((n, 2), bool)
    for s in (0, 1):
        w_kp = kp[:, 9 + s]
        w_cf = conf[:, 9 + s]
        raw_ok[:, s] = (w_cf >= min_conf) & np.isfinite(w_kp).all(axis=1)

    # Pass 1: single-frame egocentric posture checks + collect valid forearm lengths
    fa_samples = []
    for f in range(n):
        sh_pts = [kp[f, j] for j in (5, 6) if conf[f, j] >= min_conf and _in_frame(kp[f, j], w, h)]
        hp_pts = [kp[f, j] for j in (11, 12) if conf[f, j] >= min_conf and _in_frame(kp[f, j], w, h)]
        if sh_pts and hp_pts:
            sh_y = float(np.mean([p[1] for p in sh_pts]))
            hp_y = float(np.mean([p[1] for p in hp_pts]))
            if (hp_y - sh_y) > 0.10 * float(h):
                for s in (0, 1):
                    if raw_ok[f, s]:
                        why[f, s] = 1
                        stats["torso"] += 1
                continue

        for s in (0, 1):
            if not raw_ok[f, s]:
                continue
            el = kp[f, 7 + s]
            wr = kp[f, 9 + s]
            if conf[f, 7 + s] >= min_conf and np.isfinite(el).all():
                fa_len = float(np.hypot(*(wr - el)))
                if fa_len > 1.0 and (float(wr[1]) - float(el[1])) > 0.35 * fa_len:
                    why[f, s] = 2
                    stats["arm"] += 1
                elif fa_len > 1.0:
                    fa_samples.append(fa_len)

    med_fa = float(np.median(fa_samples)) if len(fa_samples) >= 3 else None

    # Pass 2: temporal swap recovery, forearm range, retake gate, and fixed 0.30*W jump check
    last_xy: list[np.ndarray | None] = [None, None]
    last_f = [-1, -1]
    max_jump = 0.30 * float(w)

    for f in range(n):
        cur_ok = [bool(raw_ok[f, s] and why[f, s] == 0) for s in (0, 1)]
        cur_wr = [kp[f, 9 + s].astype(np.float32).copy() for s in (0, 1)]
        cur_wcf = [float(conf[f, 9 + s]) for s in (0, 1)]
        cur_el = [kp[f, 7 + s].astype(np.float32).copy() for s in (0, 1)]
        cur_ecf = [float(conf[f, 7 + s]) for s in (0, 1)]

        # 2x2 L/R swap check against recently kept wrists
        if cur_ok[0] and cur_ok[1] and all(last_xy[s] is not None and f - last_f[s] <= REACQ_GAP for s in (0, 1)):
            d_keep = float(np.hypot(*(cur_wr[0] - last_xy[0])) + np.hypot(*(cur_wr[1] - last_xy[1])))
            d_swap = float(np.hypot(*(cur_wr[0] - last_xy[1])) + np.hypot(*(cur_wr[1] - last_xy[0])))
            if d_swap + 20.0 < d_keep and d_swap < 0.85 * d_keep:
                cur_wr[0], cur_wr[1] = cur_wr[1], cur_wr[0]
                cur_wcf[0], cur_wcf[1] = cur_wcf[1], cur_wcf[0]
                # Swap elbows only if the swapped wrists are closer to the swapped elbows than original elbows
                if cur_ecf[0] >= min_conf and cur_ecf[1] >= min_conf and np.isfinite(cur_el[0]).all() and np.isfinite(cur_el[1]).all():
                    e_keep = float(np.hypot(*(cur_wr[0] - cur_el[0])) + np.hypot(*(cur_wr[1] - cur_el[1])))
                    e_swap = float(np.hypot(*(cur_wr[0] - cur_el[1])) + np.hypot(*(cur_wr[1] - cur_el[0])))
                    if e_swap < e_keep:
                        cur_el[0], cur_el[1] = cur_el[1], cur_el[0]
                        cur_ecf[0], cur_ecf[1] = cur_ecf[1], cur_ecf[0]
                stats["swap"] += 1

        dup_thr = 0.08 * float(w)
        for s in (0, 1):
            if not cur_ok[s]:
                continue
            if last_xy[s] is not None and f - last_f[s] <= REACQ_GAP:
                # Tracked: wrist may not jump far from where it was just kept
                if float(np.hypot(*(cur_wr[s] - last_xy[s]))) > max_jump:
                    why[f, s] = 3
                    stats["jump"] += 1
                    continue
            else:
                # Not seen yet or lost > REACQ_GAP frames: accept only in wearer entry zone
                # and not collapsed onto the other actively tracked wrist
                in_entry = (
                    float(cur_wr[s][1]) >= 0.50 * float(h)
                    or float(cur_wr[s][0]) <= 0.12 * float(w)
                    or float(cur_wr[s][0]) >= 0.88 * float(w)
                )
                other = 1 - s
                on_other = (
                    last_xy[other] is not None
                    and f - last_f[other] <= REACQ_GAP
                    and float(np.hypot(*(cur_wr[s] - last_xy[other]))) < dup_thr
                )
                if not in_entry or on_other:
                    why[f, s] = 5
                    stats["retake"] += 1
                    continue

            if med_fa is not None and med_fa > 20.0 and cur_ecf[s] >= min_conf and np.isfinite(cur_el[s]).all():
                fa_len = float(np.hypot(*(cur_wr[s] - cur_el[s])))
                if fa_len < 0.4 * med_fa or fa_len > 2.5 * med_fa:
                    why[f, s] = 4
                    stats["forearm"] += 1
                    continue

            wr_out[f, s] = cur_wr[s]
            cf_out[f, s] = cur_wcf[s]
            last_xy[s] = cur_wr[s].copy()
            last_f[s] = f
            stats["kept_L" if s == 0 else "kept_R"] += 1

    return wr_out, cf_out, why, stats


def _read_rtm(rtm_path: Path, n_frames: int | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """Read rtm_body.npz into dense (n, 17, 2) kp and (n, 17) conf arrays."""
    with np.load(rtm_path) as z:
        fr = z["frame"].astype(int)
        n = n_frames if n_frames is not None else (
            int(z["n_frames"]) if "n_frames" in z else (int(fr.max()) + 1 if len(fr) else 0)
        )
        kp = np.full((max(n, 0), 17, 2), np.nan, np.float32)
        cf = np.zeros((max(n, 0), 17), np.float32)
        if n > 0 and len(fr):
            k = (fr >= 0) & (fr < n)
            kp[fr[k]] = z["kp"][k].astype(np.float32)
            cf[fr[k]] = z["conf"][k].astype(np.float32)
    return kp, cf, max(n, 0)


def load_wearer_wrists(
    rtm_path: Path,
    n_frames: int,
    w: int,
    h: int,
    min_conf: float = 0.3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Load rtm_body.npz and run wearer pose filtering -> (wr, wr_conf, why, stats)."""
    if not rtm_path.is_file() or n_frames <= 0:
        n0 = max(n_frames, 0)
        return filter_wearer_wrists(np.zeros((n0, 17, 2), np.float32), np.zeros((n0, 17), np.float32), w, h, min_conf)
    kp, cf, _ = _read_rtm(rtm_path, n_frames=n_frames)
    return filter_wearer_wrists(kp, cf, w, h, min_conf=min_conf)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rtm_npz", type=Path)
    ap.add_argument("width", nargs="?", type=int, default=1920)
    ap.add_argument("height", nargs="?", type=int, default=1440)
    ap.add_argument("--min-conf", type=float, default=0.3)
    a = ap.parse_args()

    kp, cf, n = _read_rtm(a.rtm_npz)
    wr, wr_cf, why, st = filter_wearer_wrists(kp, cf, a.width, a.height, min_conf=a.min_conf)
    raw_xy, raw_cf = kp[:, 9:11], cf[:, 9:11]

    print("   f | L raw            conf drop    | R raw            conf drop")
    for f in range(n):
        l_xy = f"({raw_xy[f,0,0]:5.0f},{raw_xy[f,0,1]:5.0f})" if np.isfinite(raw_xy[f, 0]).all() else "      -      "
        r_xy = f"({raw_xy[f,1,0]:5.0f},{raw_xy[f,1,1]:5.0f})" if np.isfinite(raw_xy[f, 1]).all() else "      -      "
        print(f"{f:4d} | {l_xy} {raw_cf[f,0]:4.2f} {WHY_NAMES[int(why[f,0])]:7s} | {r_xy} {raw_cf[f,1]:4.2f} {WHY_NAMES[int(why[f,1])]:7s}")
    tot_drop = st["torso"] + st["arm"] + st["jump"] + st["forearm"] + st["retake"]
    print(
        f"TOTAL n={n} kept(L={st['kept_L']}, R={st['kept_R']}) swap={st['swap']} | "
        f"dropped={tot_drop} (torso={st['torso']} arm={st['arm']} jump={st['jump']} forearm={st['forearm']} retake={st['retake']})"
    )


if __name__ == "__main__":
    main()
