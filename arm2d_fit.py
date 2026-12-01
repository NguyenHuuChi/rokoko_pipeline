#!/usr/bin/env python3
"""Rokoko arms bent onto the 2D evidence, Rokoko kept as reference.  Two steps: the phone first, then the arms.
Pipeline version: session2 (two steps) + a small clavicle offset in the arm step + hold of the last detected offsets.
Left / right arm regions (arm_regions.py: each arm enters through the image border, the left entry is the left arm, mask
pixels go to the nearer entry along the mask):
  (r1) only where BOTH arm regions exist (two separate border entries: the split is trustworthy), a WiLoR wrist is dropped
       unless it is nearer to ITS OWN side's region than to the other side's and <= REG_PX from it (a glove past the sleeve
       may be outside the mask); one entry / one arm missing: no evidence, the wrist is kept (final_code); dropped = not seen,
       so that side HOLDS its last offsets instead of following the other hand
  (r2) arm step: each arm's samples (shoulder -> elbow -> wrist -> palm) inside its own side's region (SEG_W_ARM), on the
       frames where that side has a wrist and both regions exist (held frames copy their offsets, as before)

    python arm2d_fit.py CLIP_DIR [CLIP_DIR ...] --out OUT [--wrist wilor|hand5]          (~/envs/handseg, CPU)

CLIP_DIR as hung5_detect.py (+ masks.npz from sam2_clipmask.py, + wilor_wrists.npz from wilor_wrists.py); Rokoko from
<session>/camera/rokoko_cam.npz.  Wrist target ("hand5 wrist" below): --wrist wilor (default) = wilor_wrists.npz, confident where
hand5 is confident and WiLoR agrees within RTM_AGREE px; --wrist hand5 = hand5 alone.
  1 phone  X' = C_k X + c_k for every joint: small change of the camera stage's (ARKit) camera (<= R_MAX, T_MAX, smooth) so the raw
           Rokoko arms lie in the SAM arm mask (seg), reach the SAM hands (reach) and the hand5 wrists; arms untouched
  2 arms   camera of step 1 fixed.  E' = S + a R_k (E - S),  W' = E' + b R_k D_k (W - E)   (S = UpperArm, E = LowerArm,
           W = Hand): R_k shoulder offset, <= SH_DET on frames with a hand5 wrist of that side, <= SH_HI where that wrist is
           also on a SAM hand blob (two detectors agree, within AGREE_PX: high confidence); frames without a hand5 wrist of that side HOLD the offsets (shoulder, clavicle,
           elbow) of the last frame where it was detected, until it is detected again (before the first detection: the
           first detection's; never detected in the clip: raw Rokoko); the arm step fits on detected frames only (SAM
           mask / reach act through the phone step);
           K_k clavicle about the Shoulder joint (moves S and the whole arm), <= CL_DET near a hand5 wrist easing to
           CL_NODET like the shoulder, prior SIG_CLP;  D_k elbow flex about the hinge <= EL_MAX; upper arm / forearm LENGTHS (not scales): one pair per session, the
           same for left and right, as arm length U + F in TOT_RANGE and ratio U / F in RATIO_RANGE (hard; the upper arm is
           never longer than the forearm), pulled weakly to Rokoko's own total / ratio (clipped into the ranges); each clip
           fits them on its representative frames (a confident wrist and a SAM arm mask; the RTM elbow is not trusted for
           lengths), the session takes the mean weighted by those frames, then every clip of the session is fitted with
           them fixed.  EgoSuite: arm 50-55 cm, ratio 0.99-1.05; Rokoko ~0.83.  Fingers (glove takes) move rigidly with the wrist
Residuals (robust soft-L1):
  wrist   hand5 wrist: SIG_W px if confident (pass 1 / 2 agree < P12 palm and RTM wrist within RTM_AGREE px), else SIG_W2
  elbow   RTM elbow (conf >= EL_CONF; hidden hand: >= EL_CONF_NODET and inside the picture) SIG_E px (loose: sleeves)
  seg     whole projected arm inside the SAM arm mask (masks.npz wearer: hand + arm + glove of the wearer): ARM_T samples
          along shoulder -> elbow -> wrist + palm, those inside the picture, mean distance outside / SIG_SEG x SEG_W (phone),
          x SEG_W_ARM on the arm step and only for a side without a hand5 wrist (the wrist leads where detected)
  reach   every hand blob (masks.npz hand, >= BLOB_MIN px at 1/4 res) has a projected wrist or palm (either side) near it
  prior   offsets / SIG_SHP, SIG_ELP; camera / SIG_R, SIG_T;  smooth: frame-to-frame change of every offset
Variants: noseg = the camera stage's camera, arms from the detections only; seg = phone step + arms with detections, seg and reach.
Holdout (seg worth check): wrist detections in every third 20-frame block hidden, error there.
The clips of a session are fitted --chunk at a time in one optimisation (fit() cid: same result as one by one, less
overhead); noseg and holdout are check fits, only with --debug.
Writes OUT/<clip>.npz (fitted joints: seg_*, with --debug also noseg_*), OUT/summary.csv, with --debug OUT/<clip>.mp4
(raw Rokoko | noseg | seg).
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from handseg_pilot import FF                                                    # noqa: E402
from arm_regions import regions, up                                             # noqa: E402

TORSO = ["hip", "spine", "chest", "neck", "head"]                                # drawing chains
ARM = ["neck", "{s}Shoulder", "{s}UpperArm", "{s}LowerArm", "{s}Hand"]
LEG = ["hip", "{s}UpLeg", "{s}Leg", "{s}Foot", "{s}Toe"]
COL = {"": (255, 255, 255), "left": (0, 140, 255), "right": (255, 120, 0)}

SIG_W, SIG_W2, SIG_E = 8.0, 25.0, 80.0                                        # elbow loose: trust wrist + mask
P12, RTM_AGREE, EL_CONF, SH_CONF = 0.08, 60.0, 0.5, 0.5
EL_CONF_NODET, RAMP = 0.7, 15                                               # hidden hand: strict elbow; cap 17 -> 10 deg over RAMP frames
SH_DET, SH_NODET, EL_MAX = np.radians(17), np.radians(10), np.radians(10)
SH_HI, AGREE_PX = np.radians(60), 60.0          # hand5 wrist on a SAM hand blob (both detectors agree): shoulder <= SH_HI
CL_DET, CL_NODET, SIG_CLP = np.radians(8), np.radians(3), np.radians(3)       # clavicle: the shoulder point rarely moves
SIG_SHP, SIG_ELP, SIG_R, SIG_T = np.radians(8), np.radians(3), np.radians(1), 0.015
R_MAX, T_MAX = np.radians(3), 0.05                                            # camera stays near the camera stage's
SIG_DSH, SIG_DEL, SIG_DR, SIG_DT = np.radians(1.5), np.radians(1), np.radians(0.3), 0.005
TOT_RANGE, RATIO_RANGE, SIG_TOT, SIG_RATIO = (0.46, 0.56), (0.80, 1.00), 0.02, 0.05   # arm = upper + fore (m), upper / fore
PALM = 0.08
SIG_COV, BLOB_MIN, BLOB_PTS, COV_OK = 15.0, 150, 64, 30.0
SEG_W_ARM = 5.0
ARM_T, SEG_W, SIG_SEG = np.r_[np.linspace(0.3, 1, 4), 1 + np.linspace(0.25, 1, 4)], 20.0, 5.0   # samples shoulder -> elbow (0-1) -> wrist (1-2)
SIDES = ("left", "right")
REG_PX = 100.0                                       # a wrist at most this far from its own side's region (and nearer to it)
HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
              (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]


def side_regions(cd, n, elbows):
    """Per frame left / right arm regions of masks.npz (wearer | hand), 1/4 res -> (n, h, w) int8 -1 / 0 / 1."""
    z = np.load(cd / "masks.npz")
    wm, hm = z["wearer"][:n], z["hand"][:n]
    return np.stack([up(regions(wm[f] | hm[f], elbows[f])[0], wm.shape[1:]) for f in range(len(wm))])


def own_side(V, R):
    """(n, 2) False = wrist V[f, s] on the wrong arm: both regions exist and it is not (nearer to side s's region than to the
    other's, and within REG_PX of it).  True otherwise (also when there is no wrist)."""
    out = np.ones(V.shape[:2], bool)
    for f in range(len(R)):
        if not ((R[f] == 0).any() and (R[f] == 1).any()):
            continue
        d = []
        for s in range(2):
            m = R[f] == s
            d.append(cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3) * 4 if m.any() else None)
        for s in range(2):
            if not np.isfinite(V[f, s]).all():
                continue
            u, v = (V[f, s] / 4).astype(int)
            if not (0 <= u < d[s].shape[1] and 0 <= v < d[s].shape[0]):
                continue
            own, other = d[s][v, u], d[1 - s][v, u]
            out[f, s] = own <= REG_PX and own < other
    return out
torch.set_default_dtype(torch.float64)
torch.set_default_device("cuda" if torch.cuda.is_available() else "cpu")


def rod(v):
    """Rotation vectors (..., 3) -> matrices (..., 3, 3)."""
    th = v.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    k = v / th
    K = torch.zeros(v.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K = K - K.transpose(-1, -2)
    s, c = th.sin()[..., None], th.cos()[..., None]
    return torch.eye(3) + s * K + (1 - c) * K @ K


def capped(x, m):
    n = x.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    return x * (m * torch.tanh(n / m) / n)


def observations(cd, n):
    h, r = np.load(cd / "hands.npz"), np.load(cd / "rtm_body.npz")
    w, conf = np.full((n, 2, 2), np.nan), np.zeros((n, 2), bool)
    p1, p2 = h["pass"] == 1, h["pass"] == 2
    kp2d = h["kp2d"].reshape(len(h["pass"]), 21, 2)                            # no hand in the clip: saved as (0,)
    k1, k2, fr, hd = kp2d[p1], kp2d[p2], h["frame"][p2].astype(int), h["hand"][p2].astype(int)
    kp, cf = np.full((n, 17, 2), np.nan), np.zeros((n, 17))
    kp[r["frame"]], cf[r["frame"]] = r["kp"], r["conf"]
    w[fr, hd] = k2[:, 0]
    agree = np.linalg.norm(k1[:, 0] - k2[:, 0], axis=1) / np.linalg.norm(k2[:, 0] - k2[:, 9], axis=1).clip(1) < P12
    conf[fr, hd] = agree & (np.linalg.norm(kp[fr, 9 + hd] - k2[:, 0], axis=1) < RTM_AGREE)
    inside = (kp[:, 7:9] >= 0).all(-1) & (kp[:, 7:9, 0] < 1920) & (kp[:, 7:9, 1] < 1440)
    hidden = ~np.isfinite(w).all(-1)                                            # no hand5 wrist on that side
    ok = (cf[:, 7:9] >= EL_CONF) & (~hidden | ((cf[:, 7:9] >= EL_CONF_NODET) & inside))
    e = np.where(ok[..., None], kp[:, 7:9], np.nan)
    sh = np.where((cf[:, 5:7] >= SH_CONF)[..., None], kp[:, 5:7], np.nan)
    return w, conf, e, sh


def wrists(cd, n, src, R=None):
    """observations() with the wrist target of --wrist (the elbow gate follows: hidden = no wrist of that source).
    R (n, h, w) side regions: WiLoR wrists not on their own side's region dropped (r1)."""
    w, conf, e, sh = observations(cd, n)
    if src == "hand5":
        return w, conf, e, sh
    V, k = np.full((n, 2, 2), np.nan), np.load(cd / "wilor_wrists.npz")["wrist"][:n]
    V[:len(k)] = k
    if R is not None:
        V[~own_side(V, R)] = np.nan
    conf = conf & (np.linalg.norm(V - w, axis=-1) < RTM_AGREE)
    r = np.load(cd / "rtm_body.npz")
    kp, cf, keep = np.full((n, 17, 2), np.nan), np.zeros((n, 17)), r["frame"] < n
    kp[r["frame"][keep]], cf[r["frame"][keep]] = r["kp"][keep], r["conf"][keep]
    inside = (kp[:, 7:9] >= 0).all(-1) & (kp[:, 7:9, 0] < 1920) & (kp[:, 7:9, 1] < 1440)
    ok = (cf[:, 7:9] >= EL_CONF) & (np.isfinite(V).all(-1) | ((cf[:, 7:9] >= EL_CONF_NODET) & inside))
    return V, conf, np.where(ok[..., None], kp[:, 7:9], np.nan), sh


class Proj:
    def __init__(self, z):
        self.R, self.t, self.K = (torch.tensor(np.asarray(z[k], float)) for k in ("Ruw", "tuw", "Ku"))

    def __call__(self, X):
        p = (X - self.t) @ self.R
        return p[..., :2] / p[..., 2:].clamp_min(0.05) * torch.diagonal(self.K)[:2] + self.K[:2, 2]


def held(det):
    """(n, 2) wrist seen -> (n, 2) index of the frame whose arm offsets each frame uses: itself when seen, else the last
    seen frame before it (the first seen one before the first detection; itself when never seen = no data, raw Rokoko)."""
    n = len(det)
    out = np.tile(np.arange(n)[:, None], (1, 2))
    for i in range(2):
        f = np.where(det[:, i])[0]
        if len(f):
            last = np.maximum.accumulate(np.where(det[:, i], np.arange(n), -1))
            out[:, i] = np.where(last >= 0, last, f[0])
    return out


def shoulder_cap(det, hi=SH_DET, lo=SH_NODET):
    """(n, 2) wrist seen -> cap (rad): hi on seen frames, easing to lo over RAMP frames away from the nearest seen frame
    of that side (shoulder; clavicle with CL_DET, CL_NODET)."""
    n = len(det)
    SH_DET, SH_NODET = hi, lo
    cap = np.full(det.shape, SH_NODET)
    for i in range(2):
        f = np.where(det[:, i])[0]
        if len(f):
            dist = np.abs(np.arange(n)[:, None] - f[None]).min(1)
            cap[:, i] = SH_NODET + (SH_DET - SH_NODET) * np.clip(1 - dist / RAMP, 0, 1)
    return cap


def fit(J, P, w, conf, e, mode, rep=None, lengths=None, cam=None, seg_dt=None, blobs=None, iters=1500, agree=None, side_dt=None,
        cid=None):
    """mode "cam": phone correction only (arms raw), from seg / reach; mode "arm": arm offsets on the fixed camera cam
    ((C, c) tensors, None = the camera stage's).  J: joint -> (n, 3) tensor; seg_dt (n, h, w) distance outside the arm mask (px);
    blobs from hand_blobs; rep: frames used (scale step) or None (all).
    cid (n,): clip of each frame when several clips (frames of a clip contiguous and in order) are fitted at once: every term
    is per clip (smoothness never across two clips; hold / caps per clip; without lengths one length pair per clip, "len"
    (n_clips, 2)), and Adam is element-wise, so a clip's result does not depend on the other clips (same as fitted alone);
    one optimisation for many clips only saves the per-step overhead."""
    n = len(w)
    cid = np.zeros(n, int) if cid is None else np.asarray(cid)
    seg = [np.flatnonzero(cid == k) for k in range(int(cid.max()) + 1)]
    ci, cont = torch.tensor(cid), torch.tensor(cid[1:] == cid[:-1]).double()     # cont (n - 1,): neighbours in one clip
    K, S, E, W = ({s: J[f"{s}{j}"] for s in SIDES} for j in ("Shoulder", "UpperArm", "LowerArm", "Hand"))
    th = {k: torch.zeros(sz, requires_grad=True) for k, sz in
          (("q", (n, 2, 3)), ("k", (n, 2, 3)), ("d", (n, 2)), ("r", (n, 3)), ("t", (n, 3)), ("len", (len(seg), 2)))}
    free = ["r", "t"] if mode == "cam" else ["q", "k", "d"] + (["len"] if lengths is None else [])
    lo, hi = torch.tensor([TOT_RANGE[0], RATIO_RANGE[0]]), torch.tensor([TOT_RANGE[1], RATIO_RANGE[1]])
    ix = [torch.tensor(x) for x in seg]
    ru, rf = (torch.stack([torch.median(torch.cat([(X[s][k] - Y[s][k]).norm(dim=-1) for s in SIDES])) for k in ix])
              for X, Y in ((E, S), (W, E)))                                     # (n_clips,)
    prior = torch.minimum(torch.maximum(torch.stack([ru + rf, ru / rf], 1), lo + 1e-3), hi - 1e-3)   # Rokoko's, clipped
    l0 = torch.logit((prior - lo) / (hi - lo))                                  # raw 0 = prior
    W_, C_, E_ = (torch.tensor(np.nan_to_num(x)) for x in (w, conf, e))
    hw, he = (torch.tensor(np.isfinite(x).all(-1)) for x in (w, e))
    use = torch.ones(n, dtype=torch.bool) if rep is None else torch.tensor(rep)
    det = np.isfinite(w).all(-1)
    shcap = np.concatenate([shoulder_cap(det[x]) for x in seg])
    if agree is not None:                                                       # hand5 + SAM agree: high confidence
        shcap = np.where(agree & det, SH_HI, shcap)
    shcap = torch.tensor(shcap)[..., None]                                      # (n, 2, 1)
    clcap = torch.tensor(np.concatenate([shoulder_cap(det[x], CL_DET, CL_NODET) for x in seg]))[..., None]
    src = torch.tensor(np.concatenate([held(det[x]) + x[0] for x in seg]))      # (n, 2) frame whose offsets each frame uses
    if seg_dt is not None:
        dt = torch.tensor(seg_dt)[:, None]                                      # (n, 1, h, w)
        has_mask = torch.tensor((seg_dt == 0).any((1, 2)))
    if side_dt is not None:                                                     # (r2) per side region, (n, 2, h, w)
        sdt = torch.tensor(side_dt[0], dtype=torch.float32)
        has_side = torch.tensor(side_dt[1])
    soft = lambda x: 2 * ((1 + x ** 2).sqrt() - 1)
    opt = torch.optim.Adam([th[k] for k in free], lr=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)

    def forward():
        q, d = capped(th["q"] * SIG_SHP, shcap), EL_MAX * torch.tanh(th["d"] * SIG_ELP / EL_MAX)
        kc = capped(th["k"] * SIG_CLP, clcap)
        if mode == "arm":                                                       # hidden hand: hold the last detected offsets
            q, kc = (torch.stack([X[src[:, i], i] for i in range(2)], 1) for X in (q, kc))
            d = torch.stack([d[src[:, i], i] for i in range(2)], 1)
        tr = lo + (hi - lo) * torch.sigmoid(l0 + th["len"])                     # (n_clips, 2) total, ratio
        L = torch.stack([tr[:, 0] * tr[:, 1] / (1 + tr[:, 1]), tr[:, 0] / (1 + tr[:, 1])], 1) if lengths is None \
            else lengths.expand(len(seg), 2)                                    # (n_clips, 2) U, F m
        Lf = L[ci]                                                              # (n, 2)
        if mode == "cam":
            C, c = rod(capped(th["r"] * SIG_R, R_MAX)), capped(th["t"] * SIG_T, T_MAX)
        else:
            C, c = cam if cam is not None else (torch.eye(3).expand(n, 3, 3), torch.zeros(n, 3))
        out = {}
        for i, s in enumerate(SIDES):
            u, l = E[s] - S[s], W[s] - E[s]
            ax = torch.cross(u, l, dim=-1)
            ax = ax / ax.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            Rk = rod(kc[:, i])
            Rq = rod(q[:, i]) @ Rk
            s2 = S[s] if mode == "cam" else K[s] + (Rk @ (S[s] - K[s])[..., None])[..., 0]
            un, ln = u / u.norm(dim=-1, keepdim=True), l / l.norm(dim=-1, keepdim=True)
            if mode == "cam":                                                   # phone step: Rokoko's own arm
                e2, l2 = S[s] + u, l
            else:
                e2 = s2 + Lf[:, :1] * (Rq @ un[..., None])[..., 0]
                l2 = Lf[:, 1:] * (Rq @ rod(ax * d[:, i:i + 1]) @ ln[..., None])[..., 0]
            w2 = e2 + l2
            for nm, X in (("S", s2), ("E", e2), ("W", w2), ("P", w2 + PALM * l2 / l2.norm(dim=-1, keepdim=True))):
                out[nm, i] = (C @ X[..., None])[..., 0] + c
        return out, q, d, L, C, c, kc

    for it in range(iters):
        out, q, d, L, C, c, kc = forward()
        loss = 0
        for i in range(2):
            pw, pe, ps = P(out["W", i]), P(out["E", i]), P(out["S", i])
            sig = torch.where(C_[:, i], SIG_W, SIG_W2)
            loss = loss + (soft((pw - W_[:, i]).norm(dim=-1) / sig) * (hw[:, i] & use)).sum()
            if mode == "arm":
                loss = loss + (soft((pe - E_[:, i]).norm(dim=-1) / SIG_E) * (he[:, i] & hw[:, i] & use)).sum()
            if seg_dt is not None:
                pp = torch.cat([arm_samples(ps, pe, pw), P(out["P", i])[:, None]], 1)              # (n, k, 2)
                g = torch.stack([pp[..., 0] / (dt.shape[-1] * 4) * 2 - 1, pp[..., 1] / (dt.shape[-2] * 4) * 2 - 1], -1)
                inside = (g.abs() < 1).all(-1)
                dd = torch.nn.functional.grid_sample(dt, g[:, None], align_corners=False, padding_mode="border")[:, 0, 0]
                per = (soft(dd / SIG_SEG) * inside).sum(1) / inside.sum(1).clamp_min(1)
                if mode == "cam":                                               # arm step: offsets come from detections
                    loss = loss + (per * SEG_W * (has_mask & use)).sum()
            if mode == "arm" and side_dt is not None:                           # (r2) arm inside its own side's region
                pp = torch.cat([arm_samples(ps, pe, pw), P(out["P", i])[:, None]], 1)
                g = torch.stack([pp[..., 0] / (sdt.shape[-1] * 4) * 2 - 1, pp[..., 1] / (sdt.shape[-2] * 4) * 2 - 1], -1)
                inside = (g.abs() < 1).all(-1)
                dd = torch.nn.functional.grid_sample(sdt[:, i:i + 1], g[:, None].float(), align_corners=False, padding_mode="border")[:, 0, 0].double()
                per = (soft(dd / SIG_SEG) * inside).sum(1) / inside.sum(1).clamp_min(1)
                loss = loss + (per * SEG_W_ARM * (has_side[:, i] & hw[:, i] & use)).sum()
        if blobs is not None:                                                   # arm step: only where both hands are seen
            fw = use if mode == "cam" else use & hw.all(1)
            loss = loss + (soft(reach(blobs, [P(out[j, i]) for j in ("W", "P") for i in range(2)]) / SIG_COV) * blobs[1] * fw[:, None]).sum()
        if mode == "cam":
            loss = loss + (th["r"] ** 2).sum() / 2 + (th["t"] ** 2).sum() / 2
            loss = loss + (((th["r"][1:] - th["r"][:-1]) ** 2).sum(1) * cont).sum() * (SIG_R / SIG_DR) ** 2 \
                + (((th["t"][1:] - th["t"][:-1]) ** 2).sum(1) * cont).sum() * (SIG_T / SIG_DT) ** 2
        else:
            pw_ = hw[..., None].double()                                        # prior only where the hand is seen:
            loss = loss + (q ** 2 * pw_).sum() / SIG_SHP ** 2 / 2 + (d ** 2 * pw_[..., 0]).sum() / SIG_ELP ** 2 / 2   # hidden = hold
            loss = loss + (kc ** 2 * pw_).sum() / SIG_CLP ** 2 / 2 + (((kc[1:] - kc[:-1]) ** 2).sum((1, 2)) * cont).sum() / SIG_DSH ** 2
            loss = loss + (((q[1:] - q[:-1]) ** 2).sum((1, 2)) * cont).sum() / SIG_DSH ** 2 \
                + (((d[1:] - d[:-1]) ** 2).sum(1) * cont).sum() / SIG_DEL ** 2
            if lengths is None:
                loss = loss + (((torch.stack([L[:, 0] + L[:, 1], L[:, 0] / L[:, 1]], 1) - prior) / torch.tensor([SIG_TOT, SIG_RATIO])) ** 2).sum() / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        out, q, d, L, C, c, kc = forward()
    return dict(out={k: v.cpu().numpy() for k, v in out.items()}, q=q.cpu().numpy(), kc=kc.cpu().numpy(), d=d.cpu().numpy(), len=L.detach(), cam=(C.detach(), c.detach()),
                C=C.cpu().numpy(), c=c.cpu().numpy())


_ARM_T = {}


def _arm_t(dev):
    if dev not in _ARM_T:
        _ARM_T[dev] = torch.tensor(ARM_T, device=dev)
    return _ARM_T[dev]


def arm_samples(ps, pe, pw):
    """Points along the projected shoulder -> elbow -> wrist, (n, len(ARM_T), 2); works on tensors and arrays."""
    t = _arm_t(ps.device)[None, :, None] if torch.is_tensor(ps) else ARM_T[None, :, None]
    a, b = ps[:, None] + (pe - ps)[:, None] * t.clip(0, 1), pe[:, None] + (pw - pe)[:, None] * (t - 1).clip(0, 1)
    return a * (t <= 1) + b * (t > 1)


def hand_blobs(cd, n):
    """Hand / glove blobs per frame: points (n, B, BLOB_PTS, 2) full res, valid (n, B)."""
    m = np.load(cd / "masks.npz")["hand"][:n]
    per = []
    for x in m:
        k, lab, st, _ = cv2.connectedComponentsWithStats(x.astype(np.uint8))
        bl = []
        for b in range(1, k):
            if st[b, cv2.CC_STAT_AREA] >= BLOB_MIN:
                v, u = np.nonzero(lab == b)
                i = np.linspace(0, len(u) - 1, BLOB_PTS).astype(int)
                bl.append(np.stack([u[i], v[i]], 1) * 4 + 2.0)
        per.append(bl)
    B = max(1, max(map(len, per)))
    pts, ok = np.zeros((n, B, BLOB_PTS, 2)), np.zeros((n, B), bool)
    for f, bl in enumerate(per):
        for b, q in enumerate(bl):
            pts[f, b], ok[f, b] = q, True
    return torch.tensor(pts), torch.tensor(ok)


def reach(blobs, ends):
    """Distance (n, B) from each blob to the nearest projected end point (list of (n, 2))."""
    E = torch.stack(ends, 1)                                                    # (n, k, 2)
    d = (blobs[0][:, :, :, None] - E[:, None, None]).norm(dim=-1)              # (n, B, P, k)
    return d.flatten(2).min(-1).values


def covered(blobs, ends):
    with torch.no_grad():
        d = reach(blobs, [torch.tensor(np.nan_to_num(x, nan=1e6)) for x in ends])
    return (d[blobs[1]] < COV_OK).double().mean().item()


def in_mask(pts, m):
    """Share of the in-picture points inside the (5 px dilated, 1/4 res) mask, frames with a mask."""
    hit, tot = 0, 0
    for f in range(len(m)):
        if not m[f].any():
            continue
        md = cv2.dilate(m[f].astype(np.uint8), np.ones((3, 3)))
        q = pts[f].reshape(-1, 2)
        q = (q[np.isfinite(q).all(1)].clip(-1e5, 1e5) / 4).astype(int)
        q = q[(q[:, 0] >= 0) & (q[:, 0] < m.shape[2]) & (q[:, 1] >= 0) & (q[:, 1] < m.shape[1])]
        hit, tot = hit + md[q[:, 1], q[:, 0]].sum(), tot + len(q)
    return hit / max(tot, 1)


def sam_agree(cd, w):
    """(n, 2) hand5 wrist lies on (within AGREE_PX of) a SAM hand blob of the wearer: both detectors see the hand."""
    m = np.load(cd / "masks.npz")["hand"][:len(w)]
    out = np.zeros(w.shape[:2], bool)
    for k in range(len(w)):
        if not m[k].any():
            continue
        dt = cv2.distanceTransform((~m[k]).astype(np.uint8), cv2.DIST_L2, 3) * 4
        for i in range(2):
            if np.isfinite(w[k, i]).all():
                u, v = (w[k, i] / 4).astype(int)
                out[k, i] = 0 <= u < dt.shape[1] and 0 <= v < dt.shape[0] and dt[v, u] <= AGREE_PX
    return out


def distance_outside(cd, n):
    m = np.load(cd / "masks.npz")["wearer"][:n]
    return np.stack([cv2.distanceTransform((~x).astype(np.uint8), cv2.DIST_L2, 3) * 4 if x.any() else np.zeros(x.shape, np.float32)
                     for x in m]).astype(float), m


def skeleton(z, J, f, Pnp, res=None):
    """All joints (n, 3) projected, arms from res when given (camera correction applied to every joint)."""
    out = {}
    for j, X in J.items():
        X = X.cpu().numpy()
        if res is not None:
            X = np.einsum("nij,nj->ni", res["C"], X) + res["c"]
        out[j] = X
    if res is not None:
        for i, s in enumerate(SIDES):
            out[f"{s}UpperArm"], out[f"{s}LowerArm"], out[f"{s}Hand"] = res["out"]["S", i], res["out"]["E", i], res["out"]["W", i]
            fingers = [f"{s}{d}{p}" for d in ("Thumb", "Index", "Middle", "Ring", "Little")
                       for p in ("Proximal", "Medial", "Distal", "Tip") if f"{s}{d}{p}" in J]
            if fingers:                                                         # rigid with the wrist: same rotation as the forearm
                S_, E_, W_ = (J[f"{s}{j}"].cpu().numpy() for j in ("UpperArm", "LowerArm", "Hand"))
                ax = np.cross(E_ - S_, W_ - E_)
                ax /= np.linalg.norm(ax, axis=1, keepdims=True).clip(1e-6)
                Rt = Rotation.from_rotvec(res["q"][:, i]).as_matrix() @ Rotation.from_rotvec(res["kc"][:, i]).as_matrix() \
                    @ Rotation.from_rotvec(ax * res["d"][:, i:i + 1]).as_matrix()
                w_new = np.einsum("nji,nj->ni", res["C"], res["out"]["W", i] - res["c"])          # camera correction undone
                for j in fingers:
                    x = w_new + np.einsum("nij,nj->ni", Rt, J[j].cpu().numpy() - W_)
                    out[j] = np.einsum("nij,nj->ni", res["C"], x) + res["c"]
    return {j: Pnp(X) for j, X in out.items()}, out


def prepare(cd, wrist, zs):
    """Per clip inputs that are small enough to keep for a whole session (the distance maps are made per chunk: maps())."""
    sd = Path((cd / "session.txt").read_text().strip())
    f0 = int((cd / "f0.txt").read_text())
    if sd not in zs:
        zs[sd] = dict(np.load(sd / "camera/rokoko_cam.npz"))
    z = zs[sd]
    n = min(int(cv2.VideoCapture(str(cd / "clip.mp4")).get(cv2.CAP_PROP_FRAME_COUNT)),        # header can count a last
            len(np.load(cd / "masks.npz")["hand"]))                                          # packet flagged discard
    J = {j: z[j][f0:f0 + n].astype(float) for j in z if j not in ("Ku", "Ruw", "tuw")}
    P = Proj(z)
    elb = np.stack([P(torch.tensor(J[f"{s}LowerArm"])).cpu().numpy() for s in SIDES], 1)
    R = side_regions(cd, n, elb)
    w, conf, e, _ = wrists(cd, n, wrist, R)
    hm_any = np.load(cd / "masks.npz")["wearer"][:n].any((1, 2))
    return dict(cd=cd, sd=sd, f0=f0, n=n, J=J, w=w, conf=conf, e=e, R=R, agree=sam_agree(cd, w), rep=conf.any(1) & hm_any,
                hm_any=hm_any, dropped=int((np.isfinite(np.load(cd / "wilor_wrists.npz")["wrist"][:n]).all(-1) & ~np.isfinite(w).all(-1)).sum())
                if wrist == "wilor" else 0)


def maps(v):
    """Distance maps of one clip: outside the wearer mask (n, h, w), per side region ((n, 2, h, w) float32, (n, 2) usable),
    hand blobs, wearer mask."""
    cd, n, R = v["cd"], v["n"], v["R"]
    sd_ = [np.stack([cv2.distanceTransform((R[f] != s).astype(np.uint8), cv2.DIST_L2, 3) * 4 if (R[f] == s).any()
                     else np.zeros(R.shape[1:], np.float32) for s in range(2)]) for f in range(n)]   # no region: term off (no inf)
    both = ((R == 0).any((1, 2)) & (R == 1).any((1, 2)))[:, None]                # (r2) only with a trustworthy split
    dt, hm = distance_outside(cd, n)
    return dict(dt=dt, hm=hm, bl=hand_blobs(cd, n),
                side_dt=(np.stack(sd_).astype(np.float32), np.stack([(R == s).any((1, 2)) for s in range(2)], 1) & both))


def batch(V, M):
    """Clips V (prepare) with maps M -> one set of fit() inputs over all their frames + cid."""
    cat = lambda k: np.concatenate([v[k] for v in V])
    J = {j: torch.tensor(np.concatenate([v["J"][j] for v in V])) for j in V[0]["J"]}
    B = max(m["bl"][0].shape[1] for m in M)
    pts = torch.cat([torch.nn.functional.pad(m["bl"][0], (0, 0, 0, 0, 0, B - m["bl"][0].shape[1])) for m in M])
    ok = torch.cat([torch.nn.functional.pad(m["bl"][1], (0, B - m["bl"][1].shape[1])) for m in M])
    return dict(J=J, w=cat("w"), conf=cat("conf"), e=cat("e"), agree=cat("agree"), rep=cat("rep"),
                cid=np.concatenate([np.full(v["n"], k) for k, v in enumerate(V)]),
                dt=np.concatenate([m["dt"] for m in M]), bl=(pts, ok),
                side_dt=(np.concatenate([m["side_dt"][0] for m in M]), np.concatenate([m["side_dt"][1] for m in M])))


def split(res, V):
    """fit() result over a batch -> one result per clip (as fit() of that clip alone)."""
    out, o = [], 0
    for k, v in enumerate(V):
        s_ = slice(o, o + v["n"])
        out.append(dict(out={kk: x[s_] for kk, x in res["out"].items()}, q=res["q"][s_], kc=res["kc"][s_], d=res["d"][s_],
                        C=res["C"][s_], c=res["c"][s_], len=res["len"][min(k, len(res["len"]) - 1)],
                        cam=(res["cam"][0][s_], res["cam"][1][s_])))
        o += v["n"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--wrist", choices=["wilor", "hand5"], default="wilor")
    ap.add_argument("--chunk", type=int, default=16, help="clips fitted in one optimisation (GPU memory ~0.7 GB per clip)")
    ap.add_argument("--debug", action="store_true", help="also the noseg / held-out check fits, summary columns and <clip>.mp4")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows, zs, V = [], {}, []
    for cd in a.clips:
        V.append(prepare(cd, a.wrist, zs))
        print(cd.name, "WiLoR wrists on the wrong arm dropped:", V[-1]["dropped"], flush=True)
    chunks = [[v for v in V if v["sd"] == sd][i:i + a.chunk] for sd in dict.fromkeys(v["sd"] for v in V)
              for i in range(0, sum(v["sd"] == sd for v in V), a.chunk)]                  # never two sessions in one chunk
    for C_ in chunks:                                                           # pass 1: phone step + lengths per clip
        M = [maps(v) for v in C_]
        b, P = batch(C_, M), Proj(zs[C_[0]["sd"]])
        cam = fit(b["J"], P, b["w"], b["conf"], b["e"], "cam", seg_dt=b["dt"], blobs=b["bl"], cid=b["cid"])["cam"]   # 1 phone
        L = fit(b["J"], P, b["w"], b["conf"], b["e"], "arm", rep=b["rep"], cam=cam, seg_dt=b["dt"], blobs=b["bl"], agree=b["agree"],
                side_dt=b["side_dt"], cid=b["cid"])["len"]
        o = 0
        for k, v in enumerate(C_):
            v["cam"], v["L"] = (cam[0][o:o + v["n"]].cpu(), cam[1][o:o + v["n"]].cpu()), L[k]
            o += v["n"]
            print(v["cd"].name, "clip lengths (cm)", (100 * v["L"]).cpu().numpy().round(1), "from", int(v["rep"].sum()), "frames", flush=True)
    for sd in dict.fromkeys(v["sd"] for v in V):                                # one pair of lengths per session
        S_ = [v for v in V if v["sd"] == sd]
        wt = torch.tensor([max(int(v["rep"].sum()), 1) for v in S_], dtype=torch.float64)
        Ls = (torch.stack([v["L"] for v in S_]) * wt[:, None]).sum(0) / wt.sum()
        for v in S_:
            v["Ls"] = Ls
        print(sd.name[8:23], "session lengths (cm)", (100 * Ls).cpu().numpy().round(1), flush=True)
    for C_ in chunks:                                                           # pass 2: arms with the session lengths
        M = [maps(v) for v in C_]
        b, z = batch(C_, M), zs[C_[0]["sd"]]
        P = Proj(z)
        Pnp = lambda X, P=P: P(torch.tensor(X)).cpu().numpy()
        cam = (torch.cat([v["cam"][0] for v in C_]).to(b["J"]["hip"].device), torch.cat([v["cam"][1] for v in C_]).to(b["J"]["hip"].device))
        Ls, cid = C_[0]["Ls"], b["cid"]
        res = {True: split(fit(b["J"], P, b["w"], b["conf"], b["e"], "arm", lengths=Ls, agree=b["agree"], cam=cam, seg_dt=b["dt"],
                               blobs=b["bl"], side_dt=b["side_dt"], cid=cid), C_)}
        if a.debug:                                                             # check fits: no seg; wrists hidden in blocks
            hide = np.concatenate([((np.arange(v["n"]) // 20) % 3 == 1) for v in C_])[:, None] & np.isfinite(b["w"]).all(-1)
            wh, ch = np.where(hide[..., None], np.nan, b["w"]), b["conf"] & ~hide
            res[False] = split(fit(b["J"], P, b["w"], b["conf"], b["e"], "arm", lengths=Ls, agree=b["agree"], cid=cid), C_)
            for seg in (False, True):
                kw = dict(cam=cam, seg_dt=b["dt"], blobs=b["bl"], side_dt=b["side_dt"]) if seg else {}
                ho = split(fit(b["J"], P, wh, ch, b["e"], "arm", lengths=Ls, agree=b["agree"] & ~hide, cid=cid, **kw), C_)
                o = 0
                for k, v in enumerate(C_):
                    pw = np.stack([Pnp(ho[k]["out"]["W", i]) for i in range(2)], 1)
                    hk, ck = hide[o:o + v["n"]], v["conf"]
                    v[seg, "ho"] = np.linalg.norm(pw - v["w"], axis=-1)[hk & ck]
                    o += v["n"]
        for k, (v, m) in enumerate(zip(C_, M)):
            f0, n, w, conf, e, hm, bl = v["f0"], v["n"], v["w"], v["conf"], v["e"], m["hm"], m["bl"]
            J = {j: torch.tensor(x) for j, x in v["J"].items()}
            r_ = {seg: res[seg][k] for seg in res}
            name = f"{v['sd'].name[8:23]}_{f0}"
            raw_w = np.stack([Pnp(J[f"{s}Hand"].cpu().numpy()) for s in SIDES], 1)
            raw_e = np.stack([Pnp(J[f"{s}LowerArm"].cpu().numpy()) for s in SIDES], 1)
            raw_s = np.stack([Pnp(J[f"{s}UpperArm"].cpu().numpy()) for s in SIDES], 1)
            row = dict(clip=name, agree_frames=int(v["agree"].sum()), upper_cm=100 * Ls[0].item(), fore_cm=100 * Ls[1].item(), rep_frames=int(v["rep"].sum()), conf_wrist_frames=int(conf.sum()), wrist_frames=int(np.isfinite(w).all(-1).sum()),
                       arm_mask_frames=int(hm.any((1, 2)).sum()),
                       hand_reached_raw=covered(bl, [raw_w[:, 0], raw_w[:, 1]]),
                       arm_in_mask_raw=in_mask(np.stack([arm_samples(raw_s[:, i], raw_e[:, i], raw_w[:, i]) for i in range(2)], 1), hm),
                       wrist_px_raw=np.nanmedian(np.linalg.norm(raw_w - w, axis=-1)[conf]),
                       elbow_px_raw=np.nanmedian(np.linalg.norm(raw_e - e, axis=-1)))
            if a.debug:
                row["heldout_px_raw"] = np.median(np.linalg.norm(raw_w - w, axis=-1)[(((np.arange(n) // 20) % 3 == 1)[:, None] & np.isfinite(w).all(-1)) & conf])
            for seg in r_:
                r, kk = r_[seg], "seg" if seg else "noseg"
                pw = np.stack([Pnp(r["out"]["W", i]) for i in range(2)], 1)
                pe = np.stack([Pnp(r["out"]["E", i]) for i in range(2)], 1)
                ps = np.stack([Pnp(r["out"]["S", i]) for i in range(2)], 1)
                row |= {f"hand_reached_{kk}": covered(bl, [pw[:, 0], pw[:, 1], Pnp(r["out"]["P", 0]), Pnp(r["out"]["P", 1])]),
                        f"arm_in_mask_{kk}": in_mask(np.stack([arm_samples(ps[:, i], pe[:, i], pw[:, i]) for i in range(2)], 1), hm),
                        f"wrist_px_{kk}": np.nanmedian(np.linalg.norm(pw - w, axis=-1)[conf]),
                        f"elbow_px_{kk}": np.nanmedian(np.linalg.norm(pe - e, axis=-1)),
                        f"sh_deg_med_{kk}": np.degrees(np.median(np.linalg.norm(r["q"], axis=-1))),
                        f"sh_deg_max_det_{kk}": np.degrees(np.linalg.norm(r["q"], axis=-1)[np.isfinite(w).all(-1)].max(initial=0)),
                        f"sh_deg_max_nodet_{kk}": np.degrees(np.linalg.norm(r["q"], axis=-1)[~np.isfinite(w).all(-1)].max(initial=0)),
                        f"el_deg_max_{kk}": np.degrees(np.abs(r["d"]).max()),
                        f"cl_deg_med_{kk}": np.degrees(np.median(np.linalg.norm(r["kc"], axis=-1))),
                        f"cl_deg_max_{kk}": np.degrees(np.linalg.norm(r["kc"], axis=-1).max()),
                        f"sh_point_cm_max_{kk}": 100 * np.linalg.norm(np.stack([r["out"]["S", i] for i in range(2)], 1)
                                                                    - np.einsum("nij,nsj->nsi", r["C"], np.stack([J[f"{s}UpperArm"].cpu().numpy() for s in SIDES], 1)) - r["c"][:, None], axis=-1).max(),
                        f"cam_deg_max_{kk}": np.degrees(np.arccos(np.clip((np.trace(r["C"], axis1=1, axis2=2) - 1) / 2, -1, 1)).max()),
                        f"cam_cm_max_{kk}": 100 * np.linalg.norm(r["c"], axis=1).max()}
                if a.debug:
                    row[f"heldout_px_{kk}"] = np.median(v[seg, "ho"])
            rows.append(row)
            print({kk: round(x, 2) if isinstance(x, float) else x for kk, x in row.items()}, flush=True)
            np.savez_compressed(a.out / f"{name}.npz", f0=f0, lengths=Ls.cpu().numpy(), det=np.isfinite(w).all(-1),
                                **{f"{kk}_{p_}": r_[seg][p_] for kk, seg in (("noseg", False), ("seg", True)) if seg in r_ for p_ in ("q", "kc", "d", "C", "c")},
                                **{f"{kk}_{j}": x for kk, seg in (("noseg", False), ("seg", True)) if seg in r_
                                   for j, x in skeleton(z, J, f0, Pnp, r_[seg])[1].items()})
            if a.debug:
                sk = [skeleton(z, J, f0, Pnp)[0]] + [skeleton(z, J, f0, Pnp, r_[s])[0] for s in (False, True)]
                draw(cv2.VideoCapture(str(v["cd"] / "clip.mp4")), n, sk, w, conf, e, v["R"], name, f0, a.out / f"{name}.mp4",
                     np.load(v["cd"] / "wilor_wrists.npz")["kp2d"][:n])
        del M, b
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(a.out / "summary.csv", index=False)
    print(df.round(2).T.to_string())


def draw(cap, n, sk, w, conf, e, hm, name, f0, path, kp=None):
    chains = [("", TORSO)] + [(s, c) for s in SIDES for c in (ARM, LEG)]
    labels = ["raw Rokoko", "fit, no seg", "fit + own-side regions (r1 r2)"]
    enc = subprocess.Popen([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x480", "-r", "30", "-i", "-",
                            "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    for k in range(n):
        ok, im = cap.read()
        if not ok:
            break
        panels = []
        for p, (S, lab) in enumerate(zip(sk, labels)):
            A = im.copy()
            if p == 2:                                                          # left / right arm regions
                Rk = cv2.resize(hm[k].astype(np.int16), A.shape[1::-1], interpolation=cv2.INTER_NEAREST)
                for s_, col in ((0, (0, 140, 255)), (1, (255, 120, 0))):
                    m = Rk == s_
                    A[m] = (0.55 * A[m] + 0.45 * np.array(col)).astype(np.uint8)
                for i in range(2 if kp is not None and k < len(kp) else 0):
                    for u, v_ in HAND_BONES:
                        if np.isfinite(kp[k, i, [u, v_]]).all():
                            cv2.line(A, tuple(int(x) for x in kp[k, i, u]), tuple(int(x) for x in kp[k, i, v_]), (255, 0, 255), 4, cv2.LINE_AA)
            for s, c in chains:
                pts = [S.get(j.format(s=s)) for j in c]
                for u, v in zip(pts[:-1], pts[1:]):
                    if u is not None and v is not None and np.isfinite(np.r_[u[k], v[k]]).all() and np.abs(np.r_[u[k], v[k]]).max() < 1e5:
                        cv2.line(A, tuple(int(x) for x in u[k]), tuple(int(x) for x in v[k]), COL[s], 8, cv2.LINE_AA)
            for i in range(2):
                if np.isfinite(e[k, i]).all():
                    cv2.drawMarker(A, tuple(int(x) for x in e[k, i]), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 40, 6)
                if np.isfinite(w[k, i]).all():
                    cv2.circle(A, tuple(int(x) for x in w[k, i]), 14, (0, 255, 255) if conf[k, i] else (0, 160, 160), 4 if not conf[k, i] else -1)
            A = cv2.resize(A, (640, 480), interpolation=cv2.INTER_AREA)
            cv2.rectangle(A, (0, 0), (640, 22), (0, 0, 0), -1)
            cv2.putText(A, f"{lab}  f{f0 + k}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(A)
        fr = np.hstack(panels)
        cv2.putText(fr, f"{name}  yellow dot WiLoR wrist kept (filled = confident)  magenta WiLoR hand  orange / blue = left / right arm region", (6, 470),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        enc.stdin.write(fr.tobytes())
    enc.stdin.close(); enc.wait()


if __name__ == "__main__":
    main()
