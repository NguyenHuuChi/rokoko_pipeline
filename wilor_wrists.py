#!/usr/bin/env python3
"""Hand keypoints + wrist target of the arm fit: WiLoR (ViT-L) on our SAM 2.1 hands.

    python wilor_wrists.py CLIP_DIR [CLIP_DIR ...]          (~/envs/wilor, GPU)

CLIP_DIR: clip.mp4, masks.npz, hands.npz, rtm_body.npz.  For each clip:
  sides    two tracks, each hand followed by its arm (hand_track.track_sides); RTMPose wrists only as a hint.  WiLoR models
           right hands, left crops are mirrored, so the side must be right before inference
  boxes    from the wrist (hand_track.hand_boxes): hand5 where trusted, else RTMPose, and on the hand mask.  A separate hand: the
           blob cut behind the wrist (a bare forearm is in the hand mask), nothing ahead of it = hand out of view.  Touching
           hands (one blob, two arms): a box of that hand's last size ahead of its wrist.  No prompt: the mask box
  check    touching hands: a wrist nearer the other hand's reference, or two wrists collapsed: the worse one is rejected (prompt
           wrist without fingers, or nothing)
  smooth   wrist path only (fingers as predicted, each hand moved with its wrist); separated stretches and each touch on their
           own, never across the edge of a touch
  FAH      with CLIP_DIR/fah.npz (fah_detect.py): FAH's left / right hand boxes kept only where >= fah_detect.COVER of the box is
           on the wearer | hand mask (the masks passed the wearer check: no bystanders, no feet), short gaps filled + smoothed
           (fah_detect.lock_and_smooth_boxes), WiLoR on them with FAH's side.  Where a side has such a FAH hand it replaces
           the mask-tracked one above (FAH keeps the sides apart when the hands touch); elsewhere (e.g. dark gloves FAH does
           not see) the mask-tracked hand stays
Writes CLIP_DIR/wilor_wrists.npz: kp2d (n, 2 left / right, 21, 2) full-res px, nan = none; wrist (n, 2, 2); wrist_only (n, 2);
merged (n,); src (n, 2) uint8 1 = FAH box, 2 = mask-tracked, 0 = none;
WiLoR's 3D hand of the same prediction (FAH where src 1, mask-tracked where src 2; not smoothed): kp3d_rel (n, 2, 21, 3) float32 m,
joints minus the wrist, camera axes (x right, y down, z forward); WiLoR places the hand with its own focal (~37500 px), so its
absolute position is not saved: take the wrist from the GT (arm fit); mano (n, 2, 58) float32 axis-angle = global_orient 3 |
hand_pose 15 x 3 | betas 10, left hands in MANO-left convention (the right-hand model ran on the mirrored crop: rotations
mirrored, (x, -y, -z)).
"""
import os
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import settings                                                              # noqa: E402
WD = Path(settings.WILOR).resolve()
sys.path.insert(0, str(WD))
os.chdir(WD)                                                                 # its configs use relative paths
from wilor.datasets.utils import convert_cvimg_to_tensor, expand_to_aspect_ratio, generate_image_patch_cv2  # noqa: E402
from wilor.datasets.vitdet_dataset import ViTDetDataset                      # noqa: E402
from wilor.models import load_wilor                                          # noqa: E402
from wilor.utils import recursive_to                                         # noqa: E402
from wilor.utils.renderer import cam_crop_to_full                            # noqa: E402

sys.modules["handseg_pilot"] = types.SimpleNamespace(FF="")                  # arm2d_fit needs only its ffmpeg path; this env has no sam3
from arm2d_fit import observations                                           # noqa: E402
from hand_track import apply_cuffs, hand_boxes, smooth_stretches, smooth_wrist, track_sides  # noqa: E402
from fah_detect import gate_boxes, load_rtm_wrists, lock_and_smooth_boxes   # noqa: E402

GROUP = 32                                                                   # frames whose crops go through WiLoR together
torch.set_default_dtype(torch.float32)                                       # arm2d_fit sets float64 + GPU at import
torch.set_default_device(None)                                               # cpu, without a per-call device hook


class CropDataset(ViTDetDataset):
    """WiLoR's ViTDetDataset with the same crops, faster: its anti-aliasing blur ran on the WHOLE frame for every hand; here only
    on a window of the box + the blur radius (int(4 sigma + 0.5), skimage truncate 4, mode nearest) + 2 px, clipped to the
    image, so every pixel the crop reads is the same (an image edge is the window edge in both)."""

    def __getitem__(self, idx):
        cx, cy = self.center[idx]
        bbox_size = expand_to_aspect_ratio(self.scale[idx] * 200, target_aspect_ratio=self.cfg.MODEL.get("BBOX_SHAPE", None)).max()
        flip = self.right[idx] == 0
        img, x0, y0 = self.img_cv2, 0, 0
        ds = bbox_size / self.img_size / 2.0
        if ds > 1.1:
            sig = (ds - 1) / 2
            m = bbox_size / 2 + int(4 * sig + 0.5) + 2                          # crop square (rot 0) + blur radius + bilinear
            H, W = img.shape[:2]
            x0, y0 = int(max(0, np.floor(cx - m))), int(max(0, np.floor(cy - m)))
            x1, y1 = int(min(W, np.ceil(cx + m) + 1)), int(min(H, np.ceil(cy + m) + 1))
            r = int(4 * sig + 0.5)                                              # = skimage gaussian (scipy truncate 4,
            win = cv2.GaussianBlur(img[y0:y1, x0:x1].astype(np.float64), (2 * r + 1, 2 * r + 1), sig, sigmaY=sig,
                                   borderType=cv2.BORDER_REPLICATE)            # mode nearest) to 1e-13, 2-3x faster
            if flip:                                                             # flipping mirrors about the window, not the frame:
                img = np.zeros((y1 - y0, W, 3), win.dtype)                       # keep the frame's width so the mirror is the same
                img[:, x0:x1] = win
                x0 = 0
            else:
                img = win
        patch, _ = generate_image_patch_cv2(img, cx - x0, cy - y0, bbox_size, bbox_size, self.img_size, self.img_size, flip, 1.0, 0,
                                            border_mode=cv2.BORDER_CONSTANT)
        patch = convert_cvimg_to_tensor(patch[:, :, ::-1])
        for c in range(min(self.img_cv2.shape[2], 3)):
            patch[c] = (patch[c] - self.mean[c]) / self.std[c]
        return dict(img=patch.astype(np.float32), personid=int(self.personid[idx]), box_center=self.center[idx].copy(), box_size=bbox_size,
                    img_size=1.0 * np.array([self.img_cv2.shape[1], self.img_cv2.shape[0]]), right=self.right[idx].copy())


def mano_aa(o, i, r):
    """WiLoR's MANO rotation matrices of crop i -> (58,) axis-angle global 3 | 15 joints x 3 | betas 10; left (r 0) mirrored."""
    from scipy.spatial.transform import Rotation
    m = o["pred_mano_params"]
    R = np.concatenate([m["global_orient"][i].reshape(-1, 3, 3).cpu().numpy(), m["hand_pose"][i].reshape(-1, 3, 3).cpu().numpy()])
    aa = Rotation.from_matrix(R.astype(np.float64)).as_rotvec()
    if not r:
        aa[:, 1:] *= -1
    return np.r_[aa.ravel(), m["betas"][i].reshape(-1).cpu().numpy()].astype(np.float32)


def predict(model, cfg, jobs, bs=64):
    """jobs [(image, [(box x1 y1 x2 y2, right)])] -> per job [(right, kp (21, 2) full-res px, kp3d (21, 3) m, mano (58,))];
    steps of WiLoR's demo.py, box x2.
    The crops of all jobs (frames) go through the model together, bs at a time (the same crops as one frame at a time)."""
    data, owner = [], []
    for j, (im, given) in enumerate(jobs):
        if given:
            ds = CropDataset(cfg, im, np.stack([b for b, _ in given]), np.array([r for _, r in given], float), rescale_factor=2.0)
            data += [ds[i] for i in range(len(ds))]
            owner += [j] * len(ds)
    res = [[] for _ in jobs]
    for a in range(0, len(data), bs):
        b = recursive_to({k: torch.from_numpy(np.stack([d[k] for d in data[a:a + bs]])) for k in data[a]}, "cuda")   # = default_collate, one copy
        with torch.no_grad():
            o = model(b)
        cam = o["pred_cam"]
        cam[:, 1] = (2 * b["right"] - 1) * cam[:, 1]
        size = b["img_size"].float()
        f = cfg.EXTRA.FOCAL_LENGTH / cfg.MODEL.IMAGE_SIZE * size.max()
        t = cam_crop_to_full(cam, b["box_center"].float(), b["box_size"].float(), size, f).cpu().numpy()
        for i in range(len(t)):
            j = o["pred_keypoints_3d"][i].cpu().numpy()
            r = b["right"][i].item()
            j[:, 0] = (2 * r - 1) * j[:, 0]
            p = j + t[i]
            w, h = size[i].cpu().numpy()
            res[owner[a + i]].append((int(r), np.c_[f.item() * p[:, 0] / p[:, 2] + w / 2, f.item() * p[:, 1] / p[:, 2] + h / 2],
                                      (p - p[0]).astype(np.float32), mano_aa(o, i, r)))
    return res


def main():
    model, cfg = load_wilor(checkpoint_path="./pretrained_models/wilor_final.ckpt", cfg_path="./pretrained_models/model_config.yaml")
    model = model.cuda().eval()
    for cd in map(Path, sys.argv[1:]):
        z = np.load(cd / "masks.npz")
        hm, wm = z["hand"], z["wearer"]
        n = len(hm)
        w, ok, elbow, _ = observations(cd, n)
        h = np.load(cd / "hands.npz")
        p2 = h["pass"] == 2
        palm = np.full((n, 2, 2), np.nan)
        palm[h["frame"][p2].astype(int), h["hand"][p2].astype(int)] = h["kp2d"].reshape(len(h["pass"]), 21, 2)[p2][:, 9]
        r = np.load(cd / "rtm_body.npz")
        rtm, c, k = np.full((n, 2, 2), np.nan), r["conf"][:, 9:11] >= 0.3, r["frame"] < n
        rtm[r["frame"][k].astype(int)] = np.where(c[k][..., None], r["kp"][k][:, 9:11], np.nan)
        cap = cv2.VideoCapture(str(cd / "clip.mp4"))
        sides, prompted = hand_boxes(hm, track_sides(hm, rtm, int(cap.get(3)), wm=wm), w, ok, palm, rtm, elbow)
        FB = np.full((n, 2, 4), np.nan)
        if (cd / "fah.npz").exists():
            g, _ = gate_boxes(np.load(cd / "fah.npz")["boxes"], wm | hm)
            FB[:len(g)] = lock_and_smooth_boxes(g, load_rtm_wrists(cd / "rtm_body.npz", len(g)))[0]
        K, KF = np.full((n, 2, 21, 2), np.nan), np.full((n, 2, 21, 2), np.nan)
        K3, KF3 = np.full((n, 2, 21, 3), np.nan, np.float32), np.full((n, 2, 21, 3), np.nan, np.float32)
        KM, KFM = np.full((n, 2, 58), np.nan, np.float32), np.full((n, 2, 58), np.nan, np.float32)
        for g in range(0, n, GROUP):                                        # GROUP frames per model pass
            ims = []
            for f in range(g, min(g + GROUP, n)):
                good, im = cap.read()
                if not good:
                    break
                ims.append(im)
            fr = range(g, g + len(ims))
            out = predict(model, cfg, [(im, [(b, s) for b, s, *_ in sides[f]]) for f, im in zip(fr, ims)]
                          + [(im, [(FB[f, s], s) for s in (0, 1) if np.isfinite(FB[f, s]).all()]) for f, im in zip(fr, ims)])
            for j, f in enumerate(fr):
                for s, kp, k3, mm in out[j]:
                    K[f, s], K3[f, s], KM[f, s] = kp, k3, mm
                for s, kp, k3, mm in out[len(ims) + j]:
                    KF[f, s], KF3[f, s], KFM[f, s] = kp, k3, mm
            if len(ims) < GROUP and g + len(ims) < n:
                break
        C, wo = apply_cuffs(K, sides)
        C[wo & ~prompted] = np.nan                                           # no prompt wrist: blank
        M = np.array([any(e[3] for e in a) for a in sides])
        Z = C.copy()
        Z[M] = np.nan
        S = smooth_wrist(Z)[0]
        S[M] = C[M]
        S = smooth_stretches(S, M)
        use = np.isfinite(KF[:, :, 0, 0])                                    # FAH hand of that side: it wins
        src = np.where(use, 1, np.where(np.isfinite(S[:, :, 0]).all(-1), 2, 0)).astype(np.uint8)
        S = np.where(use[..., None, None], KF, S)
        k3 = np.where(use[..., None, None], KF3, np.where((src == 2)[..., None, None], K3, np.nan)).astype(np.float32)
        km = np.where(use[..., None], KFM, np.where((src == 2)[..., None], KM, np.nan)).astype(np.float32)
        np.savez_compressed(cd / "wilor_wrists.npz", kp2d=S, wrist=S[:, :, 0], wrist_only=wo & prompted & ~use, merged=M, src=src,
                            kp3d_rel=k3, mano=km)
        print(cd.name, f"wrists {np.isfinite(S[:, :, 0]).all(-1).sum()} (FAH L/R {use.sum(0)}), with fingers {np.isfinite(S).all((2, 3)).sum()}, "
              f"touching frames {M.sum()}", flush=True)


if __name__ == "__main__":
    main()
