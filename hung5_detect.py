#!/usr/bin/env python3
"""hand5 + RTMPose detectors (detectors/, weights models/) on a video; CUDA for RTMPose and no YOLO import.

    PATH=<ffmpeg >= 5>:$PATH python hung5_detect.py VIDEO OUT_DIR       (~/envs/detect, GPU)
    PATH=<ffmpeg >= 5>:$PATH python hung5_detect.py CLIP_DIR [CLIP_DIR ...]   (each CLIP_DIR/clip.mp4 -> CLIP_DIR; one process,
                                                                               the RTMPose session made once)

  rtm    RTMPose-l body12 ft4c (whole picture, COCO-17: shoulders 5/6, elbows 7/8, wrists 9/10) -> OUT_DIR/rtm_body.npz
  prior  body_prior.py: hand crop prior from RTMPose wrist + elbow (no Rokoko)              -> OUT_DIR/body_prior.npz
  hand5  detect_hands_student.py --no-yolo --track 10 --segments 4 (as pipeline.py)          -> OUT_DIR/hands.npz
         (21 keypoints per hand, kp2d[:, 0] = wrist; hand 0 = left, 1 = right)
"""
import argparse
import sys
import types
from pathlib import Path

import onnxruntime as ort

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG / "detectors"))
import package_paths as PP                                                   # noqa: E402
PP.activate()
import rtmpose_local as R                                                    # noqa: E402


_SESSION = {}


def cuda_init(self, onnx=R.ONNX):
    if onnx not in _SESSION:                                                 # one ONNX session for all videos of the process
        ort.preload_dlls()                                                   # cuDNN 9 from the venv's nvidia wheels
        _SESSION[onnx] = ort.InferenceSession(str(onnx), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    self.s = _SESSION[onnx]
    self.inp = self.s.get_inputs()[0].name


def detect(video, out):
    out.mkdir(parents=True, exist_ok=True)
    R.video(video, out / "rtm_body.npz")
    sys.argv = ["body_prior.py", str(out / "rtm_body.npz"), str(out / "body_prior.npz"), "--wh", "1920,1440"]
    import body_prior
    body_prior.main()
    import detect_hands_student as D
    D.main([str(video), str(out / "hands.npz"), "--ckpt", str(PP.MODEL_ROOT / "hand5/hand5_r17d.pt"), "--prior",
            str(out / "body_prior.npz"), "--no-yolo", "--track", "10", "--segments", "4"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", type=Path, nargs="+", help="VIDEO OUT_DIR, or clip directories")
    a = ap.parse_args()
    R.RTMPose.__init__ = cuda_init
    sys.modules["ultralytics"] = types.SimpleNamespace(YOLO=lambda *_: None)   # --no-yolo: the model is never called
    if len(a.paths) == 2 and a.paths[0].is_file():
        return detect(*a.paths)
    for cd in a.paths:
        detect(cd / "clip.mp4", cd)


if __name__ == "__main__":
    main()
