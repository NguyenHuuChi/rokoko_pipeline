- RTMPose architecture: OpenMMLab MMPose, Apache-2.0 (Apache-2.0.txt); the weights are fine-tuned locally.
- SAM 2.1: Meta, Apache-2.0.  SAM 3: Meta SAM License.  WiLoR: CC BY-NC-ND 4.0.  MANO: own license, non-commercial, not included.
- `ultralytics` (AGPL-3.0) is a dependency of WiLoR and an import of the detectors that the pipeline replaces by a stub (`--no-yolo`).
- FAH hand detector (fah_detect.py, github.com/noahcao/FAH): code under its LICENSE, weights `shared/detector.pt` under its
  WEIGHTS_LICENSE (research / non-commercial); YOLO weights and `ultralytics` are AGPL-3.0.  Downloaded by download_models.sh.
No license is granted here for third-party models or data.
