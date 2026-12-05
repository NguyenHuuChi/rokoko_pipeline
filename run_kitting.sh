#!/usr/bin/env bash
# Kitting arm/hand pipeline for ONE session (video.mp4 + optional calibration.json; no Rokoko CSV / ARKit).
# Skips incompatible Rokoko/ARKit stages from FAH-feat:
#   sync_check, mcap_session, clean_mocap, prepare_mocap, camera_adapter, session_adapter, fit_rokoko, rokoko_cam, arm2d_fit.
# Follows the FAH-feat downstream vision flow at fixed 10 fps and 240-frame clips:
#   kitting_clips (10 fps, max_frame=240) -> hung5_detect --rtm-only -> fah_detect -> sam2_clipmask (masks.npz)
#   -> bbox_flow_refine (Flower C1 strictly per sub-vid <=240f) -> fah_wrists (FAH-L) -> arm2d_filter (YOLO+SAM flags).
# Usage:
#   JOB=<slurm job id> bash run_kitting.sh SESSION_DIR [--mode fasam|fah] [--fps 10] [--max-frames 240] [--refine flower|none] [--out-fps 30] [--model fah-l] [--mesh none|mano] [--precision auto|bf16|fp32|fp16] [--wrist fah|wilor] [--force]
set -euo pipefail

MODE=${MODE:-fasam}
FPS=${FPS:-10}
LEN=${LEN:-240}
REFINE=${REFINE:-flower}
OUT_FPS=${OUT_FPS:-30}
MODEL=${MODEL:-${FAH_MODEL:-fah-l}}
MESH=${MESH:-none}
PRECISION=${PRECISION:-${FAH_PRECISION:-auto}}
WRIST=${WRIST:-fah}
FORCE=${FORCE:-0}
CLIPS_DIR=${CLIPS_DIR:-}
OUT_DIR=${OUT_DIR:-}

ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE=${2:?--mode requires fasam|fah}; shift 2 ;;
    --mode=*) MODE=${1#*=}; shift ;;
    --fps) FPS=${2:?--fps requires numeric value}; shift 2 ;;
    --fps=*) FPS=${1#*=}; shift ;;
    --max-frames|--len) LEN=${2:?--max-frames requires integer}; shift 2 ;;
    --max-frames=*|--len=*) LEN=${1#*=}; shift ;;
    --refine) REFINE=${2:?--refine requires flower|none}; shift 2 ;;
    --refine=*) REFINE=${1#*=}; shift ;;
    --out-fps) OUT_FPS=${2:?--out-fps requires numeric value}; shift 2 ;;
    --out-fps=*) OUT_FPS=${1#*=}; shift ;;
    --model) MODEL=${2:?--model requires fah-l|fah-s|fah-h}; shift 2 ;;
    --model=*) MODEL=${1#*=}; shift ;;
    --mesh) MESH=${2:?--mesh requires none|mano}; shift 2 ;;
    --mesh=*) MESH=${1#*=}; shift ;;
    --precision) PRECISION=${2:?--precision requires auto|bf16|fp32|fp16}; shift 2 ;;
    --precision=*) PRECISION=${1#*=}; shift ;;
    --wrist) WRIST=${2:?--wrist requires fah|wilor}; shift 2 ;;
    --wrist=*) WRIST=${1#*=}; shift ;;
    --clips-dir) CLIPS_DIR=${2:?--clips-dir requires path}; shift 2 ;;
    --clips-dir=*) CLIPS_DIR=${1#*=}; shift ;;
    --out-dir) OUT_DIR=${2:?--out-dir requires path}; shift 2 ;;
    --out-dir=*) OUT_DIR=${1#*=}; shift ;;
    --force) FORCE=1; shift ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
set -- "${ARGS[@]}"
[ $# -ge 1 ] || { echo "Usage: bash run_kitting.sh SESSION_DIR [options]" >&2; exit 2; }
RAW_IN=${1%/}
if [ -f "$RAW_IN" ]; then
  SD=$(dirname "$RAW_IN")
else
  SD=$RAW_IN
fi
[ -d "$SD" ] || { echo "session folder not found: $SD" >&2; exit 1; }

case "$MODE" in
  fasam|fah) ;;
  *) echo "unknown MODE='$MODE' (expected fasam or fah)" >&2; exit 2 ;;
esac
case "$WRIST" in
  fah|wilor) ;;
  *) echo "unknown WRIST='$WRIST' (expected fah or wilor)" >&2; exit 2 ;;
esac
case "$REFINE" in
  flower|none) ;;
  *) echo "unknown REFINE='$REFINE' (expected flower or none)" >&2; exit 2 ;;
esac

JOB=${JOB:-}
HERE=$(cd "$(dirname "$0")" && pwd)
if [ -f "$HERE/.env" ]; then
  set -a; . "$HERE/.env"; set +a
fi
[ -z "${FFMPEG_DIR:-}" ] || export PATH=$FFMPEG_DIR:$PATH

DPY=${PY_DETECT:-python3}
HPY=${PY_HANDSEG:-python3}
WPY=${PY_WILOR:-python3}

FAH_PY=$DPY
if [ ! -f "$HERE/third_party/FAH/fah/detector.py" ] || ! "$DPY" -c "import torch, torchvision, scipy, cv2" 2>/dev/null; then
  for cand in "$WPY" "$HPY" python3; do
    if "$cand" -c "import torch, torchvision, scipy, cv2" 2>/dev/null; then
      FAH_PY=$cand; break
    fi
  done
fi

FAH_POSE_PY=${PY_FAH:-}
if [ -z "$FAH_POSE_PY" ]; then
  for cand in "$HPY" "$WPY" "$DPY" python3; do
    if "$cand" -c "import torch, torchvision, timm, omegaconf, einops, yacs, roma" 2>/dev/null; then
      FAH_POSE_PY=$cand; break
    fi
  done
  if [ -z "$FAH_POSE_PY" ]; then
    for cand in "$HPY" "$WPY" "$DPY" python3; do
      if "$cand" -c "import torch, torchvision, timm, einops" 2>/dev/null; then
        FAH_POSE_PY=$cand; break
      fi
    done
  fi
  [ -n "$FAH_POSE_PY" ] || FAH_POSE_PY=$HPY
fi

FILTER_PY=
for cand in "$HPY" "${PY_PIPELINE:-}" "$DPY" "$WPY" python3; do
  if [ -n "$cand" ] && "$cand" -c "import numpy, pandas, scipy, cv2" 2>/dev/null; then
    FILTER_PY=$cand; break
  fi
done
[ -n "$FILTER_PY" ] || { echo "no Python with numpy/pandas/scipy/cv2 found" >&2; exit 1; }

GPU=(); [ -z "$JOB" ] || GPU=(srun --overlap --jobid "$JOB" --export=ALL)
FPS_TAG=$("$FILTER_PY" -c "f=float('$FPS'); print(int(round(f)) if abs(f-round(f))<1e-3 else f)")
CLIPS_DIR=${CLIPS_DIR:-$SD/clips_${FPS_TAG}fps}
O=${OUT_DIR:-$SD/arm2d_${FPS_TAG}fps}
mkdir -p "$CLIPS_DIR" "$O/filter"

CUT_ARGS=("$RAW_IN" --fps "$FPS" --max-frames "$LEN" --out-dir "$CLIPS_DIR")
if [ "$FORCE" -eq 1 ]; then CUT_ARGS+=(--force); fi
"$FILTER_PY" "$HERE/kitting_clips.py" "${CUT_ARGS[@]}" > "$O/clips.log" 2>&1

mapfile -t CL < <("$FILTER_PY" -c 'import json, pathlib, sys; d = pathlib.Path(sys.argv[1]); man = json.loads((d / "manifest.json").read_text()); print("\n".join(str(d / c["clip"]) for c in man.get("clips", [])))' "$CLIPS_DIR")
[ ${#CL[@]} -gt 0 ] || { echo "no clips found in $CLIPS_DIR" >&2; exit 1; }
echo "$(basename "$SD"): ${#CL[@]} clips @ ${FPS}fps (max_frames=$LEN, mode=$MODE, pose=$WRIST/$MODEL)"

# 1) RTMPose whole-body keypoints (anchor & wrist priors, identical to FAH-feat)
for c in "${CL[@]}"; do
  if [ "$FORCE" -eq 1 ] || [ ! -s "$c/rtm_body.npz" ]; then
    "${GPU[@]}" "$DPY" "$HERE/hung5_detect.py" "$c/clip.mp4" "$c" --rtm-only > "$c/detect.log" 2>&1
  fi
done

# 2) FAH YOLOv8-seg hand detection + L/R lock (10 fps)
req=$([ "$MODE" = fah ] && echo "fah_boxes.npz" || echo "fah_prompts.npz")
todo=()
for c in "${CL[@]}"; do
  if [ "$FORCE" -eq 1 ] || [ ! -s "$c/$req" ]; then todo+=("$c"); fi
done
[ ${#todo[@]} -eq 0 ] || TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 "${GPU[@]}" "$FAH_PY" "$HERE/fah_detect.py" --mode "$MODE" "${todo[@]}" > "$O/fah_detect.log" 2>&1

# 3) SAM 2.1 propagation + ensure masks.npz is ALWAYS saved alongside fah_boxes.npz
if [ "$MODE" = fasam ]; then
  todo=()
  for c in "${CL[@]}"; do
    if [ "$FORCE" -eq 1 ] || [ ! -s "$c/masks.npz" ] || { [ ! -s "$c/fah_boxes.npz" ] && [ ! -s "$c/fah_boxes_orig.npz" ]; }; then
      rm -f "$c/fah_boxes_orig.npz" "$c/fah_boxes_30fps.npz"
      todo+=("$c")
    fi
  done
  [ ${#todo[@]} -eq 0 ] || HF_HUB_OFFLINE=1 "${GPU[@]}" "$HPY" "$HERE/sam2_clipmask.py" --mode fasam --name masks "${todo[@]}" > "$O/masks.log" 2>&1
  for c in "${CL[@]}"; do
    [ -s "$c/masks.npz" ] || { echo "ERROR: missing $c/masks.npz after sam2_clipmask.py" >&2; exit 1; }
    [ -s "$c/fah_boxes.npz" ] || { echo "ERROR: missing $c/fah_boxes.npz after sam2_clipmask.py" >&2; exit 1; }
  done
fi

# 3b) Flower C1 (flower_lflow_global) BBOX refinement strictly within <= LEN (240) frames per sub-video
if [ "$REFINE" = flower ]; then
  todo=()
  for c in "${CL[@]}"; do
    if [ "$FORCE" -eq 1 ] || [ ! -s "$c/fah_boxes_orig.npz" ]; then
      rm -f "$c/fah_wrists.npz" "$c/wilor_wrists.npz"
      todo+=("$c")
    fi
  done
  if [ ${#todo[@]} -gt 0 ]; then
    CC_OPT=()
    if [ "$MODE" = fasam ]; then CC_OPT=(--use-masks-cc); fi
    "$FILTER_PY" "$HERE/bbox_flow_refine.py" "${todo[@]}" \
      --method flower_lflow_global --fps-in "$FPS" --fps-out "$OUT_FPS" --max-frames "$LEN" \
      "${CC_OPT[@]}" --apply > "$O/bbox_refine.log" 2>&1
  fi
fi

# 4) 2D/3D hand pose at 10 fps using FAH-L (or WiLoR if WRIST=wilor)
if [ "$WRIST" = fah ]; then
  todo=()
  for c in "${CL[@]}"; do
    if [ "$FORCE" -eq 1 ] || [ ! -s "$c/fah_wrists.npz" ]; then todo+=("$c"); fi
  done
  [ ${#todo[@]} -eq 0 ] || TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 "${GPU[@]}" "$FAH_POSE_PY" "$HERE/fah_wrists.py" --model "$MODEL" --mode "$MODE" --mesh "$MESH" --precision "$PRECISION" "${todo[@]}" > "$O/fah_wrists.log" 2>&1
else
  todo=()
  for c in "${CL[@]}"; do
    if [ "$FORCE" -eq 1 ] || [ ! -s "$c/wilor_wrists.npz" ]; then todo+=("$c"); fi
  done
  [ ${#todo[@]} -eq 0 ] || TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 "${GPU[@]}" "$WPY" "$HERE/wilor_wrists.py" --mode "$MODE" "${todo[@]}" > "$O/wilor.log" 2>&1
fi

# 5) BBOX anomaly flagging (post-YOLO + post-SAM) & pose QC (Rokoko arm fit skipped cleanly)
"$FILTER_PY" "$HERE/arm2d_filter.py" "$O/filter" "${CL[@]}" --wrist "$WRIST" --fps "$FPS" --bbox-only > "$O/filter.log" 2>&1
tail -n $(( ${#CL[@]} + 5 )) "$O/filter.log" || cat "$O/filter.log"
