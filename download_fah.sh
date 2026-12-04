#!/usr/bin/env bash
# Fetch official FAH code (third_party/FAH), detector (models/fah/shared/detector.pt), and optional FAH-L/S/H pose weights.
# Needs: git, hf (huggingface_hub, e.g. from ~/envs/handseg/bin/hf).
# Usage:
#   bash download_fah.sh                       # fetch FAH code (arch + api/bench) and shared/detector.pt (~52 MB)
#   bash download_fah.sh --pose                # also fetch FAH-L (fah) pose weights + sam3d config + numpy MANO
#   bash download_fah.sh --pose --model fah-s  # choose fah-l (default, upstream "fah"), fah-s, or fah-h
#   bash download_fah.sh --arch-only           # fetch only FAH source tree (third_party/FAH)
#   bash download_fah.sh --weights-only        # fetch only requested weights
#
# Note: FAH detector/pose weights (noahcao/FAH) are governed by FAH WEIGHTS_LICENSE (research / non-commercial use),
# and its YOLO weights are Ultralytics AGPL-3.0. `sam3d` config requires HF access to facebook/sam-3d-body-dinov3.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
[ -f "$HERE/.env" ] && { set -a; . "$HERE/.env"; set +a; }

FAH_DIR=${FAH:-$HERE/third_party/FAH}
FAH_MODELS=${FAH_MODELS:-$HERE/models/fah}
FAH_DET_OUT=${FAH_DET:-$FAH_MODELS/shared/detector.pt}
FAH_SAM3D_OUT=${FAH_SAM3D:-$FAH_MODELS/sam3d}
FAH_MANO_OUT=${FAH_MANO:-$FAH_MODELS/mano}
MANO_RAW=${WILOR_MANO:-$HERE/models/mano/MANO_RIGHT.pkl}
FAH_REPO=${FAH_REPO:-https://github.com/noahcao/FAH.git}
HF_REPO=${FAH_HF_REPO:-noahcao/FAH}
POSE_MODEL=${FAH_MODEL:-fah-l}

HF_BIN=${HF_BIN:-}
if [ -z "$HF_BIN" ]; then
  if command -v hf >/dev/null 2>&1; then
    HF_BIN=$(command -v hf)
  elif [ -n "${PY_HANDSEG:-}" ] && [ -x "$(dirname "$PY_HANDSEG")/hf" ]; then
    HF_BIN="$(dirname "$PY_HANDSEG")/hf"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    HF_BIN=$(command -v huggingface-cli)
  fi
fi

DO_ARCH=1
DO_WEIGHTS=1
DO_POSE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --arch-only) DO_WEIGHTS=0; shift ;;
    --weights-only) DO_ARCH=0; shift ;;
    --pose|--all) DO_POSE=1; shift ;;
    --model) POSE_MODEL=${2:?--model requires fah-l|fah-s|fah-h}; shift 2 ;;
    --model=*) POSE_MODEL=${1#*=}; shift ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

case "$POSE_MODEL" in
  fah-l|fah) UPSTREAM_MODEL=fah ;;
  fah-s|fah-h) UPSTREAM_MODEL=$POSE_MODEL ;;
  *) echo "Unknown FAH model '$POSE_MODEL' (expected fah-l, fah-s, or fah-h)" >&2; exit 2 ;;
esac

if [ "$DO_ARCH" -eq 1 ]; then
  echo "[FAH arch] Fetching official FAH code into $FAH_DIR ..."
  if [ ! -d "$FAH_DIR/.git" ]; then
    mkdir -p "$(dirname "$FAH_DIR")"
    git clone --depth 1 --filter=blob:none --sparse "$FAH_REPO" "$FAH_DIR"
  fi
  git -C "$FAH_DIR" sparse-checkout set --no-cone \
    fah \
    bench \
    LICENSE \
    NOTICE \
    THIRD_PARTY_NOTICES.md \
    WEIGHTS_LICENSE
  git -C "$FAH_DIR" pull --ff-only || true
  for f in fah/detector.py fah/yolo.py fah/cuda_graph.py fah/api.py bench/methods/fah.py; do
    [ -s "$FAH_DIR/$f" ] || { echo "ERROR: missing $FAH_DIR/$f" >&2; exit 1; }
  done
  echo "[FAH arch] OK: $FAH_DIR"
fi

if [ "$DO_WEIGHTS" -eq 1 ]; then
  [ -n "$HF_BIN" ] || { echo "ERROR: neither 'hf' nor 'huggingface-cli' found; activate your env or set HF_BIN." >&2; exit 1; }
  mkdir -p "$FAH_MODELS"
  echo "[FAH detector] Downloading shared/detector.pt from $HF_REPO -> $FAH_MODELS ..."
  "$HF_BIN" download "$HF_REPO" shared/detector.pt --local-dir "$FAH_MODELS"
  if [ "$FAH_DET_OUT" != "$FAH_MODELS/shared/detector.pt" ] && [ ! -s "$FAH_DET_OUT" ]; then
    mkdir -p "$(dirname "$FAH_DET_OUT")"
    cp "$FAH_MODELS/shared/detector.pt" "$FAH_DET_OUT"
  fi
  [ -s "$FAH_DET_OUT" ] || { echo "ERROR: missing weights at $FAH_DET_OUT" >&2; exit 1; }
  echo "[FAH detector] OK: $FAH_DET_OUT ($(du -h "$FAH_DET_OUT" | cut -f1))"

  if [ "$DO_POSE" -eq 1 ]; then
    echo "[FAH pose] Downloading $POSE_MODEL ($UPSTREAM_MODEL) + mesh_fitter from $HF_REPO -> $FAH_MODELS ..."
    for pat in "$UPSTREAM_MODEL/model.pt" "$UPSTREAM_MODEL/config.json" "shared/mesh_fitter.pt"; do
      "$HF_BIN" download "$HF_REPO" "$pat" --local-dir "$FAH_MODELS"
      [ -s "$FAH_MODELS/$pat" ] || { echo "ERROR: missing weights at $FAH_MODELS/$pat" >&2; exit 1; }
    done
    PY_RUN=
    for cand in "${PY_FAH:-}" "${PY_HANDSEG:-}" "${PY_WILOR:-}" python3; do
      [ -n "$cand" ] && "$cand" -c "import huggingface_hub" >/dev/null 2>&1 && { PY_RUN=$cand; break; }
    done
    [ -n "$PY_RUN" ] || PY_RUN=${PY_FAH:-${PY_HANDSEG:-${PY_WILOR:-python3}}}
    echo "[FAH sam3d] Preparing sam3d configs -> $FAH_SAM3D_OUT ..."
    "$PY_RUN" -c "import sys; sys.path.insert(0, '$FAH_DIR'); from fah.api import download_sam3d; download_sam3d('$FAH_SAM3D_OUT')"
    if [ -s "$MANO_RAW" ] && [ ! -s "$FAH_MANO_OUT/MANO_RIGHT.pkl" ]; then
      echo "[FAH MANO] Converting $MANO_RAW -> pure numpy in $FAH_MANO_OUT ..."
      "$PY_RUN" "$HERE/fah_wrists.py" --prepare-mano "$MANO_RAW" --mano-out "$FAH_MANO_OUT"
    fi
  fi
fi

echo "Done. Run: python check_setup.py"
