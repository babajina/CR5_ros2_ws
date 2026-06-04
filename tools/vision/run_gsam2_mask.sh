#!/usr/bin/env bash
set -euo pipefail

# Grounded-SAM2 adapter for the FoundationPose realtime loop.
#
# Input:
#   ${SCENE_DIR}/rgb/000000.png
# Output:
#   ${SCENE_DIR}/masks/000000.png
#
# Override any variable below from the environment, for example:
#   TEXT_PROMPT='cup.' ./tools/vision/run_gsam2_mask.sh

WORKSPACE="${WORKSPACE:-/home/zrx/CR5_ros2_ws}"
FOUNDATIONPOSE_DIR="${FOUNDATIONPOSE_DIR:-/home/zrx/FoundationPose}"
GSAM2_DIR="${GSAM2_DIR:-/home/zrx/Grounded-SAM-2}"
SCENE_DIR="${SCENE_DIR:-${FOUNDATIONPOSE_DIR}/demo_data/cup0}"

IMG_PATH="${IMG_PATH:-${SCENE_DIR}/rgb/000000.png}"
MASK_DST="${MASK_DST:-${SCENE_DIR}/masks/000000.png}"
OUTPUT_DIR="${OUTPUT_DIR:-${GSAM2_DIR}/outputs/cup_foundationpose}"
MASK_SELECT_HELPER="${MASK_SELECT_HELPER:-${WORKSPACE}/tools/vision/select_gsam2_instance_mask.py}"

GSAM2_ENV="${GSAM2_ENV:-gsam2}"
GROUNDING_MODEL="${GROUNDING_MODEL:-IDEA-Research/grounding-dino-tiny}"
TEXT_PROMPT="${TEXT_PROMPT:-white cup.}"
SAM2_CHECKPOINT="${SAM2_CHECKPOINT:-checkpoints/sam2.1_hiera_tiny.pt}"
SAM2_CONFIG="${SAM2_CONFIG:-configs/sam2.1/sam2.1_hiera_t.yaml}"
HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
GSAM2_OFFLINE="${GSAM2_OFFLINE:-1}"
MASK_ERODE_KERNEL="${MASK_ERODE_KERNEL:-1}"
MASK_ERODE_ITERATIONS="${MASK_ERODE_ITERATIONS:-1}"
MASK_SELECT_MODE="${MASK_SELECT_MODE:-center}"
MASK_SELECT_CENTER_X="${MASK_SELECT_CENTER_X:-0.5}"
MASK_SELECT_CENTER_Y="${MASK_SELECT_CENTER_Y:-0.5}"
MASK_SELECT_MIN_AREA="${MASK_SELECT_MIN_AREA:-50}"

if [[ ! -f "${IMG_PATH}" ]]; then
  echo "[gsam2] missing RGB image: ${IMG_PATH}" >&2
  exit 2
fi

if [[ ! -f "${MASK_SELECT_HELPER}" ]]; then
  echo "[gsam2] missing mask selection helper: ${MASK_SELECT_HELPER}" >&2
  exit 2
fi

if ! command -v conda >/dev/null 2>&1; then
  for conda_sh in "${HOME}/miniconda3/etc/profile.d/conda.sh" "${HOME}/anaconda3/etc/profile.d/conda.sh"; do
    if [[ -f "${conda_sh}" ]]; then
      # shellcheck disable=SC1090
      source "${conda_sh}"
      break
    fi
  done
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "[gsam2] conda command not found; set PATH or source conda first" >&2
  exit 3
fi

mkdir -p "${OUTPUT_DIR}" "$(dirname "${MASK_DST}")"
rm -f \
  "${OUTPUT_DIR}"/mask*.png \
  "${OUTPUT_DIR}/selected_mask.png" \
  "${OUTPUT_DIR}/selected_mask_info.json" \
  "${OUTPUT_DIR}/grounded_sam2_hf_model_demo_results.json"

echo "[gsam2] image=${IMG_PATH}"
echo "[gsam2] prompt=${TEXT_PROMPT}"
echo "[gsam2] hf_home=${HF_HOME}"
echo "[gsam2] offline=${GSAM2_OFFLINE}"
echo "[gsam2] mask_select=${MASK_SELECT_MODE}, center=(${MASK_SELECT_CENTER_X}, ${MASK_SELECT_CENTER_Y}), min_area=${MASK_SELECT_MIN_AREA}"

export HF_HOME
if [[ "${GSAM2_OFFLINE}" == "1" ]]; then
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  LOCAL_FILES_ONLY_ARG="--local-files-only"
else
  LOCAL_FILES_ONLY_ARG=""
fi

(
  cd "${GSAM2_DIR}"
  conda run -n "${GSAM2_ENV}" python grounded_sam2_hf_model_demo.py \
    --grounding-model "${GROUNDING_MODEL}" \
    --text-prompt "${TEXT_PROMPT}" \
    --img-path "${IMG_PATH}" \
    --sam2-checkpoint "${SAM2_CHECKPOINT}" \
    --sam2-model-config "${SAM2_CONFIG}" \
    --output-dir "${OUTPUT_DIR}" \
    ${LOCAL_FILES_ONLY_ARG}
)

RESULT_JSON="${OUTPUT_DIR}/grounded_sam2_hf_model_demo_results.json"
SELECTED_MASK="${OUTPUT_DIR}/selected_mask.png"

if [[ ! -f "${RESULT_JSON}" ]]; then
  echo "[gsam2] missing result json: ${RESULT_JSON}" >&2
  exit 4
fi

MASK_SELECT_MODE="${MASK_SELECT_MODE}" \
MASK_SELECT_CENTER_X="${MASK_SELECT_CENTER_X}" \
MASK_SELECT_CENTER_Y="${MASK_SELECT_CENTER_Y}" \
MASK_SELECT_MIN_AREA="${MASK_SELECT_MIN_AREA}" \
  conda run -n "${GSAM2_ENV}" python "${MASK_SELECT_HELPER}" \
    --output-dir "${OUTPUT_DIR}" \
    --result-json "${RESULT_JSON}" \
    --selected-mask "${SELECTED_MASK}" \
    --mode "${MASK_SELECT_MODE}" \
    --center-x "${MASK_SELECT_CENTER_X}" \
    --center-y "${MASK_SELECT_CENTER_Y}" \
    --min-area "${MASK_SELECT_MIN_AREA}" \
    --erode-kernel "${MASK_ERODE_KERNEL}" \
    --erode-iterations "${MASK_ERODE_ITERATIONS}"

SAM_MASK="${SELECTED_MASK}"
if [[ ! -f "${SAM_MASK}" ]]; then
  echo "[gsam2] missing selected mask: ${SAM_MASK}" >&2
  exit 5
fi

if [[ "${MASK_ERODE_KERNEL}" != "0" && "${MASK_ERODE_ITERATIONS}" != "0" ]]; then
  echo "[gsam2] erode mask already applied by selector"
fi

install -m 0644 "${SAM_MASK}" "${MASK_DST}"
echo "[gsam2] mask -> ${MASK_DST}"
