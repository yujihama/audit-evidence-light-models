#!/usr/bin/env bash
# Turnkey 100% commercial-clean full-retraining pipeline for Colab GPU (or local --smoke test).
# Strictly excludes: u_ir, u_rvl, u_jdoc, wordfreq.json, Windows/Office fonts, Wikipedia, IR PDFs, editj.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OCR="$ROOT/ocr"
PY="${PY:-python3}"

MODE="full"
if [[ "${1:-}" == "--smoke" ]]; then
  MODE="smoke"
  shift
fi

WORK="${1:-$ROOT/data/colab_work}"
DATA_ROOT="${DATA_ROOT:-$WORK/pools}"
TEACH_DIR="${TEACH_DIR:-$WORK/teach}"
OUT_MODELS="${OUT_MODELS:-$WORK/models_clean}"
FONT_DIR="${FONT_DIR:-$ROOT/data/fonts_free}"
OTHER_FONT_DIR="${OTHER_FONT_DIR:-$ROOT/data/fonts_other}"
export FONT_DIR OTHER_FONT_DIR
export EXCLUDE_POOLS="u_ir,u_rvl,u_jdoc"

mkdir -p "$WORK" "$DATA_ROOT" "$TEACH_DIR" "$OUT_MODELS"

echo "=== [0/8] Fetch 38 SIL OFL-1.1 / Apache-2.0 fonts + non-JP script fonts ==="
"$PY" "$OCR/free_fonts.py" get "$FONT_DIR"
"$PY" "$OCR/free_fonts.py" check "$FONT_DIR"
"$PY" -c "
import os, urllib.request
os.makedirs('$OTHER_FONT_DIR', exist_ok=True)
urls = [
    ('ofl/notosanskr/NotoSansKR[wght].ttf', 'NotoSansKR_wght.ttf'),
    ('ofl/notosanssc/NotoSansSC[wght].ttf', 'NotoSansSC_wght.ttf'),
    ('ofl/notosansthai/NotoSansThai[wdth,wght].ttf', 'NotoSansThai.ttf'),
    ('ofl/notosansdevanagari/NotoSansDevanagari[wdth,wght].ttf', 'NotoSansDevanagari.ttf'),
]
for p, fn in urls:
    dst = os.path.join('$OTHER_FONT_DIR', fn)
    if not os.path.exists(dst):
        urllib.request.urlretrieve('https://raw.githubusercontent.com/google/fonts/main/' + p.replace('[','%5B').replace(']','%5D').replace(',','%2C'), dst)
print('OTHER_FONTS_OK')
"

echo "=== [1/8] Prepare permissive real pool cache (EXCLUDE_POOLS=u_ir,u_rvl,u_jdoc) ==="
PREP_PKL="$WORK/prep_clean.pkl"
if [[ ! -f "$PREP_PKL" ]]; then
  if [[ "$MODE" == "full" ]] && [[ ! -d "$DATA_ROOT/u_cord" ]]; then
    "$PY" "$ROOT/colab/fetch_permissive_pools.py" "$DATA_ROOT" "$TEACH_DIR" --label
  fi
  "$PY" "$OCR/commercial_prep.py" "$TEACH_DIR" "$DATA_ROOT" "$PREP_PKL"
fi

if [[ "$MODE" == "smoke" ]]; then
  DET_STEPS=60
  MAIN_STEPS=80
  SEC_STEPS=80
  HARD_STEPS=60
  CHK_STEPS=80
  VER_N=400
  VER_EPOCHS=2
  SEAL_FLAG="--smoke"
  WORKERS=2
  BS_LINE=32
  BS_DET=8
  BS_CHK=32
else
  DET_STEPS=35000
  MAIN_STEPS=60000
  SEC_STEPS=40000
  HARD_STEPS=12000
  CHK_STEPS=24000
  VER_N=120000
  VER_EPOCHS=8
  SEAL_FLAG=""
  WORKERS=8
  BS_LINE=160
  BS_DET=16
  BS_CHK=192
fi

cd "$OCR"

echo "=== [2/8] Train d4_clean (from-scratch commercial-clean line detector + Noise-Anchor) ==="
"$PY" commercial_det.py "$DATA_ROOT" "$PREP_PKL" "$OUT_MODELS/d4_clean" --steps "$DET_STEPS" --anchor-steps "${DET_ANCHOR:-8000}" --batch "$BS_DET" --workers "$WORKERS"

echo "=== [3/8] Train g3f_clean (from-scratch contextual O/0 + homoglyph main reader) ==="
"$PY" commercial_line.py train-main "$DATA_ROOT" "$PREP_PKL" "$OUT_MODELS/g3f_clean" --steps "$MAIN_STEPS" --batch "$BS_LINE" --workers "$WORKERS"

echo "=== [4/8] Train g1_clean (from-scratch 4px-stride second reader) ==="
"$PY" commercial_line.py train-second "$DATA_ROOT" "$PREP_PKL" "$OUT_MODELS/g1_clean" --steps "$SEC_STEPS" --batch "$BS_LINE" --workers "$WORKERS"

echo "=== [5/8] Train h1_clean (commercial-clean hard-degraded reader from g3f_clean) ==="
"$PY" commercial_line.py train-hard "$OUT_MODELS/g3f_clean/line.pt" "$DATA_ROOT" "$PREP_PKL" "$OUT_MODELS/h1_clean" --steps "$HARD_STEPS" --batch "$BS_LINE" --workers "$WORKERS"

echo "=== [6/8] Train c2_clean (from-scratch commercial-clean line checker) ==="
"$PY" commercial_check.py "$DATA_ROOT" "$PREP_PKL" "$OUT_MODELS/c2_clean" --steps "$CHK_STEPS" --batch "$BS_CHK" --workers "$WORKERS"

echo "=== [7/8] Train s3_clean (from-scratch commercial-clean seal verifier) ==="
"$PY" commercial_seal.py pipeline "$DATA_ROOT" "$WORK/seal_work" "$OUT_MODELS/s3_clean" $SEAL_FLAG

echo "=== [8/8] Build rule-free calibration data, train v4_clean, distill p70/p60, & calibrate student verifiers ==="
"$PY" commercial_ver.py build "$OUT_MODELS/g3f_clean/line_body.onnx" "$OUT_MODELS/g1_clean/line_body.onnx" "$PREP_PKL" "$DATA_ROOT" "$WORK/ver_clean" "$VER_N" --workers "$WORKERS"
"$PY" commercial_ver.py train "$WORK/ver_clean" "$OUT_MODELS/g3f_clean/line_body.onnx" "$OUT_MODELS/g1_clean/line_body.onnx" "$OUT_MODELS/v4_clean" --epochs "$VER_EPOCHS"
"$PY" commercial_distill.py "$DATA_ROOT" "$PREP_PKL" "$OUT_MODELS" --g3f-teacher "$OUT_MODELS/g3f_clean" --g1-teacher "$OUT_MODELS/g1_clean" --ratios p70,p60 --steps "${DISTILL_STEPS:-24000}" --batch 192 --workers "$WORKERS"
for RTAG in p70 p60; do
  "$PY" commercial_ver.py build "$OUT_MODELS/g3f_clean_lite_${RTAG}/line_body.onnx" "$OUT_MODELS/g1_clean_lite_${RTAG}/line_body.onnx" "$PREP_PKL" "$DATA_ROOT" "$WORK/ver_clean_${RTAG}" "${VER_LITE_N:-80000}" --workers "$WORKERS"
  "$PY" commercial_ver.py train "$WORK/ver_clean_${RTAG}" "$OUT_MODELS/g3f_clean_lite_${RTAG}/line_body.onnx" "$OUT_MODELS/g1_clean_lite_${RTAG}/line_body.onnx" "$OUT_MODELS/v4_clean_${RTAG}" --epochs "$VER_EPOCHS"
done

echo "=== Verify rule-free invariant & model exports ==="
"$PY" chk_norule.py
"$PY" -c "
import os, numpy as np, cv2
from checks import OcrPlus, SealPlus
ocr = OcrPlus('$OUT_MODELS/g3f_clean/line_body.onnx', '$OUT_MODELS/d4_clean/det.onnx', '$OUT_MODELS/c2_clean/check.onnx', threads=2, second='$OUT_MODELS/g1_clean/line_body.onnx', route=('$OUT_MODELS/v4_clean/ver.onnx', '$OUT_MODELS/h1_clean/line_body.onnx'), profile='audit')
seal = SealPlus('models/s1v4/s1.onnx', 'models/s1v4/s2.onnx', '$OUT_MODELS/s3_clean/s3.onnx', threads=2, profile='audit')
im = cv2.imread('demo_samples/01_print.jpg')
info = {}
lines = ocr(im, info, seal=seal)
print('Smoke inference OK: lines=', len(lines), 'seals=', len(info.get('seals', [])))
"
echo "COLAB_PIPELINE_DONE: $OUT_MODELS"
