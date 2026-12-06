# Commercial-Clean Full Retraining Pipeline (`colab/`)

Turnkey Colab GPU (T4 / L4 / A100) and local smoke-test pipeline to retrain the entire OCR model suite with **100% commercial-clean lineage**.

## Strict Commercial-Clean Data Policy
- **Open Fonts ONLY**: 38 SIL OFL-1.1 / Apache-2.0 fonts via `ocr/free_fonts.py` (`FONT_DIR`) + 4 SIL OFL-1.1 non-JP script fonts (`NotoSansKR`, `NotoSansSC`, `NotoSansThai`, `NotoSansDevanagari`) for `c2_clean`. Zero Windows/Office fonts.
- **Permissive Real Pools ONLY** (`EXCLUDE_POOLS=u_ir,u_rvl,u_jdoc`):
  - `u_tern` (CC0 1.0), `u_pol` (MIT), `u_kat` (MIT), `u_ptinv` (Apache-2.0), `u_nwpo` (Apache-2.0), `u_cord` (CC BY 4.0), `u_sroie` (CC BY 4.0), `u_cuad` (CC BY 4.0), `u_invjp` (CC BY 4.0), `u_dln` (CDLA-Permissive-1.0, negatives only).
- **External Models (Apache-2.0)**:
  - `PP-OCRv5` server (Apache-2.0, via RapidOCR) for pseudo-labeling permissive pools.
  - Optional `black-forest-labs/FLUX.2-klein-4B` (Apache-2.0) for synthetic hard-page visual style transfer (never using Windows fonts or `imggen/src`/`editj`).
- **Zero Forbidden Sources**: No `u_rvl`, `u_ir`, `u_jdoc`, `wordfreq`/`wordfreq.json`, Windows/Office fonts, corporate IR PDFs, Wikipedia, or `evidence_gpu/imggen/src|editj`.
- **Zero Post-Processing Rules**: All models are trained and calibrated for rule-free inference (`ocr/chk_norule.py` passes).

## Models Trained
| Model | Script | Architecture / Notes |
|---|---|---|
| `d4_clean` | `ocr/commercial_det.py` | From-scratch `DetNet(w=1.0)` line detector |
| `g3f_clean` | `ocr/commercial_line.py train-main` | From-scratch `LineNetClean` (2px stride, dilated `T1d(1,2,4)` context for O/0 & homoglyphs) + sparse `line_body.onnx` |
| `g1_clean` | `ocr/commercial_line.py train-second` | From-scratch `LineNetSecondClean` (4px stride, `full` charset) + sparse `line_body.onnx` |
| `h1_clean` | `ocr/commercial_line.py train-hard` | Hard-degraded specialist initialized from `g3f_clean` + sparse `line_body.onnx` |
| `c2_clean` | `ocr/commercial_check.py` | From-scratch `LineCheck2(w=1.0)` line verifier/orientation/script classifier |
| `s3_clean` / `s3_clean_s1` | `ocr/commercial_seal.py pipeline` | From-scratch `SealCheck(w=3, res=160)` (`s3_clean`) + stage-1 `SealCheck(w=1, res=128)` (`seal_work/s3_stage1/s3.onnx` -> `s3_clean_s1`) with 2-stage permissive-pool negative mining |
| `v4_clean` | `ocr/commercial_ver.py` | Rule-free calibrated `VerNet` router/verifier on `(g3f_clean, g1_clean)` |
| `rel/r2_trees.npz` | `rel/synth_rel.py`, `rel/train_rel.py` | 100% synthetic commercial-clean relevance ranker (500 trees, `TorchHistGBDT`) |

## Using the Commercial-Clean Profile
Once models are in `ocr/models/*_clean*/`, select the entire 100% commercial-clean stack (`det`, `main`, `second`, `hard`, `check`, `ver`, and `seal`) via:
- `OCR_PROFILE=commercial python ocr/demo_app.py` (or `python ocr/demo_app.py --profile commercial` / `python ocr/demo_app.py 8765 commercial`)
- `python ocr/page_pool.py OUT_DIR INPUT... --profile commercial --seal`
- `OcrPlus(..., profile="commercial")` and `SealPlus(..., profile="commercial")`

## Quick Start
- **Google Colab**: Open `colab/retrain_commercial_clean.ipynb` on a T4/L4/A100 GPU runtime and run cells top-to-bottom (or run `bash colab/run_all.sh /content/clean_work`).
- **Local Smoke Test**:
  ```bash
  bash colab/run_all.sh --smoke data/colab_smoke
  # Cross-platform (Windows & Linux):
  python colab/smoke_test.py data/colab_smoke --smoke
  ```
