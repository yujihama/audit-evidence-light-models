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

## Ledger-v4: 管理簿のセル向けの追加学習(issue #37)
`ocr/commercial_ledger_v4.py` は、3 つの読み手(`g4_clean_qat_int8` / `g3f_clean_lite_p70` / `g3f_clean_lite_p70_int8`)を今の重みから続けて学習します。
学習の手順は `ocr/commercial_crush_v3.py` をそのまま使い、「小さい字・つぶれた字」の行の半分を、`ocr/ledger_synth.py` が作る管理簿のセルの行
(字が切り抜きの高さいっぱいに写る、右端に余白がない、灰色の地、太字、姓と名の間の空白、似た字の並び)に置き換えます。書体は OFL-1.1 / Apache-2.0 の 38 書体だけです。

```bash
# Colab GPU(T4 で約 1 時間。L4 / A100 でも同じ)
git clone --depth 1 https://github.com/yujihama/audit-evidence-light-models.git repo && cd repo/ocr
pip -q install onnx onnxruntime rapidfuzz
python free_fonts.py get /content/fonts_free
FONT_DIR=/content/fonts_free python commercial_ledger_v4.py /content/ledger_v4 --g4-steps 2200 --lite-steps 4200 --lite-qat-steps 2000
# 出力: /content/ledger_v4/{g4_clean_qat_int8,g3f_clean_lite_p70,g3f_clean_lite_p70_int8}/{line_body.onnx,line_head.npz,chars.txt}
# 試走(CPU でも数分): 上のコマンドに --smoke を付ける
```

- `--g4-steps 0` にすると `commercial` の読み手は学習せず、軽い読み手 2 種だけを学習します(T4 で約 35 分)。
- `--icon-share`(既定 0.2)は、知らない絵記号をはさんだ行の割合です。`--icon-mark □` を付けると、絵記号の場所の正解を「□」にします(付けなければ正解に絵記号を入れません)。
- 2026-12-13 に 4 回試した結果(wide 管理簿 905 行、4 帳票 90、Holdout 44、未知アイコンの行内 6 種・単独 3 種)。どれも下がる項目があるので、`ocr/models/` の重みは入れ替えていません。

| 試した学習 | 読み手 | wide 管理簿 | 4 帳票 | Holdout | 未知アイコン(行内 / 単独) |
|---|---|---|---|---|---|
| 今の重み | `commercial` / lite / lite_int8 | 98.90% / 93.37% / 92.93% | 87 / 80 / 79 | 36 / 32 / 33 | 6・3 / 6・3 / 6・3 |
| 2 回目(3 種とも学習、絵記号の行なし) | `commercial` / lite / lite_int8 | 99.23% / 98.23% / 97.90% | 87 / 79 / 81 | 35 / 33 / 32 | 未計測 / 4・3 / 5・3 |
| 3 回目(`--g4-steps 0`、`--icon-share 0.2`) | lite / lite_int8 | 97.68% / 97.13% | 79 / 78 | 35 / 34 | 5・2 / 5・2 |
| 4 回目(3 回目 + `--icon-mark □`) | lite / lite_int8 | 95.80% / 96.13% | 未集計 | 未集計 | 5・2 / 6・2(偽の「■」が増える) |

1 回目は、でたらめなカタカナ語を学習の行に入れたため「アーカイブ → アーカイプ」「口座 → ロ座」の読み誤りが出ました。2 回目からは実在の語だけにしています。

