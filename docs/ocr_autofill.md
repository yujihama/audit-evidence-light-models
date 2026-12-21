# 自動OCRパイプラインと自動補完・無人仕分け（`print-consensus-4`）

[全体OCR（自動パイプライン）を開く](http://localhost:8765/) · [4ページの見本](../output/pdf/ocr-autofill-samples.pdf) · [起動・期待欄の登録](ocr_demo_assist.md) · [測定結果](ocr_autofill_results.json)

## 画面構成と導線（人間の操作を経ない無人パイプライン）

デモ画面は、人の確認ボタンや手動訂正操作を廃し、**初回OCRから最終確定テキスト生成までを4段階で可視化する無人処理パイプライン**として動作します。

1. **Step 1 初回全体OCR**: ページ全体の検出・認識（表抽出・押印検出を含む）を1回だけ実行します。
2. **Step 2 重要欄抽出・再読**: 日付・金額・番号・口座・短和文・見落とし疑い領域・結合行を原画像から切り出し、複数の商用クリーンモデルで再読・検証します。
3. **Step 3 無人自動仕分け**: 再読結果を機械判定のみで「**自動採用**（最終出力に反映）」「**自動不採用**（初回OCRを維持／追記を見送り）」「**初回一致**」に振り分けます。
4. **Step 4 最終確定出力**: 採用結果だけを適用した最終確定テキストを出力します。

- 既定のタブは **「最終出力」** で、`最終確定テキスト` / `新旧比較（初回 → 最終）` / `初回全体OCRのみ` の3モードを切り替えられます。行をクリックすると原画像の拡大プレビュー（ルーペ）を表示します。
- **「自動仕分け内訳」** は読み取り専用です。各候補の種別、判定理由、モデル一致数、和文判定方式（`6/6両余白一致` / `強制CTC採点`）、CTC最小スコア差・最大NLL、1文字幅・文字縦横比・実効文字高（横潰れガード判定指標）、最低文字信頼度、棄却スコア、PairCheck/ShapeGuardスコアを確認できます。不採用の短和文カードでは、OCR層の **候補格子（Rule-Zero・本文未変更）** と、該当する場合の **参考：別層マスタ照合（本文には未反映）** を別枠で表示します。
- ページ上部の **「仕分けJSONを保存」** で全ページの確定本文（`final_text` / `final_text_rule_zero: true`）・別層の参考マスタ照合一覧（`advisory_master_references`）・候補格子・判定理由・スコアをJSON形式でダウンロードできます。「最終テキストをコピー」「最終テキストを保存」も表示中の確定出力と同じ Rule-Zero 検証済み本文を出力します。
- **「自動補完・自動仕分け」** スイッチ（既定オン）を切ると再読・仕分けを省いた初回全体OCRのみを実行します。手動で任意の範囲を指定したい場合はナビゲーションの **「手動・指定欄ツール」**（`/fields`）を使います。

### 手元で確かめる見本

Windows・`commercial_int8`・CPU での挙動（開発用見本のため独立評価には含めません）。

| 見本 | 初回全体OCR | 自動仕分け結果 |
|---|---|---|
| 振込台帳（FAX）の5行目 | `2033.0927` | **自動採用**: `2033.09.27`（`date_marks`） |
| 同じ台帳の6行目・番号 | `Y-1524600` | **自動採用**: `VY-1524600`（`missing_character`・列の裏付けあり） |
| 同じ台帳の6行目・金額 | `-6,281.436.25` | **自動採用**: `-6,281,436.25`（`amount_group`・負号保持） |
| 申請書・見落とし | （行なし） | **自動採用**: `2026.08.18`（`missing_add`） |
| 申請書・誤読 | `円4` | **自動不採用**: `2021-06-24`（ハイフン字形 PairCheck スコア `0.77 < 0.88`） |

## 判定の根拠（`print-consensus-4`）

判定ロジックは [demo_autofill.py](../ocr/demo_autofill.py) とブラウザ側検証 [demo_output.mjs](../ocr/demo_output.mjs) に実装されています。**Rule-Zero を維持**し（`read.fixes == []`、`chk_norule.py` 全項目OK）、辞書・正規表現による文字列の強制書き換えは一切行いません。

### 使用する商用クリーン固定モデル

- 初回再読2モデル: `field_distilled` / `field_crops`（`Regions` 経由、照度補正ビュー）
- 追加照合2モデル: `field_clean/field.onnx` / `field_clean/verify.onnx`（`COMPACT_SHA` 検証、`field_audit.vision.prepare` 生画素 `ink_u`）
- 字形・構造ガード: `field_distilled/marks.onnx`（`ShapeGuard`）、`field_distilled/pairs.onnx`（`PairCheck`、`ink_u` 上のパッチで `0/O`・`1/I`・`,/.`・`+/-` を識別）
- 符号消失プローブ（無符号金額）: `field_clean/stroke.onnx` + `phase.onnx` + `scan.json`
- 行検証・和文検証: `line_print_only`（`checked_read`）、短和文向けに `line_paper_clean` および `h1_clean`
  - **高速一致パス（`consensus_fast`）**: 全3モデル×狭・広2余白の6/6完全一致かつ、全モデル `min >= 0.96` または劣化紙面2モデル `paper`/`hard` が `>= 0.975` かつ `print` が `min >= 0.88`・`max >= 0.92` のとき、強制CTCを省略して即時採用。
  - **強制CTCフォールバック（`ctc_forced`・案1組み込み＋横潰れガード）**: 上記高速パスを通らなかった**不一致・低確信の単独短和文欄のみ**を対象に、3モデル×2余白で候補集合（6ビューの貪欲出力・`■`を含まない原文・ピーク第2候補の1文字置換）の厳密なCTC前向き対数尤度を計算（C++ `head_sess`＋候補文字サブセット列 Gemm）。`item["candidate"]` が全3モデルで第1位・最小スコア差 **`>= 2.0`**・最大NLL **`<= 1.0`** のときのみ採用。さらに **`ctc_forced` 経路限定**で、外周罫線除去後の画素量による横潰れ・文字幅不足ガード（`effective_rows >= 12`、`char_width >= 13.5 px`、かつ `char_width < 16.0 px` のときは `char_aspect >= 0.78`）を課し、極端に横潰れした切り出しを自動不採用（`consensus_fast` や英数字ゲートは未変更）。通貨記号 `¥`/`￥` や類似和文ペアのみの差分も引き続き自動不採用。
  - **候補格子と別層参考マスタ（案5・Rule-Zero維持）**: 上記でも未確定（自動不採用）となった短和文欄では、本文（`assist.text` / `auto_value`）を一切書き換えず、OCR層出力として `visual_lattice`（例: `新{聞|閲}図書費`）と `visual_candidates`（画素側確率 `p_vis >= 0.05`）を付与。外部参考語彙 [jp_advisory_master.json](../ocr/jp_advisory_master.json) と1件だけ一致し `p_vis >= 0.20` の場合は `master_reference`（`applied_to_text: false`）として別枠に記録し、画面および `仕分けJSON`（`advisory_master_references`）でも確定本文（`final_text_rule_zero: true`）と明確に分離表示。

### 対応する4種類の自動反映アクション

| アクション | 内容 | 主な安全条件 |
|---|---|---|
| `single_replace` | 単一行の置換 | 押印重複・再読候補の不明文字（`partial=True`）・競合なし。初回読みのみ `■` 等の不明文字を含む場合は、英数字は4モデル全一致（`min >= 0.90`）＋`ShapeGuard`＋`PairCheck`（金額先頭の不明文字は負号消失ガードで無符号化を拒否）、短和文は上記3モデル×2余白一致を通過した場合のみ採用 |
| `fragment_replace` | 複数断片行の統合置換 | 全断片行の排他所有・`source` 完全一致・追加モデル/字形検証通過 |
| `spanning_split` | 結合行の複数欄分割 | 全分割片（`pieces`）が個別検証（英数字は `PairCheck` 含む、和文片は2モデル両余白一致）を通過 |
| `missing_add` | 未検出欄の追記 | `origin` が `label` / `column` / `cell` / `expected` に限定、既存行・他追記・押印枠と非重複、白紙/残差ノイズを除外 |

### 前処理と境界条件の修正

- `ocr/demo_regions.py`: 近接行を覆わない範囲で適応的に余白を広げる `_safe_pad_rect` を導入。
- `ocr/demo_columns.py`: `leading_mark` を隣接値のピークに応じた適応閾値に調整し、薄い負号を検出。
- `ocr/demo_autofill.py`: 端欠け拡張（`ex_box`）は `meta0["edge"] == True` かつ拡張後 `meta_e["edge"] == False` の場合のみ適用し、表罫線の巻き込みを防止。二値画像の無符号金額は無条件で自動不採用（`-` で始まる有符号金額は許可）。`missing_character` は二値画像では同一列の他2件以上かつ2/3以上の書式・桁数一致を必須化、非二値でも2件以上見えていれば2/3以上の整合を要求。

## 独立データでの検証（横潰れガード導入後の再計測: 3,200枚＋表オン280枚、および短和文800枚追加検証）

未使用のシード（`928104111..928104115`）で生成した重複なし合成帳票 **3,200枚（重要欄114,040件・全欄117,000件・空欄対照1,800件）** と、`blind` 280枚に対する表オン別集計を、横潰れガード導入後のコードで再実行しました（コード・閾値・ガード基準の変更なし）。生データは [ocr_autofill_results.json](ocr_autofill_results.json) に保存しています。診断専用48枚（`audit_holdout_20261219`）は一切参照していません。

### ガード導入前 vs 導入後の比較（3,200枚・`auto`）

| 区分 | 自動採用数（前 → 後） | 内訳 | 誤採用 / 悪化（前 → 後） | 誤採用率 [95% CI] | ガードによる不採用 |
|---|---:|---|---|---|---:|
| 和文高速パス `consensus_fast`（未変更） | 346 → **346** | 採点欄62・見出し284（全件一致） | **0 → 0** | **0.000% [0.000–1.060%]** | — |
| **案1 `ctc_forced`（横潰れガード対象）** | 594 → **594** | 採点欄27・見出し567（全件一致※） | **0 → 0** | **0.000% [0.000–0.619%]** | **0件**（正当採用減少 **0件**） |
| 英数字ゲート（5ルール計・未変更） | 1,176 → **1,176** | `corrected` 1,161, `still_wrong` 10, `regressed` 5 | `regressed` 5 / `still_wrong` 10（完全一致） | `regressed`: 0.425% [0.138–0.989%] / 計 1.276% [0.715–2.095%] | — |
| **全体（重複なし3,200枚）** | 2,116 → **2,116** | `corrected` 1,250, `unscored` 851, `still_wrong` 10, `regressed` 5 | `regressed` 5 / `still_wrong` 10（完全一致） | 採点欄 `regressed`: **0.395% [0.128–0.920%]** / 全体(見出し含) **0.709% [0.397–1.167%]** | **0件** |

- **完全一致確認**: `consensus_fast`（346件）および英数字ゲート5種（`verified_value` 987 / `amount_group` 81 / `date_marks` 51 / `spanning_split` 35 / `missing_character` 22）は、全スイート・全アーム（`review` / `auto` / `declared`）でガード導入前と1件の差異もなく一致しました。
- **`ctc_forced` の横潰れガード該当件数**: 3,200枚＋`with-table` 280枚の全採用候補のうち、ガードのみで新たに不採用となった件数（`blocked_by_squash == True`）は **0件**（正当採用の減少 0件）。採用された594件の最小 `char_width` は `16.714 px`（`blind-0018.png` `水道橋部賃借料`）、最小 `effective_rows` は `16 px` でした。なお `char_width >= 16.0 px` の大フォント見出し（`char_aspect` 最小 `0.626`, `char_width=29.4 px` 等）も仕様どおり維持されました。別途、既にCTC基準外（`models_agreed=2`, `ctc_min_margin=-4.3723`）で不採用となる候補1件（`voucher-0111.png` `■口支店管償料 → 酉口支店賃借料`, `char_width=12.857 px`）のみ `squashed=True`（`blocked_by_squash=False`）でした。
- **期待欄定義あり（`declared`）条件**: `ctc_forced` は導入前後とも **587件・誤採用0件（0.000% [0.000–0.626%]）**、`consensus_fast` は 358件、全体 `97,034 / 114,040`（`+1,204 / -6`、`corrected` 1,271, `unscored` 850, `still_wrong` 8, `regressed` 6）で完全一致。
- ※見出し等 `unscored` のうち自動文字列不一致となった7件（`ctc_forced` 3件: `振込先北■通信費→振込先北町通信費` / `件金録→照合明細` / `件→照合明細`、`consensus_fast` 4件: `確認票男→確認票`×2 / `確認票■→確認票` / `件目:B→照合明細`）はいずれも正解であることを確認済みです。
- **処理時間増分（参考: ガード導入前単体ベンチ比）**: 3,200枚平均経過時間差（`auto - review`）は `+20.28 ms` → **`+19.45 ms`**（中央値 `+16.94` → `+16.60 ms`、CPU時間差 `+27.36` → `+27.27 ms`）。200枚（`blind` 100枚＋`dense` 100枚）の交互ペアA/B計測では、案1・案5の現行ゲート比 `+4.90 ms/P`（中央値 `+2.65 ms`）でした。
- **旧版比**: 旧 `print-consensus-3`（3,200枚）の重要欄誤り修正率 **0.742%** に対し、新 `print-consensus-4`（3,200枚）は **6.521%**（**+1,192 / -5**、`18,204` 誤り中・約 **8.8倍**）、全欄（`all_fields`・短和文含む）では **6.799%**（**+1,285 / -5**）。空欄対照 `blank_text` は `review`・`auto` とも `2/1,800`（自動追記による誤記入 **0件**）。

### スイート別結果（`commercial_int8`・CPU・3,200枚＋表オン280枚、ガード導入前 → 後）

| 試験 | 枚数 | 重要欄 | `review` 完全一致 | `auto` 完全一致（前→後） | 改善 / 悪化 | `still_wrong` | 誤り修正率 | `auto` 平均時間（前→後） | `auto - review`（前→後） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `blind`（台帳） | 280 | 6,440 | 5,735 | 5,803 → **5,803** | +68 / 0 | 0 | 9.65% | 270.91 → 282.31 ms | +13.90 → +14.66 ms |
| `voucher`（申請書） | 160 | 1,120 | 968 | 986 → **986** | +18 / 0 | 0 | 11.84% | 226.70 → 227.12 ms | +12.58 → +12.77 ms |
| `transfer`（上下別列順） | 160 | 3,680 | 3,295 | 3,332 → **3,332** | +37 / 0 | 0 | 9.61% | 289.35 → 288.47 ms | +18.74 → +17.60 ms |
| `dense`（数字中心明細） | 1,400 | 56,000 | 50,736 | 51,288 → **51,288** | +552 / 0 | 2 | 10.49% | 328.45 → 312.15 ms | +18.32 → +16.88 ms |
| `boundary`（逆境文字・書式） | 1,200 | 46,800 | 35,102 | 35,614 → **35,614** | +517 / 5 | 8 | 4.38% | 353.35 → 346.44 ms | +25.28 → +24.70 ms |
| **合計（重複なし）** | **3,200** | **114,040** | **95,836 (84.037%)** | **97,023 → 97,023 (85.078%)** | **+1,192 / 5** | **10** | **6.52%** | **325.71 → 316.96 ms** | **+20.28 → +19.45 ms** |
| `with-table`（`blind` 表オン・別集計） | 280 | 6,440 | 5,718 | 5,781 → **5,781** | +63 / 0 | 0 | 8.73% | 450.68 → 454.90 ms | +11.15 → +14.20 ms |

- 主帳票（`main_forms` 440枚: `blind` + `voucher`）: 重要欄 `6,703 → 6,789 / 7,560`（+86 / 0、修正率 **10.035%**）、全欄 `8,293 → 8,445 / 9,560`（+152 / 0、修正率 **11.997%**）、平均 `248.27 → 262.24 ms`（導入前 `241.42 → 254.83 ms`、`auto - review`: `+13.42 → +13.97 ms`）。
- `all_unique` 編集内訳（`auto`）: `corrected` 1,250, `unscored` 851, `still_wrong` 10, `regressed` 5（`declared`: `corrected` 1,271, `unscored` 850, `still_wrong` 8, `regressed` 6、平均 `321.56 ms`）。
- `all_unique` ルール別内訳（`auto`）: `verified_value` 987（corrected 972, still_wrong 10, regressed 5）、`verified_jp` 940（`consensus_fast` 346 + `ctc_forced` 594、全件正当）、`amount_group` 81、`date_marks` 51、`spanning_split` 35、`missing_character` 22（左記4種は全件 corrected）。

### 記録された誤採用・悪化事例の全件開示（閾値変更なし）

通常帳票（`blind`, `voucher`, `transfer`, `with-table`）では **`regressed=0, still_wrong=0`** でした。`dense`（1,400枚）および逆境 `boundary`（1,200枚）で記録された全15件（`declared` 追加1件含む計16件）は、すべて既存の英数字ゲート（`verified_value`）に起因し、案1（`ctc_forced`）による誤採用は **0件** です。

#### `regressed`（正解を壊した事例: `auto` 5件、`declared` 追加1件）

| スイート | ファイル / 欄 | 条件 | 変換前 → 変換後（正解） | `min_peak` / `pair_min` | 原因 |
|---|---|---|---|---:|---|
| `boundary` | `boundary-0362.png` `r7c1` (`id`) | `fax`, 0° | `AR/O225492` → `AR/0225492` (`AR/O225492`) | 0.977 / 0.974 | 逆境IDの英字 `O` を全4モデル＋PairCheckが数字 `0` と誤認 |
| `boundary` | `boundary-0452.png` `r5c4` (`id`) | `fax`, 270° | `AR/O827876` → `AR/0827876` (`AR/O827876`) | 0.980 / 0.999 | 同上（`AR/O...` → `AR/0...`） |
| `boundary` | `boundary-0563.png` `r6c1` (`id`) | `small`, 0° | `AR/O137401` → `AR/0137401` (`AR/O137401`) | 0.879 / 0.946 | 同上（`AR/O...` → `AR/0...`） |
| `boundary` | `boundary-0837.png` `r4c4` (`id`) | `fax`, 0° | `AR/O905757` → `AR/0905757` (`AR/O905757`) | 0.945 / 0.968 | 同上（`AR/O...` → `AR/0...`） |
| `boundary` | `boundary-1188.png` `r5c3` (`id`) | `small`, 270° | `AR/O841309` → `AR/0841309` (`AR/O841309`) | 0.979 / 0.973 | 同上（`AR/O...` → `AR/0...`） |
| `boundary` (`declared`のみ) | `boundary-0104.png` `r1c1` (`id`) | `shadow`, 0° | `AR/O196400` → `AR/0196400` (`AR/O196400`) | 0.877 / 0.982 | 同上（`AR/O...` → `AR/0...`） |

#### `still_wrong`（誤→誤: `auto` 10件）

| スイート | ファイル / 欄 | 条件 | 変換前 → 変換後（正解） | 内訳 |
|---|---|---|---|---|
| `dense` | `dense-0817.png` `r8c2` (`account`) | `fax`, 90° | `27908030` → `27908036` (`27908086`) | 末尾 `0→6` は正解、隣桁 `3/8` のFAX潰れが未解消 |
| `dense` | `dense-0842.png` `r6c1` (`id`) | `fax`, 0° | `BF/743729)` → `BF/7437291` (`BE/7437291`) | `)→1` は正解、`F/E` のFAX欠けが未解消 |
| `boundary` | `boundary-0157.png` `r2c4` (`id`) | `fax`, 0° | `VY-359117D` → `VY-3391170` (`VY-339117O`) | `5→3` は正解、末尾 `O/0` が未解消 |
| `boundary` | `boundary-0402.png` `r6c4` (`account`) | `fax`, 0° | `1/638641` → `17638641` (`-17638641`) | `/→7` は正解、二値FAXで口座欄の負号消失 |
| `boundary` | `boundary-0717.png` `r2c4` (`id`) | `fax`, 0° | `YY-9359470` → `VY-9359470` (`VY-935947O`) | `Y→V` は正解、末尾 `O/0` が未解消 |
| `boundary` | `boundary-0717.png` `r6c4` (`id`) | `fax`, 0° | `:KO-725300` → `:K0-725300` (`K0-725300`) | 罫線由来先頭 `:` が未除去、`O→0` は正解 |
| `boundary` | `boundary-0907.png` `r5c1` (`account`) | `fax`, 0° | `5854(04.35` → `53540435` (`-53540435`) | 数字・記号修正は正解、二値FAXで口座欄の負号消失 |
| `boundary` | `boundary-0992.png` `r8c3` (`account`) | `fax`, 0° | `79051320` → `79051328` (`-79051328`) | `0→8` は正解、二値FAXで口座欄の負号消失 |
| `boundary` | `boundary-1067.png` `r6c3` (`id`) | `fax`, 0° | `AR/0658118` → `AR/0658110` (`AR/O658110`) | `8→0` は正解、`O/0` が未解消 |
| `boundary` | `boundary-1087.png` `r6c2` (`date`) | `fax`, 0° | `202Z-04-01` → `2022-04-01` (`2022-04-O1`) | `Z→2` は正解、逆境日付の `O/0` が未解消 |

### 短和文ストレステスト（新規シード800枚・未知書体/未知劣化/原本誤植混在）

3,200枚構成では `dense`/`boundary` が英数字中心のため、追加で未使用シード `9510401` の短和文特化 **800枚（400文書・12,800欄・誤り/未確定3,687件、うち未知書体50%・未知劣化3種・OOV 2,085欄・原本1文字誤植1,278欄）** を本番 `demo_app.run` で検証しました（結果は `output/jp_triage_exp/stress_800p_prod.json`）。

| 方式 | 採用数 | 正解 | 誤採用 | 誤採用率 [95% CI] | 内訳 |
|---|---:|---:|---:|---|---|
| 和文高速パス (`consensus_fast`) | 446 | 446 | 0 | 0.000% [0.000–0.824%] | 誤植上書 0 / OOV誤 0 |
| **案1 `ctc_forced`（増分）** | **367** | **366** | **1** | **0.272% [0.007–1.509%]** | 誤植上書 1 / OOV誤 0 |
| 合計 | 813 | 812 | 1 | 0.123% [0.003–0.683%] | 採用数 **+82%** |

- **案1 `ctc_forced` の誤採用1件（透明開示・ガード導入前の記録）**:
  - `eval-doc138_p1.png`（`MPLUS1Code_wght.ttf`、未知劣化 `squash_extreme_jpeg`、`PRINTED_TYPO`）: **`監視遷用費` → `監視遵用費`（正解: `監視連用費`）**、`ctc_min_margin=3.0092`, `ctc_max_nll=0.0545`, `min_peak=0.9060`。極端な横潰れ＋JPEG圧縮下でしんにょう漢字の細線が潰れ、全3モデルがマスタ語（`監視運用費`）ではなく別のしんにょう誤字 `遵` に高スコア差で一致した事象です。

#### 横潰れガード導入後の新規未使用シード検証（`seed=9720501`・800枚）

上記の誤採用（`seed=9510401`）と3,200枚回帰シード（`928104111..928104115`）を一切参照せず、学習/調整用フォントのみによる専用調整シード（`9600101`, `9600202`, `9600303`, `9600404`）で罫線除去後の画素量ガード（`effective_rows >= 12`、`char_width >= 13.5 px`、`char_width < 16.0 px` 時は `char_aspect >= 0.78`）を決定しました。さらに別の完全未使用シード **`9720501`（400文書・800枚・12,800欄・誤り/未確定3,716件）** で評価した結果は次のとおりです（生データは [stress_800p_guarded.json](../output/jp_triage_exp/stress_800p_guarded.json)）。

| 方式 | 採用数 | 正解 | 誤採用 | 誤採用率 [95% CI] | ガードによる正当採用の減少 |
|---|---:|---:|---:|---|---:|
| 和文高速パス (`consensus_fast`・未変更) | 480 | 480 | 0 | 0.000% [0.000–0.766%] | 0 |
| `ctc_forced`（ガードなし） | 311 | 310 | 1 | 0.322% [0.008–1.778%] | — |
| **`ctc_forced`（ガードあり）** | **244** | **244** | **0** | **0.000% [0.000–1.500%]** | **-66件**（`squash_h` 28, `squash_extreme_jpeg` 23, `print` 5, `small` 4, `copy` 3, `shadow` 3） |
| 合計（ガードなし → あり） | 791 → **724** | 790 → **724** | 1 → **0** | 0.126% → **0.000% [0.000–0.508%]** | -66件 |

- **ガードが止めた新規シード上の誤採用（1件）**: `eval-doc126_p1.png`（`ZenKakuGothicNew-Regular.ttf`, `squash_extreme_jpeg`, `master`）`千業金庫 → 千業倉庫`（正解: `千葉倉庫`）、`ctc_min_margin=2.1408`, `ctc_max_nll=0.1422`, `char_width=11.5 px`, `char_aspect=0.767`, `effective_rows=15`。残存誤採用は **0件**（閾値の事後調整なし）。
- **旧誤採用 `eval-doc138_p1.png`（`seed=9510401`・確認専用）**: ガードにより自動不採用となることを確認（`char_width=11.2 px`, `char_aspect=0.80`, `effective_rows=14`, 判定理由: `横潰れ・文字幅不足(1文字幅11.2px・縦横比0.80・実効高14px)のため強制CTC採用の対象外`）。
- **処理時間増分（`seed=9720501` 先頭200枚・3条件交互ペア計測）**: ガードなし `367.47 ms/P` → ガードあり **`367.69 ms/P`（壁時計 `+0.22 ms/P`、中央値 `+0.85 ms/P`、CPU時間差 `-6.33 ms/P`）** と実質ゼロ。なお短和文が1枚あたり16欄・高劣化率で並ぶ同ストレス条件では、`consensus_fast` のみ（`271.26 ms/P`）比で `+96.43 ms/P` でした（通常の `blind`＋`dense` 200枚では既報の `+4.90 ms/P`）。

### 実行環境と制限事項

- 環境: Windows / Intel64 Family 6 Model 151（8物理コア・16論理コア）/ Python 3.13.12 / OpenCV 4.13.0 / ONNX Runtime 1.20.1。ガード導入後3,200枚平均経過時間差（`auto - review`）は +19.45 ms（中央値 +16.60 ms）、平均CPU時間差 +27.27 ms、平均CPU使用率 14.63%（導入前: +20.28 ms / 中央値 +16.94 ms / CPU +27.36 ms / 14.72%）。
- **制約**: 上記の数値は合成帳票ベンチマーク（同一生成器系・OFLフォント群）での結果であり、実スキャン証憑・手書き・極端な歪み・外部ベンチマークでの正答率や安全性を保証するものではありません。`ocr/models/` 配下の学習済み重みおよび `ocr/field_audit/*.lock.json` は変更していません。

## APIと保存

- 既定のHTTP処理（`/run`, `/batch`）は `assist=1`・`auto_apply=1` で動作し、無人自動仕分け後の本文を `assist.text`、採用件数を `assist.auto_applied`、仕分け内訳を `assist.triage_counts`（`adopted`, `matched`, `rejected`）に返します。各要素には `triage`・`triage_label`・`triage_reason` が付与されます。
- 自動反映を止めたい場合のみ `/run?auto_apply=0` や `/batch` の `"auto_apply": false` を指定します。再読全体を省くには `assist=0` または `"assist": false` を指定します。
- ブラウザ側でも [demo_output.mjs](../ocr/demo_output.mjs) が `print-consensus-4` の証拠・対象行・件数・スコアを検証し、不整合がある場合は自動採用を破棄して初回読みを保持します。

## 再現手順

```powershell
# デモ起動
python ocr/demo_app.py --port 8765 --profile commercial_int8 --enable-table

# 自動試験（要 FONT_DIR）
node --test ocr/test_demo_output.mjs
Push-Location ocr
python chk_norule.py
python -m unittest -q test_demo_assist test_demo_autofill test_demo_fields test_field_audit test_field_distill test_field_rescan test_field_spacing test_field_lens
python eval_holdout_audit.py --profile commercial
Pop-Location
python tools/ocr_assist_smoke.py --inventory
python tools/ocr_assist_smoke.py --port 8765
```

独立評価のシード: `blind=928104111 (280)`, `voucher=928104112 (160)`, `transfer=928104113 (160)`, `dense=928104114 (1400)`, `boundary=928104115 (1200)`（および短和文検証: ガード前 `seed=9510401`, 800枚 / ガード調整専用 `seeds=9600101..9600404` / ガード後新規評価 `seed=9720501`, 800枚）。`ocr_assist_cases.py` / `ocr_assist_transfer.py` / `ocr_autofill_cases.py` で生成し、`ocr_assist_bench.py --verify-edits --rounds 1` → `ocr_assist_exports.mjs` → `ocr_autofill_score.py` → `ocr_autofill_report.py` で再集計できます。
