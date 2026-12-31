# 重要欄の追加学習・再測定

利用手順は [台帳照合](ocr_field_audit.md)、採用判断は [独立評価](ocr_field_evaluation.md)、素材の管理は [データの出所](data_sources.md) を参照する。

ここで説明するのは `field_clean` と従来の確認モデル。これらを元に紙の影、薄い文字、再印刷などで学習を続けた版は [追加学習と蒸留](ocr_field_distill.md) を参照。

## 学習と分割

学習の入力は許可リストの書体で描いた合成画像と、合成帳票を商用向けの既存OCRで処理したときの特徴量。元の診断用48枚を読み込む処理はない。専用読取器と表抽出器は初期化した重みから学習した。推論と速度測定はCPUだけで実施した。読取器と表抽出器の学習にはGPUを使い、細線の検査と項目リスク予測の学習にはCPUを使った。

| 分割名 | 帳票形式 | 画像 | 期待欄 | 使い道 |
|---|---|---:|---:|---|
| risk | T00〜05 | 896 | 32,864 | 誤読・脱落予測の学習 |
| calibrate | T06〜08 | 256 | 9,912 | 候補の確率較正と文字数範囲 |
| tune | T09〜11 | 160 | 6,392 | モデルと採用閾値の選択、動作例 |
| test | T12〜15 | 320 | 12,160 | 初回評価。鮮明・FAX風各160枚 |
| stress | T16〜19 | 32 | 1,280 | 強い劣化、必須空欄、反復、記号、遮蔽など |
| novel | T20〜21 | 68 | 2,890 | 自動採用対象のIDに未知記号・既知記号を対で挿入 |
| confirm | T22〜25 | 512 | 19,456 | 二次検査の独立評価。鮮明・FAX風各256枚 |
| unseen | T26〜29 | 128 | 6,080 | 新たな16記号を1,024欄に挿入。既知文字の対照1,024欄 |
| markdev | T30〜32 | 96 | 4,640 | 字形モデルの選択。調整用12記号と既知文字の対照を各768欄 |

同一原票の鮮明版とFAX風は同じ分割に置く。系列・欄順・行間隔・乱数種を分割し、全画像のSHA-256重複を検査する。書体や合成方法は共通する。未知の企業書式や未使用書体について独立性を保証する試験ではない。実運用では、取引先、帳票系列、取り込み機器、同一原票の再スキャンを考慮して分割し直す。

- 読取器は合成した欄を鮮明版と劣化版の対で学ぶ。16,000ステップの後、印刷サイズで描画した対を増やして8,000ステップを追加した。各64入力。学習時に一部を意図的に空欄・遮蔽・不明記号にし、明示的な遮蔽では文字列・文字数の正解を強制しない。副出力は中心密度と棄却で、CTCの出力長を入力しない。
- 文字密度の積分と正解長の誤差から95％分位に基づく幅を求める。較正時の幅の最小値は0.5文字。複数の再読では最小〜最大を含む整数範囲に広げる。標本外での被覆保証はない。
- 細線の検査には、先頭の負号を隠して残りの金額だけを入力する。1位置で測った消失と、7通りの位置の消失割合を別モデルで学習する。二値の画像で符号が読めないとき、単一位置の予測が0.05以上、または複数位置の予測が0.02以上で保留する。負号は足さない。
- 誤りと脱落の正解は別に作る。一般OCRと画像由来の候補それぞれについて、最小確信度、次点との差、候補一致、文字数、端や内部の未説明インク、劣化状態などを使う。実際のIDや帳票番号は特徴量に入れない。隠れ層24・12のネットワークを5回、各54エポック学習し、平均ロジットを別々に較正した。
- 採用スコアは誤りと脱落の予測値の和。元の最低確信度が0.90以上で別候補に変える場合は2倍する。各種の保留条件を通った候補から、調整用で採用誤り率0.3％以下、脱落・金額の誤採用0件、スコア0.10以下となる最大件数の閾値を選ぶ。これは確率の和を順位に利用する方法で、スコアそのものは確率ではない。再スコア用の温度1.0、重み0.10とは別の設定。
- 小型の欄読取器も同じ合成系で初期化から別に学習した。調整用で単独使用時の採用率はINT8版82.09％、標準版82.70％だった。主読取器には大きい方を使い、小型版は `--recheck` 時に検出位置の競合を確認する用途に限定する。両者は学習素材の作り方を共有しているので、誤りが統計的に独立とは仮定しない。
- 未知字形の棄却器は正解文字を入力せず、欄の画像だけを使う。初回は110種の対象外文字で18,000ステップ、拡張版は同じ110種に加え、許可書体のうち10書体以上にある863字と、短い線を足した合成字形で26,000ステップ学習した。各バッチ64入力。追加文字の抽出では書体ごとに予約済み文字と同じグリフを指す符号位置も除く。元々似ている字や、FAXで区別がなくなる字には限界がある。
- `novel` の17種、`unseen` の16種、`markdev` の12種を分離し、いずれも字形検査器の重みの学習から除外した。`markdev` の12種のみモデルの選択に使用した。2倍率で得た最大スコアの幾何平均を使い、`calibrate` の対象内9,656欄を二値画像とそれ以外に分け、各4,828欄の99.5％分位と0.20の大きい方を閾値にした。割り当てた検出の文字列と採用候補が異なる場合は上限を0.50にする。検査の結果で候補を改変しない。[候補選択の記録](ocr_field_selection.json) に初回・拡張版と採用設定を収録した。
- 初回評価の後に二次検査を追加した。新しい分割の帳票形式・乱数種・目的は推論前に固定した。二次検査の開発には従来の学習・較正・調整用分割を使用した。試験用の出力で重みや閾値を更新しない。初回評価と二次検査の比較には同じ `confirm` を使い、`test` との成績差から追加効果を計算しない。

## 同梱の重みで再測定する

Linux / WSL を想定。`ocr` から実行する。Pythonの基本依存に加え、`pillow`、`fonttools`、`regex` を用意する。再学習には `torch`、`onnx` も必要。使った版は評価記録にある。書体のファイル名・出所・SHA-256 は [fonts.json](../ocr/models/field_clean/fonts.json) で確認できる。書体の自動ダウンロードや別書体への代替は行わない。

```bash
set -euo pipefail
export FONT_DIR=/absolute/path/to/verified/fonts_free
export ORT_DYLIB_PATH=/absolute/path/to/libonnxruntime.so
export LD_LIBRARY_PATH="$(dirname "$ORT_DYLIB_PATH"):${LD_LIBRARY_PATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset OCR_SMART_SKIP OCR_FULL_INT8 OCR_EVIDENCE
WORK=$(mktemp -d)
BIN=$(realpath ../rust/target/release/ocr-rs)
python -m field_audit.verify --fonts
for s in risk calibrate tune test stress novel confirm unseen markdev
do
  python -m field_audit.corpus "$WORK/$s" "$s"
done
python -m field_audit.verify --corpus "$WORK" --fonts --rust-bin "$BIN"
taskset 0x55 python -m field_audit.experiment "$WORK" "$WORK/results" --rust-bin "$BIN"
taskset 0x55 python -m field_audit.experiment "$WORK" "$WORK/confirmation" --rust-bin "$BIN" --confirm
python ../tools/ocr_field_summary.py "$WORK/results" "$WORK/test_summary.json"
python ../tools/ocr_field_summary.py "$WORK/confirmation" "$WORK/confirm_summary.json"
python ../tools/ocr_field_effects.py "$WORK" "$WORK/confirmation" "$WORK/paired_effects.json"
python ../tools/ocr_field_errors.py "$WORK" "$WORK/confirmation" "$WORK/errors.html"
(cd .. && python -m tools.ocr_field_signs "$WORK" "$WORK/confirmation" "$WORK/signs.json")
```

`0x55` は今回のWSLで別コアに対応するCPU番号0、2、4、6。別環境ではCPU配置に合わせる。Rustは [利用手順](ocr_field_audit.md) のコマンドでビルドする。旧版の実行ファイルと対応する旧版のOCRディレクトリを保存している場合のみ、各 `experiment` コマンドに `--legacy-bin /path/to/old/ocr-rs --legacy-ocr /path/to/old/ocr` を追加する。旧版は今回の変更前の作業ツリーから採取した。コミットIDだけで同じ状態を再現できるとは限らない。

`experiment` は評価の前に重み、実行コード、分割ハッシュ、CPUの割当を固定し、順に実行する。完了時に再照合する。中断から再開する場合は同じ設定で `--resume` を付ける。データ生成時にはフォント描画・PNG圧縮等の版差でハッシュが変わる可能性がある。変更された画像を元の評価と混ぜない。

`--confirm` では通常帳票の評価用に `confirm` を使用し、未知記号用に `unseen` を追加する。`plain1` は同じ表・欄モデルで二次検査を無効にしたRustの1並列。`rust1` と `rust4` は二次検査ありで1並列・4並列。`python1` は二次検査ありでページを逐次処理する。初回と同じ `stress` と `novel` は回帰確認に使う。`ocr_field_errors.py` は合成原本と項目の画像ハッシュを照合し、誤採用数が実測値と一致した場合だけ原画像付きの一覧を書き出す。

### 金額の原本確認を追加した場合の検証

`ocr_field_signs` は保存済みの判定に原本確認の設定を適用して、採用件数と文書完了数を再集計する。正解座標で負号の画素を数える処理は診断だけに使う。OCRが用いる画像・重み・閾値・候補は変えない。この設定は評価後に追加したため、事後の試算と独立した新規入力の動作確認を分けて報告した。

別の乱数種と3列の書式で、原票32枚を鮮明版、白黒二値版、二値版を品質78でJPEG圧縮した画像の3通りで保存する。各画像にIDが8欄、金額が16欄あり、半数の金額が負。二値の出力が再圧縮された場合を含め、実際のPython版のコマンドを3回実行し、金額以外の判定と文字列候補が変化しないこと、文書の保留と突合用データの有無を照合する。

```bash
# ocr ディレクトリから実行。画像生成には先の FONT_DIR が必要。
PYTHONPATH="$PWD" python ../tools/ocr_field_amount_check.py "$WORK/amounts" --prepare
PYTHONPATH="$PWD" python ../tools/ocr_field_amount_check.py "$WORK/amounts" --out "$WORK/check_amounts.json"
```

Windowsで同じ入力を使う場合は生成済みの `amounts` ディレクトリをコピーし、リポジトリのルートで次を実行する。検証時の出力ファイルには集計とモデルのハッシュが入る。一時ディレクトリには判定の全記録を出力し、検証後に破棄する。

```powershell
$env:PYTHONPATH = (Resolve-Path ocr).Path
python tools/ocr_field_amount_check.py C:\path\to\amounts --out check_amounts.json
```

### 再圧縮の検査器

`--review-amounts degraded` は原本確認に回す欄を増やすための追加設定。既存の欄モデルが出した金額の候補や、その候補の採用スコアを変更しない。金額が既に保留されているときは元の理由を維持する。

- 合成した金額を同じ文字列・書体・文字サイズ・紙の明るさで対にする。一方だけ解像度を下げて白黒二値に変換する。両方に同じ条件のJPEG圧縮やサイズ変更、明るさの差、ノイズを加える。学習の正解は低解像度で二値化する工程を通したかどうか。欠けた負号の正解や実際のファイル形式を入力に使わない。
- 元の欄画像から、線の周辺の濃淡分布、縦横の明るさの変化、隣り合う走査線の重なりを25個の数値にする。検査器は隠れ層24、12の小型ネットワーク。CPUで24,000対を使って30エポック学習し、別の4,096対の劣化側スコアの下側0.5％分位を保留の境界とした。さらに別の4,096対で単体評価する。スコアは符号が抜けている確率を示すものではない。
- 既存モデルの判断を固定してから、別の40原票で動作を評価する。9行×3列、1枚に金額18欄とID9欄。鮮明なPNG、鮮明な画像を直接JPEG圧縮、低解像度の二値PNG、同じ二値画像をJPEG圧縮、最後にそのJPEGを縮小・拡大してPNGで保存し直したものの5形態。JPEG品質は原票別に45、60、75、90、96の5通り。各原票では鮮明な画像と二値画像を同じ品質で圧縮する。
- 先の96枚、主評価の512枚、診断用48枚はこの検査器の学習・較正に使用しない。新しい200枚も、学習や閾値の選択に使わない。

```bash
# ocr 内。先の WORK、FONT_DIR を使用。再学習した重みは専用の作業コピーで検証する。
PYTHONPATH="$PWD" python ../tools/ocr_field_amount_check.py "$WORK/scan_series" --prepare-scan
python -m field_audit.train_scan "$WORK/scan.json"
cp "$WORK/scan.json" models/field_clean/scan.json
python -m field_audit.verify --fonts
PYTHONPATH="$PWD" python ../tools/ocr_field_amount_check.py "$WORK/scan_series" --out "$WORK/check_scans.json"
```

同梱の重みで再測定する場合は上の学習コマンドとコピーを省略する。Windows上では生成済みの `scan_series` を先のWindows用コマンドの入力にする。生成時の条件とハッシュは各入力の `plan.json` に残る。

### CPU待機時の再測定

主評価の後、字形検査器のONNX Runtimeセッションで `session.intra_op.allow_spinning` を `0` に変更した。OCRと検査器の間でCPUの使用時間が増えたことを調べるため、両プロファイルでPython、Rustの1並列と4並列を再測定した。変更前後の `fields.json` のSHA-256、全指標、検出位置、不明状態、採用値を照合した。同じ入力での実行設定の比較で、別の独立評価としては数えない。

```bash
# ocr 内から、同じ重みや画像、ライブラリ、RustバイナリとCPU割り当てで実行する。
PYTHONPATH="$PWD" taskset 0x55 python ../tools/ocr_field_retime.py "$WORK" "$WORK/confirmation" "$WORK/retime" --rust-bin "$BIN"
```

参照先には完了した実験の `observations.jsonl` と設定ファイルが必要。実行時に利用する検査器の待機設定を読み取り、前回と今回の重みや入力が違う場合は停止する。同じ版を2回実行すれば再現性の検査になる。記録した再測定は画質検査器の追加前に実施した。待機設定以外の追加変更は原本確認の任意設定と確認票で、主評価の自動判定には適用していない。

## 再学習する

専用の作業コピーを使用する。以下はそのコピーの `ocr` 内で、前節のコーパスと環境変数を使う例。比較前に従来の配布重みを退避する。再学習の結果は同じ環境でも完全なバイト一致を保証しない。

```bash
python -m field_audit.train --out "$WORK/base" --steps 16000 --workers 4 --batch 64 --every 1000
python -m field_audit.train --print-adapt "$WORK/base" --out "$WORK/print" --steps 8000 --workers 5 --batch 64 --every 1000
python -m field_audit.quantize "$WORK/print" --out "$WORK/quantized"
python -m field_audit.train --compact --out "$WORK/compact" --steps 24000 --workers 6 --batch 64 --every 2000
python -m field_audit.quantize "$WORK/compact" --out "$WORK/compactq"
python -m field_audit.train_marks "$WORK/marks_rich" --diverse --steps 26000 --batch 64 --workers 5 --every 2000
python -m field_audit.train_grid "$WORK/grid" --steps 14000 --batch 6 --workers 5
python -m field_audit.train_stroke "$WORK/stroke" --device cpu --steps 6000 --batch 48 --workers 3
python -m field_audit.train_stroke "$WORK/phase" --device cpu --phase --steps 9000 --batch 48 --workers 4

M="$PWD/models/field_clean"
cp "$WORK/quantized/"{field.onnx,train.json} "$M/"
cp "$WORK/compactq/field.onnx" "$M/verify.onnx"
cp "$WORK/compactq/train.json" "$M/verify.json"
cp "$WORK/grid/"{grid.onnx,grid.json} "$M/"
cp "$WORK/stroke/"{stroke.onnx,stroke.json} "$M/"
cp "$WORK/phase/stroke.onnx" "$M/phase.onnx"
cp "$WORK/phase/stroke.json" "$M/phase.json"

for p in commercial_int8 commercial
do
  mkdir -p "$WORK/$p"
  for s in risk calibrate tune
  do
    taskset 0x55 "$BIN" run --ocr-dir "$PWD" --profile "$p" --workers 4 --field-source --table --keyed-json "$WORK/$p/$s.keyed.json" "$WORK/$s/"*.png
    python -m field_audit.collect "$WORK" "$s" --profile "$p" --raw "$WORK/$p/$s.keyed.json" --output "$WORK/$s.$p.jsonl"
  done
  python -m field_audit.fit "$WORK" --tag "$p" --profile "$p" --model-dir "$M"
  python -m field_audit.evaluate "$WORK/tune" "$WORK/tune.$p.jsonl" --risk "$M/risk_$p.json" --out "$WORK/$p/tune.json"
done
python -m field_audit.calibrate_marks "$WORK" "$WORK/marks_rich" --tail 0.005
cp "$WORK/marks_rich/"marks.{onnx,json} "$M/"
python -m field_audit.verify --corpus "$WORK" --fonts --rust-bin "$BIN"
python -m unittest -q test_field_audit
```

新しい学習を始めるときに、既に成績を確認した評価用帳票を閾値や規則の調整に再利用しない。採用を判断するたびに、未使用の系列で評価する。帳票の原本、許諾、学習や評価への使用履歴を別途管理する。
