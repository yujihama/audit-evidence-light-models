# 学習に使ったモデルとデータの出どころ

このリポジトリのモデルを作るのに使った外部のモデル・データ・書体を、すべて洗い出したものです。
利用条件は、2026-12-01 に配布元(Hugging Face のページの記載)を確認した内容です。条件は変わることがあるので、再配布や商用利用の前には配布元で確かめ直してください。

調べ方: データの取得スクリプト(`prep_real.py`、`prep_more.py`、`prep_pool.py`、`prep_pool2.py`。作業時のもの)、教師の読みを付けるスクリプト(`ocr/teach_pp.py`)、教師の読みをまとめたファイルの中身(`teach/prep.pkl`、5,102 ページ)、各学習スクリプトが読むファイル、を突き合わせました。

## 1. まとめ

| 区分 | 件数 | 学習への入り方 |
|---|---|---|
| 公開の実ページ(ラベルなし) | 13 種類 | 画像だけを使う。既存の OCR の読みを教師にする、または「押印でない例」として使う。`general` の行検出 d6i では、自分の行検出の出力を正解にして、画像だけを使う |
| 外部のモデル | 2 つ | PP-OCRv5(教師)、FLUX.2 klein 4B(見た目を変える) |
| 書体 | Windows に入っているもの 約 40 | 合成の字を描く。書体のファイルは配布していない |
| 自作の合成データ | ― | 字・印影・クエリの文・関連判定の組を、コードで生成 |

**気をつける点が 3 つあります。**

1. **RVL-CDIP の抜粋(800 枚)** は、配布元に利用条件の記載がありません。元の RVL-CDIP は、研究目的での利用が前提とされるデータです。
2. **mychen76/invoices-and-receipts_ocr_v1(1,000 枚)** は、配布元に利用条件の記載がありません。
3. **JDocQA(568 枚)** は CC BY-SA 4.0(継承)です。

この 3 つは、行の検出 d4・読み手 g3f / g1 / h1・行の確認 c2・読めたかを当てる v3 の学習に、教師つきの実ページとして入っています。押印を確かめる s3d(u_rvl)と s3f(u_rvl、u_jdoc、u_ir)にも、「押印でない例」の切り抜きとして入っています(3 章の表)。商用で使う場合は、この 3 つを除いて作り直すのが安全です(教師つき 5,102 ページのうち 2,368 ページ、46% に当たります)。

4. **語の頻度表 wordfreq**(日本語 9 万語・英語 2.5 万語。2026-12-02 に追記)。合成の行に書く語を選ぶのに使っています(`ocr/ocrsynth.py` が読む `wordfreq.json`。このリポジトリには入れていません)。配布元の説明では、プログラムは Apache-2.0、同梱の頻度のデータは CC BY-SA 4.0(継承・出典の表示)で再配布でき、元になった語の集まりごとに出典の表示などの条件が挙げられています。これを通る合成の行で学習したのは、g3f・h1・c2・v3 と、空白のコマを飛ばす版の門番(g3f_sp、g1_sp、h1_sp)です。g3f の字種(どの字を読めるか)も、この表の語に出てくる字で決めています。

外すときの手順と、モデルごとの配布の見通しは [release_checklist.md](release_checklist.md) にまとめました。

## 2. 公開の実ページ(ラベルなし)

元のラベルは一切使っていません。画像だけを取り込み、長辺 1414 画素に縮めて使いました。検証に使ったページとは重ならないようにしています(配布元の学習用の分割、または検証に使わなかった案件・ファイル)。

「教師つき」= PP-OCRv5 が付けた行の位置と読みを、正解の代わりにして学習に使った枚数(`teach/prep.pkl`)。

| 呼び名 | 配布元(Hugging Face) | 中身 | 取り込んだ枚数 | 教師つき | 利用条件(配布元の記載) |
|---|---|---|---|---|---|
| u_ir | mychen76/invoices-and-receipts_ocr_v1 | 英語の請求書・レシート | 1,000 | 1,000 | **記載なし** |
| u_rvl | jordyvl/rvl_cdip_100_examples_per_class | RVL-CDIP の抜粋。1990 年代の英語のスキャン文書 | 800 | 800 | **記載なし**(元の aharley/rvl_cdip は「other」) |
| u_cord | naver-clova-ix/cord-v2 | インドネシアのレシートの写真 | 600 | 600 | CC BY 4.0 |
| u_sroie | jsdnrs/ICDAR2019-SROIE | マレーシアのレシートのスキャン | 600 | 600 | CC BY 4.0 |
| u_jdoc | umiyuki/JDocQA_SingleImage(元は shunk031/JDocQA) | 日本語の公開文書(パンフレット、スライド、報告書) | 568 | 568 | **CC BY-SA 4.0** |
| u_tern | Azzindani/Tern_Business_Documents | 第三者が生成した取引書類一式 | 489 | 489 | CC0 1.0 |
| u_cuad | ginntonicfun/cuad-pdf-contracts | 米国の商取引契約書 | 295 | 295 | CC BY 4.0 |
| u_pol | Isamu136/Japanese-Political-Money-OCR-with-Qwen | 政治資金収支報告書のスキャン | 250 | 250 | MIT |
| u_invjp | raihan-js/invoice-check-jp | 日本語の請求書 | 200 | 200 | CC BY 4.0 |
| u_kat | katanaml-org/invoices-donut-data-v1 | 英語の請求書 | 120 | 120 | MIT |
| u_ptinv | Francisco-Cruz/InvoicesReceiptsPT | ポルトガル語の請求書・レシートの写真 | 120 | 120 | Apache-2.0 |
| u_nwpo | boussad/northwind_PurchaseOrders | 発注書 | 60 | 60 | Apache-2.0 |
| u_dln | docling-project/DocLayNet-v1.2 | 財務報告、マニュアル、論文、法令、特許、入札文書 | 1,800 | 0 | CDLA-Permissive-1.0(取得時の記録。配布元のページには記載なし) |

教師つきは 12 種類・合計 5,102 ページです。u_dln は教師の読みを付けておらず、押印の「押印でない例」にだけ使っています。

## 3. モデルごとの内訳

| モデル | 合成データ | 公開の実ページ | 外部のモデル |
|---|---|---|---|
| d4(行の検出) | 自作の合成ページ(半分) | 教師つき 12 種類(半分)。教師の「行の位置」を使用 | PP-OCRv5 server(教師) |
| g3f、g1(読み手) | 自作の合成の行(g3f は語の頻度表 wordfreq の語を含む) | 教師つき 12 種類。教師の「行の位置と読み」を使用(g1 は下の注) | PP-OCRv5 server(教師) |
| h1(読みにくい行の読み手) | g3f と同じ + 見た目を変えたページの行 | g3f と同じ | PP-OCRv5 server(教師)、FLUX.2 klein 4B |
| c2(行の確認) | 自作の合成の行(手書き風・外国語を含む) | 教師つき 12 種類。教師の「行の位置」の内と外を使用 | PP-OCRv5 server(教師) |
| v3(読めたかを当てる) | 自作の合成の行 + 見た目を変えたページの行 | 教師つき 12 種類(全体の約 4 割) | PP-OCRv5 server(教師)、FLUX.2 klein 4B |
| s1v4(押印を探す)、s2(印影だけにする) | 自作の合成だけ | なし | なし |
| s3d(押印を確かめる) | 自作の合成 | 「押印でない例」: u_cord、u_cuad、u_dln、u_rvl | なし |
| s3f(押印を確かめる) | 自作の合成 | 「押印でない例」: 上の 4 種類 + u_invjp、u_jdoc、u_ir、u_pol、u_tern、u_nwpo、u_ptinv | なし |
| q1(クエリを分ける) | 自作の合成の文だけ | なし | なし |
| t2(表の構造) | 自作の合成の表つきページだけ | なし | なし |
| n1(ノイズの見積もり。`auto` 用) | 自作の合成ページにノイズを重ねたもの + 見た目を変えたページ。正解は、自分の行検出(d5c_8k)と行の確認(c2)にかけて、書いた行の外に出た枠を数えて作る | なし | FLUX.2 klein 4B |
| d6i(`general` の行の検出。2026-12-06) | 自作の合成ページと記号の表、自分で描いたきれいなページ 300 枚。6 割に自作のノイズを重ねる。見た目を変えたページ 500 枚 | 13 種類のうち 6,428 枚の画像だけ(ノイズ検知モデルの見積もりが 20 本以上の 309 枚は除く)。元のラベルも PP-OCRv5 の読みも使わない。正解は、ひとつ前の自分の行検出(d5c_8k。d4 の枠を手本に学習したもの)が、ノイズを重ねる前の切り抜きに出した出力 | FLUX.2 klein 4B(見た目を変えたページ) |
| r2(関連判定) | 自作の合成の組だけ | なし | なし |

**外部のデータもモデルも使っていないのは、s1v4、s2、q1、r2、t2 の 5 つです。**

s3d・s3f の「押印でない例」は、探すモデル(s1v4)が実ページから誤って拾った場所の切り抜き(128〜160 画素)です。

注(g1): 管理簿の 4-2 節は g1 の学習データを「合成のみ、80,000 ステップ」と書いていて、上の表と食い違います。どちらが正しいかは、残っている記録からは決められませんでした。配布を考えるときは、実ページが入っている前提で扱うのが安全です。

### 軽い読み手(g3f_lite_*、g1_lite_*。2026-12-01 追加)

今の読み手 g3f・g1 の網を間引き、g3f・g1 の出力を手本にして学習し直したものです(管理簿 7-16)。正解の文字列も、PP-OCRv5 の読みも使っていません。行の画像として、次のものを使いました。

| 区分 | 中身 |
|---|---|
| 公開の実ページ(画像だけ。行の位置は d4 で検出) | u_cord 600、u_sroie 600、u_tern 489(PDF の先頭 2 ページを画像にしたもの)、u_pol 400、u_invjp 400、u_kat 200、u_dln 1,200 の計 3,889 枚。**注意つきの 3 種類(u_ir、u_rvl、u_jdoc)は使っていません。** u_dln(DocLayNet、CDLA-Permissive-1.0)を読み手の学習に使うのは、今回が初めてです |
| 自作の合成の行・合成ページ | `ocr/ocrsynth.py`、`ocr/detsynth.py`(2,500 ページ) |
| 書体 | 自由に使える 35 種(下の 5 章)。Windows の書体は使っていません |
| 語の頻度表 | wordfreq(日本語 9 万語・英語 2.5 万語。`ocr/mk_wordfreq.py`)。今の読み手の合成データと同じ表です |

ただし、手本にした g3f・g1 は上の表のとおり注意つきの 3 種類を含むデータで学習してあるので、軽い読み手もその影響を受け継いでいます。

## 4. 外部のモデル

| モデル | 使い方 | 入手先 | 利用条件 |
|---|---|---|---|
| PP-OCRv5 server(検出 + 読み取り、中国語・日本語の版) | 教師。ラベルなしの実ページに、行の位置と読みを付けた(RapidOCR 経由、`ocr/teach_pp.py`) | PaddlePaddle/PP-OCRv5_server_det、PP-OCRv5_server_rec | Apache-2.0 |
| FLUX.2 klein 4B | 自分で字を描いたページ 400 枚の見た目を、画像編集で 12 通りに変えた(FAX、しわ、撮影など)。h1 と v3 の学習に使用(`imggen/edit_batch.py`)。n1 の学習にも、同じやり方で作った 600 枚を使用 | black-forest-labs/FLUX.2-klein-4B | Apache-2.0 |

学習には使っていないが、作業の中で使ったもの:

| モデル | 使い方 |
|---|---|
| Z-Image-Turbo(Tongyi-MAI、Apache-2.0) | 検証データのページの見た目を揺らして、押印の検出を実測するのに使用(`imggen/zvar.py`)。文章からの生成も試したが、字が正確でないので不採用 |
| Qwen-Image-2512 | 文章からの生成を試しただけ。不採用 |
| PP-OCRv5 mobile、RapidOCR | 成績の比較の相手として使用 |

## 5. 書体

合成の字と印影は、作業した Windows PC に入っている書体で描きました。書体のファイルは配布していません。モデルは、描いた画像から学習しています。

- 日本語: MS ゴシック、MS 明朝、メイリオ、游ゴシック、游明朝、BIZ UD ゴシック、BIZ UD 明朝、UD デジタル教科書体、HG 系(行書体・楷書体・丸ゴシックなど。Office に付属)
- 欧文: Arial、Times New Roman、Courier New、Consolas、Calibri、Tahoma、Verdana、Georgia、OCR-B、OCR A Extended、Segoe UI、Segoe Print、Segoe Script

書体の利用条件は、描いた画像を機械学習に使うことについて明記していないものが多く、ここは確認しきれていません。

作り直すときのために、利用条件のはっきりした書体(SIL Open Font License 1.1 または Apache-2.0。Google Fonts の配布物 38 個)の一覧と、それだけで合成の字を描く切り替えを用意しました(`ocr/free_fonts.py`、環境変数 `FONT_DIR`)。読み手の字種 3,532 字(英数字以外)は、この書体で全部描けることを確かめています。今のモデルは Windows の書体で描いた画像で学習したもののままです。

軽い読み手(g3f_lite_*、g1_lite_*)の学習では、Windows の書体の代わりに、自由に使える書体を使いました(`ocr/distill_setup.sh`): IPA ゴシック・明朝、IPAex ゴシック・明朝、Takao ゴシック・明朝、Noto Sans / Serif CJK、Noto Sans / Serif JP、BIZ UD ゴシック・明朝(Google Fonts 版)、Kosugi、Kosugi Maru、Sawarabi Gothic、M PLUS 1p、M PLUS Rounded 1c、Zen Kaku Gothic New、Zen Old Mincho、Shippori Mincho、Klee One、Yuji Syuku(IPA フォントライセンス、SIL Open Font License、Apache-2.0 のいずれか)。欧文は Liberation、DejaVu、FreeFont。

## 6. 自作の合成データ

次のものは、コードで生成しました。外部のデータは使っていません。

| 何を作ったか | コード |
|---|---|
| 字の行、ページ片 | `ocr/ocrsynth.py`、`ocr/detsynth.py` |
| 印影、印影つきのページ | `ocr/sealsynth.py`、`ocr/sealsynth4.py` |
| 字を自分で描いた帳票(見た目を変える元) | `ocr/gen_src.py` |
| 表つきのページ(罫線あり・横線だけ・線なし・縞・フォーム・承認欄、結合セル) | `ocr/tablesynth.py`(t2 の学習に使ったのは `ocr/tablesynth.v3.py`) |
| 自由な文のクエリ | `ocr/qsynth.py` |
| 関連判定の問いとページの組 | `rel/synth_rel.py` |

会社名・人名・品名などの語は、コードの中の字や語の一覧から組み立てた架空のものです。

## 7. 検証だけに使ったデータ(学習には入っていない)

| データ | 配布元 | 使い方 | 利用条件 |
|---|---|---|---|
| 内部監査の検証データ(合成の証跡 425 ページ) | yujihama/internal-audit-ai-testdata | 読み取り・押印・表・関連判定の採点。押印の設定(しきい値、画像の大きさ)と、表の読み方の設定(しきい値、罫線の確かめ方)は、この半分で選んだ。表の正解は、同じデータの PDF 版にある罫線の長方形を、ページ画像に位置合わせして作った(`ocr/table_gt.py`) | ― |
| 印影つきの書類 | hyperbots-inc/synthetic-stamped-documents | 押印の採点。確かめるモデルのしきい値の一部は、この半分で選んだ | CC BY 4.0 |
| レシート、フォーム、フロー図(押印の無いページ) | naver-clova-ix/cord-v2、jsdnrs/ICDAR2019-SROIE、nielsr/funsd、Kingsoft-LLM/QZhou-Flowchart-QA-Benchmark の検証用の分割 | 押印の誤検出の採点 | CC BY 4.0、CC BY 4.0、記載なし、Apache-2.0 |

| 企業の統合報告書 6 社・120 ページ(2026-12-02 に追記) | 各社のサイトで公開されている PDF(伊藤忠商事、日立製作所、三菱 UFJ フィナンシャル・グループ、丸紅、味の素、花王) | 証跡以外の文書での読み取りの採点と、汎用向けの設定(行を探す大きさ、苦手の目安の式と基準)選び。管理簿 7-17 | 各社の著作物。採点にだけ使い、PDF もページ画像もリポジトリに入れていない |

次のデータは、作業の初期にページの種類を分けるモデル(このリポジトリには入れていない)の検証に使いました。このリポジトリのモデルの学習には入っていません: IngCrowd/japanese-receipts-basic(CC BY-NC 4.0)、cvusk/japanese-contract-document-understanding、Voxel51/high-quality-invoice-images-for-ocr。

## 9. 100% 商用クリーンな新規学習モデル(`*_clean` および `r2_trees.npz`、2026-12-07 追加)

`--profile commercial` / `OCR_PROFILE=commercial` で使用する `*_clean` モデル群と、関連判定の `rel/r2_trees.npz` は、上記の気をつける 4 点(`u_ir`、`u_rvl`、`u_jdoc`、`wordfreq`)、Windows/Office 書体、企業統合報告書、Wikipedia、`imggen/src|editj` を**一切使わず**に、一から新規学習し直したモデルです(`ocr/commercial_eval.py audit-lineage` および AST 検査で検証済み)。

| モデル | 学習データとコード | 外部データ・書体 |
|---|---|---|
| `d4_clean`、`g3f_clean`、`g1_clean`、`h1_clean`、`c2_clean`、`v4_clean` | 許容実ページ 9 種(`u_cord`, `u_cuad`, `u_invjp`, `u_kat`, `u_nwpo`, `u_pol`, `u_ptinv`, `u_sroie`, `u_tern` の計 2,734 枚、`PP-OCRv5` Apache-2.0 の擬似ラベル) + `ocr/commercial_synth.py` によるプログラム生成合成データ(`ocr/commercial_{prep,det,line,check,ver}.py`) | Open Fonts のみ(SIL OFL-1.1 / Apache-2.0 の 38 書体 via `ocr/free_fonts.py` + `NotoSans{KR,SC,Thai,Devanagari}`)。Windows 書体・`wordfreq` ゼロ |
| `s3_clean`、`s3_clean_s1` | 上記 9 種 + `u_dln`(CDLA-Permissive-1.0)計 10 種の許容実ページのみから 2 段階で負例採取 + `sealsynth` 合成印影(`ocr/commercial_seal.py`) | 同上 Open Fonts のみ(s3d/s3f 等の従来モデルは負例選別にも不使用) |
| `rel/r2_trees.npz` | 100% 自作コードによる商用クリーン合成クエリ・文書対 2,675,822 組(`rel/synth_rel.py`, `rel/train_rel.py`) | 外部データ・外部モデル・書体ともに不使用 |

**残る確認点(押印の前段)**: 押印の候補出し `s1v4` / `s2` 自体は外部データ・外部モデル不使用ですが、学習時の合成印影に Windows 書体を使用しています(詳細は [release_checklist.md](release_checklist.md))。また、Colab GPU(`colab/`)で `*_clean` 全モデルをゼロから再現できるターンキースイートも同梱しました。

## 8. 確認しきれていないこと

- 利用条件は、Hugging Face のページに書かれた種類を読んだだけです。各データの元の出どころ(たとえば SROIE や CUAD の原典)の条件までは追っていません。
- 「公開データで学習したモデル」に、元のデータの利用条件がどこまで及ぶかは、法的に定まっていない部分があります。ここでは判断していません。
- DocLayNet の利用条件(CDLA-Permissive-1.0)は取得時の記録によるもので、今回は配布元のページで確認できませんでした。
- wordfreq の利用条件は、PyPI に載っている配布元の説明(3.1.1 版)を 2026-12-02 に読んだ内容です。作業時に使った版の番号は記録に残っていません。元になった語の集まり(Google Books Ngrams、SUBTLEX、Wikipedia など)ごとの条件までは追っていません。

## 期待欄の監査向け追加モデル（2026-12-19）

[台帳照合の試験版](ocr_field_audit.md) の追加学習には、コードで生成した数値・英字・記号・表と、[許可リスト](../ocr/models/field_clean/fonts.json) にある Google Fonts の30書体を使った。各書体は [SIL Open Font License 1.1](https://openfontlicense.org/open-font-license-official-text/) で、元の相対パス、ファイル名、SHA-256 を記録した。学習前にローカルの書体、ハッシュと書体内ライセンス名を照合する。書体ファイル自体は同梱していない。

| 追加ファイル | 学習入力・来歴 |
|---|---|
| `field.onnx` | 自作の欄画像。鮮明版とFAX風を合わせて延べ1,536,000入力。初期学習した自分の重みだけを印刷条件の追加学習に使用。文字列、中心密度、棄却の3出力。別の合成768入力で量子化 |
| [`verify.onnx` の学習記録](../ocr/models/field_clean/verify.json) | 同じ許可書体と自作生成器で別に学習した小型読取器。初期化から24,000ステップ、延べ1,536,000入力。検出位置が競合した欄を再検査する際だけ使用 |
| [`marks.onnx` の学習記録](../ocr/models/field_clean/marks.json) | 未知字形の検査。自作の合成入力で初期化から26,000ステップ、延べ1,664,000入力。基本の棄却用110字と、同じ許可済み書体に収録された追加863字、線を加えた合成字形を利用。評価用文字は除外。画像からの棄却専用で、OCR出力や帳票の正解は入力しない |
| `grid.onnx` | プログラム生成した表・非表の84,000入力。既存の表ネットワークの構造と損失関数だけを再利用し、重みは初期化して学習 |
| `stroke.onnx`、`phase.onnx` | 細線の欠落検査。合成した負号自体を入力から除外し、近くの印刷の状態から推定。単一位置288,000入力、7通りの走査位置432,000入力 |
| [`scan.json`](../ocr/models/field_clean/scan.json) | 二値化・再処理が疑われる欄の検査。許可書体で描いた金額の対から濃淡と線の変化を学習。24,000対で学習し、別の4,096対で閾値を決定、さらに別の4,096対で単体検証。重み、乱数種、実測値、書体リストのハッシュを同梱 |
| `risk_commercial.json`、`risk_commercial_int8.json` | 自作帳票に既存の商用向けOCRと追加モデルを実行した際の数値特徴と、生成時の正解から作った誤り・脱落ラベル。各プロファイルで個別に学習、較正、閾値選択 |

実企業の画像、外部OCRの出力を正解にしたデータ、OSの書体、語彙頻度表、診断用48枚は今回の追加学習・較正・閾値選択に使っていない。全ページのOCRには既存の商用向けモデルを利用する。既存モデルの来歴は上の節と各学習スクリプトを参照。押印前段を使わず、監査時の表検出は `grid.onnx` に限定した。旧版の表モデルは旧版の比較測定と既存機能の回帰試験で使用した。

追加モデルの記録は [読取器](../ocr/models/field_clean/train.json)、[表](../ocr/models/field_clean/grid.json)、[細線](../ocr/models/field_clean/stroke.json)、[走査位置](../ocr/models/field_clean/phase.json) にある。既存OCRのハッシュは各誤読予測器に記録した。これらは学習素材の管理記録であり、既存依存物も含めた製品全体の法的適合性を保証するものではない。

## 紙面統計を使った監査OCRの追加学習

[学習と再現手順](ocr_field_distill.md) と [合成帳票での比較](ocr_field_distill_evaluation.md) を参照。

| 用途 | 入力の範囲と確認方法 |
|---|---|
| 紙面の条件を得る | [FLUX.2 klein 4Bの公式配布](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) のリビジョン `e7b7dc27f91deacad38e78976d1f2b499d76a294` をローカルで使用。モデルカード、[同梱ライセンス](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/blob/main/LICENSE.md)、[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)、[提供元の利用方針](https://bfl.ai/legal/usage-policy) を確認。別サイズ・商用APIの条件は流用していない。照合先は [20ファイルの固定リスト](../ocr/field_distill/klein.lock.json) |
| 生成入力と出力 | 自作合成台帳の欄を白くした画像と自作のプロンプト。128枚の生成物のファイル名、種、素材、ハッシュを記録。原画像は来歴付きで実験用に別保管。OCR学習には空間的な紙面の統計量だけを使用。生成画像の印字を正解にせず、生成器の重みも出荷しない |
| 重要欄 | 元の自作合成帳票の `risk` 448組、同じ[許可書体一覧](../ocr/models/field_clean/fonts.json) の [OFL](https://openfontlicense.org/open-font-license-official-text/) 30ファイルで新たに描いた欄、既存の自作 `field_clean` 学習で保存した重み。濃淡・歪みの計算は自前。`field_distilled` の [学習記録](../ocr/models/field_distilled/train.json) と [字形検査器](../ocr/models/field_distilled/pairs.json) に記録 |
| 和文の既存モデルを追加学習 | 上の許可書体で描いた自作の項目名、架空の文字列、1文字と空欄の対。親は本書第9節の `h1_clean` のみ。既存の文字表と出力ヘッドを維持し、本文の画像特徴抽出器を学習。[和文モデルの記録](../ocr/models/line_paper_clean/transfer.json) で親と入力を照合 |
| 和文を合成印字から独立学習 | [学習記録](../ocr/models/line_print_only/training.json)。対象字種はプロジェクトの既存の集合から選び、Unicode順に再構成した。ランダム初期化から既知の正解で学習し、自身の移動平均を使って蒸留。外部OCRの推定値、既存の認識重み、実画像の持ち込みはない。再印刷用の7書体と試験用1書体は [Google Fontsの固定版](https://github.com/google/fonts/tree/ba5b6e57f9ba58c967fbe54dafb5eaa12fcc77c9/ofl) から取得し、各OFL原文と共に [書体別の照合値](../ocr/field_distill/styles.lock.json) で検査する。[OFLのFAQ](https://openfontlicense.org/ofl-faq/) も参照 |
| 合成学習の指定欄版 | [登録した2つの読取器と選択器](../ocr/field_audit/crop_only.lock.json) を使用。元の448組のOCR学習と、別に作成したT00〜05の候補選択の学習を分けた。新規の合成文字列、別の再印刷、ノイズの有無、紛らわしい1文字だけが異なる対を比較した。学習時・実行時とも、ページOCRの出力や実取引のデータは使わない |
| 追加試験 | [再印刷](ocr_field_rescan.md) に合成印字の学習済みモデルと元の配列を利用。評価専用の新たな4書体は [固定したOFL原文と照合値](../ocr/field_rescan/proof_fonts.lock.json) により区別。[英数字の字形](ocr_field_lens.md) と [送り幅の比較](ocr_field_spacing.md) は上記の合成帳票448組、OFL書体30点と同一の生成紙面統計を使用。判別器はランダム初期化。鮮明な合成画像で学んだ自作の教師のみを使用 |
| 確認と採点 | 既存の `commercial` または `commercial_int8` のページ出力はリスク予測用の特徴と比較対象。元の文字列は自作描画時の正解から取得。他社OCRによる新しい擬似正解、実取引文書、OS書体、診断用48枚は使用しない。押印の前段は無効 |

商用条件の確認対象は今回追加した素材と使用した配布物。既存の商用向けページOCRとH1には第9節の来歴が引き継がれる。既存データの原典と生成モデルの事前学習素材の全権利を個別に確認したという意味はない。この処理は転記候補と確認箇所の提示用で、個人の権利や義務を決める自動判断には使わない。
