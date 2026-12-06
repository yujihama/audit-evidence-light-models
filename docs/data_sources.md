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
