# 合成和文を毎回異なる条件で再印刷する追加実験

試験対象は [合成印字だけで学習した指定欄版](ocr_field_distill.md) の和文読取器。1回目の独立評価に使った画像や判定結果は学習・較正・候補選択に使わない。英数字の読取器、既存のページ処理、和文の再読条件は変えない。

## 何を変えたか

最初の実験では、開発帳票の正解300/320欄、通常行2,196/2,560行、可変幅1,436/1,536行、単字2,104/2,176字で `print_marks6` を選んだ。通常行の開発誤りには、半濁点、漢字とカタカナの形の近さ、細い記号の消失があった。追加実験はこのモデルの学習済み重みから始める。語の辞書や正解候補のリストは読取器に渡さない。

| 条件 | 16,000ステップの追加学習 |
|---|---|
| `repeat` | 既存の印刷画像で同じ回数だけ学習を継続する |
| `flat` | 解像度、画素位置、ぼけ、印刷の濃さ、撮り直しの条件を変えてその場で再印刷する |
| `paper` | 同じ再印刷条件に、FLUX.2 klein 4Bで作った128枚から得た濃淡、粒子、トナーの分布も加える |

- [シミュレーション](../ocr/field_rescan/expose.py) は各バッチの劣化33行のうち、記号対6行を固定し、別の24行を新たな条件で印刷する。最大384,000件は延べ処理数であり、元の文字列の種類数ではない。全ての条件で共通の初期モデルに、過去の生成紙面の情報が含まれる。ここで検証するのは追加段階で紙面統計を使う効果に限る。
- トナーと紙の濃淡、雑音をそろえて、文字のある面と白紙の面を生成する。両者の差が文字中心付近に残ることを検査する。2文字の中心が同じフレームに入り切り分けられない場合も不合格とする。画像の一部に信号が残るという確認で、全文字の判別可能性の保証ではない。
- `flat` と `paper` の両方を通った行だけを差し替え、片方でも落ちれば両条件とも元の画像を使う。記号対、単字、空欄の意味は変えない。追加画像はGPU上で生成して都度使い、全件は保存しない。乱数種、使用件数、光学条件とチェックポイントを保存する。
- [学習](../ocr/field_rescan/train.py) では、鮮明な対応画像で全文字に正解し、信頼度条件も満たした自己教師の特徴だけを蒸留に使う。検出器、文字の並べ直し、外部OCRや画像生成器の文字列による補完はない。

## 新しい試験を開く前に

[開発データによる選定](../ocr/field_rescan/development.py) では同じ4分割で元の採点を再現する。正解率の重みは帳票50%、通常行25%、可変幅15%、単字10%。無印字への誤出力が増える候補、帳票の正解数が減る候補、単字の正解数が4件以上減る候補は対象外とする。残りの中で無印字への誤出力を先に比べ、同数なら加重正解率で決める。0.10ポイント以上の改善がなければ元のモデルを残す。

選定結果と各候補の指紋、実験コードを固定してから、[独立試験の原稿](../ocr/field_rescan/proof.py) を作る。追加の4書体は [Google Fontsの固定版](https://github.com/google/fonts/tree/ba5b6e57f9ba58c967fbe54dafb5eaa12fcc77c9/ofl) にある [Kiwi Maru](https://github.com/google/fonts/blob/ba5b6e57f9ba58c967fbe54dafb5eaa12fcc77c9/ofl/kiwimaru/OFL.txt)、[Kaisei HarunoUmi](https://github.com/google/fonts/blob/ba5b6e57f9ba58c967fbe54dafb5eaa12fcc77c9/ofl/kaiseiharunoumi/OFL.txt)、[Zen Kaku Gothic Antique](https://github.com/google/fonts/blob/ba5b6e57f9ba58c967fbe54dafb5eaa12fcc77c9/ofl/zenkakugothicantique/OFL.txt)、[Shippori Antique](https://github.com/google/fonts/blob/ba5b6e57f9ba58c967fbe54dafb5eaa12fcc77c9/ofl/shipporiantique/OFL.txt)。[ファイルの指紋と対応文字数](../ocr/field_rescan/proof_fonts.lock.json) を照合する。4ファイルはいずれも開発・学習に使用しない。似た系統の書体まで未使用であるとは限らない。

- 通常の伝票風の行1,024通り、似た和文1文字だけを変えた256対、英数字や記号だけを変えた256対を用意する。6条件で計12,288行。別に無印字・罫線のみの1,536行を評価する。濃淡・罫線などが同一の空欄もあるので相互に独立な行数とはみなさない。
- 元画像、傾斜、感熱印刷風の局所二値化、低解像度の二値画像、再複写、照明むらを別の処理で作る。ここには生成紙面の統計を使わない。同じ原稿の対には同じ雑音・劣化条件を適用し、画像が区別できなくなった組も分母に残す。
- [採点](../ocr/field_rescan/evaluate.py) では同じ原稿の2行と6条件をまとめ、5,000回の復元抽出で差の95%区間を求める。複数比較補正なし。開発で選んだ1候補だけを配布判定に使う。全体の完全一致率差の区間下限が正で、通常行の正解数、空欄の正解数、英数字・記号対の両方を読めた数が悪化せず、総編集数も増えないことが条件。未達なら別の候補を試験結果から繰り上げない。

## 再実行

先に [1回目の学習と検証](ocr_field_distill.md) を参照する。完全な追試には同梱の元の `jp/print_marks6/ema.pt` と開発時の選定記録が必要。別の再学習で作った重みと混同しないよう、[指紋](../ocr/field_rescan/__init__.py) を固定している。作業ディレクトリに1回目の `jp/` の学習配列と開発用の全データ、学習済み候補、事前の評価用マニフェストと正解を戻す。以前の正解は重複検査に限って照合する。初期の `separate/` は書体のフォルダーだけを置く。

```sh
# Linux の ocr/ で、WORK は絶対パス
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# 固定した書体が既にあれば取得処理は省略できる
python -m field_rescan.proof "$WORK" --download
python -m unittest -q test_field_rescan
for arm in repeat flat paper
do
  taskset 0x55 python -m field_rescan.train "$WORK" "$arm"
done
taskset 0x55 python -m field_rescan.development "$WORK"
taskset 0x55 python -m field_rescan.proof "$WORK"
taskset 0x55 python -m field_rescan.evaluate "$WORK"
```

`separate/choice.json` に開発時の候補と選択、`separate/proof/comparison.json` に独立評価と判定が残る。採用条件を満たした場合だけ `taskset 0x55 python -m field_rescan.release "$WORK" "$WORK/separate/export"` で照合用ファイルと和文モデルを新規出力できる。配布済みのファイルは上書きしない。
