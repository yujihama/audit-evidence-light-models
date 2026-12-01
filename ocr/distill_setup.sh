#!/bin/bash
# 軽い読み手(生徒)の蒸留の準備(Linux・Colab 向け)。和文・欧文の書体、Python の部品、語の頻度表(wordfreq.json)を用意する。ocr フォルダで実行する。
# 書体はすべて自由に使えるもの(IPA、Noto、Takao、VL ゴシック、Google Fonts の BIZ UD・Kosugi・Sawarabi・M PLUS・Zen・Shippori・Klee・Yuji)。Windows の書体(MS ゴシックなど)の代わりに使う。
set -u
apt-get update -qq && apt-get install -y -qq fonts-noto-cjk fonts-ipafont fonts-ipaexfont fonts-takao fonts-vlgothic fonts-liberation fonts-dejavu fonts-freefont-ttf fontconfig > /dev/null
mkdir -p /usr/share/fonts/truetype/gf && cd /usr/share/fonts/truetype/gf
for f in bizudgothic/BIZUDGothic-Regular.ttf bizudgothic/BIZUDGothic-Bold.ttf bizudpgothic/BIZUDPGothic-Regular.ttf bizudmincho/BIZUDMincho-Regular.ttf bizudpmincho/BIZUDPMincho-Regular.ttf ../apache/kosugi/Kosugi-Regular.ttf ../apache/kosugimaru/KosugiMaru-Regular.ttf \
  sawarabigothic/SawarabiGothic-Regular.ttf sawarabimincho/SawarabiMincho-Regular.ttf mplus1p/MPLUS1p-Regular.ttf mplus1p/MPLUS1p-Bold.ttf mplusrounded1c/MPLUSRounded1c-Regular.ttf zenkakugothicnew/ZenKakuGothicNew-Regular.ttf zenkakugothicnew/ZenKakuGothicNew-Bold.ttf \
  zenoldmincho/ZenOldMincho-Regular.ttf shipporimincho/ShipporiMincho-Regular.ttf kleeone/KleeOne-Regular.ttf yujisyuku/YujiSyuku-Regular.ttf; do
  [ -s "$(basename $f)" ] || curl -sfL -o "$(basename $f)" "https://github.com/google/fonts/raw/main/ofl/$f" || echo "取れなかった書体: $f"
done
cd - > /dev/null; fc-cache -f > /dev/null; echo "和文の書体: $(fc-list :lang=ja file | wc -l) 個"
pip install -q numpy opencv-python-headless onnxruntime onnx pillow rapidfuzz wordfreq datasets pymupdf torch
[ -s wordfreq.json ] || python mk_wordfreq.py wordfreq.json
