#!/bin/bash
# 汚した行に正解を付ける → 読み手の学習。切れたら: LOAD=1 bash /content/law/stage3.sh(500 歩ごとの保存の続きから)
cd /content/w/ocr
[ -s /content/data/hard.pkl ] || python law_hard.py /content/law/src /content/law/edit /content/data/hard.pkl > /content/law/hard.log 2>&1
STUDENTS=g3f:p100,h1:p100,g1:p100,g1:p60+,g3f:p60+ P_CTX=0.30 P_HARD=0.12 P_LOW=0.3 HARD_PKL=/content/data/hard.pkl python ctx_train.py /content/data /content/out/r1 12000 192 >> /content/law/train_r1.log 2>&1
