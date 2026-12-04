#!/bin/bash
# 読み手の追加学習 r2: r1 の重みから、そっくりな字を入れ替えて描いた文の行を混ぜて続ける。切れたら: LOAD=1 bash /content/law/stage4.sh
cd /content/w/ocr
INIT=/content/out/r1 STUDENTS=g3f:p100,h1:p100,g1:p60+ P_CTX=0.30 P_HARD=0.12 P_LOW=0.3 P_SWAP=0.35 HARD_PKL=/content/data/hard.pkl python ctx_train.py /content/data /content/out/r2 6000 192 >> /content/law/train_r2.log 2>&1
cd /content/out && tar cf r2.tar r2/*/ && echo R2DONE >> /content/law/train_r2.log
