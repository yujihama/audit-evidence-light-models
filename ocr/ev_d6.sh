#!/bin/sh
# 学習し直した行検出(管理簿 7-29 節)を、general の決めごとに入れて読み取りまで通して採点する。検証データは採点にだけ使う。
# usage(ocr/ で): sh ev_d6.sh NAME     NAME = models/NAME/det.onnx の名前(例 d6i)。abl/general_NAME.json が要る
N=$1
M="models/g3f_sp/line_body.onnx models/d4/det.onnx models/c2/check.onnx models/g1_sp/line_body.onnx models/v3/ver.onnx models/h1_sp/line_body.onnx"
PY=../venv/Scripts/python.exe
export PYTHONUTF8=1
ROUTE_SKIP=0.99 OCR_PROFILE=abl/general_$N.json $PY eval_plus3.py c_general_$N $M > c_general_$N.log 2>&1 &
for v in n4 n2 s50 s67 s80; do $PY route_run.py $v abl/general_$N.json > ${v}_$N.log 2>&1 & done
wait
tail -1 c_general_$N.log | cut -c1-300
$PY route_d6.py general_$N --sets call,n2,n4,s50,s67,s80 2>&1 | grep -v Warning
