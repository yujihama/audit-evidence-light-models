#!/bin/sh
# 証跡の検証データ C を、general と、audit に general の違いを 1 種類ずつ足した設定で読んで採点する。usage(ocr/ で): sh ev_abl.sh
M="models/g3f_sp/line_body.onnx models/d4/det.onnx models/c2/check.onnx models/g1_sp/line_body.onnx models/v3/ver.onnx models/h1_sp/line_body.onnx"
PY=../venv/Scripts/python.exe
for p in general abl/abl_readers.json abl/abl_detect.json abl/abl_style.json; do
  n=c_$(basename $p .json)
  PYTHONUTF8=1 ROUTE_SKIP=0.99 OCR_PROFILE=$p $PY eval_plus3.py $n $M > $n.log 2>&1 &
done
wait
for n in c_general c_abl_readers c_abl_detect c_abl_style; do tail -4 $n.log; done
