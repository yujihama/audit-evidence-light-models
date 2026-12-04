#!/bin/sh
# 読んだ後の規則あり(audit_prev)・なし(audit)で、検証データ C を読んで採点する。usage(ocr/ で): sh ev_norule.sh
M="models/g3f_sp/line_body.onnx models/d4/det.onnx models/c2/check.onnx models/g1_sp/line_body.onnx models/v3/ver.onnx models/h1_sp/line_body.onnx"
PY=../venv/Scripts/python.exe
PYTHONUTF8=1 ROUTE_SKIP=0.99 OCR_PROFILE=audit_prev $PY eval_plus3.py norule_prev $M > norule_prev.log 2>&1 &
PYTHONUTF8=1 ROUTE_SKIP=0.99 OCR_PROFILE=audit $PY eval_plus3.py norule_new $M > norule_new.log 2>&1 &
wait
tail -4 norule_prev.log; tail -4 norule_new.log
