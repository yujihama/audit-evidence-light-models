#!/bin/sh
# 振り分けの検討: 字の小さいページ(縮小・2 面・4 面)を、設定ごとに読む。usage(ocr/ で): sh ev_route.sh ARM VARIANT…   例: sh ev_route.sh general s50 n2 n4
PY=../venv/Scripts/python.exe; A=$1; shift; mkdir -p results_w/route
for v in "$@"; do PYTHONUTF8=1 $PY route_run.py $v $A > results_w/route/$v.$(basename $A .json).log 2>&1; tail -1 results_w/route/$v.$(basename $A .json).log; done
