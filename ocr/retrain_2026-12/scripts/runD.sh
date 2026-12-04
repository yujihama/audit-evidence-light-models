# 新しい行検出を 120 ページ(w150)で採点する。usage: bash runD.sh TAG(d5a_3k) [WORK=w150]   モデルは wtA/ocr/models/<TAG>/det.onnx
SP=/tmp/claude-0/-home-user-audit-evidence-light-models/3958d508-43cc-5f7c-82a4-0fc39dd11ebc/scratchpad; . $SP/venv/bin/activate; cd $SP/cA; T=$1; W=$SP/ir/${2:-w150}
env M_DET=models/$T/det.onnx python par3.py $W D_one_$T g_one.json 4 1 1 0 0
python acc.py ${2:-w150} T_n4_base_a D_one_d4 D_one_$T
