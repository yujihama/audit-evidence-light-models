# 追加学習した読み手(TAG)を、決めた構成(作り直した行検出 1.5 倍で 1 回 + 2 人目は 6 割版)で採点する。usage: bash runR3.sh TAG(r2) [WORK=w150]
SP=/tmp/claude-0/-home-user-audit-evidence-light-models/3958d508-43cc-5f7c-82a4-0fc39dd11ebc/scratchpad; . $SP/venv/bin/activate; cd $SP/cA; T=$1; WN=${2:-w150}; W=$SP/ir/$WN; M=models
N="M_DET=$M/d5c_8k/det.onnx OCR_UP1=1.5 M_MAIN=$M/g3f_ctx_p100_$T/line_body.onnx M_HARD=$M/h1_ctx_p100_$T/line_body.onnx M_SECOND=$M/g1_ctx_p60_$T/line_body.onnx"
env $N python par3.py $W N_${T}_all6_nofix g_one_nofix.json 4 1 1 0 0
env $N python par3.py $W N_${T}_all6_fix g_one.json 4 1 1 0 0
python acc.py $WN T_n4_base_a N_r1_all6_nofix N_${T}_all6_nofix N_${T}_all6_fix
