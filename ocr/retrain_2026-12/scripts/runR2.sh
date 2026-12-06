# 新しい読み手 + 作り直した行検出(1.5 倍で 1 回)を採点する。usage: bash runR2.sh TAG(r1_6k) [WORK=w150]
SP=/tmp/claude-0/-home-user-audit-evidence-light-models/3958d508-43cc-5f7c-82a4-0fc39dd11ebc/scratchpad; . $SP/venv/bin/activate; cd $SP/cA; T=$1; WN=${2:-w150}; W=$SP/ir/$WN; M=models
G="M_MAIN=$M/g3f_ctx_p100_$T/line_body.onnx"; H="M_HARD=$M/h1_ctx_p100_$T/line_body.onnx"; S="M_SECOND=$M/g1_ctx_p100_$T/line_body.onnx"; S6="M_SECOND=$M/g1_ctx_p60_$T/line_body.onnx"; G6="M_MAIN=$M/g3f_ctx_p60_$T/line_body.onnx"; D="M_DET=$M/d5c_8k/det.onnx OCR_UP1=1.5"
env $D $G $H $S python par3.py $W N_${T}_all_nofix g_one_nofix.json 4 1 1 0 0
env $D $G $H $S python par3.py $W N_${T}_all_fix g_one.json 4 1 1 0 0
env $D $G $H $S6 python par3.py $W N_${T}_all6_nofix g_one_nofix.json 4 1 1 0 0
env $D $G6 $H $S6 python par3.py $W N_${T}_66_nofix g_one_nofix.json 4 1 1 0 0
env $G $H $S python par3.py $W R_${T}_all_nofix g_nofix.json 4 1 1 0 0
python acc.py $WN T_n4_base_a R_nofix D_up15_d5c D_up15_d5c_nofix N_${T}_all_nofix N_${T}_all_fix N_${T}_all6_nofix N_${T}_66_nofix R_${T}_all_nofix
