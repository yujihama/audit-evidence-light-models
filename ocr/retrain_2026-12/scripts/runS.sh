# 速さの測り直し: 今の設定と決めた構成を交互に 2 回ずつ(1 ページずつ / 同時 4)。usage: bash runS.sh
SP=/tmp/claude-0/-home-user-audit-evidence-light-models/3958d508-43cc-5f7c-82a4-0fc39dd11ebc/scratchpad; . $SP/venv/bin/activate; cd $SP/cA; W=$SP/ir/w150; M=models
N="M_DET=$M/d5c_8k/det.onnx OCR_UP1=1.5 M_MAIN=$M/g3f_ctx_p100_r1/line_body.onnx M_HARD=$M/h1_ctx_p100_r1/line_body.onnx M_SECOND=$M/g1_ctx_p60_r1/line_body.onnx"
for r in a b; do
  echo "== $r base n1 $(date -u +%T)"; python par3.py $W S_base_n1_$r general 1 4 2 1 1
  echo "== $r new n1 $(date -u +%T)"; env $N python par3.py $W S_new_n1_$r g_one_nofix.json 1 4 2 1 1
  echo "== $r base n4 $(date -u +%T)"; python par3.py $W S_base_n4_$r general 4 1 1 0 0
  echo "== $r new n4 $(date -u +%T)"; env $N python par3.py $W S_new_n4_$r g_one_nofix.json 4 1 1 0 0
done
echo "== done $(date -u +%T)"
