# 速さ: #5(今の設定)と新しいブランチ(general の既定 = 決めた構成)を交互に 2 回ずつ。1 ページずつ / 同時 4。最後にページ並列の道具でも測る
SP=/tmp/claude-0/-home-user-audit-evidence-light-models/3958d508-43cc-5f7c-82a4-0fc39dd11ebc/scratchpad; . $SP/venv/bin/activate; cd $SP/cA; W=$SP/ir/w150
for r in a b; do
  echo "== $r #5 n1 $(date -u +%T)"; WT=$SP/wt5 python par3.py $W S5_base_n1_$r general 1 4 2 1 1
  echo "== $r new n1 $(date -u +%T)"; WT=$SP/wtQ python par3.py $W SQ_new_n1_$r general 1 4 2 1 1
  echo "== $r #5 n4 $(date -u +%T)"; WT=$SP/wt5 python par3.py $W S5_base_n4_$r general 4 1 1 0 0
  echo "== $r new n4 $(date -u +%T)"; WT=$SP/wtQ python par3.py $W SQ_new_n4_$r general 4 1 1 0 0
done
echo "== pool4 $(date -u +%T)"; cd $SP/cQ; python pool_eval.py $SP/wtQ $W SQ_pool4 general 4
python same.py $W N_r1_all6_nofix SQ_new_n4_a; python same.py $W N_r1_all6_nofix SQ_new_n1_a; python same.py $W N_r1_all6_nofix SQ_pool4; python same.py $W T_n4_base_a S5_base_n4_a
echo "== done $(date -u +%T)"
