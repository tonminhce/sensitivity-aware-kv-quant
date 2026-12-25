# GPU, nothing else running. Pilot: speed, level of each task, share of items that only one arm solves
cd /private/tmp/claude-501/s/395372284326/scratchpad/swarm/eval-tasks; P=/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/.venv/bin/python
caffeinate -i $P -u run_tasks.py --dense --out pilot.jsonl --arms exact tcqw@2 --contexts 5 --tasks {kv,vt,agg}:{0,1,2,3}@4096
caffeinate -i $P -u run_tasks.py --dense --out gsm.jsonl --tasks gsm --questions 64
$P run_tasks.py --analyze pilot.jsonl gsm.jsonl --pairs exact,tcqw@2 wmean_r@2,tcqw@2 tcqw@2,tcq@2 exact,wmean_r@2 exact,tdiag@4
