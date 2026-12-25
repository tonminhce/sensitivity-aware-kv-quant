# After the pilot: sh main.sh KV VT AGG, the level per task at which the exact cache scores 60 to 90%. Every step resumes from its file.
cd /private/tmp/claude-501/s/395372284326/scratchpad/swarm/eval-tasks; P=/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/.venv/bin/python
caffeinate -i $P -u run_tasks.py --dense --out gsm.jsonl --tasks gsm --questions 640
caffeinate -i $P -u run_tasks.py --dense --out main.jsonl --seed0 0 --contexts 23 --tasks kv:$1@4096 vt:$2@4096 agg:$3@4096
caffeinate -i $P -u run_tasks.py --out main.jsonl --seed0 0 --contexts 17 --tasks kv:$1@16384
$P run_tasks.py --analyze main.jsonl gsm.jsonl
