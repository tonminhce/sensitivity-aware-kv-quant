# one GPU chain next to queue10: baselines first
while pgrep -f "run30.sh|honest_all.py" > /dev/null; do sleep 5; done
mkdir -p /private/tmp/claude-501/s/395372284326/scratchpad/ex32 /private/tmp/claude-501/s/395372284326/scratchpad/ex31 /private/tmp/claude-501/s/395372284326/scratchpad/ex29; cd /private/tmp/claude-501/s/395372284326/scratchpad/swarm/baselines-5
echo "== $(date +%H:%M) strong"; /Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/.venv/bin/python strong_arms.py /private/tmp/claude-501/s/395372284326/scratchpad/ex32/strong.json 6 s1n1,s4w128 tcqw:2 tmean:2 higgs:2 aqua:2 aqua2:2 aquat:2 oscar:2
cd /private/tmp/claude-501/s/395372284326/scratchpad/swarm/round5
echo "== $(date +%H:%M) read all"; for r in 0 0.0003; do BAND="2048_256_14_768:4096" READ=$r /Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/.venv/bin/python honest_all.py /private/tmp/claude-501/s/395372284326/scratchpad/ex31/band2048_read$r.json 3 s2048k2v2; done
echo "== $(date +%H:%M) keys"; KEYS="256 1 256" /Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/.venv/bin/python honest_key.py /private/tmp/claude-501/s/395372284326/scratchpad/ex29/keys256.json 3 s1024k2v2 s1024k2v1 s1024k3v2
cd /private/tmp/claude-501/s/395372284326/scratchpad/swarm/baselines-5
echo "== $(date +%H:%M) kvtc"; RANK=8192 /Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/.venv/bin/python strong_arms.py /private/tmp/claude-501/s/395372284326/scratchpad/ex32/kvtc.json 3 s1n1,s4w128 kvtc:2 kvtc:0.75 kvtcx:2 kvtct:2
echo "== $(date +%H:%M) pilot"; bash /private/tmp/claude-501/s/395372284326/scratchpad/swarm/eval-tasks/pilot.sh
echo "== $(date +%H:%M) chain done"
