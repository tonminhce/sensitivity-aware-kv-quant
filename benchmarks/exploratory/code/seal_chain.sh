# second GPU lane while chain.sh runs; the name makes queue15.sh wait for it ("chain.sh")
cd /private/tmp/claude-501/s/395372284326/scratchpad/swarm/baselines-6; P=/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/.venv/bin/python
echo "== $(date +%H:%M) seal"; $P closest_arms.py /private/tmp/claude-501/s/395372284326/scratchpad/ex35/seal.json 6 s128r256,s1n1 sealc:2 seal:2 sealw:2 tcqw:2 white_v:2 wmean:2
echo "== $(date +%H:%M) bellows"; $P closest_arms.py /private/tmp/claude-501/s/395372284326/scratchpad/ex35/bellows.json 3 s4r64,s1n1 bellows2:4 bellows4:4 bellows4:2.5 wmean:2
while pgrep -f "scratchpad/chain.sh" > /dev/null; do sleep 10; done
echo "== $(date +%H:%M) kvbits"; $P closest_arms.py /private/tmp/claude-501/s/395372284326/scratchpad/ex35/kvbits.json 3 s4r128,s1n1 kvbits_untrained:2 kvbits_untrained_dense:2 wmean:2
echo "== $(date +%H:%M) seal lane done"
