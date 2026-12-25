# one study at a time, replaces queues 8 and 9; every step resumes from its result file
cd /Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant; S=$1; M=(qwen3-1.7b phi4-mini smollm3-3b qwen3-4b)
run() { echo "== $(date +%H:%M) $*"; .venv/bin/python -u "$@" 2>&1 | grep --line-buffered -v transformers; }
run $S/swarm/control/control_arm.py --model qwen3-1.7b --regimes s1n1 --bits 2 3 --lengths 2048 --texts 6 --out $S/ex33 --arms tcqw white_k q_bits r_bits r_tdiag r_wush r_white q_wush; touch $S/control.done
run /private/tmp/claude-501/s/395372284326/scratchpad/swarm/port-models/run_all.py --model qwen3-1.7b --texts 1 --out $S/ex34/check --arms tcqw white_v wmean s0k2v2 s1024k2v2
while pgrep -f "chain.sh" > /dev/null; do sleep 10; done
if .venv/bin/python $S/swarm/port-models/gate.py; then for m in smollm3-3b phi4-mini qwen3-4b qwen3-1.7b; do run /private/tmp/claude-501/s/395372284326/scratchpad/swarm/port-models/run_all.py --model $m --texts 6 --out $S/ex34 --arms tcqw white_v wmean wmean_n s0k2v2 s1024k2v2; done; else echo "GATE FAILED"; fi; touch $S/models.done
echo "== $(date +%H:%M) pilot"; bash $S/swarm/eval-tasks/pilot_run.sh; touch $S/pilot.done
run $S/swarm/enc-noise/noise_arm.py --model qwen3-1.7b --regimes s1n1 --bits 2 3 --lengths 512 --texts 12 --out $S/ex23 --arms tcqw tcqp noisev noise relnoise; touch $S/noise.done
for m in $M; do run $S/stack2/explore_axes.py --model $m --out $S/ex16 --articles 12; done
# locked CPU studies, alone on the machine because of memory
while pgrep -f "chain.sh" > /dev/null; do sleep 20; done
run research/probe_hybrid_qwen35.py run --threads 8
run research/probe_modern_mechanism.py run --models qwen3.5-4b --threads 8
for m in $M; do run $S/swarm/baseline-port/published_arms.py --model $m --out $S/ex18 --regimes s1n1 s4w128 --lengths 2048 --texts 12 --arms wush wush_pos flagrot turbo rotatekv kivi128 squat tdiag shape tcq tcqw wush_pos_mid wush_pos_tcqw; done
for off in 0 3584; do OFFSET=$off run $S/stack2/explore_stack.py --model phi4-mini --out $S/ex13b/p$off --articles 12; done
for m in phi4-mini smollm3-3b; do run $S/stack2/run_token_axis.py --model $m --out $S/ex17/long --length 4096 --articles 6 --arms stack:u:3.125 stack:pos:3.125:f3 stack:pos:3.125:f3:fix stack:u:4; done
run $S/swarm/algo-tokens/run_tokens.py --repo $PWD --model qwen3-4b --out $S/ex11 --articles 12
for step in fisher arms; do run research/explore_allocation.py $step --model qwen3-4b --out $S/ex9 --articles 12; done
for m in $M; do for off in 0 3584; do OFFSET=$off run $S/stack2/explore_codes.py --model $m --out $S/ex15/p$off --articles 12; done; done
for m in $M; do run $S/stack2/explore_stack_alloc.py --model $m --out $S/ex14 --articles 12; done
