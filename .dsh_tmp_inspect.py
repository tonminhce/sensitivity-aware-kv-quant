from pathlib import Path
ROOT = Path(r'C:\Users\tonminh123\Documents\llm')

# NOVELTY: update the contradicting-evidence bullet with the metric test result.
p = ROOT / 'research' / 'NOVELTY_ANALYSIS.md'
text = p.read_text(encoding='utf-8')
old = '  - **Contradicting evidence exists.** *TurboAngle* reports the *earliest* layer group as the *least* sensitive for **phi-1.5** - the same size class as this project\'s 1.5B - under a perplexity metric. The most likely reconciliation is **metric dependence** (this project measures logit divergence; KVTuner measures attention-output error; the contradicting results measure perplexity), and that is testable.',
new = '  - **Contradicting evidence exists, and the metric explanation for it has been ruled out.** *TurboAngle* reports the *earliest* layer group as the *least* sensitive for **phi-1.5** - the same size class as this project\'s 1.5B - under a perplexity metric. The candidate reconciliation was **metric dependence** (this project measures logit divergence; KVTuner measures attention-output error; the contradicting results measure perplexity). **That reconciliation was tested and it fails**: under a *paired* perplexity comparison, layer 0 degraded to Int4 is **1.43x worse (0.5B)** and **82.46x worse (1.5B)** than the uniform baseline, worse in **3 of 3** passages under **both** metrics - and the last layer is insensitive under **both** metrics. The remaining candidates are **model family** and **quantizer**, not metric.',
assert old in text, 'contradiction bullet not found'
text = text.replace(old, new, 1)
old2 = '- **Still outstanding:** a second model size for the full per-layer *sweep* (only the confirmation experiment has been replicated); **a third model family** (the contradicting result is on phi-1.5, and a Qwen-only claim would be weak); **the same sensitivity ranking under a second metric** (perplexity as well as logit divergence) to test the metric-dependence reconciliation; head-level and channel-level sensitivity; ARM64/Metal replication; and independent reproduction.',
new2 = '- **Still outstanding:** a second model size for the full per-layer *sweep* (only the confirmation experiment has been replicated); **a third model family** (the contradicting result is on phi-1.5, and a Qwen-only claim would be weak); a **direct test of the massive-activation hypothesis** (whether layer-0 sensitivity tracks the magnitude of that layer\'s activations); head-level and channel-level sensitivity; ARM64/Metal replication; and independent reproduction. **The metric-dependence reconciliation has been closed** - the two metrics agree on the layer-0 outlier and on the last-layer insensitivity (`research/RESULTS.md` §3.6.12).',
assert old2 in text, 'outstanding bullet not found'
text = text.replace(old2, new2, 1)
p.write_text(text, encoding='utf-8')
print('novelty ok')

# LIMITATIONS: record the metric test and its caveat.
p2 = ROOT / 'research' / 'LIMITATIONS.md'
text2 = p2.read_text(encoding='utf-8')
marker = '- **The layer-sensitivity result has prior art and a contradicting result.**'
extra = ('- **The per-layer perplexity signal is measured over a 128-token evaluation prefix**, not a full passage or dataset. The *sign* of the '

         '  layer-0 effect is far outside what a short window could produce by chance (3 of 3 passages, up to 82x worse perplexity on the 1.5B), '

         '  but the *magnitudes* must not be compared with the full-dataset perplexities reported in the literature. A longer-prefix perplexity '

         '  measurement is an outstanding improvement.',
         '- **The metric-dependence reconciliation with the contradicting result has been closed, but the contradiction itself has not.** Under a paired '

         '  perplexity comparison, layer 0 is the outlier on both tested models and the last layer is insensitive on both, under both metrics. The '

         '  remaining candidate explanations are **model family** and **quantizer**, and neither has been tested: there is no third model family in the '

         '  corpus, and the project\'s per-token symmetric quantizer is not the angle quantizer the contradicting work uses.',
assert marker in text2, 'limitation marker missing'
if 'The per-layer perplexity signal is measured over a 128-token evaluation prefix' not in text2:
    text2 = text2.replace(marker, extra + chr(10) + marker, 1)
p2.write_text(text2, encoding='utf-8')
print('limitations ok')