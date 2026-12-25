# values-2: a better Value code at equal bytes

Exploratory. Qwen3-1.7B, offline tensors, 28 layers, 512-token texts, score on rows 256..511, first token exact. A per-layer proxy: no KL, no NLL, nothing ran on MPS.
Control `tcqw` reproduced: 57.14 / 12.52 (tune1), 56.55 / 12.30 (tune0).

## 1. Is the Value the bottleneck?
About half. Share V / (V + K) with `tcqw`: median over layers 0.52 / 0.55 at 2 / 3 bits on tune1, 0.51 / 0.54 on tune0. Range 0.44 to 0.88; layer 0 is the extreme (0.86 to 0.88).
A Value code with ratio r therefore gives about 0.48 + 0.52 r on the total.

## 2. Result (sum.py, main2.json, budget.json)
Each cell: error x 1000 (geometric mean), ratio to `tcqw`, layers better, worst layer ratio.
```
a  Keys and Values | error x 1000, ratio to tcqw, layers better | tune1 2b, 3b | tune0 2b, 3b [28, 28]
  tcqw                     |  57.14 1.000  0 max 1.00 |  12.52 1.000  0 max 1.00 |  56.55 1.000  0 max 1.00 |  12.30 1.000  0 max 1.00
  eig                      |  48.14 0.843 28 max 0.96 |  10.93 0.873 28 max 0.96 |  52.23 0.924 23 max 1.07 |  11.73 0.953 21 max 1.12
  flat heads               |  52.90 0.926 24 max 1.18 |  10.98 0.877 26 max 1.07 |  52.77 0.933 21 max 1.18 |  10.92 0.887 24 max 1.12
  flat heads + K heads     |  53.00 0.928 20 max 1.27 |  10.80 0.862 26 max 1.32 |  55.24 0.977 20 max 1.86 |  10.93 0.889 22 max 1.44
  eig heads                |  44.55 0.780 28 max 0.92 |   9.74 0.778 28 max 0.91 |  49.30 0.872 24 max 1.06 |  10.52 0.855 26 max 1.09
  eig heads + K heads      |  44.69 0.782 26 max 1.10 |   9.53 0.761 27 max 1.03 |  51.55 0.912 20 max 1.82 |  10.52 0.855 23 max 1.50
  key flat                 |  49.47 0.866 28 max 0.99 |  10.92 0.872 28 max 1.00 |  50.30 0.889 27 max 1.02 |  11.05 0.898 27 max 1.06
  key eig                  |  45.88 0.803 28 max 0.93 |  10.20 0.814 28 max 0.95 |  48.38 0.855 28 max 1.00 |  10.65 0.865 27 max 1.05
  key eig heads            |  42.15 0.738 28 max 0.84 |   9.10 0.726 28 max 0.84 |  45.94 0.812 28 max 0.98 |   9.76 0.793 27 max 1.02
b  Keys only | error x 1000, ratio to tcqw, layers better | tune1 2b, 3b | tune0 2b, 3b [28, 28]
  tcqw                     |  24.53 1.000  0 max 1.00 |   5.07 1.000  0 max 1.00 |  24.57 1.000  0 max 1.00 |   5.09 1.000  0 max 1.00
  K heads                  |  24.59 1.002 17 max 1.47 |   4.81 0.950 22 max 1.52 |  26.53 1.080 14 max 3.06 |   5.03 0.988 16 max 2.09
c  Values only | error x 1000, ratio to tcqw, layers better | tune1 2b, 3b | tune0 2b, 3b [28, 28]
  tcqw                     |  29.84 1.000  0 max 1.00 |   7.09 1.000  0 max 1.00 |  28.92 1.000  0 max 1.00 |   6.82 1.000  0 max 1.00
  eig                      |  22.27 0.746 28 max 0.96 |   5.54 0.781 28 max 0.96 |  25.80 0.892 22 max 1.16 |   6.26 0.918 21 max 1.21
  flat heads               |  25.47 0.854 24 max 1.32 |   5.59 0.788 26 max 1.12 |  25.02 0.865 22 max 1.35 |   5.47 0.803 24 max 1.22
  eig heads                |  18.65 0.625 28 max 0.86 |   4.40 0.621 28 max 0.83 |  22.79 0.788 23 max 1.15 |   5.10 0.748 25 max 1.16
  key flat                 |  23.22 0.778 27 max 1.01 |   5.45 0.769 27 max 1.01 |  23.91 0.827 27 max 1.06 |   5.59 0.820 27 max 1.08
  key eig                  |  20.09 0.673 28 max 0.91 |   4.78 0.675 28 max 0.93 |  22.26 0.770 27 max 1.01 |   5.18 0.760 27 max 1.06
  key eig heads            |  16.50 0.553 28 max 0.77 |   3.75 0.529 28 max 0.77 |  19.82 0.685 27 max 1.04 |   4.34 0.636 27 max 1.04
```
Arms. `eig`: eigenbasis of the Value moments weighted by W_O, 0..5 whole bits per channel, 16-state trellis, channels of one width share a rotation.
`heads`: the 8 x 128 channels of a token share one budget; a head counts by its attention energy sum a^2 |v|^2 in the fitting texts, floor 1/4 of the mean. `flat`: `tdiag` map, no eigenbasis.
`key`: linear prediction from the token's own DECODED Key (tcqw at the same bits), turned back by the centre of its 64-token block; closed loop. `K heads`: `tcqw` Keys with a budget per head.
- tune1 gains more than tune0 for every eigenbasis arm. The earlier `evq` showed the same (0.63 against 0.76). The moments exclude both scored texts (dump_moments.py takes tune[2:]). Two texts say nothing about the spread over texts.
- Against `evq`: its published ratio is 0.69 of PLAIN codes at 2 bits, plain trellis 0.53 of plain. I did not run `evq` here. `eig heads` is 0.63 / 0.79 of the plain trellis.
- `K heads` fails: 1.00 / 0.95 and 1.08 / 0.99, one layer 3.06 times worse. The budget of a Key head does not transfer between texts.

## 3. Bounds computed first (bounds.py; no quantization, held-out text; ratio of squared error at equal bits; tune1 / tune0)
| idea | ratio | verdict |
|---|---|---|
| own Key, linear | 0.75 / 0.78 | built |
| all 8 Keys | 0.59 / 0.64 | little of it survived in 4 layers at 2 bits (0.78, 0.64, 0.62, 0.91 against 0.79, 0.68, 0.64, 0.92 with the own Key) |
| heads coded before + all Keys (joint covariance, chain rule) | 0.54 / 0.58 | not built: every Query head would have to sum the channels of all 8 heads, 8 times the Value reads |
| heads coded before | 0.63 / 0.66 | same |
| previous token, all heads | 0.92 / 0.93 | below 10%, dropped |
| mean Value | 0.97 / 0.98 | dropped |
| W_O metric inside a head / across heads | 0.97 / 0.98 | dropped |
| head budgets by attention energy | 0.76 / 0.78 (alpha.py) | built |
| error feedback over distance, static / with the current attention row / oracle | 0.91 / 0.84 / 0.57 (tune1), 0.90 / 0.84 / 0.56 (tune0) | belongs to enc-noise, not stacked here |

The regressions pick their ridge on the scored text, so these bounds are optimistic; they also have only 766 fitting tokens, which works the other way.
The "eigenbasis" rows in bounds.txt compare with an unscaled reference and overstate the gain; use section 2.
Not tested: 1.5 and 2.5 bits. The budget is a free integer per token and layer, so the arms allow any rate, but I did not run one. Token importance: not repeated, settled earlier.

## 4. What it needs
- Calibration size matters. With moments from only 766 tokens the eigenbasis LOSES to `tcqw` (layer 0, 2 bits: `veig` 46.0 against 39.4; `vheads` 39.9). With `moments.npz` it wins. The `tdiag` baseline does not gain from the same moments (0.99 to 1.00, run3.py, 4 layers).
- Residual covariance after the Key prediction cannot be estimated from 766 tokens (ratios up to 2.2). What works: basis from the large sample, channel variances from held-out residuals.
- Bytes: none extra. The sum over the 8 heads of a token equals `tcqw`; single heads get 0.8 to 3.5 bits at "2 bits".
- Static: E (write) and E^-1 (read) per head, 7.3 M numbers for the model; E^-1 can be folded into W_O. One width per channel (28,672 small integers).
- Encoder, computed: 16,384 multiplications per Value vector for the map plus the unweighted trellis.
- Decoder: widths 0..5 differ by channel (fixed runs once sorted by width), one more level table (1 bit). Not timed.
- `key` adds: a second pass over the Keys after the softmax (128 multiply-adds per cached token and Query head, +50% on 256), one turn per 64-token block, 3.7 M numbers.

## 5. Risks
- Heads that seldom fire on running text get few bits (down to 0.8). A retrieval head may be one of them. The floor limits the loss to about 1 bit below an average head. Test retrieval before any claim.
- Exponent and floor were chosen on the fitting texts (alpha.py). But I kept the head budget after seeing a few scored layers, so the choice of arms is exploratory.
- A layer-output proxy may weigh heads differently from the KL.

## 6. Prior work (pages read through a summarizing fetch, first 100,000 characters)
- AATC, https://arxiv.org/html/2608.14191v1: transform over all heads, reverse water-filling over layers and channels, Value weight from W_O only (Sec. V-B); leaves the token factor sum a^2 out of scope (Sec. IV-B); uniform scalar codes.
- RateQuant 2605.06675: budgets per head (search summary and BRIEF.md).
- AQUA-KV, https://arxiv.org/html/2501.19392v4, Sec. 3.2: predicts Values from the same layer's reconstructed Keys and the previous layer's Values. So the Key prediction is NOT new. LowRAM 2611.07025 (search summary) also rebuilds Values from Keys.
- Not found in two searches: head attention energy, eigenbasis bits and a trellis together. It is a combination of known parts.

## 7. Files
- `heads_arm.py`: add-on for `published_arms.py` (same options). Arms `veig`, `vheads`, `kheads`, `kvheads`. `test_heads.py` checked it on the CPU for layers 0 and 9, both folds: `tcqw` equal to the table; `vheads` within 8% of `eig heads` at the same moments (it uses another gain start). Not run on MPS or with a real model. The Key prediction is not in it.
- `vcodes_heads.py`, `main2.py`: all arms of section 2. `lib2.py`: bench. `run1..3`: development on 4 layers.
