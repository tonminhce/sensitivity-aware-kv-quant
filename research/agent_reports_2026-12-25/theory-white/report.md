# theory-white: why a weighted search wants a white map and plain rounding does not
Pencil work plus small CPU scripts on dumped tensors of Qwen3-1.7B. No model was run end to end. All ratios below are errors divided by the error of `tcqw`'s own map (tdiag, one balanced scale per channel).

## 0. Verdict
- The statement is true at high rate and has a short proof. **Its core is a corollary of known results** (Linder-Zamir 1999; Martinian-Wornell-Zamir 2004/2008; Li-Chaddha-Gray 1999). The rounding half is the WUSH idea plus a standard trace inequality. The application to KV caches and the split "source spread + weight spread" are ours to use, not a new theorem.
- The high-rate formula gets the ORDER of the maps right for both encoders, and the order flips as predicted. It overstates the SIZE of the gain of the white map: 0.38 predicted, 0.54-0.57 measured.
- A second, equally short model (the search as error feedback, no fitted parameter) gets the size right within about 8% on Keys before RoPE. It also explains the ridge and the small colour exponent. It fails badly in one case (section 5).

## 1. Setting
x in R^d has covariance C > 0. The error weight H_j > 0 may differ from vector to vector, is independent of x, and is known to the encoder only. Error: (x - x^)' H_j (x - x^). A map M, a code with 2^(dR) points that is the same in all directions (white) after the map, one scale per code, decoder x^ = M^-1 y.
S = M C M' (source after the map), W_j = M^-T H_j M^-1 (weight after the map), P = M'M, Hm = E H_j. AM(A) = tr A / d, GM(A) = det(A)^(1/d). lam = eigenvalues of C H.

**Rounding.** One scale and the same number of bits for each element: errors after the map are uncorrelated, each with variance kap * AM(S) (kap = 0.0668 at 2 bits, 0.0172 at 3 bits for our trellis on white Gaussian data; the ideal is 2^-2R = 0.0442 and 0.0110). So

  D_round / d = kap * AM(S) * AM(W),   W for the mean weight Hm.   (1)

**Weighted search.** The encoder takes the code point with the smallest weighted error:

  D_search / d = 2^-2R * AM(S) * E_j GM(W_j).   (2)

**The only difference is AM(W) against GM(W): the search turns the arithmetic mean of the weight spectrum into the geometric mean.**

### Statement
(a) D_round is smallest for M'M ~ C^-1 # Hm, with value d * kap * (AM of sqrt(lam))^2.
(b) At high rate D_search is smallest for M C M' ~ I, for every H_j at once, with value d * 2^-2R * GM(C) * E_j GM(H_j). This is the Gaussian rate-distortion bound of an encoder and decoder that BOTH know H_j (same rate for every vector).

### Proof
(a) By Cauchy-Schwarz for the Frobenius norm, tr(CP) tr(H P^-1) = |C^1/2 P^1/2|^2 |P^-1/2 H^1/2|^2 >= (nuclear norm of C^1/2 H^1/2)^2 = (sum sqrt(lam))^2. Equality iff P C P ~ H, whose positive solution is C^-1 # H. (Checked numerically in `theory.py`.)
(b) Draw the points from N(0, Sig), Sig = s^2 P^-1. For given x and H, the ellipsoid {e'He <= t} has volume v_d t^(d/2) det(H)^(-1/2). Hence for many points the smallest weighted error is, on average, Gamma(1+2/d) * [2^(dR) v_d p(x)]^(-2/d) * det(H)^(1/d), with p the density of the points. **H enters only as the factor det(H)^(1/d), so the best p cannot depend on H.** For a Gaussian source, E p(x)^(-2/d) = 2 pi GM(Sig) det(I - (2/d) C Sig^-1)^(-1/2), which for large d is 2 pi GM(Sig) exp(AM(C Sig^-1)). The constants tend to 1/(2 pi e), so D/d = 2^-2R GM(H) GM(Sig) exp(AM(C Sig^-1) - 1). The best s^2 is AM(S), which gives (2). Since GM(W) = GM(H) / GM(P), (2) equals 2^-2R GM(C) GM(H) * AM(S)/GM(S), and AM >= GM with equality iff S ~ I. The lower bound is the Shannon lower bound given H_j. QED.
At finite d the best points have covariance (1 + 2/d) C: 1.6% wider at d = 128, still the same shape for every H.
The order of limits matters: many points first, then large d. "Random code" is an existence argument, not a property of our trellis.

### Losses in bits per value against the bound
| encoder | loss |
|---|---|
| rounding, any map | 1/2 log2 AM(S)/GM(S) + 1/2 log2 AM(W)/GM(W) + 1/2 log2(kap 2^2R) = source spread + weight spread + code loss |
| ideal search, any map | 1/2 log2 AM(S)/GM(S) = source spread only |
| rounding on the balanced map | log2( AM(sqrt lam) / GM(sqrt lam) ) + code loss: both spreads are equal |
| ideal search on the balanced map | half of that |
| ideal search on the white map | 0 |
| rounding on the white map | 1/2 log2( AM(lam) / GM(lam) ) + code loss |
In words: the balanced map splits the spread evenly between source and weight. Rounding pays both halves, a search on the balanced map pays one, a search on the white map pays none.
The source-spread term is the relative entropy between source and code density, times 1/d. This is the known mismatch loss. It is also the price of a map fitted on other text: use the test covariance in S.
If H_j varies, knowing it gives a further factor GM(Hm) / E_j GM(H_j) >= 1 (det^(1/d) is concave). A pure scalar weight per vector (H_j = q_j H) changes nothing in the search when each vector has the same number of bits.

### Conditions and what breaks them
- All eigenvalues of C^1/2 H_j C^1/2 must lie above the water level. A singular H_j (fewer readers than dimensions) makes GM = 0: the formula is then void, not "free".
- (a) holds for one scale and EQUAL bits per element. With unequal bits, b_i = R + 1/2 log2(lam_i / GM(lam)) in the eigenbasis, plain rounding also reaches GM(lam) for ONE fixed H (classical transform coding). **A reviewer will say this.** What is left for the search: it needs no bit allocation, and it follows H_j without telling the decoder.
- The independence of H_j and x is an assumption. In a transformer the readers of a Key depend on the Key.

## 2. What changes at 2 and 3 bits
**The rate itself: little.** Below the water level lie 16% (median over layers, 6-24%) of the directions at 2.25 bits and 10% at 3.25 bits (Keys before RoPE, mean removed). A white code with an ideal search is only 2% (0.5-3%) worse than the exact Gaussian bound at 2.25 bits and 0.8% at 3.25 bits. So white stays right for an ideal search. The exact finite-rate formula is `f2` (enc-search/floor.py).

**The search: this is the real change.** Write W + ridge = R'R with R triangular, U = R / diag R. Our search is a quantizer with error feedback: it quantizes x plus filtered past errors, and its error is e = U^-1 n. The quantizer input has variance
  v_j = S_jj / s^2 + sum_{i<j} (U^-1)_ji^2 sig_i^2,  sig_j^2 = g_b(v_j),  D = s^2 tr(W U^-1 diag(sig^2) U^-T).   (3)
g_b(v) is the error of the plain trellis on N(0, v), measured once on random numbers. Nothing is fitted to Keys. A steep W makes U^-1 large, so the input outgrows the fixed scale and overloads the code. The ridge limits U^-1 at the price of a wrong weight.

**Why a small colour exponent helps.** With M = L^beta U' C^-1/2 the weight after the map is L^(1-2 beta).
- The source spread costs about beta^2 var(ln lam) / ln 2 bits: second order in beta.
- The flatter weight lowers the feedback in (3) at first order in beta. So the best beta is above 0 whenever feedback costs anything.
- It is NOT a finite-rate effect of the ideal code. Reverse water-filling gives strong directions slightly MORE code variance, (1 - water/lam_i)+, which is a NEGATIVE exponent, and the predicted effect is nil (0.519 at -0.05, 0.521 at +0.05). Measured: -0.05 is 17-20% worse than +0.05.

**One scale per vector.** If x = (random size) * Gaussian, the scale removes the size and the statement holds per vector. The scale costs 1/16 bit per value, already counted in the rate. It cannot repair a source spread.
**Ridge inside the map (eps on C).** In the high-rate formula eps = 0.003 costs 0.36 bit (median of 10 layers). Directions with little Key energy look expensive there, but they are under water. (3) says eps does not matter, and the measurement agrees (section 4).

## 3. Predictions for every layer from C and H (bigdata, before RoPE, mean removed, `moments.py`)
Median over 28 layers [min..max], ratio to tdiag, 2 bits / 3 bits. These medians were not themselves measured. Section 4B measures the same setting on 7 layers.
| map | rounding, (1) | ideal search, high rate, (2) | ideal search, finite rate | feedback model, (3) |
|---|---|---|---|---|
| C^-1 # H | 0.55 [0.47..0.65] | 0.86 [0.78..0.91] | 0.87 / 0.87 | 0.78 / 0.78 |
| white per channel | 1.72 [1.26..2.09] | 0.66 [0.39..0.92] | 0.77 / 0.75 | 0.90 / 0.87 |
| white | 1.33 [1.03..1.72] | 0.38 [0.24..0.53] | 0.44 / 0.42 | 0.54 [0.47..0.60] / 0.52 |
Spread of the balanced map: 1.54 bits [0.72..2.26], half of the total. Weight spread on the white map: 2.58 bits [1.69..3.39]. Both are high-rate numbers and overstate what can be won at 2 bits.

## 4. Comparison with measurements (error = weighted score error e'He)
**A. After RoPE, maps and moments from 768 fit tokens, other text scored, 28 layers** (`compare.py`, `table.py`; search numbers from enc-search conf1/conf0; rounding measured here on 10 layers of tune1).
| map, bits | search: measured tune1 / tune0 | (2) | (3) | rounding: measured | (1) |
|---|---|---|---|---|---|
| C^-1 # H, 2 | 0.84 / 0.86 | 0.83 | 0.69 | 0.75 | 0.69 |
| C^-1 # H, 3 | 0.83 / 0.85 | 0.83 | 0.64 | 0.71 | 0.69 |
| white per channel, 2 | 0.76 / 0.77 | 0.68 | 0.70 | 1.98 | 2.30 |
| white per channel, 3 | 0.77 / 0.78 | 0.68 | 0.64 | 2.22 | 2.30 |
| white, 2 | 0.54 / 0.57 | 0.38 | 0.38 | 2.78 | 2.75 |
| white, 3 | 0.54 / 0.57 | 0.38 | 0.34 | 3.28 | 2.75 |
- The flip holds in every layer: white is the best of the four under the search in 28 of 28 (both texts, both rates). Under rounding C^-1 # H is the best and white is worse than tdiag in 10 of 10.
- Gain of the search over rounding on the SAME map (2 bits, measured / model 3): tdiag 0.36 / 0.54, C^-1 # H 0.42 / 0.55, white per channel 0.14 / 0.17, white 0.072 / 0.077.

**B. Before RoPE, mean removed, maps from 16,352 tokens, 1 test window, 7 layers. Predictions were saved before the measurement** (`eps.py`; the test covariance is used in the formulas).
| | search measured 2 / 3 bits | (3) | finite-rate ideal | (2) | rounding measured | (1) |
|---|---|---|---|---|---|---|
| C^-1 # H | 0.860 / 0.841 | 0.808 / 0.801 | 0.897 / 0.889 | 0.881 | 0.596 / 0.562 | 0.558 |
| white, eps 0.01 | 0.629 / 0.609 | 0.590 / 0.563 | 0.560 / 0.544 | 0.507 | 1.29 / 1.34 | 1.29 |
| white, eps 0.003 | 0.625 / 0.603 | 0.587 / 0.559 | 0.541 / 0.520 | 0.472 | 1.34 / 1.36 | 1.33 |
| white, eps 0.0003 | 0.629 / 0.607 | 0.590 / 0.560 | 0.528 / 0.500 | 0.427 | 1.37 / 1.41 | 1.36 |
| white, eps 0.00001 | 0.629 / 0.608 | 0.592 / 0.563 | 0.526 / 0.494 | 0.383 | 1.38 / 1.42 | 1.38 |
(3) is within 8% everywhere and has the same flat optimum at eps 0.003. (1) is within 7%. (2) promised 0.507 -> 0.383 from a smaller eps, and nothing of it arrived.

**C. Exponent, ridge, rotation, 4 layers of tune0** (`beta.py own`; 15 settings of enc-search). Correlation of the logs of (3) with the measurement: 0.99 at 2 bits, 1.00 at 3 bits; ideal search 0.34 / 0.30. **Not a blind test:** I had seen these numbers before I wrote (3), and the covariance of the scored text is used.

**D. Blind test, 13 new settings, 5 layers of tune1, predictions saved first** (`blind.py`; covariance of the scored text). 2 bits, measured | (3):
beta .05: .545 | .496; beta -.05: .639 | .634; beta .35: 1.59 | 1.48; beta .5: 8.67 | 8.98; search ridge .003: .543 | .498; .0003: .548 | .509; random rotation instead of Hadamard: .539 | .497; equal pivots: .542 | .490; order reversed: .544 | .495; **no mixing (W diagonal): 1.03 | 4.43**; white with plain rounding: 6.17 | 5.11. The other two (beta .1 with ridge .001; equal pivots with beta .15) are also within 10%. At 3 bits (3) is 10-19% too low for most settings, and 25% too low for white with plain rounding.

**E. End to end (KL, given to me, not rerun).** 0.91 / 0.97, 0.76 / 0.82 and 0.63 / 0.67 follow the predicted order for the search and contradict the order for rounding. The theory does not predict KL: Values, error propagation and the softmax are outside.

## 5. Where the theory fails
1. **Size of the gain, high rate.** (2) promises 0.38 for white after RoPE, measured 0.54-0.57; before RoPE 0.47 against 0.62. Use it for the order only.
2. **Moments of other text.** With calibration moments in (3), white is predicted at 0.34-0.38, still far from 0.54-0.57. With the covariance of the scored text on the settings of test D it is 0.50 against 0.55 at 2 bits. So part of the gap is transfer: a dense white map trusts its calibration text. (With 511 scored tokens in 128 dimensions that covariance is itself noisy.)
3. **Diagonal W.** (3) predicts 4.4, measured 1.03. It treats the trellis as noise per element and misses that a trellis lets unimportant elements choose the path for important ones. (3) is valid only when a rotation mixes the weights.
4. **Single layers.** For white, the rank correlation over layers between (3) and the measurement is only about 0.6 (0.2-0.3 for (2)); it is 0.7-0.9 for the other maps.
5. **3 bits.** After RoPE (3) is 10-19% too optimistic. I did not isolate the cause; heavy tails of real Keys are a candidate.
6. Position dependence of H, dependence between H_j and x, and Values were not tested here.

## 6. Predictions that can still fail
- Any rotation after the white map (Hadamard, random, equal pivots) gives the same error within 2% at search ridge 0.01. Dropping the rotation about doubles it. (Seen offline; the KL is open.)
- With plain rounding on the GPU the order must flip: C^-1 # H best, white WORSE than tdiag. **This is the most useful control for the paper: two arms, same bytes.**
- A better search should move the optimal exponent towards 0. The existing list search with 4 paths does not show it clearly (K-only 0.592 at 0.05, 0.620 at 0, 2 bits), so this is at risk.
- Lower eps in the map will not help (already failed for (2), held for (3)).

## 7. One page for the paper
> **Proposition (which map for which encoder).** Let x have covariance C and let the error be weighted by H_j, independent of x and known to the encoder only. Quantize y = Mx with a code that is isotropic in the mapped space, one scale and equal rate R per element, and decode with M^-1. Let S = M C M', W_j = M^-T H_j M^-1, and let AM and GM be the arithmetic and geometric means of the eigenvalues.
> (i) If each element is rounded, with error variance kap AM(S), then D = d kap AM(S) AM(E W_j). It is minimal iff M'M ~ C^-1 # E H_j.
> (ii) If the encoder minimizes the weighted error over a random Gaussian code, then at high rate and large d, D = d 2^-2R AM(S) E_j GM(W_j). It is minimal iff M C M' ~ I, whatever the H_j are, and then equals the Gaussian bound with H_j known on both sides.
>
> *Proof.* (i) tr(CP) tr(HP^-1) >= (tr (C^1/2 H C^1/2)^1/2)^2 by Cauchy-Schwarz, with equality iff PCP ~ H, where P = M'M. (ii) The number of code points with weighted error below t around x is 2^(dR) p(x) v_d t^(d/2) det(H_j)^(-1/2), so the smallest error is proportional to p(x)^(-2/d) det(H_j)^(1/d). The weight is a factor that does not involve the code density p. Averaging over a Gaussian x and choosing the scale leaves AM(S)/GM(S) >= 1, with equality iff S ~ I. []
>
> **Loss in bits per value.** Rounding: 1/2 log2 AM(S)/GM(S) + 1/2 log2 AM(W)/GM(W), plus the loss of the code. Search: 1/2 log2 AM(S)/GM(S). The balanced map C^-1 # H makes both terms equal; the search removes the second one, so the first should be removed by whitening.
>
> **What is known.** Part (ii) is a corollary of high-resolution theory: the rate-distortion function for locally quadratic measures [Linder & Zamir 1999], the absence of a rate loss when distortion side information is known to the encoder only [Martinian, Wornell & Zamir], and the relative-entropy cost of a mismatched code density [Li, Chaddha & Gray 1999; Gray & Linder 2003]. White codebooks searched under a weighted error are the principle of CELP speech coding [Schroeder & Atal 1985]. The map in (i) is that of WUSH-KV. We only apply these facts to KV caches, where the readers of a Key define H_j.
>
> **Not covered.** The statement assumes high rate and an ideal search; at 2-3 bits with a 16-state trellis it predicts the order of the maps but overstates the gain (predicted error ratio 0.38, measured 0.54-0.57), and it says nothing about KL.

## 8. Citations: what I read
| source | read | supports |
|---|---|---|
| Martinian, Wornell, Zamir, "Source Coding With Encoder Side Information", arXiv cs/0412112 | PDF text: abstract, section V, Theorems 3, 8, 9, Definition 2. Conference version cs/0408062: abstract page only. Journal version (IEEE Trans. IT 54(10), 2008): search result only; the host refused access | Theorem 3: no asymptotic loss for encoder-only distortion side information, for vector sources and difference distortions under technical conditions; proof idea: the reproduction tends to the source. **That e'He with matrix H fits their Definition 2 is my reading; their explicit examples are scaled norms.** Their rate can be shared between vectors, ours cannot (E det^(1/d) instead of exp E log det^(1/d)) |
| Linder, Zamir, "High-resolution source coding for non-difference distortion measures: the rate-distortion function", IEEE Trans. IT 45(2), 1999, from p. 533 | NOT the paper (the author's PDF link gave 404). I read its theorem as restated in Ostergaard, Derpich, Channappayya on the SSIM rate-distortion function (vbn.aau.dk, Theorem 1) | R(D) + (n/2) log2(2 pi e D / n) -> h(X) + 1/2 E log2 det B(X). Read the original before citing details |
| Li, Chaddha, Gray, "Asymptotic performance of vector quantizers with a perceptual distortion measure", IEEE Trans. IT 45(4), 1082-1091, 1999 | abstract, in an index (manuscript.isc.ac); publisher repository refused access | input-weighted quadratic measures; mismatch in dB linear in the relative entropy |
| Gray, Linder, "Mismatch in high-rate entropy-constrained vector quantization", IEEE Trans. IT 49(5), 1204-1217, 2003 | abstract, same index | relative entropy as mismatch loss; extends Bucklew's fixed-rate result of 1984 |
| Gardner, Rao, "Theoretical analysis of the high-rate vector quantization of LPC parameters", IEEE Trans. SAP 3(5), 367-381, 1995 | search result only | weighted quadratic error with a "sensitivity matrix" |
| Linder, Zamir, Zeger, "On source coding with side-information-dependent distortion measures", IEEE Trans. IT 46, 2697-2704, 2000 | search result and the reference in cs/0412112 | related; read before submission |
| Schroeder, Atal, CELP, ICASSP 1985, 937-940 | parts of the PDF text (abstract, codebook and weighting passages) | Gaussian random codebook, exhaustive search under a weighted error |
| WUSH-KV, arXiv 2609.38121 | PDF text: sections 3 and 4.3, Eq. 1, Theorem 2 | T'T = L (L'ML)^(-1/2) L' = M^-1 # H in their notation (my algebra). Their Theorem 2: near-optimal among "sensitivity-balanced" transforms, rounding modelled as independent noise. In the passages I read the encoder rounds; I saw no weighted search there |
Lapidoth 1997 (mismatched code books) and Gerzon-Craven 1989 (noise shaping) are related to `f2` and (3); I saw them in search results only. I did not search for earlier versions of recursion (3), so do not call it new.

## 9. Files (all in S/swarm/theory-white)
`theory.py` (formulas, identity checks), `compare.py` + `table.py` (A), `eps.py` (B), `beta.py` (C), `blind.py` (D), `moments.py` (section 3), `calib.py` (transfer and ridge cost), and the .json results.
Run with OMP_NUM_THREADS=1; each script takes under about 90 s. Peak memory of the final scripts: at most 200 MB where I measured it. Two early test runs exceeded the 250 MB limit (606 and 439 MB) before I removed torch.
Check of (b) by brute force in d = 5 with 40,000 random points: matched / isotropic code 0.75, 0.74, 0.80 for three very different weights; the formula says 0.71 for all three. The independence of H is approximate at finite size.
