# 09 — Phase 9: Paged, Prefix-Cached, Quantized/KIVI, & SnapKV Caches + Policy Interfaces

> Companion guide to `crates/mnemosyne-nn/src/kv/{paged.rs, prefix.rs, quantized.rs, snapkv.rs, mod.rs}`, `crates/mnemosyne-nn/src/policy.rs`, and [ADR-0016](../adr/0016-paged-prefix-quantized-snapkv-cache-and-policy-interfaces.md).

---

## 1. Mathematical Foundations

### A. Paged KV & Copy-on-Write (`vLLM` PagedAttention)
Logical sequence position $t \in [0, S)$ maps to physical block index $\lfloor t / B \rfloor$ and intra-block slot $t \bmod B$, where each fixed-size physical block stores $[H_{\text{kv}}, B, D]$ K and V vectors with reference count $\text{rc} \ge 1$. Forking a sequence retains physical block IDs in $O(S / B)$ pointer increments; mutating a shared block ($\text{rc} > 1$) copies only that single $B$-token page (`COW`).

### B. Collision-Safe Prefix Caching
Hashes of length-$B$ aligned token blocks $h_k = H(h_{k-1}, \text{tokens}[kB..(k+1)B])$ index candidate immutable block chains, **gated by exact token sequence comparison** (`entry.tokens == query_tokens[..kB]`) to guarantee zero false-hit probability regardless of hash width.

### C. Quantized & `KIVI`-Style Asymmetric 2-Bit KV Cache
Transformer keys exhibit **channel-wise outliers** across tokens, whereas values vary more uniformly across feature channels within each token (Liu et al., *KIVI*):
- **Symmetric `Int8` / `Int4` (per-token, per-head):**
  $$d = \frac{\max_i |x_i|}{Q_{\max}}, \qquad q_i = \text{round}(x_i / d) \quad (Q_{\max}=127\text{ or }7)$$
- **Asymmetric `Kivi2Bit` (2-bit integer levels $\{0, 1, 2, 3\}$):**
  - **Keys (per-channel over flushed group of $G = 32$ tokens):**
    $$\alpha_{h,c} = \frac{\max_{t} K_{t,h,c} - \min_t K_{t,h,c}}{3.0}, \qquad z_{h,c} = \min_t K_{t,h,c}, \qquad \hat{K}_{t,h,c} = z_{h,c} + q_{t,h,c} \alpha_{h,c}$$
  - **Values (per-token across $D$ channels):**
    $$\alpha_{t,h} = \frac{\max_c V_{t,h,c} - \min_c V_{t,h,c}}{3.0}, \qquad z_{t,h} = \min_c V_{t,h,c}, \qquad \hat{V}_{t,h,c} = z_{t,h} + q_{t,h,c} \alpha_{t,h}$$
  - **Residual buffer:** The trailing $S \bmod G < G$ most recent tokens remain in exact FP32 until the group reaches size $G$ and flushes into packed 2-bit storage.

### D. `SnapKV` Eviction with Exact `RoPE` Tracking
Given an observation window $W$ at the end of a prompt, attention probabilities $A_{q,k}$ from $W$ to prefix keys are summed per prefix key slot $k$ and smoothed with a 1D max-pool of kernel width $K_{\text{pool}}$ (`pool_kernel_size = 5`):
$$I(k) = \max_{|j - k| \le \lfloor K_{\text{pool}}/2 \rfloor} \sum_{q \in W} \sum_{h} \text{softmax}_k\left(\frac{Q_{q,h} \cdot K_{k,h}}{\sqrt{d}}\right)$$
Always retain `[0 .. sink_tokens]` (attention sinks) $\cup$ top-$(M - \text{sinks} - W)$ pooled prefix positions $\cup$ `[S - W .. S]`, sorted chronologically while preserving `original_positions[slot]` and keeping `next_rope_position == S` **strictly monotonic**.

---

## 2. Tensor Dimensions & Worked Byte Example (`Qwen2.5-0.5B`)

`Qwen2.5-0.5B` has `L = 24` layers, `H_kv = 2`, `D = 64` (`K + V` = `24 * 2 * 64 * 2 = 6,144` scalar elements per token):
- **FP32 (`4 B/elem`):** `24,576 B/tok` (`24.0 KiB/tok` -> `16,384` tokens = `384 MiB` KV).
- **FP16 / BF16 (`2 B/elem`):** `12,288 B/tok` (`12.0 KiB/tok` -> **2.0x** smaller).
- **Int8 (`1 B` + `4 B` scale/128-or-64 elems):** `6,144 + 24*2*2*4 = 6,528 B/tok` (**3.76x** smaller).
- **Int4 (`0.5 B` + `4 B` scale/64 elems):** `3,072 + 384 = 3,456 B/tok` (**7.11x** smaller).
- **Kivi2Bit (steady state flushed groups of `G=32`):**
  - Payload: `24 * (K: 2*64*(32/4)/32 + V: 2*(64/4)) = 1,536 B/tok` (`0.25 B/elem`).
  - Metadata (FP32 `scale + zero`): K adds `8 B` per `(head, chan)` per `32` tokens = `768 B/tok`; V adds `8 B` per `(head, token)` = `384 B/tok`. Total flushed steady state = **`2,688 B/tok`** (**9.14x** smaller than FP32, plus FP32 residual tail for `< 32` tokens!).

---

## 3. Memory Representation & Ledger Accounting

- `BlockPool` (`kv/paged.rs`) holds individual `MemoryReservation` guards per physical block; releasing a sequence pushes blocks to `free_list` (instant reuse) or `reclaim_free_blocks()` drops reservations back to `MemoryLedger`.
- `QuantizedLayerKvCache` (`kv/quantized/mod.rs`) reports `QuantizedKvBytes { payload_bytes, metadata_bytes, residual_bytes }` and reconciles dynamically via `try_grow` / `try_shrink_to` when `Kivi2Bit` residual tails compact into 2-bit groups.
- **Cross-layer RoPE invariant (`layer_rope_position(layer_idx)`):** During model forward, layer `0` appends before layer `1` executes. Querying layer-specific `layer_rope_position(layer_idx)` guarantees every layer rotates `Q` and `K` at the identical logical sequence offset—especially critical during `prefill_chunked` and `SnapKV`!

---

## 4. Numerical Stability

- **Fused dequantized online softmax:** `QuantizedLayerKvCache::sdpa` dequantizes K/V element-by-element inside registers/tile loop (`tile_k = 64` or `G = 32` stack/workspace slice), **never** materializing a dequantized `[seq_len, head_dim]` FP32 tensor.
- **Zero-range quantization guards:** Zero vectors (`max_abs == 0` or `range <= 1e-12`) set `scale = 1.0` cleanly so zero divides never produce `NaN`.
- **`SnapKV` causality check:** Compares `original_positions[slot] <= query_abs_pos` rather than slot index, preventing temporal leakage if slots compact.

---

## 5. Computational Complexity

- Attention FLOPs remain $O(S^2 d)$ for exact backends (`Contiguous`, `Paged`, `Prefix`, `Quantized`).
- `SnapKV` bounds subsequent attention cost per decode step from $O(S d)$ down to $O(M d)$ once $S > M$, at the cost of $O(S \cdot W \cdot H_q \cdot d)$ one-time importance scoring during eviction.
- `prefill_chunked(chunk_size)` reduces peak activation tensors (`hidden`, `Q/K/V`, MLP `gate/up`) from $O(S \cdot \text{hidden})$ down to $O(C \cdot \text{hidden})$ (`C = 256` or `512`).

---

## 6. Memory Bandwidth Implications

For decode steps (`q_len = 1`), loading cached `K` and `V` vectors from DRAM dominates long-context latency. Compressing `24.6 KiB/tok` -> `6.5 KiB/tok` (`Int8`) or `~2.7 KiB/tok` (`Kivi2Bit`) cuts DRAM KV read traffic by **3.8x–9.1x**, though fused unpacking introduces extra bit-manipulation ALU instructions on CPU that make short contexts slightly slower while winning on DRAM-bound long contexts.

---

## 7. Hardware-Specific Optimizations (Future Opportunities)

- Current Phase 9 `Int4` / `Kivi2Bit` fused attention unpacks nibbles/2-bit slices scalar-by-element in `Rust`; vectorizing 16-element (`AVX2` `_mm256_shuffle_epi8`) or `NEON` `vqtbl1q_u8` LUT dequantization and Metal threadgroup-cached `Kivi2Bit` attention are high-impact next optimizations.

---

## 8. Trade-Offs & Adaptive Policy Guardrails

| Policy | Memory | Prefill/Decode Speed | Quality Impact | When Appropriate |
|---|---|---|---|---|
| `Contiguous` / `Paged F32` | Baseline (`1x`) | Fastest on small context | **Exact (`0` drift)** | Sufficient budget or strict accuracy |
| `PrefixCache` (Paged) | Saves `100%` of shared prefix KV | Skips prefix prefill compute | **Exact (`0` drift)** | Multi-turn chat / system prompts |
| `Int8` KV | **~3.8x** savings | Slight scalar unpack overhead | Near-zero (`delta PPL ~ 0.0`) | Safe default low-precision upgrade |
| `Int4` / `Kivi2Bit` | **~7x–9x** savings | Higher unpack cost vs FP32 | Noticeable at 2-bit on tiny models (`0.5B`) | Extreme context under hard RAM cap |
| `SnapKV` (`M` budget) | Caps KV at `M` (`O(1)` vs `S`) | Faster long-context decode (`O(Md)`) | Depends on keeping needle tokens | Explicitly opted-in long-context compression |

`StaticPolicyAdvisor` (`mnemosyne-nn/src/policy.rs`) enforces **opt-in quality guardrails**: it **never** enables `Int8`/`Int4`/`Kivi2Bit` unless `QualityConstraints::allow_lossy_kv == true`, and **never** enables `SnapKV` unless `allow_eviction == true`.

---

## Review Questions & Mini-Exercise
1. Why does `Kivi2Bit` quantize Keys **per-channel** across tokens while quantizing Values **per-token** across channels?
2. **Exercise:** Trace what would happen to query `RoPE` phases on Layer `1` vs Layer `0` during `prefill_chunked(tokens, 4, ...)` if `GroupedQueryAttention` queried `kv_cache.rope_position()` (Layer `0`) instead of `kv_cache.layer_rope_position(layer_idx)`.
