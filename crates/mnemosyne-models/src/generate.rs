//! Autoregressive text generation loop, greedy/top-k/top-p sampling, & telemetry.

use std::sync::Arc;
use std::time::Instant;

use mnemosyne_core::{MemoryLedger, MnemosyneError, Result};
use mnemosyne_cpu::{ExecutionConfig, get_execution_config, set_execution_config};
use mnemosyne_nn::{ForwardProfile, KvCache, ManagedKvCache, TransformerConfig, TransformerModel};

use crate::tokenizer::TextTokenizer;

/// Overrides the thread count during a run and restores the configuration afterwards.
struct ThreadOverride {
    base: ExecutionConfig,
}

impl ThreadOverride {
    fn new() -> Self {
        Self {
            base: get_execution_config(),
        }
    }

    /// Uses `threads` from now on; `None` selects the thread count from before the run.
    fn set(&self, threads: Option<usize>) {
        set_execution_config(ExecutionConfig {
            num_threads: threads.map_or(self.base.num_threads, |n| Some(n.max(1))),
            ..self.base
        });
    }
}

impl Drop for ThreadOverride {
    fn drop(&mut self) {
        set_execution_config(self.base);
    }
}

/// Autoregressive sampling and stopping configuration.
#[derive(Debug, Clone)]
pub struct GenerationConfig {
    /// Maximum number of new tokens to sample after prompt prefill.
    pub max_new_tokens: usize,
    /// Sampling temperature (`<= 0.0` triggers deterministic greedy `argmax`).
    pub temperature: f32,
    /// Optional top-k truncation (`0` disables top-k filtering).
    pub top_k: usize,
    /// Optional nucleus probability threshold `(0.0..=1.0]`.
    pub top_p: f32,
    /// Deterministic PRNG seed for stochastic sampling.
    pub seed: u64,
    /// Stop token IDs (in addition to `model.config.eos_token_ids` if caller wishes).
    pub stop_tokens: Vec<i32>,
    /// Optional thread-count override used only during prompt prefill.
    pub prefill_threads: Option<usize>,
    /// Optional thread-count override used only during autoregressive decode.
    pub decode_threads: Option<usize>,
    /// Collect cumulative per-operator forward timings separated into prefill & decode profiles.
    pub enable_profile: bool,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 32,
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            seed: 42,
            stop_tokens: Vec::new(),
            prefill_threads: None,
            decode_threads: None,
            enable_profile: false,
        }
    }
}

/// Measured latency, throughput, and memory metrics from one generation run.
#[derive(Debug, Clone)]
pub struct GenerationMetrics {
    /// Number of prompt tokens processed during prefill.
    pub prompt_tokens: usize,
    /// Number of newly generated tokens emitted.
    pub generated_tokens: usize,
    /// Time to first generated token (`prefill` + first sample) in milliseconds.
    pub ttft_ms: f64,
    /// Prompt tokens processed per second during prefill.
    pub prefill_tok_per_sec: f64,
    /// Total decode wall time (excluding first token emitted after prefill) in ms.
    pub decode_ms: f64,
    /// Average Time Per Output Token across decode steps (`steps = generated_tokens - 1` or `1`).
    pub tpot_ms: f64,
    /// Decode tokens per second.
    pub decode_tok_per_sec: f64,
    /// Peak `MemoryLedger` managed bytes observed during the generation run.
    pub peak_tracked_bytes: usize,
    /// Weight bytes managed in `MemoryLedger`.
    pub weights_bytes: usize,
    /// KV cache bytes reserved in `MemoryLedger`.
    pub kv_cache_bytes: usize,
    /// Optional operator timing breakdown for prompt prefill.
    pub prefill_profile: Option<ForwardProfile>,
    /// Optional cumulative operator timing breakdown across decode steps.
    pub decode_profile: Option<ForwardProfile>,
}

#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[allow(clippy::cast_precision_loss)]
    fn next_f32_unit(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) / ((1_u32 << 24) as f32)
    }
}

/// Samples or greedily selects the next token ID from unnormalized `logits`.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub fn select_next_token(
    logits: &[f32],
    cfg: &GenerationConfig,
    seed_state: &mut u64,
) -> Result<i32> {
    if logits.is_empty() {
        return Err(MnemosyneError::InvalidShape {
            reason: "cannot sample from empty logits".to_string(),
        });
    }
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            return Err(MnemosyneError::InvalidParameter {
                name: "logits",
                reason: format!("encountered NaN logit at index {idx}"),
            });
        }
    }

    if cfg.temperature <= 0.0 {
        let best = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(idx, _)| idx);
        return i32::try_from(best).map_err(|_| MnemosyneError::SizeOverflow {
            context: "greedy token id fits in i32",
        });
    }

    let inv_temp = 1.0_f32 / cfg.temperature;
    let mut candidates: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v * inv_temp))
        .collect();
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

    if cfg.top_k > 0 && cfg.top_k < candidates.len() {
        candidates.truncate(cfg.top_k);
    }

    let max_l = candidates[0].1;
    let mut sum = 0.0_f64;
    let mut probs: Vec<(usize, f64)> = Vec::with_capacity(candidates.len());
    for (idx, l) in candidates {
        let e = f64::from(l - max_l).exp();
        sum += e;
        probs.push((idx, e));
    }
    for (_, p) in &mut probs {
        *p /= sum;
    }

    if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        let mut cum = 0.0_f64;
        let mut keep = 0_usize;
        for (_, p) in &probs {
            cum += *p;
            keep += 1;
            if cum >= f64::from(cfg.top_p) {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let re_sum: f64 = probs.iter().map(|(_, p)| *p).sum();
        for (_, p) in &mut probs {
            *p /= re_sum;
        }
    }

    let mut rng = SplitMix64(*seed_state);
    let u = f64::from(rng.next_f32_unit());
    *seed_state = rng.0;
    let mut cum = 0.0_f64;
    let mut chosen = probs[0].0;
    for (idx, p) in probs {
        cum += p;
        chosen = idx;
        if u <= cum {
            break;
        }
    }
    i32::try_from(chosen).map_err(|_| MnemosyneError::SizeOverflow {
        context: "sampled token id fits in i32",
    })
}

/// The model side of a generation run: what one forward pass is and what happens around it.
pub trait GenerationBackend {
    /// Processes the whole prompt and returns the logits of its last token.
    fn prefill(
        &mut self,
        prompt_tokens: &[i32],
        profile: Option<&mut ForwardProfile>,
    ) -> Result<Vec<f32>>;

    /// Processes one generated token and returns the logits of the next one.
    ///
    /// `step` is the number of tokens generated so far.
    fn decode(
        &mut self,
        step: usize,
        token: i32,
        profile: Option<&mut ForwardProfile>,
    ) -> Result<Vec<f32>>;
}

/// Tokenizer and callback that receive the generated text piece by piece.
pub type TextOutput<'a> = (&'a TextTokenizer, &'a mut dyn FnMut(&str));

/// Emits the text of a growing token sequence.
struct TextStream<'a> {
    output: TextOutput<'a>,
    emitted: String,
}

impl TextStream<'_> {
    /// Emits the new text of `tokens`.
    ///
    /// Incomplete UTF-8 sequences at the end are held back until the text is `complete`.
    fn update(&mut self, tokens: &[i32], complete: bool) -> Result<()> {
        let (tokenizer, on_text) = &mut self.output;
        let decoded = tokenizer.decode(tokens, true)?;
        let text = if complete {
            decoded.as_str()
        } else {
            decoded.trim_end_matches('\u{FFFD}')
        };
        if let Some(piece) = text.strip_prefix(self.emitted.as_str())
            && !piece.is_empty()
        {
            on_text(piece);
            self.emitted.push_str(piece);
        }
        Ok(())
    }
}

/// Runs prefill and autoregressive decode on `backend`.
///
/// Returns the generated token ids, without the stop token, and the metrics.
#[allow(clippy::cast_precision_loss)]
pub fn run_generation(
    backend: &mut impl GenerationBackend,
    model_cfg: &TransformerConfig,
    prompt_tokens: &[i32],
    gen_cfg: &GenerationConfig,
    ledger: &Arc<MemoryLedger>,
    output: Option<TextOutput<'_>>,
) -> Result<(Vec<i32>, GenerationMetrics)> {
    if prompt_tokens.is_empty() {
        return Err(MnemosyneError::InvalidShape {
            reason: "generation requires at least 1 prompt token".to_string(),
        });
    }
    let is_stop = |token: i32| {
        model_cfg.eos_token_ids.contains(&token) || gen_cfg.stop_tokens.contains(&token)
    };
    let mut stream = output.map(|output| TextStream {
        output,
        emitted: String::new(),
    });
    let mut prefill_profile = gen_cfg.enable_profile.then(ForwardProfile::default);
    let mut decode_profile = gen_cfg.enable_profile.then(ForwardProfile::default);
    let mut rng_state = gen_cfg.seed;

    let threads = ThreadOverride::new();
    threads.set(gen_cfg.prefill_threads);
    let prefill_start = Instant::now();
    let logits = backend.prefill(prompt_tokens, prefill_profile.as_mut())?;
    let mut token = select_next_token(&logits, gen_cfg, &mut rng_state)?;
    let ttft_secs = prefill_start.elapsed().as_secs_f64();

    let mut generated = Vec::new();
    let mut decode_secs = 0.0_f64;
    if gen_cfg.max_new_tokens > 0 && !is_stop(token) {
        generated.push(token);
        if let Some(stream) = &mut stream {
            stream.update(&generated, false)?;
        }
        threads.set(gen_cfg.decode_threads);
        let decode_start = Instant::now();
        for step in 1..gen_cfg.max_new_tokens {
            let logits = backend.decode(step, token, decode_profile.as_mut())?;
            token = select_next_token(&logits, gen_cfg, &mut rng_state)?;
            if is_stop(token) {
                break;
            }
            generated.push(token);
            if let Some(stream) = &mut stream {
                stream.update(&generated, false)?;
            }
        }
        if let Some(stream) = &mut stream {
            stream.update(&generated, true)?;
        }
        decode_secs = decode_start.elapsed().as_secs_f64();
    }

    let decode_steps = generated.len().saturating_sub(1) as f64;
    let ratio = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
    let snapshot = ledger.snapshot()?;
    let metrics = GenerationMetrics {
        prompt_tokens: prompt_tokens.len(),
        generated_tokens: generated.len(),
        ttft_ms: ttft_secs * 1000.0,
        prefill_tok_per_sec: (prompt_tokens.len() as f64) / ttft_secs.max(1e-9),
        decode_ms: decode_secs * 1000.0,
        tpot_ms: ratio(decode_secs * 1000.0, decode_steps),
        decode_tok_per_sec: ratio(decode_steps, decode_secs),
        peak_tracked_bytes: snapshot.peak_bytes,
        weights_bytes: snapshot.weights_bytes,
        kv_cache_bytes: snapshot.kv_cache_bytes,
        prefill_profile,
        decode_profile,
    };
    Ok((generated, metrics))
}

struct ContiguousBackend<'a> {
    model: &'a TransformerModel,
    kv: &'a mut KvCache,
    ledger: &'a Arc<MemoryLedger>,
}

impl GenerationBackend for ContiguousBackend<'_> {
    fn prefill(
        &mut self,
        prompt_tokens: &[i32],
        profile: Option<&mut ForwardProfile>,
    ) -> Result<Vec<f32>> {
        self.model
            .forward_next_token_logits_profiled(prompt_tokens, self.kv, self.ledger, profile)?
            .to_vec_f32()
    }

    fn decode(
        &mut self,
        _step: usize,
        token: i32,
        profile: Option<&mut ForwardProfile>,
    ) -> Result<Vec<f32>> {
        self.prefill(&[token], profile)
    }
}

struct ManagedBackend<'a> {
    model: &'a TransformerModel,
    kv: &'a mut ManagedKvCache,
    ledger: &'a Arc<MemoryLedger>,
    /// Tokens per prefill pass; `None` runs the prompt in one pass.
    prefill_chunk: Option<usize>,
}

impl GenerationBackend for ManagedBackend<'_> {
    fn prefill(
        &mut self,
        prompt_tokens: &[i32],
        profile: Option<&mut ForwardProfile>,
    ) -> Result<Vec<f32>> {
        match self.prefill_chunk {
            Some(chunk) if chunk > 0 && prompt_tokens.len() > chunk => {
                self.model
                    .prefill_chunked(prompt_tokens, chunk, self.kv, self.ledger, profile)?
            }
            _ => self.model.forward_next_token_logits_with_cache(
                prompt_tokens,
                self.kv,
                self.ledger,
                profile,
            )?,
        }
        .to_vec_f32()
    }

    fn decode(
        &mut self,
        _step: usize,
        token: i32,
        profile: Option<&mut ForwardProfile>,
    ) -> Result<Vec<f32>> {
        self.model
            .forward_next_token_logits_with_cache(&[token], self.kv, self.ledger, profile)?
            .to_vec_f32()
    }
}

/// Generates text with a contiguous FP32 [`KvCache`], invoking `on_text(&str)` with each
/// newly decoded UTF-8 piece and returning `(generated_token_ids, metrics)`.
pub fn generate_tokens<F>(
    model: &TransformerModel,
    tokenizer: &TextTokenizer,
    kv_cache: &mut KvCache,
    prompt_tokens: &[i32],
    gen_cfg: &GenerationConfig,
    ledger: &Arc<MemoryLedger>,
    mut on_text: F,
) -> Result<(Vec<i32>, GenerationMetrics)>
where
    F: FnMut(&str),
{
    let max_needed = prompt_tokens.len().saturating_add(gen_cfg.max_new_tokens);
    if max_needed > kv_cache.max_seq_len() {
        return Err(MnemosyneError::InvalidParameter {
            name: "max_seq_len",
            reason: format!(
                "prompt ({}) + max_new_tokens ({}) exceeds KvCache capacity ({})",
                prompt_tokens.len(),
                gen_cfg.max_new_tokens,
                kv_cache.max_seq_len()
            ),
        });
    }
    let mut backend = ContiguousBackend {
        model,
        kv: kv_cache,
        ledger,
    };
    run_generation(
        &mut backend,
        &model.config,
        prompt_tokens,
        gen_cfg,
        ledger,
        Some((tokenizer, &mut on_text)),
    )
}

/// Generates text with any [`ManagedKvCache`] (`Contiguous`, `Paged`, `Quantized`/`Kivi2Bit`,
/// or `SnapKv`) and an optional prefill chunk size.
#[allow(clippy::too_many_arguments)]
pub fn generate_tokens_with_cache<F>(
    model: &TransformerModel,
    tokenizer: &TextTokenizer,
    kv_cache: &mut ManagedKvCache,
    prompt_tokens: &[i32],
    prefill_chunk_size: Option<usize>,
    gen_cfg: &GenerationConfig,
    ledger: &Arc<MemoryLedger>,
    mut on_text: F,
) -> Result<(Vec<i32>, GenerationMetrics)>
where
    F: FnMut(&str),
{
    let mut backend = ManagedBackend {
        model,
        kv: kv_cache,
        ledger,
        prefill_chunk: prefill_chunk_size,
    };
    run_generation(
        &mut backend,
        &model.config,
        prompt_tokens,
        gen_cfg,
        ledger,
        Some((tokenizer, &mut on_text)),
    )
}
