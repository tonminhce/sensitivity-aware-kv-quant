//! Command-line options of `run` and the helpers shared by all argument parsers.

use std::fmt::Display;
use std::path::PathBuf;
use std::str::FromStr;

use mnemosyne_core::{MnemosyneError, Result};
use mnemosyne_cpu::{KernelTier, dispatch::detect_best_tier};
use mnemosyne_engine::{LadderOrdering, PressureMetric};
use mnemosyne_models::safetensors::WeightLoadPrecision;
use mnemosyne_nn::{
    AttentionMode, KvMode, KvPrecision, KvPrecisionSchedule, KvSelectionStatistic,
    QualityCalibration,
};

/// Options for the runtime-derived per-layer KV schedule.
///
/// The schedule is derived from the measured **Key dynamic range** of each
/// layer, which is available after one forward pass and needs no labels and no
/// model evaluation. The layers with the widest dynamic range are the ones that
/// are most sensitive to KV quantization, so they are the ones that receive the
/// protected precision.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AutoLayerOptions {
    /// Precision given to the protected layers. Taken from `--kv-auto-protected`
    /// if explicitly passed, otherwise from `--kv-dtype` (default `Int8`).
    pub(crate) protected: KvPrecision,
    /// Tracks whether `--kv-auto-protected` was explicitly supplied.
    protected_explicit: bool,
    /// Precision given to every other layer.
    pub(crate) base: KvPrecision,
    /// Fraction of layers that receive the protected precision.
    pub(crate) fraction: f64,
    /// Which per-layer statistic decides which layers are protected.
    pub(crate) statistic: KvSelectionStatistic,
    /// How many prompt tokens the calibration pass consumes.
    pub(crate) calib_tokens: usize,
    /// Force full K/V dequantization statistics even when `Scale` or `ScaleSq`
    /// is selected (for diagnostics / benchmarking the fast path).
    pub(crate) full_stats: bool,
}

impl Default for AutoLayerOptions {
    fn default() -> Self {
        Self {
            protected: KvPrecision::Int8,
            protected_explicit: false,
            base: KvPrecision::Int4,
            fraction: 0.5,
            statistic: KvSelectionStatistic::Scale,
            calib_tokens: 128,
            full_stats: false,
        }
    }
}

/// Options of the `run` command.
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct RunCliOptions {
    pub(crate) model_dir: PathBuf,
    pub(crate) tokenizer_dir: Option<PathBuf>,
    pub(crate) prompt: String,
    pub(crate) max_tokens: usize,
    pub(crate) temperature: f32,
    pub(crate) top_k: usize,
    pub(crate) top_p: f32,
    pub(crate) seed: u64,
    pub(crate) max_context: usize,
    pub(crate) budget_mb: Option<usize>,
    pub(crate) threads: Option<usize>,
    pub(crate) prefill_threads: Option<usize>,
    pub(crate) decode_threads: Option<usize>,
    pub(crate) tier: Option<KernelTier>,
    pub(crate) add_special_tokens: bool,
    pub(crate) chat_mode: bool,
    pub(crate) system_prompt: Option<String>,
    pub(crate) dtype: Option<WeightLoadPrecision>,
    pub(crate) attention_mode: AttentionMode,
    pub(crate) kv_mode: KvMode,
    pub(crate) kv_precision: KvPrecision,
    pub(crate) kv_profile: KvPrecisionSchedule,
    /// When set, the per-layer schedule is **derived at runtime** from the
    /// measured Key dynamic range instead of being named on the command line.
    pub(crate) auto_layer: Option<AutoLayerOptions>,
    pub(crate) adaptive: bool,
    pub(crate) allow_lossy_kv: bool,
    pub(crate) allow_eviction: bool,
    pub(crate) allow_extreme_quant: bool,
    pub(crate) adaptive_soft_pct: Option<usize>,
    pub(crate) adaptive_high_pct: Option<usize>,
    pub(crate) adaptive_pressure_metric: PressureMetric,
    pub(crate) ladder_ordering: LadderOrdering,
    pub(crate) quality_calibration: Option<QualityCalibration>,
    pub(crate) require_retrieval_safe: bool,
    pub(crate) max_relative_ppl_delta: Option<f64>,
    pub(crate) prefill_chunk: Option<usize>,
    pub(crate) snapkv_budget: Option<usize>,
    pub(crate) snapkv_window: Option<usize>,
    pub(crate) snapkv_sinks: Option<usize>,
    pub(crate) eval_ppl: bool,
    pub(crate) eval_prefix_len: usize,
    pub(crate) dump_logits: Option<PathBuf>,
    pub(crate) dump_logits_positions: usize,
    pub(crate) enable_profile: bool,
    pub(crate) verify_json: Option<PathBuf>,
    pub(crate) json_output: bool,
}

impl Default for RunCliOptions {
    fn default() -> Self {
        Self {
            model_dir: PathBuf::new(),
            tokenizer_dir: None,
            prompt: String::from("The capital of France is"),
            max_tokens: 32,
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            seed: 42,
            max_context: 512,
            budget_mb: None,
            threads: None,
            prefill_threads: None,
            decode_threads: None,
            tier: None,
            add_special_tokens: true,
            chat_mode: false,
            system_prompt: None,
            dtype: None,
            attention_mode: AttentionMode::StandardSdpa,
            kv_mode: KvMode::Contiguous,
            kv_precision: KvPrecision::F32,
            kv_profile: KvPrecisionSchedule::Uniform,
            auto_layer: None,
            adaptive: false,
            allow_lossy_kv: false,
            allow_eviction: false,
            allow_extreme_quant: false,
            adaptive_soft_pct: None,
            adaptive_high_pct: None,
            adaptive_pressure_metric: PressureMetric::default(),
            ladder_ordering: LadderOrdering::default(),
            quality_calibration: None,
            require_retrieval_safe: false,
            max_relative_ppl_delta: None,
            prefill_chunk: None,
            snapkv_budget: None,
            snapkv_window: None,
            snapkv_sinks: None,
            eval_ppl: false,
            eval_prefix_len: 0,
            dump_logits: None,
            dump_logits_positions: 1,
            enable_profile: false,
            verify_json: None,
            json_output: false,
        }
    }
}

/// Returns the value that follows `flag`.
pub(crate) fn next_arg_value(
    args: &mut impl Iterator<Item = String>,
    flag: &str,
) -> Result<String> {
    args.next().ok_or_else(|| MnemosyneError::InvalidParameter {
        name: "cli_arg",
        reason: format!("missing value for {flag}"),
    })
}

/// Parses the value that follows `flag`. `name` identifies the parameter in errors.
pub(crate) fn next_parsed<T>(
    args: &mut impl Iterator<Item = String>,
    flag: &str,
    name: &'static str,
) -> Result<T>
where
    T: FromStr,
    T::Err: Display,
{
    let raw = next_arg_value(args, flag)?;
    raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
        name,
        reason: format!("invalid value '{raw}' for {flag}: {e}"),
    })
}

fn parse_tier(raw: &str) -> Result<Option<KernelTier>> {
    match raw {
        "auto" => Ok(None),
        "scalar" => Ok(Some(KernelTier::ScalarReference)),
        "blocked" => Ok(Some(KernelTier::BlockedSafe)),
        "simd" => Ok(Some(detect_best_tier())),
        other => Err(MnemosyneError::InvalidParameter {
            name: "tier",
            reason: format!("expected auto|scalar|blocked|simd, got {other}"),
        }),
    }
}

fn read_quality_calibration(path: &str) -> Result<QualityCalibration> {
    let error = |reason: String| MnemosyneError::InvalidParameter {
        name: "quality_calibration",
        reason,
    };
    let text =
        std::fs::read_to_string(path).map_err(|e| error(format!("failed to read {path}: {e}")))?;
    serde_json::from_str(&text)
        .map_err(|e| error(format!("invalid quality calibration JSON in {path}: {e}")))
}

/// Parses the options of `run`.
#[allow(clippy::too_many_lines)]
pub(crate) fn parse_run_args(mut args: impl Iterator<Item = String>) -> Result<RunCliOptions> {
    let args = &mut args;
    let mut opts = RunCliOptions::default();
    let mut model_dir: Option<PathBuf> = None;

    while let Some(arg) = args.next() {
        let flag = arg.as_str();
        match flag {
            "--model-dir" | "--model" => model_dir = Some(next_arg_value(args, flag)?.into()),
            "--tokenizer-dir" => opts.tokenizer_dir = Some(next_arg_value(args, flag)?.into()),
            "--dtype" => {
                opts.dtype = Some(WeightLoadPrecision::parse(&next_arg_value(args, flag)?)?);
            }

            // Prompt and sampling.
            "--prompt" => opts.prompt = next_arg_value(args, flag)?,
            "--no-special-tokens" => opts.add_special_tokens = false,
            "--chat" => opts.chat_mode = true,
            "--system" => opts.system_prompt = Some(next_arg_value(args, flag)?),
            "--max-tokens" => opts.max_tokens = next_parsed(args, flag, "max_tokens")?,
            "--temperature" => opts.temperature = next_parsed(args, flag, "temperature")?,
            "--top-k" => opts.top_k = next_parsed(args, flag, "top_k")?,
            "--top-p" => opts.top_p = next_parsed(args, flag, "top_p")?,
            "--seed" => opts.seed = next_parsed(args, flag, "seed")?,

            // Execution.
            "--max-context" => opts.max_context = next_parsed(args, flag, "max_context")?,
            "--budget-mb" => opts.budget_mb = Some(next_parsed(args, flag, "budget_mb")?),
            "--threads" => opts.threads = Some(next_parsed(args, flag, "threads")?),
            "--prefill-threads" => {
                opts.prefill_threads = Some(next_parsed(args, flag, "prefill_threads")?);
            }
            "--decode-threads" => {
                opts.decode_threads = Some(next_parsed(args, flag, "decode_threads")?);
            }
            "--tier" => opts.tier = parse_tier(&next_arg_value(args, flag)?)?,
            "--attention" => {
                opts.attention_mode = AttentionMode::parse(&next_arg_value(args, flag)?)?;
            }
            "--prefill-chunk" => {
                opts.prefill_chunk = Some(next_parsed(args, flag, "prefill_chunk")?);
            }
            "--profile" => opts.enable_profile = true,

            // KV cache.
            "--kv-mode" => opts.kv_mode = KvMode::parse(&next_arg_value(args, flag)?)?,
            "--kv-dtype" => opts.kv_precision = KvPrecision::parse(&next_arg_value(args, flag)?)?,
            "--kv-profile" => {
                let raw = next_arg_value(args, flag)?;
                if raw.eq_ignore_ascii_case("auto") {
                    // The schedule is derived at runtime from the measured Key
                    // dynamic range. Preserve any earlier `--auto-layer-*` flags
                    // instead of overwriting them with defaults.
                    let _ = opts.auto_layer.get_or_insert_default();
                } else {
                    opts.kv_profile = KvPrecisionSchedule::parse(&raw)?;
                }
            }
            "--kv-auto-protected" => {
                let protected = KvPrecision::parse(&next_arg_value(args, flag)?)?;
                let auto = opts.auto_layer.get_or_insert_default();
                auto.protected = protected;
                auto.protected_explicit = true;
            }
            "--kv-auto-base" => {
                let base = KvPrecision::parse(&next_arg_value(args, flag)?)?;
                opts.auto_layer.get_or_insert_default().base = base;
            }
            "--kv-auto-statistic" => {
                let statistic = KvSelectionStatistic::parse(&next_arg_value(args, flag)?).map_err(
                    |reason| MnemosyneError::InvalidParameter {
                        name: "kv-auto-statistic",
                        reason,
                    },
                )?;
                opts.auto_layer.get_or_insert_default().statistic = statistic;
            }
            "--kv-auto-full-stats" => opts.auto_layer.get_or_insert_default().full_stats = true,
            "--auto-layer-frac" => {
                let fraction = next_parsed(args, flag, "auto-layer-frac")?;
                opts.auto_layer.get_or_insert_default().fraction = fraction;
            }
            "--auto-layer-calib-tokens" => {
                let calib_tokens = next_parsed(args, flag, "auto-layer-calib-tokens")?;
                opts.auto_layer.get_or_insert_default().calib_tokens = calib_tokens;
            }
            "--snapkv-budget" => {
                opts.snapkv_budget = Some(next_parsed(args, flag, "snapkv_budget")?);
            }
            "--snapkv-window" => {
                opts.snapkv_window = Some(next_parsed(args, flag, "snapkv_window")?);
            }
            "--snapkv-sinks" => opts.snapkv_sinks = Some(next_parsed(args, flag, "snapkv_sinks")?),

            // Adaptive controller.
            "--adaptive" => opts.adaptive = true,
            "--allow-lossy-kv" => opts.allow_lossy_kv = true,
            "--allow-eviction" => opts.allow_eviction = true,
            "--allow-extreme-quant" => opts.allow_extreme_quant = true,
            "--adaptive-soft-pct" => {
                opts.adaptive_soft_pct = Some(next_parsed(args, flag, "adaptive_soft_pct")?);
            }
            "--adaptive-high-pct" => {
                opts.adaptive_high_pct = Some(next_parsed(args, flag, "adaptive_high_pct")?);
            }
            "--adaptive-pressure-metric" => {
                opts.adaptive_pressure_metric =
                    PressureMetric::parse(&next_arg_value(args, flag)?)?;
            }
            "--ladder-ordering" => {
                opts.ladder_ordering = LadderOrdering::parse(&next_arg_value(args, flag)?)?;
            }
            "--quality-calibration" => {
                let path = next_arg_value(args, flag)?;
                opts.quality_calibration = Some(read_quality_calibration(&path)?);
            }
            "--require-retrieval-safe" => opts.require_retrieval_safe = true,
            "--max-relative-ppl-delta" => {
                opts.max_relative_ppl_delta =
                    Some(next_parsed(args, flag, "max_relative_ppl_delta")?);
            }

            // Evaluation and output.
            "--eval-ppl" => opts.eval_ppl = true,
            "--eval-prefix-len" => {
                opts.eval_prefix_len = next_parsed(args, flag, "eval_prefix_len")?;
            }
            "--dump-logits" => opts.dump_logits = Some(next_arg_value(args, flag)?.into()),
            "--dump-logits-positions" => {
                opts.dump_logits_positions = next_parsed(args, flag, "dump_logits_positions")?;
                if opts.dump_logits_positions == 0 {
                    return Err(MnemosyneError::InvalidParameter {
                        name: "dump_logits_positions",
                        reason: "must be >= 1".to_string(),
                    });
                }
            }
            "--verify-json" => opts.verify_json = Some(next_arg_value(args, flag)?.into()),
            "--json" => opts.json_output = true,
            "-h" | "--help" => {
                println!(
                    "USAGE:\n\tmnemosyne run --model <FILE_OR_DIR> [--tokenizer-dir <DIR>] [--prompt <TEXT>] [--chat] [--system <TEXT>] \
                     [--dtype auto|f32|bf16|f16|q8_0|q4_0] [--max-tokens N] [--temperature F] [--top-k K] [--top-p P] \
                     [--seed S] [--max-context N] [--budget-mb MB] [--threads N] [--prefill-threads N] [--decode-threads N] \
                     [--tier auto|scalar|blocked|simd] [--no-special-tokens] [--eval-ppl] [--profile] [--verify-json PATH] [--json]"
                );
                std::process::exit(0);
            }
            other => {
                return Err(MnemosyneError::InvalidParameter {
                    name: "cli_arg",
                    reason: format!("unknown flag for run: {other}"),
                });
            }
        }
    }

    opts.model_dir = model_dir.ok_or_else(|| MnemosyneError::InvalidParameter {
        name: "model_dir",
        reason: "--model <FILE_OR_DIR> (or --model-dir) is required".to_string(),
    })?;
    if let Some(auto) = &mut opts.auto_layer {
        if !auto.protected_explicit && opts.kv_precision != KvPrecision::F32 {
            auto.protected = opts.kv_precision;
        }
    }
    Ok(opts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<RunCliOptions> {
        parse_run_args(args.iter().map(|s| (*s).to_string()))
    }

    #[test]
    fn values_and_defaults() {
        let opts = parse(&["--model", "m", "--top-k", "7", "--threads", "3", "--json"])
            .expect("valid arguments");
        assert_eq!(opts.model_dir, PathBuf::from("m"));
        assert_eq!(
            (opts.top_k, opts.threads, opts.json_output),
            (7, Some(3), true)
        );
        assert_eq!(
            (opts.max_tokens, opts.max_context, opts.seed),
            (32, 512, 42)
        );
        assert!(opts.auto_layer.is_none());
    }

    #[test]
    fn auto_profile_keeps_earlier_flags_and_takes_the_kv_dtype() {
        let base = [
            "--model",
            "m",
            "--auto-layer-frac",
            "0.25",
            "--kv-profile",
            "auto",
        ];
        let auto = |extra: &[&str]| {
            let args = [&base[..], extra].concat();
            parse(&args)
                .expect("valid arguments")
                .auto_layer
                .expect("auto")
        };
        assert!((auto(&[]).fraction - 0.25).abs() < f64::EPSILON);
        assert_eq!(auto(&[]).protected, KvPrecision::Int8);
        assert_eq!(
            auto(&["--kv-dtype", "int8k4v"]).protected,
            KvPrecision::Int8KInt4V
        );
        let explicit = auto(&["--kv-dtype", "int8k4v", "--kv-auto-protected", "f16"]);
        assert_eq!(explicit.protected, KvPrecision::F16);
    }

    #[test]
    fn errors() {
        assert!(parse(&[]).is_err());
        assert!(parse(&["--model"]).is_err());
        assert!(parse(&["--model", "m", "--seed", "x"]).is_err());
        assert!(parse(&["--model", "m", "--dump-logits-positions", "0"]).is_err());
        assert!(parse(&["--model", "m", "--unknown"]).is_err());
    }
}
