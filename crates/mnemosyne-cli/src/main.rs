//! Command-line entrypoint for Project Mnemosyne (Phase 5 real-model inference & diagnostics).

mod args;
mod diagnostics;
mod eval_ppl;
mod generation;
mod inspect;
mod kv_stats;
mod loading;
mod run;
mod verify_hf;

use std::process::ExitCode;

/// Reuses tensor buffers between layers instead of returning them to the system.
#[global_allocator]
static ALLOCATOR: mnemosyne_cpu::RecyclingAllocator = mnemosyne_cpu::RecyclingAllocator::new();

/// Converts bytes to MiB for display.
#[allow(clippy::cast_precision_loss)]
fn mib(bytes: usize) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn print_help() {
    println!(
        "Project Mnemosyne v{}\n\
         Memory-aware, research-grade LLM inference runtime\n\n\
         USAGE:\n\
         \tmnemosyne <COMMAND> [OPTIONS]\n\n\
         COMMANDS:\n\
         \tinspect-model  Inspect config.json, safetensors dtypes/shapes, and memory estimates\n\
         \trun            Load a Hugging Face safetensors model and generate text\n\
         \tkv-stats       Report the per-layer KV dynamic range of a model\n\n\
         \tinfo           Inspect host CPU, SIMD capabilities, and backend status\n\
         \tself-check     Run core layout, storage, view, scalar kernel, and ledger invariants\n\
         \tverify-tiny    Verify synthetic Llama Transformer prefill + KV-cache decode invariants\n\
         \thelp           Show this help message\n\
         \tversion        Show version information",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let Some(cmd) = args.next() else {
        print_help();
        return ExitCode::SUCCESS;
    };

    let result = match cmd.as_str() {
        "inspect-model" => inspect::run_inspect_model(args),
        "run" => run::run_inference_cmd(args),
        "kv-stats" => kv_stats::run_kv_stats_cmd(args),
        "info" => {
            diagnostics::run_info();
            Ok(())
        }
        "self-check" => diagnostics::run_self_check(),
        "verify-tiny" => diagnostics::run_verify_tiny(),
        "help" | "-h" | "--help" => {
            print_help();
            Ok(())
        }
        "version" | "-V" | "--version" => {
            println!("mnemosyne {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        other => {
            eprintln!("Unknown command: {other}\n");
            print_help();
            return ExitCode::FAILURE;
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("FAIL: {err}");
            ExitCode::FAILURE
        }
    }
}
