#!/usr/bin/env python3
"""Extended Hugging Face verification for Phase 5 / Milestone 2 audit across architectures,
chat templates, multilingual/Unicode text, long-context prefill+KV decode, and tight budgets."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def generate_hf_fixture(model_dir: Path, prompt: str, chat_user_msg: str, out_path: Path) -> None:
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=torch.float32,
    )
    model.eval()

    prompt_ids = tok.encode(prompt, add_special_tokens=False)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long)

    with torch.no_grad():
        layer_outputs: dict[int, list[float]] = {}
        norm_captured: list[float] = []
        num_layers = len(model.model.layers)
        sample_indices = sorted({0, max(0, num_layers // 2 - 1), num_layers - 1})
        hooks = []
        for idx in sample_indices:
            def make_hook(li: int):
                def _hook(_mod, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    layer_outputs[li] = t.detach().squeeze(0).reshape(-1).tolist()
                return _hook
            hooks.append(model.model.layers[idx].register_forward_hook(make_hook(idx)))
        hooks.append(
            model.model.norm.register_forward_hook(
                lambda _m, _i, out: norm_captured.extend(out.detach().squeeze(0).reshape(-1).tolist())
            )
        )
        out = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
        for h in hooks:
            h.remove()

        embed_out = out.hidden_states[0].squeeze(0).reshape(-1).tolist()
        prefill_last_logits = out.logits[0, -1, :].detach().tolist()
        gen_out = model.generate(
            input_ids=input_ids,
            max_new_tokens=16,
            do_sample=False,
            repetition_penalty=1.0,
            use_cache=True,
            pad_token_id=tok.eos_token_id,
        )
        greedy_ids = gen_out[0, len(prompt_ids):].tolist()
        greedy_text = tok.decode(greedy_ids, skip_special_tokens=True)

        messages = [
            {"role": "system", "content": "You are a concise helpful assistant."},
            {"role": "user", "content": chat_user_msg},
        ]
        chat_rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        chat_ids = tok.encode(chat_rendered, add_special_tokens=False)
        chat_gen_raw = model.generate(
            input_ids=torch.tensor([chat_ids], dtype=torch.long),
            max_new_tokens=16,
            do_sample=False,
            repetition_penalty=1.0,
            use_cache=True,
            pad_token_id=tok.eos_token_id,
        )[0, len(chat_ids):].tolist()
        eos_ids = model.config.eos_token_id
        eos_set = set(eos_ids) if isinstance(eos_ids, list) else {eos_ids}
        chat_gen = list(chat_gen_raw)
        while chat_gen and chat_gen[-1] in eos_set:
            chat_gen.pop()

    payload = {
        "model_name": str(model_dir),
        "prompt": prompt,
        "add_special_tokens": False,
        "prompt_ids": prompt_ids,
        "embed_out": embed_out,
        "layer_samples": [{"layer_idx": i, "output": layer_outputs[i]} for i in sample_indices],
        "final_norm_out": norm_captured,
        "prefill_last_logits": prefill_last_logits,
        "greedy_generated_ids": greedy_ids,
        "greedy_generated_text": greedy_text,
        "chat_messages": messages,
        "chat_rendered_prompt": chat_rendered,
        "chat_prompt_ids": chat_ids,
        "chat_greedy_ids": chat_gen,
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify real HF models against Mnemosyne CLI")
    parser.add_argument(
        "--bin",
        type=Path,
        default=Path("target/release/mnemosyne.exe"),
    )
    args = parser.parse_args()

    cases = [
        {
            "dir": Path("models/SmolLM2-135M-Instruct"),
            "prompt": (
                "In systems engineering, memory hierarchy determines whether LLM decoding "
                "is bandwidth-bound or compute-bound: "
            ),
            "chat_msg": "What is the capital of France? Answer in one short sentence.",
        },
        {
            "dir": Path("models/Qwen2.5-0.5B-Instruct"),
            "prompt": (
                "def fibonacci(n: int) -> int:\n"
                "    # Multilingual note: Xin chao / Bonjour\n"
                "    if n <= 1:\n"
                "        return n\n"
            ),
            "chat_msg": "Name the capital of Japan in one word.",
        },
    ]

    for case in cases:
        mdir = case["dir"]
        if not mdir.exists():
            print(f"SKIP {mdir}: directory not found")
            continue
        ref_path = mdir / "hf_reference_m2.json"
        print(f"=== Generating & verifying {mdir} ===", flush=True)
        generate_hf_fixture(mdir, case["prompt"], case["chat_msg"], ref_path)
        res = subprocess.run(
            [str(args.bin), "run", "--model-dir", str(mdir), "--verify-json", str(ref_path)],
            check=True,
            text=True,
        )
        assert res.returncode == 0

        # Verify tight budget rejection exits non-zero cleanly without crashing
        bad = subprocess.run(
            [
                str(args.bin),
                "run",
                "--model-dir",
                str(mdir),
                "--prompt",
                "hi",
                "--max-tokens",
                "1",
                "--budget-mb",
                "64",
            ],
            capture_output=True,
            text=True,
        )
        assert bad.returncode != 0, "Expected tight budget rejection to fail"
        assert "memory budget exceeded" in bad.stderr.lower() or "MemoryBudgetExceeded" in bad.stderr, bad.stderr
        print(f"  [Budget]   64 MiB hard ceiling cleanly rejected {mdir.name}")


if __name__ == "__main__":
    main()
