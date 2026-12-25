#!/usr/bin/env python3
"""EXPLORATORY: GSM8K accuracy with a quantized KV cache (few-shot, greedy, short reasoning, no thinking mode).

Eight questions of the test file serve as worked examples and are never scored. They are prefilled once per arm; batches of other
questions branch off that cache. Every Key and Value is quantized once, when it is written, so all later reads see the stored codes.

    python gsm8k.py --model qwen3-1.7b --out DIR --questions 256 --arms f16 k8v4 diag_3,3 shape_3,3
    python gsm8k.py --check
"""
import argparse, json, random, re, time
from pathlib import Path

import torch
from transformers import DynamicCache

import explore_codes as ec

es, ex, al, A = ec.es, ec.ex, ec.al, ec.A
DATA = ex.ROOT / "benchmarks/corpora/gsm8k/test.jsonl"
SHOTS, NEW, BATCH = 8, 320, 32
QUANT = {  # name: (map, Key code, Value code, first token exact?)
    "f16": ("none", "mid", "mid", False), "paper": ("none", "max", "max", False), "mid": ("none", "mid", "mid", False),
    "rot": ("rot", "mid", "mid", False), "diag": ("diag", "mid", "mid", False), "tdiag": ("tdiag", "mid", "mid", True),
    "shape": ("tdiag", "shape", "mid", True), "tcqw": ("tdiag", "tcqw", "tcq", True),
}  # fmt: skip


def parse(arm):
    if arm in ("f16", "k8v4"):
        return ("f16", (16, 16)) if arm == "f16" else ("paper", (8, 4))
    name, bits = arm.rsplit("_", 1)
    return name, tuple(map(int, bits.split(",")))


def encode(x, bits, side, layer):
    """[B, H, T, d] -> what a reader of the cache sees. All vectors of a head are coded alike, whatever the batch and token."""
    if bits == 16:
        return x
    code, pair = A.codes[side], (ex.S.mk, ex.S.mv)[side].get(layer)
    b, h, t, d = x.shape
    flat = x.transpose(0, 1).reshape(1, h, b * t, d)
    if code in ("mid", "max"):
        ex.S.code, ex.S.clip = code, code == "mid"
        y = ec.CODED(flat, bits, pair, side)
    else:
        u = flat @ pair[0].transpose(-1, -2)
        y = (
            al.shaped(u, bits, A.weight["tdiag"][layer], al.FLIPS) if code == "shape"
            else ec.trellis.compact(u, bits, 4, ec.root(layer) if code == "tcqw" else None)
        ) @ pair[1].transpose(-1, -2)  # fmt: skip
    return y.reshape(h, b, t, d).transpose(0, 1)


class KV(DynamicCache):
    def __init__(self, bits, first, prefix=None):
        super().__init__()
        self.bits, self.first, self.prefix = bits, first, prefix

    def update(self, k, v, layer, *_, **__):
        start = self.prefix is None and super().get_seq_length(layer) == 0
        q = [encode(x, b, side, layer) for side, (x, b) in enumerate(zip((k, v), self.bits))]
        if start and self.first:
            q = [torch.cat([x[:, :, :1], y[:, :, 1:]], 2) for x, y in zip((k, v), q)]
        k, v = super().update(*q, layer)
        if self.prefix is not None:
            p = self.prefix.layers[layer]
            k, v = (torch.cat([a.expand(len(b), -1, -1, -1), b], 2) for a, b in ((p.keys, k), (p.values, v)))
        return k, v

    def get_seq_length(self, layer_idx=0):
        return super().get_seq_length(layer_idx) + (self.prefix.get_seq_length(layer_idx) if self.prefix is not None else 0)

    def get_mask_sizes(self, query_length, layer_idx):
        return self.get_seq_length(layer_idx) + query_length, 0


def answer(text):
    m = re.search(r"####\s*\$?(-?[\d,]*\.?\d+)", text)
    return float(m[1].replace(",", "")) if m else None


@torch.no_grad()
def solve(model, tok, bits, first, prefix_ids, asks, device, new=NEW):
    """Greedy answers for all asks; rows are padded on the left behind the shared prefix, padding is masked out."""
    prefix = KV(bits, first)
    for i in range(0, len(prefix_ids), 512):
        model(input_ids=torch.tensor([prefix_ids[i : i + 512]], device=device), cache=prefix, use_cache=True, logits_to_keep=1)
    out, base = [], len(prefix_ids)
    for i in range(0, len(asks), BATCH):
        part = asks[i : i + BATCH]
        width = max(map(len, part))
        pad = torch.tensor([width - len(a) for a in part], device=device)
        ids = torch.tensor([[0] * (width - len(a)) + a for a in part], device=device)
        mask = torch.cat([torch.ones(len(part), base, device=device, dtype=torch.long), (torch.arange(width, device=device) >= pad[:, None]).long()], 1)
        pos = base + (torch.arange(width, device=device) - pad[:, None]).clamp(min=0)
        cache, texts, done = KV(bits, first, prefix), [[] for _ in part], [False] * len(part)
        for step in range(new):
            logits = model(input_ids=ids, cache=cache, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1).logits[:, -1]
            ids = logits.argmax(-1, keepdim=True)
            for j, t in enumerate(ids[:, 0].tolist()):
                texts[j] += [] if done[j] else [t]
            if step % 8 == 7:
                done = [d or bool(re.search(r"####[^\n]*\n|Question:", tok.decode(t))) for d, t in zip(done, texts)]
                if all(done):
                    break
            mask = torch.cat([mask, torch.ones(len(part), 1, device=device, dtype=torch.long)], 1)
            pos = pos[:, -1:] + 1
        out += [tok.decode(t).split("Question:")[0] for t in texts]
    return out


def check():
    """A tiny random Qwen3 on the CPU: the cached path gives the logits of the full pass, padding and quantization included."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    assert answer("so 3\n#### 1,234\n") == 1234 and answer("#### $-5.50") == -5.5 and answer("none") is None
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=99, hidden_size=64, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=128, attn_implementation="eager")
    model, h = Qwen3ForCausalLM(cfg).eval(), 2
    r = torch.randn(h, 128, 128, dtype=torch.float64)
    w = ex.shrink(r @ r.transpose(-1, -2) / 128, 1e-2)
    pair = tuple(t.float() for t in ex.transform("diag", torch.eye(128, dtype=torch.float64).expand(h, 128, 128), w, 1e-2))
    ex.S.mk, ex.S.mv = {0: pair, 1: pair}, {0: pair, 1: pair}
    A.weight["tdiag"] = {i: w.float() for i in range(2)}
    ids = torch.randint(0, 99, (1, 40))
    for name in QUANT:
        kind, *A.codes, first = QUANT[name]
        if kind == "none":
            ex.S.mk, ex.S.mv = {}, {}
        else:
            ex.S.mk, ex.S.mv = {0: pair, 1: pair}, {0: pair, 1: pair}
        bits = (16, 16) if name == "f16" else (3, 3)
        with torch.no_grad():
            full = model(input_ids=ids, cache=KV(bits, first), use_cache=True).logits[0, -1]
            prefix = KV(bits, first)
            model(input_ids=ids[:, :25], cache=prefix, use_cache=True)
            fork, pad = KV(bits, first, prefix), 3  # the second row is padded by three tokens
            two = torch.cat([ids[:, 25:39], torch.cat([torch.zeros(1, pad, dtype=torch.long), ids[:, 25:36]], 1)])
            mask = torch.ones(2, 39, dtype=torch.long)
            mask[1, 25 : 25 + pad] = 0
            pos = torch.stack([torch.arange(25, 39), (torch.arange(25, 39) - pad).clamp(min=25)])
            model(input_ids=two, cache=fork, attention_mask=mask, position_ids=pos, use_cache=True)
            last = model(input_ids=ids[:, [39]].expand(2, 1), cache=fork, attention_mask=torch.cat([mask, torch.ones(2, 1, dtype=torch.long)], 1), position_ids=torch.tensor([[39], [36]]), use_cache=True).logits[:, -1]
            short = model(input_ids=torch.cat([ids[:, :36], ids[:, [39]]], 1), cache=KV(bits, first), use_cache=True).logits[0, -1]
        assert torch.allclose(last[0], full, atol=2e-3) and torch.allclose(last[1], short, atol=2e-3), (name, float((last[0] - full).abs().max()), float((last[1] - short).abs().max()))
        if name != "f16":
            with torch.no_grad():
                exact = model(input_ids=ids).logits[0, -1]
            assert (exact - full).abs().max() > 1e-3, name  # the codes do something
    print("gsm8k self-check passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-1.7b")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--questions", type=int, default=256)
    ap.add_argument("--arms", nargs="+", default=["f16"])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        return check()
    from transformers import AutoTokenizer

    rows = [json.loads(s) for s in DATA.read_text(encoding="utf-8").splitlines()]
    order = random.Random(0).sample(range(len(rows)), len(rows))
    clean = lambda s: re.sub(r"<<[^>]*>>", "", s)  # noqa: E731  (calculator marks of the data set)
    shots = "".join(f"Question: {rows[i]['question']}\nAnswer: {clean(rows[i]['answer'])}\n\n" for i in order[:SHOTS])
    use = sorted(order[SHOTS : SHOTS + args.questions], key=lambda i: len(rows[i]["question"]))  # little padding inside a batch
    tok = AutoTokenizer.from_pretrained(ex.ROOT / ex.MODELS[args.model][0], local_files_only=True)
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    prefix, asks = enc(shots), [enc(f"Question: {rows[i]['question']}\nAnswer:") for i in use]
    dev = json.loads(ex.DEV.read_text(encoding="utf-8"))
    ids = {s: [a["by_model"][args.model]["token_ids"] for a in dev[s]] for s in ("calibration", "tune")}
    model, cfg = ex.load(args.model, "mps")
    es.KINDS = ("rot", "diag", "tdiag")
    es.OFFSET = 2048 - 512  # the maps are averaged over the positions this test uses
    maps = {**es.all_maps(model, cfg, ids, "mps"), "none": ({}, {})}
    ex.S.offset, ex.S.bits = 0, None
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"gsm8k_{args.model}.json"
    done = json.loads(path.read_text()) if path.exists() else {"status": "exploratory", "questions": use, "shots": order[:SHOTS], "prefix_tokens": len(prefix), "arms": {}}
    assert done["questions"] == use, f"{path} holds other questions"
    for arm in args.arms:
        if arm in done["arms"]:
            continue
        name, bits = parse(arm)
        kind, *A.codes, first = QUANT[name]
        ex.S.mk, ex.S.mv = maps[kind]
        t0 = time.time()
        out = solve(model, tok, bits, first, prefix, asks, "mps")
        hits = [answer(o) == answer(rows[i]["answer"]) for o, i in zip(out, use)]
        done["arms"][arm] = {"hits": hits, "out": out, "seconds": time.time() - t0}
        part = path.with_suffix(".part")
        part.write_text(json.dumps(done), encoding="utf-8")
        part.replace(path)
        print(f"{args.model} {arm:12} {sum(hits)}/{len(hits)}  no answer {sum(answer(o) is None for o in out)}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
