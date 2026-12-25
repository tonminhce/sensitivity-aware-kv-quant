#!/usr/bin/env python3
"""split_arm.py with the shared code z of every token computed from the pass WITH codes, as an engine that decodes has to do.

    python split_own.py [arguments of split_arm.py, another --out]     python split_own.py --selfcheck   (CPU, tiny random model)
split_arm.py takes z from the exact pass. Token t reads z of tokens < t only, so repeating the pass with the z that the last pass produced
converges to token-by-token decoding (Jacobi steps on a causal system). ROUNDS further passes per arm; the KL of every round goes to stdout."""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round5"))
import split_arm as s  # noqa: E402

pa, L, ROUNDS, new = s.pa, s.L, 3, {}
inner, once = s.attention, pa.states
shared = lambda arm: bool(arm) and arm[0] in s.ARMS and s.ARMS[arm[0]][0] > 0  # noqa: E731


def attention(module, query, key, value, mask, scaling, dropout=0.0, **kw):
    if shared(pa.P.arm):
        i = module.layer_idx; z = ((value[0] - L.mv[i]) * L.w[i]).transpose(0, 1).flatten(1) @ L.B[i]; new["z"] = z if i == 0 else new["z"] + z  # noqa: E702
    return inner(module, query, key, value, mask, scaling)


def states(model, ids, device, arm=None):
    h = once(model, ids, device, arm)
    if not shared(arm):
        new["ref"] = h
        return h
    exact, line = L.z, [h]
    for _ in range(ROUNDS):
        L.z = new["z"]; line.append(once(model, ids, device, arm))  # noqa: E702
    L.z = exact
    print(arm[0], "KL x 1000, z of the exact pass, then rounds:", [round(1e3 * float(pa.losses(model, ids, new["ref"], x)[0].mean()), 2) for x in line], flush=True)
    return line[-1]


pa.attention = pa.ex.attention = attention
pa.states = states


def selfcheck():
    from transformers import AttentionInterface, AutoConfig, AutoModelForCausalLM
    from transformers.masking_utils import AttentionMaskInterface, eager_mask
    torch.set_num_threads(1); s.trellis.fastpath.THREADS = 1; torch.manual_seed(int(sys.argv[-1]) if sys.argv[-1].isdigit() else 0); globals().update(ROUNDS=8); s.GRID, s.TOP = {0: "", 256: ""}, 256  # noqa: E702
    AttentionInterface.register("kvx", attention); AttentionMaskInterface.register("kvx", eager_mask)  # noqa: E702
    cfg = AutoConfig.for_model("qwen3", vocab_size=300, hidden_size=128, intermediate_size=256, num_hidden_layers=6, num_attention_heads=8, num_key_value_heads=4, head_dim=128, max_position_embeddings=8192, pad_token_id=0, tie_word_embeddings=False)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, attn_implementation="kvx").eval().requires_grad_(False)
    for mod in model.modules():
        if isinstance(mod, torch.nn.Linear): mod.packed = pa.Dense(mod.weight)  # noqa: E701
    model.lm_head.weight.mul_(30); pa.ex.S.rotary = pa.ex.rotary_table(model)  # noqa: E702
    draw = lambda n: torch.randint(1, 300, (n,)).tolist()  # noqa: E731
    L.text = [draw(512) for _ in range(8)]; windows, ids = [draw(1024), draw(1024)], draw(48)  # noqa: E702
    with torch.no_grad():
        stats = pa.statistics(model, windows, "cpu"); pa.fit_maps(model, cfg, stats, 48, "cpu")  # noqa: E702
        for a, b in ((2, 0), (2, 1), (2, 2)):
            name = f"s256k{a}v{b}"; s.ARMS[name] = 256, a, b; arm = (name, "s1n1", 2)  # noqa: E702
            ref = states(model, ids, "cpu"); exact = L.z.clone(); fixed = states(model, ids, "cpu", arm); first = once(model, ids, "cpu", arm); L.z, seq = exact.clone(), []  # noqa: E702
            for t in range(len(ids)):  # an engine: token t is run when the codes of all tokens before it are fixed
                seq.append(once(model, ids, "cpu", arm)[t]); L.z[t] = new["z"][t]  # noqa: E702
            L.z = exact; seq = torch.stack(seq); kl = 1e3 * float(pa.losses(model, ids, ref, seq)[0].mean()); size = float((seq - ref).norm())  # noqa: E702
            print(f"{name}: distance to token-by-token decoding, relative to the damage: now {float((first - seq).norm()) / size:.3f}, after {ROUNDS} rounds {float((fixed - seq).norm()) / size:.4f}; damage now / decoding {float((first - ref).norm()) / size:.3f}; KL of decoding {kl:.1f}", flush=True)


if __name__ == "__main__":
    if "--selfcheck" in sys.argv: selfcheck()  # noqa: E701
    else: L.text = s.text(sys.argv[sys.argv.index("--model") + 1]); pa.main()  # noqa: E701,E702
