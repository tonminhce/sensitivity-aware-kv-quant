import json
import math
from pathlib import Path

ROOT = Path(r"C:\Users\tonminh123\Documents\llm")
BASELINES = ROOT / "benchmarks" / "baselines"

PROXIES = [
    ("k_scale_mean", "S_l (Rust, the project statistic)"),
    ("k_scale_sq_mean", "S_l^2 (Rust, mean squared scale)"),
    ("k_rms", "Key RMS (Rust, no maximum in it)"),
    ("k_outlier_factor", "outlier factor (Rust, max_abs / RMS)"),
    ("k_scale_mean_py", "S_l (PyTorch, independent re-derivation)"),
    ("k_scale_sq_mean_py", "S_l^2 (PyTorch, independent re-derivation)"),
    ("k_rms_py", "Key RMS (PyTorch)"),
    ("attn_entropy_mean", "ARKV-style attention entropy"),
    ("attn_entropy_max", "ARKV-style max attention entropy"),
    ("attn_variance_mean", "ARKV-style attention variance"),
    ("attn_variance_max", "ARKV-style max attention variance"),
    ("attn_kurtosis_mean", "ARKV-style attention kurtosis"),
    ("attn_kurtosis_max", "ARKV-style max attention kurtosis"),
    ("q_norm_mean", "RateQuant-style Q activation norm"),
    ("v_norm_mean", "RateQuant-style V activation norm"),
]


def _ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        mean_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = mean_rank
        i = j + 1
    return ranks


def _spearman(xs, ys):
    if len(xs) < 3:
        return float("nan")
    rx = _ranks(xs)
    ry = _ranks(ys)
    n = len(rx)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den > 0 else float("nan")


def _rust_layers(path):
    """The Rust per-layer statistics, averaged over the passages."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    acc = {}
    for run in doc["runs"]:
        for row in run["layers"]:
            layer = int(row["layer"])
            cell = acc.setdefault(layer, {"__n__": 0})
            cell["__n__"] += 1
            for key, value in row.items():
                if key == "layer" or not isinstance(value, (int, float)):
                    continue
                cell[key] = cell.get(key, 0.0) + float(value)
    out = {}
    for layer, cell in acc.items():
        out[layer] = {k: v / cell["__n__"] for k, v in cell.items() if k != "__n__"}
    return out


def _py_layers(path):
    """The PyTorch per-layer proxies, averaged over the passages."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    acc = {}
    for run in doc["passages"]:
        for row in run["layers"]:
            layer = int(row["layer"])
            cell = acc.setdefault(layer, {"__n__": 0})
            cell["__n__"] += 1
            for key, value in row.items():
                if key == "layer" or not isinstance(value, (int, float)):
                    continue
                cell[key] = cell.get(key, 0.0) + float(value)
    out = {}
    for layer, cell in acc.items():
        out[layer] = {k: v / cell["__n__"] for k, v in cell.items() if k != "__n__"}
    return out


def _ground_truth(path):
    """The measured per-layer fragility: the KL ratio of degrading one layer."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    base = {}
    cells = {}
    for row in doc["rows"]:
        if row["degraded"] == "none":
            base[row["passage"]] = float(row["kl_ref_got"])
        elif row["degraded"] == "int4":
            cells.setdefault(int(row["layer"]), {})[row["passage"]] = float(row["kl_ref_got"])
    out = {}
    for layer, cell in cells.items():
        ratios = [cell[p] / base[p] for p in base if base.get(p, 0.0) > 0 and cell.get(p, 0.0) > 0]
        if len(ratios) == len(base) and ratios:
            prod = 1.0
            for x in ratios:
                prod *= x
            out[layer] = prod ** (1.0 / len(ratios))
    return out


MODELS = [
    ("0.5b", "m4_layer_sensitivity_windows_x86_64.json", "m4_mechanism_test_0_5b_windows_x86_64.json", "m4_proxy_probes_0.5b_windows_x86_64.json"),
    ("1.5b", "m4_layer_sensitivity_1.5b_windows_x86_64.json", "m4_mechanism_test_1_5b_windows_x86_64.json", None),
    ("smollm2_360m", "m4_layer_sensitivity_smollm2_360m_windows_x86_64.json", "m4_mechanism_test_smollm2_360m_windows_x86_64.json", "m4_proxy_probes_smollm2_360m_windows_x86_64.json"),
    # The cross-family model. Its Rust ground truth and its PyTorch probes are
    # both measured, so it enters the comparison on the same footing as the
    # others. It is a Llama architecture, so it also widens the family claim.
    ("tinyllama_1_1b", "m4_layer_sensitivity_tinyllama_1_1b_windows_x86_64.json", "m4_mechanism_test_tinyllama_1_1b_windows_x86_64.json", "m4_proxy_probes_tinyllama_1_1b_windows_x86_64.json"),
]


def main():
    out = {"models": [], "pooled": {}}
    print("## One-pass proxies against the measured per-layer fragility")
    print("")
    pooled = {name: [] for name, _ in PROXIES}
    for slug, sens_file, mech_file, probe_file in MODELS:
        probe_file = probe_file or f"m4_proxy_probes_{slug}_windows_x86_64.json"
        if not (BASELINES / probe_file).exists():
            print(f"### {slug}: skipped, no proxy artifact")
            continue
        truth = _ground_truth(BASELINES / sens_file)
        rust = _rust_layers(BASELINES / mech_file)
        pyt = _py_layers(BASELINES / probe_file)
        layers = sorted(set(truth) & set(rust) & set(pyt))
        y = [truth[l] for l in layers]
        best = max(layers, key=lambda l: truth[l])
        print(f"### {slug}  ({len(layers)} layers, measured peak = layer {best})")
        print("")
        print("| proxy | Spearman rho | top-1 hit |")
        print("| :--- | ---: | :---: |")
        rows = []
        for name, desc in PROXIES:
            source = pyt if name.endswith("_py") or name.startswith(("attn_", "q_", "v_")) else rust
            if any(name not in source[l] for l in layers):
                continue
            xs = [source[l][name] for l in layers]
            rho = _spearman(xs, y)
            pick = max(layers, key=lambda l: source[l][name])
            hit = pick == best
            # A constant statistic has an UNDEFINED rank correlation, not a
            # number. Printing it as `nan` invites the reader to treat it as a
            # measurement; it is the absence of one.
            shown = "undefined" if math.isnan(rho) else f"{rho:+.3f}"
            print(f"| {desc} | {shown} | {"**yes**" if hit else "no"} |")
            rows.append({
                "proxy": name,
                "description": desc,
                "rho": None if math.isnan(rho) else rho,
                "rho_undefined": math.isnan(rho),
                "top1_hit": hit,
                "picked_layer": pick,
            })
            if name in pooled and not math.isnan(rho):
                pooled[name].append(rho)
        out["models"].append({"model": slug, "measured_peak_layer": best, "n_layers": len(layers), "proxies": rows})
        print("")

    print("### Pooled over the models measured")
    print("")
    print("| proxy | mean Spearman rho | models |")
    print("| :--- | ---: | ---: |")
    for name, desc in PROXIES:
        vals = pooled.get(name) or []
        if not vals:
            continue
        mean = sum(vals) / len(vals)
        # The count matters: a mean over one model is not the same claim as a
        # mean over two, and a statistic that is undefined on one model is
        # pooled over fewer models than its neighbours.
        print(f"| {desc} | {mean:+.3f} | {len(vals)} |")
        out["pooled"][name] = {"mean_rho": mean, "rhos": vals, "n_models": len(vals)}
    print("")

    # The cross-implementation check: the Rust and PyTorch statistics must
    # agree, otherwise the comparison between them is meaningless.
    print("### Cross-implementation check (Rust vs PyTorch)")
    print("")
    out["cross_implementation"] = []
    for slug, sens_file, mech_file, probe_file in MODELS:
        probe_file = probe_file or f"m4_proxy_probes_{slug}_windows_x86_64.json"
        if not (BASELINES / probe_file).exists():
            continue
        truth = _ground_truth(BASELINES / sens_file)
        rust = _rust_layers(BASELINES / mech_file)
        pyt = _py_layers(BASELINES / probe_file)
        layers = sorted(set(truth) & set(rust) & set(pyt))
        if not layers:
            continue
        rx = [rust[l]["k_scale_mean"] for l in layers]
        px = [pyt[l]["k_scale_mean_py"] for l in layers]
        rho = _spearman(rx, px)
        ratio = (sum(px) / len(px)) / (sum(rx) / len(rx)) if sum(rx) > 0 else float("nan")
        entry_ci = {
            "model": slug,
            "spearman_rust_vs_pytorch": rho,
            "mean_ratio": ratio,
        }
        if all("k_scale_sq_mean" in rust[l] and "k_scale_sq_mean_py" in pyt[l] for l in layers):
            rx2 = [rust[l]["k_scale_sq_mean"] for l in layers]
            px2 = [pyt[l]["k_scale_sq_mean_py"] for l in layers]
            entry_ci["spearman_sq_rust_vs_pytorch"] = _spearman(rx2, px2)
        print(f"- **{slug}**: the Rust and PyTorch mean Key scales agree at Spearman {rho:+.3f} (mean ratio {ratio:.3f})")
        out["cross_implementation"].append(entry_ci)
    print("")

    path = BASELINES / "m4_proxy_comparison_windows_x86_64.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved " + str(path))


if __name__ == "__main__":
    main()