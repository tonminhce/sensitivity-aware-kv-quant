"""Read-only, retrospective checks of the 24-page preprint at 1967bff.

Run with Python and NumPy. No models, downloads or benchmark runs. The
enumeration for 4K is a post-hoc diagnostic, not a replacement for the
original Monte Carlo tests or a new confirmatory family.
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "benchmarks" / "baselines"
J = ROOT / "benchmarks" / "j7_revision"
NAMES = ("P1_key", "P1_joint", "First_key", "RRF_key", "P4_causal_key", "P1_val_only")
FAMILY = (
    "P1_key_vs_P1_joint", "P1_key_vs_P1_val_only", "P1_key_vs_rand_keepL0_mean2",
    "P1_key_vs_First_key", "RRF_key_vs_P1_key", "P4_causal_key_vs_P1_key",
)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_corpus(path):
    chunks = re.split(r"(?m)^ = ([^=].*?) = \s*$", path.read_text(encoding="utf-8"))
    by_title = {}
    for title, body in zip(chunks[1::2], chunks[2::2], strict=True):
        text = (title.strip() + "\n\n" + body.strip()).strip()
        by_title.setdefault(title.strip().lower(), sha256(text.encode("utf-8")).hexdigest())
    return by_title


def adjusted(contrasts):
    ordered = sorted(FAMILY, key=lambda k: contrasts[k]["perm_p_two_sided"])
    highest = 0
    result = {}
    for i, k in enumerate(ordered):
        highest = max(highest, (len(ordered) - i) * contrasts[k]["perm_p_two_sided"])
        result[k] = min(highest, 1.0)
    return result


def check_pair(first, second, record):
    # Equal-length sequences. Mirror the saved sign-flip and percentile bootstrap design.
    na, nb = (np.array([r["nll_sum"] for r in rows]) for rows in (first, second))
    n = len(na)
    delta = na.sum() / (511*n) - nb.sum() / (511*n)
    assert math.isclose(delta, record["delta_nll_a_minus_b"], abs_tol=1e-12)
    rng = np.random.default_rng(20261218)
    idx = rng.integers(0, n, size=(10000, n))
    sims = (na[idx].sum(axis=1) - nb[idx].sum(axis=1)) / (511*n)
    ci = np.percentile(sims, [2.5, 97.5])
    assert np.allclose(ci, record["ci95_delta_nll"], rtol=0, atol=1e-12)
    flips = rng.choice([-1.0, 1.0], size=(10000, n))
    p = (1 + np.sum(abs((flips*(na-nb)).sum(axis=1) / (511*n)) >= abs(delta))) / 10001
    assert math.isclose(p, record["perm_p_two_sided"], abs_tol=1e-12)
    return delta, ci


def check_ppl(cells, reserved, calibration):
    ids = []
    n_rows = 0
    print("PPL order:", *NAMES)
    for name, cell in cells.items():
        rows = cell["per_article"]
        n = cell["n_articles"]
        model = cell["model"]
        reference = reserved[:n]
        expected_ids = [r["article_id"] for r in reference]
        assert len(set(expected_ids)) == n
        ids.append(set(expected_ids))
        ppls = {}
        for arm, measurements in rows.items():
            assert [r["article_id"] for r in measurements] == expected_ids
            for r, item in zip(measurements, reference, strict=True):
                tokens = item["by_model"][model]
                digest = sha256(json.dumps(tokens["token_ids"], separators=(",", ":")).encode()).hexdigest()
                assert r["token_ids_sha256"] == tokens["token_ids_sha256"] == digest
                assert len(tokens["token_ids"]) == 512 and r["eval_steps"] == 511
                assert r["kv_bytes_per_logical_token"] == cell["arms"][arm]["expected_bytes"]
                if not arm.startswith("uniform_"):
                    assert r["kv_bytes_per_logical_token"] == cell["expected_iso_bytes"]
            n_rows += len(measurements)
            ppls[arm] = math.exp(sum(r["nll_sum"] for r in measurements) / (511*n))
            assert math.isclose(ppls[arm], cell["summaries"][arm]["pooled_ppl"], rel_tol=1e-11)
        print(name, "n", n, "B/tok", cell["expected_iso_bytes"], *(f"{ppls[k]:.5f}" for k in NAMES))
        contrasts = cell["contrasts"]
        holm = adjusted(contrasts)
        for key in FAMILY:
            x, y = key.split("_vs_")
            if y == "rand_keepL0_mean2":
                b = [{"nll_sum": (v["nll_sum"] + w["nll_sum"]) / 2}
                     for v, w in zip(rows["rand_keepL0_s1"], rows["rand_keepL0_s2"], strict=True)]
            else:
                b = rows[y]
            d, ci = check_pair(rows[x], b, contrasts[key])
            print(f"  {key}: delta={d:+.6f} CI [{ci[0]:+.6f},{ci[1]:+.6f}] Holm={holm[key]:.6f}")
        assert ppls["P1_key"] < min(ppls["P1_joint"], ppls["P1_val_only"])
        assert ppls["First_key"] < ppls["First_joint"]
        print(f"  P1 Key vs Joint relative PPL {(ppls['P1_key']/ppls['P1_joint'] - 1)*100:.2f}%")
        # Confirm that the selected schedules use cal_0.
        layers = calibration[model]["per_prompt"][0]["layers"]
        for arm, score in (("P1_key", "k_scale_mean"), ("P4_causal_key", "scale_sq_q_sq_causal_mean")):
            protected = cell["arms"][arm]["protected"]
            order = sorted(layers, key=lambda x: (-x[score], x["layer"]))
            assert sorted(x["layer"] for x in order[:len(protected)]) == protected
        for x, y in (("P1_key", "P4_causal_key"), ("First_key", "RRF_key")):
            if cell["arms"][x]["sig"] == cell["arms"][y]["sig"]:
                print("  identical schedules:", x, y)
    print("All arm-article rows including duplicates:", n_rows)
    print("Article-cell pairs:", sum(map(len, ids)), "distinct:", len(set.union(*ids)),
          "common to all:", len(set.intersection(*ids)))
    print("Number of cells per article -> article count:", dict(Counter(Counter(i for g in ids for i in g).values())))
    return set.union(*ids)


def score_qa(row):
    line = next((t.strip() for t in row["generated_text"].splitlines() if t.strip()), "")
    gold = row["gold"].strip().lower()

    def tokens(s):
        return [x.strip(".,") for x in re.findall(r"[a-z0-9.,-]+", s.lower()) if x.strip(".,")]

    g, pred = tokens(gold), tokens(line)
    match = bool(re.search(r"(?<![a-z0-9])" + re.escape(gold) + r"(?![a-z0-9])", line.lower()))
    f1 = 2 * (Counter(g) & Counter(pred)).total() / (len(g) + len(pred))
    assert (line, match, g == pred) == (row["first_line"], row["contains_gold"], row["exact_match"])
    assert math.isclose(f1, row["f1"])
    return match, g == pred, f1


def check_tasks(tasks, reserved):
    qa = tasks["qa_80_articles"]
    types = Counter(r["type"] for r in qa["items"]["P1_key"])
    print("Synthetic QA items:", dict(types))
    for arm, rows in qa["items"].items():
        assert [r["article_id"] for r in rows] == [r["article_id"] for r in reserved["test_qa"]]
        hits, em, f1 = zip(*(score_qa(r) for r in rows))
        v = qa["summary"][arm]
        assert sum(hits) == v["answer_containment_count"] and sum(em) == v["exact_match_count"]
        assert math.isclose(sum(f1)/len(rows), v["mean_f1_untruncated"])
        print(f"  {arm} contain {sum(hits)}/80 EM {sum(em)}/80 F1 {sum(f1)/len(rows):.6f}")
    for label, r in qa["contrasts"].items():
        if "RRF_key" in label or label.endswith("contains_gold") or "First_key__exact" in label:
            print(f"  {label} diff={r['delta_a_minus_b']:.5f} CI {r['ci95']} raw MC p={r['perm_p_two_sided']:.6f}")
    seen = set()
    for ctx, block in tasks["retrieval_long_context"].items():
        expected = [z["article_id"] for z in reserved["test_retrieval"][:block["n_articles"]]]
        seen.update(expected)
        print(f"Retrieval {ctx} tokens: {len(expected)} distinct articles x 3 depths")
        scores = {}
        for arm, records in block["trials"].items():
            assert [(r["article_id"],r["depth"]) for r in records] == [(i,d) for i in expected for d in (0.15,0.5,0.85)]
            for r in records:
                assert r["full_key_match"] == (r["passkey"].upper() in r["generated_text"].upper())
            counts = [sum(r["full_key_match"] for r in records if r["article_id"] == i) for i in expected]
            assert sum(counts) == block["summary"][arm]["hits"]
            scores[arm] = counts
            print(f"  {arm} {sum(counts)}/{len(records)}")
        if ctx == "4096":
            print("Post-hoc sensitivity check only: unadjusted, exact two-sided sign flips over 10 articles.")
            for x, y in product(("P1_key", "RRF_key"), ("First_key", "P1_joint", "uniform_k8v4")):
                diff = [i-k for i,k in zip(scores[x], scores[y], strict=True)]
                extreme = sum(abs(sum(d*q for d,q in zip(diff, signs))) >= abs(sum(diff))
                              for signs in product((-1, 1), repeat=len(diff)))
                print(f"  {x} - {y}: differences {diff}, p={extreme}/{2**len(diff)} = {extreme/2**len(diff):.8f}")
    print("Retrieval unique across lengths:", len(seen))
    return seen


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so verification is enabled.")
    print("Retrospective editorial audit at 1967bff. Python", sys.version.split()[0], "NumPy", np.__version__)
    pdf = ROOT / "paper/build/journal_draft.pdf"
    print("PDF SHA-256", sha256(pdf.read_bytes()).hexdigest())
    dev = load(J/"dev_splits_v1.json")
    test = load(J/"sealed_test_splits_v1.json")
    ppl = load(B/"j7_confirm_ppl_windows_x86_64.json")
    tasks = load(B/"j7_confirm_tasks_qwen3_1_7b_windows_x86_64.json")
    lock = J/"stage2_locked_protocol.json"
    assert ppl["lock_sha256"] == tasks["lock_sha256"] == sha256(lock.read_bytes()).hexdigest()
    print("Lock hash matches both artifacts. Hash alone does not establish chronology.")
    items = [r for k in dev["counts"] for r in (dev if k in dev else test)[k]]
    source = ROOT / dev["source_corpus"]
    print("Corpus", dev["source_corpus"], "reserved", dev["counts"])
    for field in ("article_id", "text_sha256", "title"):
        assert len({r[field] for r in items}) == len(items)
    if source.is_file():
        docs = read_corpus(source)
        assert all(docs[r["title"].lower()] == r["text_sha256"] for r in items)
        other = set().union(*(read_corpus(source.parent/name) for name in dev["excluded_historical_corpora"]))
        assert not {r["title"].lower() for r in items}.intersection(other)
        print("Unique training titles", len(docs), "matched text hashes", len(items), "valid/test title overlap 0.")
    else:
        print("Raw corpus unavailable. Skipped full-text hash verification.")
    cal = load(J/"stage0_calibration_exact128.json")["models"]
    print("Calibration models", list(cal))
    for file in ("stage1_explore_tune_results", "stage2_validation_results"):
        stage = load(J/(file+".json"))
        print(file, list(stage["cells"]), "arms per cell", [len(c["arms"]) for c in stage["cells"].values()])
    gemma = load(B/"j7_audit_gemma4_factorial_windows_x86_64.json")
    print("Gemma audit articles in tune:",
          len({r["article_id"] for r in gemma["eval_docs"]} & {r["article_id"] for r in dev["tune"]}))
    used = check_ppl(ppl["cells"], test["test_ppl"], cal)
    retrieval = check_tasks(tasks, test)
    qa_ids = {r["article_id"] for r in test["test_qa"]}
    print("Distinct test articles used across PPL, QA, retrieval:", len(used | retrieval | qa_ids))
    for name in ("j4_fair_calibration_bench", "j6_modern_calib_bench"):
        data = load(B/(name+"_windows_x86_64.json"))
        for model, v in data["models"].items():
            methods = [k for k in ("auto_fast","offline_kl_sweep","auto_query_p4") if k in v]
            counts = {k:len(v[k]["total"]["samples_ms"]) for k in methods}
            print(name, data["git_commit"], model, "repetitions", counts, "host load", v["host_busy_fraction"])
    print("Read-only checks completed. No inference, latency measurement or manuscript build.")


if __name__ == "__main__":
    main()
