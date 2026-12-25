"""Writes predictions.json. Inputs seen for SmolLM3-3B and Qwen3-4B: ex6 (single-tensor KL, NLL), ex13 (first token exact). NOT seen: their ex9 and ex11."""
import hashlib, json, time
P = {  # name: (basis, {model: (value, low, high)})
 "kv_diag_3": ("theory: the split (4,2) beats (3,3) only if S_K/S_V > 4; ex6 gives 2.8 and 3.1", (0, 0, .02), (0, 0, .02)),
 "kv_diag_4": ("same, (5,3) against (4,4)", (0, 0, .02), (0, 0, .02)),
 "kv_rot_4": ("same threshold; ex6 ratio S_K/S_V with rot 4.3 (on the edge) and 11", (.05, 0, .20), (.45, .25, .75)),
 "dp_diag": ("layers and K/V, mean of 2.5/3/3.5/4 bits; ex6 spread 0.26 and 0.17, shrunk as on the two known models", (.12, .04, .20), (.08, 0, .16)),
 "head_over_dp_diag": ("heads on top of layers; spread of the two known models times (1-1/H)/(1-1/8), H = 4 and 8 KV heads, times 0.8 realised", (.09, .04, .14), (.115, .06, .17)),
 "spread_head_diag_4": ("Fisher table, half log2 AM/GM of heads within layer and side", (.12, .08, .17), (.145, .10, .20)),
 "spread_side_diag_4": ("Fisher table, Key against Value sums", (.08, .02, .13), (.08, .02, .14)),
 "additive_error_dp_diag": ("|gain predicted from tune-article Fisher tables, no fitted parameter, minus measured KL gain|, mean of four budgets", (0, 0, .07), (0, 0, .07)),
 "additive_error_head_diag": ("same for the per-head schedule", (0, 0, .07), (0, 0, .07)),
 "tk4_first": ("token 0 at 8 bits, against 4,4+u; line through the two known models on the ex13 effect of an exact first token", (.12, .02, .22), (.41, .27, .55)),
 "tk3_first": ("same at 3 bits", (.02, -.07, .12), (.33, .15, .52)),
 "tk4_pos": ("tk4_first + 0.33 (window part on the two known models 0.31 and 0.35)", (.45, .32, .60), (.73, .55, .92)),
 "tk3_pos": ("tk3_first + 0.2 (0.18 and 0.27)", (.26, .12, .40), (.52, .33, .72)),
 "tk4_growth": ("gain of tk4-pos in blocks 4-7 minus blocks 0-1: the window costs a share 64/t that shrinks while the damage share of old tokens stays constant", (.45, .20, .70), (.45, .20, .70)),
 "tokens_minus_heads_4": ("tk4-pos gain minus the whole per-head schedule at 4 bits: the token axis stays the largest", (.25, .10, .45), (.50, .25, .75)),
}
out = dict(status="written before any ex9 or ex11 result of these models was seen", written=time.strftime("%Y-%m-%d %H:%M:%S %z"), unit="bits = 1/2 log2(KL uniform / KL method)",
           falsified_if="theory statements (kv_diag_3, kv_diag_4, additive_error_*, tk4_growth > 0, tokens_minus_heads_4 > 0) fail on either model; the other rows are calibrated guesses from two models, a miss there hits the extrapolation, not the decomposition",
           predictions={k: dict(basis=v[0], **{m: dict(zip(("value", "low", "high"), v[1 + i])) for i, m in enumerate(("smollm3-3b", "qwen3-4b"))}) for k, v in P.items()})
s = json.dumps(out, indent=1); open("predictions.json", "w").write(s); print(out["written"], hashlib.sha256(s.encode()).hexdigest(), len(P))
