t = open("report.md").read()
def sub(a, b):
    global t
    assert t.count(a) == 1, a; t = t.replace(a, b)
sub("Stops after 8.7 / about 11 / 12.2 moves per Key at 4 / 3 / 2 bits (3-bit count not printed separately, see t2).", "Stops after 8.7 / 9.8 / 12.2 moves per Key at 4 / 3 / 2 bits (`t2.py`).")
sub("KL falls about 4x per bit, so 0.47 is worth roughly half a Key bit.", "One more Key bit gives 0.248 at 4 bits (`t5.py`), so 0.466 is worth log(0.466)/log(0.248) = 0.55 Key bit.")
sub("Diag + centred + shaped + first token exact: KL 0.251, output error 0.489 (4 bits).", "Diag + centred + shaped + first token exact: KL 0.251, output error 0.489 (4 bits), the same as 5-bit Keys (0.248, 0.493).")
sub("so there is no direction to protect. Unbiased", "so there is little to protect: shaped rounding of the Values with that metric lowers the output error from 0.666 to 0.638 at 4 bits, not in the patch. Unbiased")
sub("T5_PLACEHOLDER", """**Encoder variants, 4 bits (`t5.py`), KL / output error.** Moves 0.466 / 0.666. Sequential error feedback over all 128 coordinates (the element-wise limit of SQuat's update, with our W): 0.504 / 0.691.
Feedback, then moves: 0.454 / 0.657. Clip chosen after the moves: 0.461 / 0.665. First token at 8 bits instead of exact: the same as exact, 0.341 / 0.534 (cost 4 bits x 1 token, 0.008 bit per value at 512 tokens).
Most of the gain thus comes from the metric W and the principle SQuat already states; the moves are the simpler and slightly better encoder.

**Synthetic check** (Gaussian Keys, d = 128, 512 tokens). KL ratio of shaped rounding at 2 / 3 / 4 bits against the bound GM/AM of W: flat W 1.000 / 1.000 / 1.000 (bound 1.000);
one direction with 30% of the energy 0.734 / 0.770 / 0.795 (bound 0.728); power law 0.413 / 0.451 / 0.465 (bound 0.487; the KL is not exactly the squared error, so it can fall below). The -v/2 correction gives 1.000 to 1.018 in all nine cases.""")
sub("tables in `t3.out`, `t45.out`.", "tables in `t3.out`, `t45.out`. The map and encoder comparisons (t4, t5) are complete at 4 bits only, unless `t45.out` shows more.")
open("report.md", "w").write(t)
