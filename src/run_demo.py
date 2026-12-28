"""Entry point. Toy illustration on synthetic data.

Inspired by Liou et al., ReplaySSM: Cache SSM Inputs, Not State
(arXiv:2610.13778). This toy only asks one narrow question: in a decaying
linear recurrence, how much larger is the output error when the rounded state
is carried into later updates than when only a read copy is rounded, and how
does that depend on decay and bit width. It does not reproduce or test any
result from the paper.

Run from the repo root:  python3 src/run_demo.py
Writes results/results.json and results/figure.png.
"""

import json
import os
import sys
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from toy_ssm import make_inputs, reference_ratio, run_recurrence  # noqa: E402

# Toy settings (all chosen for this demo only).
SEED = 0
STEPS = 3000          # decode steps per run
TAIL = 1000           # errors are averaged over the last TAIL steps
HEADS = 4
DK = 32
DV = 32
ALPHAS = [0.8, 0.9, 0.95, 0.98, 0.99, 0.995]   # memory length 5 to 200
BITS = [8, 4]
TRACE_ALPHA = 0.99
TRACE_BITS = 8


def tag(alpha):
    """Short key fragment for a decay value, e.g. 0.99 becomes a099."""
    return "a" + f"{alpha:.3f}".replace("0.", "0").rstrip("0")


def sig(x):
    """Round to 4 significant digits for the JSON file."""
    return float(f"{x:.4g}")


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    # The same synthetic inputs are used for every run, so only alpha and
    # bits change between runs.
    k, v, q = make_inputs(rng, STEPS, HEADS, DK, DV)

    table = {}
    trace = None
    for bits in BITS:
        for alpha in ALPHAS:
            err_c, err_r = run_recurrence(alpha, bits, k, v, q)
            ec = float(np.mean(err_c[-TAIL:]))
            er = float(np.mean(err_r[-TAIL:]))
            table[(alpha, bits)] = (ec, er, ec / er)
            if alpha == TRACE_ALPHA and bits == TRACE_BITS:
                trace = (err_c, err_r)

    # Plain-text summary.
    print("Toy illustration on synthetic data (seed %d, %d steps)" % (SEED, STEPS))
    print("Relative output error, mean over last %d steps" % TAIL)
    print(f"{'bits':>4} {'alpha':>6} {'mem':>5} {'carried':>10} "
          f"{'read copy':>10} {'ratio':>7} {'ref':>7}")
    for bits in BITS:
        for alpha in ALPHAS:
            ec, er, ratio = table[(alpha, bits)]
            print(f"{bits:>4} {alpha:>6.3f} {1 / (1 - alpha):>5.0f} {ec:>10.2e} "
                  f"{er:>10.2e} {ratio:>7.2f} {reference_ratio(alpha):>7.2f}")

    # Flat results file (12 keys).
    os.makedirs("results", exist_ok=True)
    a_hi, a_lo = 0.99, 0.9
    results = {
        "seed": SEED,
        "steps": STEPS,
        f"err_carried_8b_{tag(a_hi)}": sig(table[(a_hi, 8)][0]),
        f"err_read_8b_{tag(a_hi)}": sig(table[(a_hi, 8)][1]),
        f"ratio_8b_{tag(a_hi)}": sig(table[(a_hi, 8)][2]),
        f"ratio_4b_{tag(a_hi)}": sig(table[(a_hi, 4)][2]),
        f"ref_ratio_{tag(a_hi)}": sig(reference_ratio(a_hi)),
        f"ratio_8b_{tag(a_lo)}": sig(table[(a_lo, 8)][2]),
        f"ratio_4b_{tag(a_lo)}": sig(table[(a_lo, 4)][2]),
        f"ref_ratio_{tag(a_lo)}": sig(reference_ratio(a_lo)),
        "max_ratio_8b": sig(max(table[(a, 8)][2] for a in ALPHAS)),
        "max_ratio_4b": sig(max(table[(a, 4)][2] for a in ALPHAS)),
    }
    with open(os.path.join("results", "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Figure: 7.5 x 5 inches at dpi 120 gives 900 x 600 px.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 5), dpi=120)
    mem = [1.0 / (1.0 - a) for a in ALPHAS]
    styles = {8: ("-", "o", "black"), 4: ("--", "s", "0.45")}
    for bits in BITS:
        ls, mk, col = styles[bits]
        ax1.plot(mem, [table[(a, bits)][2] for a in ALPHAS], linestyle=ls,
                 marker=mk, color=col, label=f"measured, {bits}-bit")
    ax1.plot(mem, [reference_ratio(a) for a in ALPHAS], linestyle=":",
             color="black", label="independent-error ref.")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("memory length 1/(1 - a)")
    ax1.set_ylabel("error ratio, carried / read copy")
    ax1.set_title("Error ratio vs decay", fontsize=10)
    ax1.legend(fontsize=8)
    ax1.grid(True, which="both", color="0.85", linewidth=0.5)

    steps_axis = np.arange(1, STEPS + 1)
    ax2.plot(steps_axis, trace[0], color="black", linewidth=0.8,
             label="rounded state carried")
    ax2.plot(steps_axis, trace[1], color="0.5", linewidth=0.8,
             linestyle="--", label="only read copy rounded")
    ax2.set_yscale("log")
    ax2.set_xlabel("decode step")
    ax2.set_ylabel("relative output error")
    ax2.set_title(f"Per-step error, a = {TRACE_ALPHA}, {TRACE_BITS}-bit",
                  fontsize=10)
    ax2.legend(fontsize=8)
    ax2.grid(True, which="both", color="0.85", linewidth=0.5)

    fig.suptitle("Synthetic data, toy recurrence: rounding a carried state "
                 "vs rounding a read copy", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join("results", "figure.png"), dpi=120)
    plt.close(fig)

    print("Wrote results/results.json and results/figure.png "
          "in %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
