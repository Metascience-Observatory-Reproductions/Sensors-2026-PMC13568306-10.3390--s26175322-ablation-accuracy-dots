"""Regenerate the 450 plotted Accuracy values and horizontal positions of Figure 6 from NumPy's seed 42.

Paper: "Reliable Hardware Sensor and Large Language Model Fusion for Intelligent Short-Term Market
Risk Sensing and Prediction", Sensors 26(17), 5322, 2026. https://doi.org/10.3390/s26175322

The values are the positions of the 450 dots of the box-and-dot plot of Figure 6 (Accuracy (%) of the
nine ablation variants, 50 dots each), read from the vector graphics of the article PDF by
extract_figure_points.py and written to the CSV next to this script. This script regenerates them
with NumPy only:

    np.random.seed(42)
    for (mean, sd) in Table 7 'Accuracy (%)' column, in the order of the boxes of Figure 6:
        accuracy = np.random.normal(mean, sd / 1.96, 50)       # height of the dots
    for each of the nine variants:
        jitter = np.random.uniform(-0.1, 0.1, 50)              # horizontal offset from the box centre,
                                                               # in category units

and compares every dot with the generated values. A dot position in a PDF has no printed digits (the
coordinates are stored as 32-bit floats, and the grid lines that calibrate the axis are stored to
0.001 pt), so the comparison uses a tolerance instead of a printed rounding step: TOL = 5e-5 Accuracy
points (about 0.001 pt) vertically and TOL_X = 1e-4 category units (about 0.004 pt) horizontally,
both under 0.3% of the 1.6 pt dot diameter. The largest differences found are about 1e-5 and 3e-6. The
mean and SD of each block are not fitted here: they are the Table 7 values.

Run:  python replay.py      (needs only numpy; writes compare.csv; exits non-zero on any mismatch)
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "Sensors-2026-PMC13568306-10.3390--s26175322-ablation-accuracy-dots.csv"
TOL = 5e-5            # Accuracy (%) points; see the docstring
TOL_X = 1e-4          # category units (box spacing = 1)
N = 50                # dots per box

# Figure 6 variant (left to right) -> (Table 7 mean, Table 7 SD) of the Accuracy (%) column
RECIPE = {
    "w/o LLM Semantic": (73.24, 0.61),
    "w/o Hardware Sensor": (74.06, 0.58),
    "w/o Reliability Modeling": (75.31, 0.55),
    "w/o Soft Alignment": (74.72, 0.57),
    "w/o Cross-Attention": (75.89, 0.52),
    "w/o Gated Fusion": (76.37, 0.51),
    "Feature Concatenation": (74.39, 0.55),
    "Single-task": (77.41, 0.48),
    "Full HSF-LLMNet": (78.62, 0.46),
}
SD_DIVISOR = 1.96     # the dots' scale is the Table 7 SD divided by this


def generate():
    """The values in stream order: nine normal calls, then the jitter, after one np.random.seed(42)."""
    np.random.seed(42)
    acc = {name: np.random.normal(mean, sd / SD_DIVISOR, N) for name, (mean, sd) in RECIPE.items()}
    jit = {name: np.random.uniform(-0.1, 0.1, N) for name in RECIPE}
    return acc, jit


def main():
    acc, jit = generate()
    rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
    assert len(rows) == N * len(RECIPE), len(rows)
    out = []
    per_variant = {}
    worst = {"Accuracy": 0.0, "jitter": 0.0}
    for r in rows:
        first = list(RECIPE).index(r["variant"]) * N
        k = int(r["dot"]) - 1
        pa, ga = float(r["Accuracy (%)"]), float(acc[r["variant"]][k])
        px, gx = float(r["x_offset"]), float(jit[r["variant"]][k])
        da, dx = pa - ga, px - gx
        t = per_variant.setdefault(r["variant"], [0, 0, 0])
        t[0] += abs(da) <= TOL
        t[1] += abs(dx) <= TOL_X
        t[2] += 1
        worst["Accuracy"] = max(worst["Accuracy"], abs(da))
        worst["jitter"] = max(worst["jitter"], abs(dx))
        out.append({"variant": r["variant"], "dot": r["dot"], "x_pt": r["x_pt"], "y_pt": r["y_pt"],
                    "normal_draw": first + k, "uniform_draw": first + k,
                    "Accuracy_published": r["Accuracy (%)"], "Accuracy_generated": repr(ga),
                    "Accuracy_diff": "0" if da == 0 else f"{da:.2e}",
                    "jitter_published": r["x_offset"], "jitter_generated": repr(gx),
                    "jitter_diff": "0" if dx == 0 else f"{dx:.2e}"})

    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    for name, (a, x, n) in per_variant.items():
        mean, sd = RECIPE[name]
        print(f"{name:26s} {a:2d} of {n} Accuracy values within {TOL} of normal({mean}, {sd}/{SD_DIVISOR}) draws, "
              f"{x:2d} of {n} horizontal positions within {TOL_X} of uniform(-0.1, 0.1) draws")
    ta = sum(a for a, x, n in per_variant.values())
    tx = sum(x for a, x, n in per_variant.values())
    n_all = sum(n for a, x, n in per_variant.values())
    print(f"largest |published - generated|: Accuracy {worst['Accuracy']:.2e} points, "
          f"horizontal offset {worst['jitter']:.2e} category units")
    print(f"\n{ta} of {n_all} Accuracy values and {tx} of {n_all} horizontal positions (Figure 6) "
          "reproduced by np.random.seed(42): 450 normal draws, then 450 uniform draws")
    sys.exit(0 if ta == n_all and tx == n_all else 1)


if __name__ == "__main__":
    main()
