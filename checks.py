"""Consistency checks on the plotted values; they need no generator beyond NumPy's own.

Run:  python checks.py        (needs numpy and pymupdf; reads the CSV files written by
                               extract_figure_points.py and the PDF in sources/)
"""

import csv
import re

import fitz
import numpy as np

from replay import DATA, HERE, N, RECIPE, SD_DIVISOR, TOL, TOL_X

PDF = HERE / "sources" / "10.3390--s26175322.pdf"
rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
names = list(RECIPE)
val = np.array([float(r["Accuracy (%)"]) for r in rows])
blocks = [val[k * N:(k + 1) * N] for k in range(9)]

# Table 7, 'Accuracy (%)' column, as transcribed from the article
t7 = {r["Model Variant"]: r for r in csv.DictReader(open(HERE / "table7_ablation.csv", encoding="utf-8"))}
t7_acc = [tuple(float(x) for x in r["Accuracy (%) ↑"].split("±")) for r in t7.values()]

print("1. What was read from the PDF")
axes = list(csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")))
y = np.array([float(a["tick_y_pt"]) for a in axes])
v = np.array([float(a["tick_label"]) for a in axes])
b_ax, a_ax = np.polyfit(y, v, 1)
print(f"   {len(rows)} dots in {len(blocks)} blocks of {N}; y axis calibrated from {len(axes)} grid lines: "
      f"largest residual {np.abs(a_ax + b_ax * y - v).max():.1e} Accuracy points, {-1 / b_ax:.4f} pt per Accuracy point")
print(f"   dots are 1.6 pt wide, so the tolerance TOL = {TOL} is {TOL / -b_ax:.4f} pt")

print("\n2. Table 7 'Accuracy (%)' mean and SD are the parameters of the nine blocks")
print("   least-squares fit of each block to its draws, value = a + b * z (not constrained to round numbers):")
from replay import generate  # noqa: E402
gen, _jit = generate()
z = np.random.RandomState(42).standard_normal(450)
ratios = []
for k, name in enumerate(names):
    b, a = np.polyfit(z[k * N:(k + 1) * N], blocks[k], 1)
    mean, sd = t7_acc[k]
    ratios.append(b / sd)
    print(f"   {name:26s} a = {a:.5f} (Table 7 mean {mean})   b = {b:.5f}   Table 7 SD {sd}   b/SD = {b / sd:.4f}")
print(f"   1/{SD_DIVISOR} = {1 / SD_DIVISOR:.4f}; the nine b/SD ratios span {min(ratios):.4f} - {max(ratios):.4f}")
tab_names = list(t7)
print("   Table 7 row names, in the order of the boxes:", "; ".join(tab_names))

print("\n3. Sample mean and SD of the dots against the Table 7 mean and SD of the same variant")
for k, name in enumerate(names):
    mean, sd = t7_acc[k]
    print(f"   {name:26s} dots: mean {blocks[k].mean():.3f}, SD {blocks[k].std(ddof=1):.3f}   "
          f"Table 7: {mean} +- {sd}   SD ratio {blocks[k].std(ddof=1) / sd:.2f}")
sds = np.array([blocks[k].std(ddof=1) / t7_acc[k][1] for k in range(9)])
print(f"   sample SD / Table 7 SD: {sds.min():.2f} - {sds.max():.2f}, mean {sds.mean():.2f}")

print("\n4. The boxes of the figure are drawn from the same 50 values")
page = fitz.open(str(PDF))[34]
draws = [d for d in page.get_drawings(extended=True) if "items" in d and "rect" in d]
to_val = lambda yy: a_ax + b_ax * yy  # noqa: E731
boxes = sorted([d for d in draws if d.get("type") == "f" and len(d["items"]) == 4 and d["rect"].width > 30],
               key=lambda d: d["rect"].x0)
medians = sorted([d for d in draws if d.get("type") == "s" and d["rect"].height == 0
                  and 32 < d["rect"].width < 33.5 and d["rect"].y0 < 440 + 40],
                 key=lambda d: d["rect"].x0)
medians = [d for d in medians if any(abs(d["rect"].x0 - bx["rect"].x0) < 1 for bx in boxes)]
caps = [d for d in draws if d.get("type") == "s" and d["rect"].height == 0 and 16 < d["rect"].width < 17
        and d["rect"].x0 > 190 and 300 < d["rect"].y0 < 470 and d.get("width") and abs(d["width"] - 0.3976) < 0.001
        and d["color"] and abs(d["color"][0] - 0.348) < 0.01]
worst = {"q1": 0.0, "median": 0.0, "q3": 0.0, "whisker low": 0.0, "whisker high": 0.0}
for k, bx in enumerate(boxes):
    s = gen[names[k]]
    q1, med, q3 = np.percentile(s, [25, 50, 75])
    iqr = q3 - q1
    lo, hi = s[s >= q1 - 1.5 * iqr].min(), s[s <= q3 + 1.5 * iqr].max()
    r = bx["rect"]
    mdn = [m for m in medians if abs(m["rect"].x0 - r.x0) < 1][0]
    cp = sorted(to_val(c["rect"].y0) for c in caps if r.x0 < c["rect"].x0 + 8 < r.x1)
    got = {"q1": to_val(r.y1), "median": to_val(mdn["rect"].y0), "q3": to_val(r.y0),
           "whisker low": cp[0], "whisker high": cp[-1]}
    exp = {"q1": q1, "median": med, "q3": q3, "whisker low": lo, "whisker high": hi}
    for key in worst:
        worst[key] = max(worst[key], abs(got[key] - exp[key]))
print(f"   {len(boxes)} boxes read from the PDF; largest |drawn - computed from the generated values| over the boxes:")
print("   " + ", ".join(f"{k} {w:.1e}" for k, w in worst.items()) + " Accuracy points")

print("\n5. Controls: other stream positions and other seeds")
ref = np.concatenate([gen[n] for n in names])
long_stream = np.concatenate([np.random.RandomState(42).standard_normal(3000)])
hits = []
for off in range(0, 3000 - 450):
    ref_off = np.concatenate([RECIPE[n][0] + RECIPE[n][1] / SD_DIVISOR * long_stream[off + k * N:off + (k + 1) * N]
                              for k, n in enumerate(names)])
    hits.append(int((np.abs(val - ref_off) <= TOL).sum()))
hits = np.array(hits)
print(f"   same recipe, seed 42, shifted start 0 ... 2549: {hits[0]} of 450 dots within TOL at start 0; "
      f"best other start gives {np.sort(hits)[-2]}")
best_seed = []
for seed in range(0, 2000):
    zz = np.random.RandomState(seed).standard_normal(450)
    gg = np.concatenate([RECIPE[n][0] + RECIPE[n][1] / SD_DIVISOR * zz[k * N:(k + 1) * N] for k, n in enumerate(names)])
    best_seed.append((int((np.abs(val - gg) <= TOL).sum()), seed))
best_seed.sort(reverse=True)
print(f"   same recipe at start 0 for seeds 0 ... 1999: seed {best_seed[0][1]} gives {best_seed[0][0]} of 450; "
      f"the best other seed gives {best_seed[1][0]}")
print(f"   with the SD divisor changed to 1 or 2 instead of {SD_DIVISOR}: dots within TOL = "
      + ", ".join(str(int((np.abs(val - np.concatenate([RECIPE[n][0] + RECIPE[n][1] / dv * z[k * N:(k + 1) * N]
                                                         for k, n in enumerate(names)])) <= TOL).sum()))
                  for dv in (1.0, 2.0)))

print("\n6. Horizontal positions (jitter) of the dots")
off = np.array([float(r["x_offset"]) for r in rows])
print(f"   offset from the box centre: min {off.min():.4f}, max {off.max():.4f} category units "
      f"(spacing of two boxes = 1 unit = {float(rows[0]['unit_pt']):.2f} pt)")
from replay import generate as _gen  # noqa: E402
_, jit = _gen()
jg = np.concatenate([jit[n] for n in names])
print(f"   np.random.uniform(-0.1, 0.1, 50) for each variant, drawn after the 450 normals of the same seed: "
      f"largest |published - generated| = {np.abs(off - jg).max():.1e} category units "
      f"(correlation {np.corrcoef(off, jg)[0, 1]:.6f})")
n_hit = int((np.abs(off - jg) <= TOL_X).sum())
print(f"   {n_hit} of {len(off)} within TOL_X = {TOL_X}")
ctrl = []
for skip in range(0, 600, 1):
    rs = np.random.RandomState(42)
    rs.standard_normal(skip)
    u = rs.uniform(-0.1, 0.1, 450)
    ctrl.append(int((np.abs(off - u) <= TOL_X).sum()))
ctrl = np.array(ctrl)
print(f"   control: the same uniform draws after skipping 0 ... 599 normals instead of 450: "
      f"{ctrl[450]} of 450 at 450; best skip other than 449 and 450 gives "
      f"{np.delete(ctrl, [449, 450]).max()} (skipping 449 normals leaves the generator at the same word as 450, "
      f"because normals are drawn in pairs)")
print("   the jitter is drawn after all 450 normals, so one seeded program drew the heights first and the "
      "horizontal positions second")
