"""Read the plotted dots of Figure 6 out of the article PDF and convert them to axis units.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as
sources/10.3390--s26175322.pdf (open access, not redistributed with this repository).
Writes the two CSV files that the other scripts read:

  axes.csv      the y-axis grid lines of Figure 6 (PDF y coordinate and tick label)
  <name>.csv    one row per plotted dot: model variant, dot number, PDF x and y coordinates (pt),
                the Accuracy (%) read off the y axis and the horizontal offset of the dot from the
                centre of its box in category units (the spacing of two boxes is one unit)

How it works: every dot of the strip plot is a filled black circle (four-by-two Bezier curves, 1.6 pt
wide, 30% opacity). Its centre is the centre of its bounding box. The y axis is calibrated from the
seven horizontal grid lines (one per tick label 73 ... 79): value = a + b * y_pt, fitted by least
squares (the largest tick residual is printed). Dots are kept in the order in which the PDF draws
them, which is the order of the rows of the plotted data; they fall into nine consecutive groups of
50, one per box, and the group's variant is the x-axis label below the box that is nearest in x. The box centres are read
from the nine filled box rectangles; the distance between neighbouring centres (40.86 pt) is one
category unit.

Run:  python extract_figure_points.py
"""

import csv
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s26175322.pdf"
OUT = HERE / "Sensors-2026-PMC13568306-10.3390--s26175322-ablation-accuracy-dots.csv"
AXES = HERE / "axes.csv"
PAGE = 35  # 1-based page of Figure 6 in the PDF

# x axis labels of the figure, left to right (the boxes appear in this order)
VARIANTS = ["w/o LLM Semantic", "w/o Hardware Sensor", "w/o Reliability Modeling",
            "w/o Soft Alignment", "w/o Cross-Attention", "w/o Gated Fusion",
            "Feature Concatenation", "Single-task", "Full HSF-LLMNet"]


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    page = fitz.open(str(PDF))[PAGE - 1]
    draws = page.get_drawings(extended=True)
    dots, grid, boxes = [], [], []
    order = 0
    for d in draws:
        if "items" not in d or "rect" not in d:
            continue
        order += 1
        r = d["rect"]
        if d.get("type") == "f" and len(d["items"]) == 8 and all(i[0] == "c" for i in d["items"]) \
                and abs(r.width - 1.6) < 0.05 and abs(r.height - 1.6) < 0.05:
            dots.append({"order": order, "x": (r.x0 + r.x1) / 2, "y": (r.y0 + r.y1) / 2})
        elif d.get("type") == "f" and len(d["items"]) == 4 and r.width > 30:
            boxes.append((r.x0 + r.x1) / 2)  # box rectangles (interquartile range), one per variant
        elif d.get("type") == "s" and r.height == 0 and r.width > 300 and d.get("color") \
                and abs(d["color"][0] - 0.8) < 0.01 and abs(d["width"] - 0.3976) < 0.001:
            grid.append(r.y0)  # the seven grid lines at the tick values (the two wider ones are the frame)
    grid.sort(reverse=True)  # bottom (73) to top (79)
    words = page.get_text("words")
    labels = sorted([float(w[4]) for w in words if re.fullmatch(r"7[3-9]", w[4]) and 150 < w[0] < 200])
    if len(grid) != len(labels) or len(dots) != 450 or len(boxes) != 9:
        sys.exit(f"unexpected page content: {len(grid)} grid lines, {len(labels)} labels, {len(dots)} dots, "
                 f"{len(boxes)} boxes")
    boxes.sort()
    unit = float(np.mean(np.diff(boxes)))
    y = np.array(grid)
    v = np.array(labels)
    b, a = np.polyfit(y, v, 1)
    print(f"Figure 6: {len(grid)} grid lines, value = {a:.5f} + {b:.7f} * y, "
          f"largest tick residual {np.abs(a + b * y - v).max():.2e}")
    with open(AXES, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["figure", "page", "tick_y_pt", "tick_label"])
        for yy, vv in zip(grid, labels):
            w.writerow(["Figure 6", PAGE, f"{yy:.3f}", f"{vv:g}"])
    dots.sort(key=lambda d: d["order"])
    rows = []
    for k, d in enumerate(dots):
        g = k // 50
        rows.append({"figure": "Figure 6", "page": PAGE, "variant": VARIANTS[g], "dot": k % 50 + 1,
                     "draw_order": d["order"], "x_pt": f"{d['x']:.3f}", "y_pt": f"{d['y']:.4f}",
                     "Accuracy (%)": f"{a + b * d['y']:.5f}",
                     "box_centre_pt": f"{boxes[g]:.4f}", "unit_pt": f"{unit:.4f}",
                     "x_offset": f"{(d['x'] - boxes[g]) / unit:.6f}"})
    # each block of 50 consecutive dots must sit around one box (x spread of a strip plot is small)
    for g in range(9):
        xs = [d["x"] for d in dots[g * 50:(g + 1) * 50]]
        print(f"  {VARIANTS[g]:26s} x {min(xs):7.2f} - {max(xs):7.2f}")
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT.name}: {len(rows)} dots in 9 variants; wrote {AXES.name}")


if __name__ == "__main__":
    main()
