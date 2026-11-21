"""Overlay the generated values on Figure 6 of the article PDF.

Left, the figure as published; right, the same figure with
  - every dot that replay.py reproduces circled in red,
  - the generated position drawn as a black cross: height = Table 7 mean + SD / 1.96 * z of
    np.random.seed(42); np.random.normal, horizontal = box centre + uniform(-0.1, 0.1) draw,
  - dots that are not reproduced circled in grey (there are none when all 450 are reproduced),
  - each reproduced box labelled with its stream positions and constants.

Writes overlays/figure_6_overlay.png and a close-up overlays/figure_6_zoom_full-hsf-llmnet.png.
Needs PyMuPDF, NumPy and matplotlib. Run replay.py first: it writes compare.csv.
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from replay import DATA, N, RECIPE, SD_DIVISOR, TOL, TOL_X  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s26175322.pdf"
OUT = HERE / "overlays"
ZOOM = 6  # render scale (pixels per pt)


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def main():
    OUT.mkdir(exist_ok=True)
    gen = {(r["variant"], int(r["dot"])): r for r in csv.DictReader(open(HERE / "compare.csv", encoding="utf-8"))}
    axes = list(csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")))
    a_ax, b_ax = (lambda p: (p[1], p[0]))(np.polyfit([float(t["tick_label"]) for t in axes],
                                                      [float(t["tick_y_pt"]) for t in axes], 1))
    # y_pt = a_ax + b_ax * value
    d = []
    for r in csv.DictReader(open(DATA, encoding="utf-8")):
        g = gen[(r["variant"], int(r["dot"]))]
        diff = float(r["Accuracy (%)"]) - float(g["Accuracy_generated"])
        dx = float(r["x_offset"]) - float(g["jitter_generated"])
        d.append({"variant": r["variant"], "x": float(r["x_pt"]), "y": float(r["y_pt"]),
                  "y_gen": a_ax + b_ax * float(g["Accuracy_generated"]),
                  "x_gen": float(r["box_centre_pt"]) + float(g["jitter_generated"]) * float(r["unit_pt"]),
                  "diff": diff, "dx": dx, "ok": abs(diff) <= TOL and abs(dx) <= TOL_X})
    page = fitz.open(PDF)[34]
    words = page.get_text("words")
    ylab = max(w[3] for w in words if w[4] == "Variants")
    xs, ys = [r["x"] for r in d], [r["y"] for r in d]
    clip = fitz.Rect(150, min(ys) - 22, 565, ylab + 6)
    img = render(page, clip)
    ext = [clip.x0, clip.x1, clip.y1, clip.y0]
    sim = [r for r in d if r["ok"]]
    other = [r for r in d if not r["ok"]]
    xy = lambda rows, k="y": ([r["x"] for r in rows], [r[k] for r in rows])  # noqa: E731

    w_in, h_in = 7.8, 7.8 * clip.height / clip.width + 1.0
    fig_, axs = plt.subplots(1, 2, figsize=(2 * w_in, h_in), dpi=200)
    for ax in axs:
        ax.imshow(img, extent=ext, interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1)
        ax.set_ylim(clip.y1, clip.y0)
        ax.axis("off")
    axs[0].set_title("Figure 6 as published", fontsize=11)
    axs[1].set_title(f"Figure 6: {len(sim)} of {len(d)} dots reproduced by np.random.seed(42); normal(), uniform()",
                     fontsize=10)
    ax = axs[1]
    if other:
        ax.scatter(*xy(other), s=26, facecolors="none", edgecolors="0.55", linewidths=0.7)
    ax.scatter(*xy(sim), s=24, facecolors="none", edgecolors="#d62728", linewidths=0.8)
    ax.scatter([r["x_gen"] for r in sim], [r["y_gen"] for r in sim], s=10, marker="+", color="black", linewidths=0.6)
    for k, (name, (mean, sd)) in enumerate(RECIPE.items()):
        col = [r for r in sim if r["variant"] == name]
        if not col:
            continue
        label = f"draws {k * N}-{k * N + N - 1}\n{mean} + {sd / SD_DIVISOR:.4f} z"
        ax.annotate(label, (np.mean([r["x"] for r in col]), clip.y0 + 3), ha="center", va="top", fontsize=4.6,
                    color="#d62728", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#d62728", lw=0.4, alpha=0.9))
    handles = [
        Line2D([], [], ls="", marker="o", mfc="none", mec="#d62728", label="published dot, reproduced"),
        Line2D([], [], ls="", marker="+", color="black", label="generated position"),
        Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label="published dot, not reproduced"),
    ]
    fig_.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig_.text(0.5, 0.075, f"max |published - generated| in this figure: {max(abs(r['diff']) for r in sim):.1e} "
              f"Accuracy points (height), {max(abs(r['dx']) for r in sim):.1e} category units (horizontal)", ha="center", fontsize=7.5, color="0.3")
    fig_.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.1, wspace=0.03)
    fig_.savefig(OUT / "figure_6_overlay.png")
    plt.close(fig_)

    # close-up of the last box, to show that every cross sits in the centre of its ring
    col = [r for r in sim if r["variant"] == "Full HSF-LLMNet"]
    cx, cy = xy(col)
    zc = fitz.Rect(min(cx) - 8, min(cy) - 8, max(cx) + 8, max(cy) + 8)
    fz, axz = plt.subplots(figsize=(4.5, 4.5 * zc.height / zc.width + 0.6), dpi=250)
    axz.imshow(render(page, zc), extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
    axz.scatter(cx, cy, s=70, facecolors="none", edgecolors="#d62728", linewidths=0.8)
    axz.scatter([r["x_gen"] for r in col], [r["y_gen"] for r in col], s=45, marker="+", color="black", linewidths=0.8)
    axz.set_xlim(zc.x0, zc.x1)
    axz.set_ylim(zc.y1, zc.y0)
    axz.axis("off")
    axz.set_title("Figure 6, Full HSF-LLMNet (close-up)\nred ring = published dot, black + = 78.62 + 0.2347 z[400:450]",
                  fontsize=7)
    fz.tight_layout()
    fz.savefig(OUT / "figure_6_zoom_full-hsf-llmnet.png")
    plt.close(fz)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
