# Reproducing data in "Reliable Hardware Sensor and Large Language Model Fusion for Intelligent Short-Term Market Risk Sensing and Prediction" with a random number generator

**Summary**

- All 450 dots of the box-and-dot plot in Figure 6 (page 35; "Accuracy (%)", nine ablation variants, 50 dots each) equal the output of NumPy's legacy seeded generator: `np.random.seed(42)`, then nine `np.random.normal(mean, sd / 1.96, 50)` calls. The largest difference between a dot and its generated height is 1.0e-05 percentage points.
- The nine means and SDs of the recipe are the "Accuracy (%)" means and SDs printed in Table 7 (73.24 ± 0.61, 74.06 ± 0.58, and so on), and the dots' scale is each printed SD divided by 1.96.
- The horizontal positions of the same 450 dots are the next 450 draws of the same stream, `np.random.uniform(-0.1, 0.1)` (largest difference 2.7e-06 category units): one seeded program drew the heights and then the jitter.
- The paper presents the figure as "Accuracy distributions of different HSF-LLMNet ablation variants". It does not say the values were simulated or how 50 values per variant were obtained; the Methods describe five-fold evaluation. The sample SDs of the dots are 0.39-0.56 times the SDs printed in Table 7.

## Paper

Zijian Zhou, Nuo Wang, Shengzhe Xu, Surui Hua, Hanyang Wang, Yachi Liu, Manzhou Li. "Reliable Hardware Sensor and Large Language Model Fusion for Intelligent Short-Term Market Risk Sensing and Prediction". *Sensors* (Basel, Switzerland) 26(17), article 5322, 2026.
DOI: [10.3390/s26175322](https://doi.org/10.3390/s26175322) · Europe PMC: [PMC13568306](https://europepmc.org/article/PMC/PMC13568306)

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

Figure 6 of the article is a seaborn-style box plot with the individual points drawn over each box: nine boxes, one per ablation variant (w/o LLM Semantic, w/o Hardware Sensor, w/o Reliability Modeling, w/o Soft Alignment, w/o Cross-Attention, w/o Gated Fusion, Feature Concatenation, Single-task, Full HSF-LLMNet), 50 dots each, with y axis "Accuracy (%)". It is a vector graphic: `extract_figure_points.py` reads the 450 dots (filled circles, in drawing order) and the seven y-axis grid lines (73 to 79) from the article PDF into the CSV files of this repository. Table 7 is transcribed in `table7_ablation.csv`.

What the paper says (all from the article):

- Figure 6 caption: "Accuracy distributions of different HSF-LLMNet ablation variants for market direction prediction, with the complete model achieving the highest and most stable performance and confirming the effectiveness of its constituent modules."
- Table 7 caption: "Ablation results for different components of HSF-LLMNet. The results are reported as the mean ± standard deviation."
- Results, 4.4 Ablation Study: "Full HSF-LLMNet also achieved the lowest RMSE, FAR, and MAR values of 0.0135, 6.82%, and 8.14%, respectively, together with relatively narrow confidence intervals, demonstrating stable performance improvements."
- Results, 4.1.1: "Five-fold evaluation followed a rolling-origin expanding-window design, in which the training interval expanded over time and every validation and test interval occurred strictly later than its corresponding training interval."
- Data availability: "The data presented in this study are available on request from the corresponding author."

The paper says "Hardware measurements were collected from a controlled trading-platform simulation" (Data Collection); that concerns the infrastructure measurements, not Figure 6. Nothing in the Methods, captions or data availability statement says the plotted values were generated, simulated or illustrative, or what one dot is.

## Finding

The complete generating program (Python, NumPy legacy generator):

```python
import numpy as np

# Table 7, "Accuracy (%)" column: mean and SD of each variant, in the order of the boxes of Figure 6
table7 = [
    ("w/o LLM Semantic", 73.24, 0.61),
    ("w/o Hardware Sensor", 74.06, 0.58),
    ("w/o Reliability Modeling", 75.31, 0.55),
    ("w/o Soft Alignment", 74.72, 0.57),
    ("w/o Cross-Attention", 75.89, 0.52),
    ("w/o Gated Fusion", 76.37, 0.51),
    ("Feature Concatenation", 74.39, 0.55),
    ("Single-task", 77.41, 0.48),
    ("Full HSF-LLMNet", 78.62, 0.46),
]

np.random.seed(42)
# heights of the dots: 9 x 50 normal draws (stream order)
accuracy = {name: np.random.normal(mean, sd / 1.96, 50) for name, mean, sd in table7}
# horizontal offsets of the dots from the box centre, in category units: 9 x 50 uniform draws
jitter = {name: np.random.uniform(-0.1, 0.1, 50) for name, mean, sd in table7}

for name, mean, sd in table7:
    print(name, accuracy[name][:3].round(3), jitter[name][:3].round(3))
```

- **Heights.** Variant *k* (0-8) takes normal draws 50k to 50k+49. Each is `mean + (sd / 1.96) * z`, where `mean` and `sd` are the two numbers printed in Table 7 for that variant. A least-squares fit of each block gives the mean to 5 decimals and a scale of 0.5102 times the printed SD in all nine blocks (item 2 below); 1/1.96 = 0.5102.
- **Horizontal positions.** The jitter is `uniform(-0.1, 0.1)` drawn after all 450 normals, in the same order (variant by variant), measured from the box centre in units of the spacing of two boxes.
- **Tolerance.** A PDF dot position has no printed digits, so `replay.py` compares at 5e-05 Accuracy points (0.0011 pt of a 1.6 pt dot) vertically and 1e-4 category units horizontally, not at a printed rounding step.
- The paper does not say the values were simulated.

Replay: `python replay.py` writes `compare.csv` and prints, as its last line:

```
450 of 450 Accuracy values and 450 of 450 horizontal positions (Figure 6) reproduced by np.random.seed(42): 450 normal draws, then 450 uniform draws
```

## Published vs generated values

Dots as read from the PDF ("published") and as generated; first and last dot of each box. `compare.csv` has all 450.

<table>
<tr><th rowspan="2">Model variant (box)</th><th rowspan="2">dot</th><th rowspan="2">draw</th><th colspan="3">Accuracy (%) (height)</th><th colspan="3">horizontal offset</th></tr>
<tr><th>published</th><th>generated</th><th>diff</th><th>published</th><th>generated</th><th>diff</th></tr>
<tr><td>w/o LLM Semantic</td><td>1</td><td>0</td><td>73.39459</td><td>73.39459</td><td>3.91e-07</td><td>0.07936</td><td>0.07936</td><td>3.18e-07</td></tr>
<tr><td>w/o LLM Semantic</td><td>50</td><td>49</td><td>72.69130</td><td>72.69130</td><td>1.27e-06</td><td>-0.03450</td><td>-0.03450</td><td>-4.70e-07</td></tr>
<tr><td>w/o Hardware Sensor</td><td>1</td><td>50</td><td>74.15590</td><td>74.15590</td><td>-2.40e-06</td><td>-0.07605</td><td>-0.07605</td><td>-4.26e-07</td></tr>
<tr><td>w/o Hardware Sensor</td><td>50</td><td>99</td><td>73.99058</td><td>73.99058</td><td>-1.36e-06</td><td>-0.05152</td><td>-0.05152</td><td>5.35e-08</td></tr>
<tr><td>w/o Reliability Modeling</td><td>1</td><td>100</td><td>74.91283</td><td>74.91283</td><td>3.61e-07</td><td>-0.07703</td><td>-0.07703</td><td>6.35e-07</td></tr>
<tr><td>w/o Reliability Modeling</td><td>50</td><td>149</td><td>75.39334</td><td>75.39334</td><td>2.46e-06</td><td>0.00054</td><td>0.00054</td><td>-1.08e-06</td></tr>
<tr><td>w/o Soft Alignment</td><td>1</td><td>150</td><td>74.79285</td><td>74.79285</td><td>2.59e-06</td><td>-0.05356</td><td>-0.05356</td><td>-5.39e-07</td></tr>
<tr><td>w/o Soft Alignment</td><td>50</td><td>199</td><td>74.38760</td><td>74.38761</td><td>-5.58e-06</td><td>0.02229</td><td>0.02229</td><td>1.53e-07</td></tr>
<tr><td>w/o Cross-Attention</td><td>1</td><td>200</td><td>75.98492</td><td>75.98492</td><td>-3.18e-06</td><td>-0.09638</td><td>-0.09638</td><td>-3.68e-08</td></tr>
<tr><td>w/o Cross-Attention</td><td>50</td><td>249</td><td>75.99744</td><td>75.99744</td><td>-4.13e-06</td><td>0.09221</td><td>0.09221</td><td>-2.06e-06</td></tr>
<tr><td>w/o Gated Fusion</td><td>1</td><td>250</td><td>76.04191</td><td>76.04191</td><td>-2.85e-06</td><td>-0.07027</td><td>-0.07027</td><td>4.54e-07</td></tr>
<tr><td>w/o Gated Fusion</td><td>50</td><td>299</td><td>76.53383</td><td>76.53383</td><td>-1.99e-06</td><td>-0.02057</td><td>-0.02056</td><td>-2.71e-06</td></tr>
<tr><td>Feature Concatenation</td><td>1</td><td>300</td><td>74.15737</td><td>74.15737</td><td>-3.85e-06</td><td>0.03362</td><td>0.03362</td><td>-1.03e-06</td></tr>
<tr><td>Feature Concatenation</td><td>50</td><td>349</td><td>74.33010</td><td>74.33010</td><td>-4.12e-06</td><td>0.06595</td><td>0.06595</td><td>-3.61e-07</td></tr>
<tr><td>Single-task</td><td>1</td><td>350</td><td>77.48614</td><td>77.48614</td><td>-6.28e-07</td><td>-0.05872</td><td>-0.05872</td><td>-2.54e-07</td></tr>
<tr><td>Single-task</td><td>50</td><td>399</td><td>77.71314</td><td>77.71314</td><td>1.31e-06</td><td>0.01805</td><td>0.01805</td><td>-1.33e-07</td></tr>
<tr><td>Full HSF-LLMNet</td><td>1</td><td>400</td><td>78.24580</td><td>78.24580</td><td>2.41e-06</td><td>-0.02780</td><td>-0.02781</td><td>2.21e-07</td></tr>
<tr><td>Full HSF-LLMNet</td><td>50</td><td>449</td><td>78.37141</td><td>78.37141</td><td>9.29e-07</td><td>0.02518</td><td>0.02518</td><td>2.72e-06</td></tr>
</table>

## Figure overlays

Red ring: published dot that `replay.py` reproduces (height and horizontal position); black `+`: the generated position; grey ring: not reproduced (none).

![Figure 6: 450 of 450 points reproduced](overlays/figure_6_overlay.png)

Figure 6 of Zhou et al. 2026 (CC BY 4.0), with markers added.

![Figure 6, Full HSF-LLMNet: close-up](overlays/figure_6_zoom_full-hsf-llmnet.png)

Close-up of the last box of Figure 6 of Zhou et al. 2026 (CC BY 4.0), with markers added.

## Supporting observations

Run `python checks.py`.

1. **Extraction.** 450 dots in 9 blocks of 50; the 7 grid lines fit the tick labels to 1.3e-05 Accuracy points.
2. **Table 7 gives the parameters.** Fitted block means equal the Table 7 means (73.24 ... 78.62) to the printed digit; the fitted scale divided by the printed SD is 0.5102 in all nine blocks.
3. **The dots do not have Table 7's SD.** The sample SD of the 50 dots is 0.22-0.29, 0.39-0.56 times (mean 0.49) the SD printed for the same variant (0.46-0.61).
4. **The boxes come from the same values.** The nine box edges, medians and whisker ends drawn in the PDF equal the quartiles and 1.5 IQR whisker ends of the generated values to 3.8e-06.
5. **Controls.** Starting at any of the other 2,549 stream positions of seed 42, or with seeds 0-1999 other than 42, gives at most 2 of 450 dots within tolerance; replacing 1.96 by 1 or 2 gives 0 and 2.
6. **Jitter.** Offsets lie between -0.0991 and 0.0994 category units; the same uniform draws after any other number of skipped normals (0-599, apart from the equivalent 449) give at most 3 of 450.
7. **Tables.** The screen of the article XML (19 tables, 91 sequences) found no generator match; the matches are only in the figure.

## Not explained

- What a dot is: 50 dots per variant, while the Methods describe five folds ("Five-fold evaluation ..."), and Table 7 gives one mean ± SD per variant. The paper does not say what the 50 values per variant are, or how they relate to the table.
- Why the scale is the printed SD divided by 1.96, and why the dots' SDs are about half the table's.

## Open checks

- Figure 5 (page 34, ten panels of 200 "predicted" against "true" volatility points): the original screen of the PDF reported nothing there; a CPU screen of its extracted coordinates (`screen/figure5_points.csv`, ordered, sorted and trend matchers) stopped at its 600 s limit with no hits before the timeout (`screen/figure5_points_screen.json`), so this is not a complete negative.
- Compare Table 7's accuracies with the values behind Figure 6 if the authors' data become available ("available on request").
- Figure 5's points: extracted as PDF coordinates (2,000 dots, 10 panels) and screened on the CPU; see the status line below.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access article-PDF figure screen, 2026-11-21).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.

The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## Related reproductions

Manzhou Li, the last author here, is also the last author of three other *Sensors* 2026 papers with the same affiliations (China Agricultural University and Peking University, per each paper's XML):

- [Sensors-2026-PMC13120609-10.3390--s26082418-ablation-accuracy-dots](https://github.com/Metascience-Observatory-Reproductions/Sensors-2026-PMC13120609-10.3390--s26082418-ablation-accuracy-dots): Lei Shi, Mingran Tian, Yinfei Yi, Xinyi Hu, Xiaoya Wang, Yating Yang, Manzhou Li. "Artificial Intelligence-Driven Multimodal Sensor Fusion for Complex Market Systems via Federated Transformer-Based Learning". Sensors 26(8), 2418, 2026. Shared author: Manzhou Li. Same recipe: seed 42, normal draws around Table 6 means, then uniform jitter.
- [Sensors-2026-PMC13120463-10.3390--s26082319-ablation-f1-boxplot](https://github.com/Metascience-Observatory-Reproductions/Sensors-2026-PMC13120463-10.3390--s26082319-ablation-f1-boxplot): Hanzhi Sun, Jiarui Zhang, Wei Hong, Yihan Fang, Mengqi Ma, Kehan Shi, Manzhou Li. "A Cross-Modal Temporal Alignment Framework for Artificial Intelligence-Driven Sensing in Multilingual Risk Monitoring". Sensors 26(8), 2319, 2026. Shared author: Manzhou Li. Same recipe: seed 42, normal draws around Table 4 means, then uniform jitter.
- Related flagged paper (no reproduction repo yet): Xinhan Wu, Jingyi Yuan, Lanteng Zhang, Biao Wu, Yongshun Zhang, Layun Yuan, Manzhou Li. "Environmental Sensing and Borrower Feature Interaction for Uncertainty-Aware Loan Risk Prediction Under Extreme Climatic Conditions". Sensors 2026 (10.3390/s26206488); shared author: Manzhou Li. The screen matched its Figure 6 dots to NumPy PCG64 draws.

## About this reproduction

This repository documents one paper. A short script reproduces values that the paper presents as data or results exactly from a standard random-number generator with a well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the authors probably used that language), so you do not need to trust any detection tool: run them and compare the output with the published values.

The match was replayed independently and reviewed against the paper's text. The scripts and this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every cell it reports as reproduced equals the published value, and any published cell that does not reproduce is listed under "Not explained".

**Reading it.** A reproduced column shows that the published numbers equal a generator's output. It does not show how they got there. There can be innocent explanations, such as a placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed anonymisation. The sections above state what the paper says about the values and what is still unexplained.

## Technical notes

- `np.random.seed(42)` seeds NumPy's legacy `RandomState` (Mersenne Twister). `normal()` uses the polar method in pairs, so 450 normals use whole pairs; the 450 uniforms follow directly.
- The "Generator details" table below lists the same nine blocks in PDF points rather than Accuracy points: with `value = 93.24179 - 0.0448985 * y_pt`, the first box's `73.24 + 0.3112 z` is `y_pt = 445.489 - 6.9317 z`. The kit's per-value tolerance (about 4e-08) is far below what a PDF position carries, which is why its "values reproduced" column reads 0 while `replay.py` here compares in axis units.
- The PDF stores coordinates as 32-bit floats; the y axis is calibrated from the seven grid lines (22.2725 pt per Accuracy point), the x unit is the spacing of the box centres (40.8595 pt), and a dot's centre is the centre of its bounding box.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13568306.1/PMC13568306.1.pdf [page 35], y 'p35-fam0' | `np.random.seed(42)`, then `445.4892697048103 + -6.931740317087388 * np.random.standard_normal(50)` | — | 0–49 | 0 of 49 |
| F1B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13568306.1/PMC13568306.1.pdf [page 35], y 'p35-fam0' | `np.random.seed(42)`, then `427.22591008573323 + -6.59083750508425 * np.random.standard_normal(100)` | — | 50–99 | 0 of 49 |
| F1B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13568306.1/PMC13568306.1.pdf [page 35], y 'p35-fam0' | `np.random.seed(42)`, then `399.3852904378511 + -6.249924259570442 * np.random.standard_normal(150)` | — | 100–149 | 0 of 49 |
| F1B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13568306.1/PMC13568306.1.pdf [page 35], y 'p35-fam0' | `np.random.seed(42)`, then `412.52609948824625 + -6.477205635606497 * np.random.standard_normal(200)` | — | 150–199 | 0 of 48 |
| F1B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13568306.1/PMC13568306.1.pdf [page 35], y 'p35-fam0' | `np.random.seed(42)`, then `386.467300642807 + -5.90902200732963 * np.random.standard_normal(250)` | — | 200–249 | 0 of 50 |
| F1B6 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13568306.1/PMC13568306.1.pdf [page 35], y 'p35-fam0' | `np.random.seed(42)`, then `375.7764878507084 + -5.795393134007343 * np.random.standard_normal(300)` | — | 250–299 | 0 of 48 |
| F1B7 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13568306.1/PMC13568306.1.pdf [page 35], y 'p35-fam0' | `np.random.seed(42)`, then `419.87601213139214 + -6.2499303676896005 * np.random.standard_normal(350)` | — | 300–349 | 0 of 50 |
| F1B8 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13568306.1/PMC13568306.1.pdf [page 35], y 'p35-fam0' | `np.random.seed(42)`, then `352.6130270510336 + -5.454487032932337 * np.random.standard_normal(400)` | — | 350–399 | 0 of 48 |
| F1B9 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13568306.1/PMC13568306.1.pdf [page 35], y 'p35-fam0' | `np.random.seed(42)`, then `325.6634155296353 + -5.2272132285423805 * np.random.standard_normal(450)` | — | 400–449 | 0 of 48 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `Sensors-2026-PMC13568306-10.3390--s26175322-ablation-accuracy-dots.csv` | the 450 dots read from Figure 6 (PDF coordinates, Accuracy (%), horizontal offset) |
| `axes.csv` | y-axis grid lines of Figure 6 (PDF y coordinate and tick label) |
| `table7_ablation.csv` | Table 7 as printed |
| `extract_figure_points.py` | reads the dots, grid lines and boxes from `sources/10.3390--s26175322.pdf` (not committed) |
| `replay.py` | regenerates every dot with NumPy only, writes `compare.csv`, exits non-zero on any mismatch |
| `compare.csv` | published, generated and diff for the height and horizontal position of every dot |
| `checks.py` | supporting observations 1-6 |
| `make_overlays.py`, `overlays/` | overlay images of Figure 6 |
| `screen/` | Figure 5's extracted points and the saved output of the (timed-out) detector run on them |
| `requirements.txt`, `.gitignore` | dependencies; ignores `sources/` and run logs |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python extract_figure_points.py   # needs sources/10.3390--s26175322.pdf
python replay.py
python checks.py
python make_overlays.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding statement). "This research received no external funding."
