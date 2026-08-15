# WallScorer

**A training-free wall surface inspector.** No CNN, no ViT, no learned weights,
no training loop, no manual annotation. One spatial operator — max pooling —
finds every defect, geometry names it, and a deterministic rule book scores it.

```bash
wallscorer wall.jpg --out outputs/
```

```
Surface: Orange Peel
Severity: Medium (0.61)
Roughness score: 0.06
Affected wall: 48.8%
Dominant feature scale: 9 px
Explanation: 567 compact, isotropic responses (1.1 per kilopixel) peaking
             at 9 px, with no directional preference.
```

## Examples

Each row is one run of that command. Colours: 🟥 crack · 🟧 orange peel ·
🟦 dust · 🟪 rough plaster · ⬜ unclassified.

| input | output | reported |
| --- | --- | --- |
| ![](docs/figures/orange_peel_input.png) | ![](docs/figures/orange_peel_result.png) | **Orange peel — medium (0.61)**<br>48.8% of wall, 9 px<br>567 isotropic bumps, 1.1 per kilopixel |
| ![](docs/figures/crack_input.png) | ![](docs/figures/crack_result.png) | **Crack — high (0.72)**<br>2.5% of wall, 9 px<br>553 px long, anisotropy 0.47 |
| ![](docs/figures/dust_input.png) | ![](docs/figures/dust_result.png) | **Dust — low (0.23)**<br>2.9% of wall, 9 px<br>huge contrast, still not serious |
| ![](docs/figures/rough_plaster_input.png) | ![](docs/figures/rough_plaster_result.png) | **Rough plaster — high (0.81)**<br>58.2% of wall, 65 px<br>only appears at wide windows |
| ![](docs/figures/clean_input.png) | ![](docs/figures/clean_result.png) | **Clean wall — low (0.00)**<br>nothing reported, nothing drawn |

The dust row is the one to look at: those specks are among the highest-contrast
things in the corpus and still score **0.23**. A large response is not a serious
defect, and severity is built to know the difference.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[app,data,dev]"
```

## Use

```python
from wallscorer import inspect_wall

result = inspect_wall(image, wall_mask)   # mask optional; defaults to whole frame
print(result.summary())
result.to_dict()                          # JSON-friendly
result.mask_of("crack")                   # boolean mask per defect type
```

```bash
python app.py                    # Gradio demo, with generated examples built in
python scripts/build_dataset.py  # synthetic corpus with exact ground-truth masks
python scripts/benchmark.py      # metrics, confusion matrix, failure gallery
```

## How it works

```
photograph → flatten lighting → pooling pyramid → dominant scale + persistence
          → connected components → group repeated ones → rules → severity
```

A defect is a local deviation from the surrounding wall, and pooling exposes
deviations. The useful part is *which window size* swallows each one: a speck, an
orange-peel bump and a plaster undulation are all "brightness variation" until
you ask how wide they are.

So the image is peeled apart one window at a time — 3, 5, 9, 17, 33, 65 px — each
scale seeing only what the finer scales left behind. Every structure lands in the
band matching its own size:

![dominant scale](docs/figures/06_dominant_scale.png)

That single picture is the whole idea. Fine texture and coarse relief separate
into different colours, and the crack is a continuous fine-scale line through a
field of bumps — all **before anything has been classified**.

Geometry then names each region (a crack is long, thin, dark and directional; a
speck is small and compact; orange peel is a *population* of bumps), and severity
blends response strength, extent, persistence and scale with weights per defect
type.

📖 **[Design notes](docs/DESIGN.md)** — the pooling mathematics, why the obvious
operator fails at every kernel size, the rules per defect type, and severity.

## Results

64 generated samples with exact masks, nothing tuned per sample:

| generated | n | classified correctly | IoU | component recall |
| --- | --- | --- | --- | --- |
| orange peel | 12 | **100%** | 0.74 | 1.00 |
| rough plaster | 12 | **92%** | 0.80 | 1.00 |
| crack | 12 | **92%** | 0.48 | 1.00 |
| dust | 12 | **100%** | 0.11 | 1.00 |
| mixed (3 at once) | 4 | **100%** | 0.92 | 1.00 |

**96.2% overall**, every ground-truth blob hit. On clean walls, **10 of 12 report
nothing at all** and the falsely flagged area is 0.00%; the two exceptions are at
JPEG-grade sensor noise. Severity rises with defect level for all four types
without ever being fitted to it.

📊 **[Benchmark](docs/BENCHMARK.md)** — full tables, the ablation study (grouping
contributes +36 points; directional pooling contributes nothing measurable), and
the failure gallery.

## Limitations

The honest headline: on a **real** photograph of sunlit exterior render, the
surface is described accurately as rough but **the crack is missed**.

| real photograph | what WallScorer reported |
| --- | --- |
| ![](docs/figures/real_crack_input.png) | ![](docs/figures/real_crack_result.png) |

Every long thin component in that image is *bright*-dominated — aggregate ridges,
not the fracture. The crack's contrast simply is not exceptional relative to the
wall's own texture, which is exactly what a wall-relative threshold measures. A
human reads it from **continuity over distance**, and continuity is not something
a pooling pyramid plus per-component geometry can express.

Also: pixels are not millimetres (this measures *visual* severity, not structural
severity), faint texture over large areas is under-segmented, and shadow edges
suppress detections rather than fabricate them. Details and the rest of the list
are in the [benchmark notes](docs/BENCHMARK.md#failure-cases).

## Layout

```
wallscorer/   pooling · pyramid · features · components · texture
              classify · severity · explain · pipeline · synthetic · visualize
scripts/      download_data · build_dataset · benchmark · operator_study · make_figures
tests/        102 tests
```

Notice what is absent: `train.py`, `checkpoints/`, `weights/`, `optimizer.py`.
There is nothing to train.

## Development

```bash
pytest                                       # 102 tests
pylint wallscorer/ scripts/ tests/ app.py    # 10.00/10
flake8 wallscorer/ scripts/ tests/ app.py    # clean
```

Both linters run clean with **no inline suppressions** — no `# noqa`, no
`# pylint: disable`, no ignore lists.

## Datasets

Nothing is trained on these; they exist for calibration, benchmarking and
regression testing. `python scripts/download_data.py` fetches BD3, the Mendeley
wall-crack set (526 photographs, CC BY 4.0) and the NYUAD construction-materials
set (208 surfaces, CC BY 4.0). Every source is optional — whatever cannot be
reached is skipped, and the synthetic benchmark builds without any of it.

## Licence

MIT.
