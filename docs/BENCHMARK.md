# Benchmark

```bash
python scripts/build_dataset.py
python scripts/benchmark.py --ablation
```

Writes `metrics.json`, `results.csv`, a confusion matrix, severity distributions
and an HTML failure gallery to `outputs/benchmark/`.
Back to the [README](../README.md).

## Why the data is generated

Nothing is trained, so the datasets exist for development, threshold
calibration, benchmarking and regression testing — no optimizer ever sees them.

**Synthetic samples carry their own ground truth**, so segmentation and severity
are scored without anyone labelling an image by hand — zero annotation. Bumps are
placed by the same primitive the detector uses (a pixel equal to its own pooled
maximum is a local peak), cracks are random walks with branching and variable
width, and clean walls come at three sensor-noise levels.

Real photographs are used as **backdrops** under the synthetic defects when
`download_data.py` has fetched them, so the rules are exercised against genuine
wall texture, lighting and camera noise.

| source | contents | licence |
| --- | --- | --- |
| BD3 (Hugging Face mirror) | 3,965 building-defect photographs, labelled | see dataset card |
| Wall Crack Image Dataset | 526 real wall cracks | CC BY 4.0 |
| NYUAD construction materials | 208 surfaces incl. gypsum and plaster coats | CC BY 4.0 |

## Detection and classification

64 samples, exact ground-truth masks, nothing tuned per sample.

| generated | n | classified correctly | IoU | Dice | precision | recall | component recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| orange peel | 12 | **100%** | 0.74 | 0.83 | 0.93 | 0.77 | 1.00 |
| rough plaster | 12 | **92%** | 0.80 | 0.89 | 0.91 | 0.87 | 1.00 |
| crack | 12 | **92%** | 0.48 | 0.64 | 0.52 | 0.93 | 1.00 |
| dust | 12 | **100%** | 0.11 | 0.18 | 0.11 | 1.00 | 1.00 |
| mixed (3 defects at once) | 4 | **100%** | 0.92 | 0.96 | 0.93 | 0.99 | 1.00 |

**Overall classification accuracy on defect images: 96.2%.** Every ground-truth
blob of every type was hit (component recall 1.00 throughout); the low pixel
precision on dust and cracks is the top-hat halo, not a miss — a response around a
three-pixel speck is inevitably wider than the speck, which is why component
recall is reported alongside IoU.

Confusion is concentrated in two cells: one crack and one plaster region fall
through to *unclassified*, the intended failure direction — the rule book declines
rather than guessing.

![confusion matrix](figures/confusion.png)

## Clean-wall false positives

Arguably more important than crack accuracy.

| metric | value |
| --- | --- |
| clean images | 12 |
| images with any detection | **2** (16.7%) |
| falsely flagged wall area | **0.00%** |
| what they were called | dust ×2 |

Both failures are at the highest simulated sensor-noise level (σ = 0.02, JPEG
grade); at σ = 0.004 and σ = 0.010 the detector reports **nothing at all**, and a
pure lighting gradient with no texture also reports nothing.

## Severity ordering

Median severity by generated level — never used as a fitting target:

| defect | low | medium | high | monotone |
| --- | --- | --- | --- | --- |
| crack | 0.44 | 0.67 | 0.83 | ✅ |
| orange peel | 0.44 | 0.60 | 0.76 | ✅ |
| rough plaster | 0.70 | 0.77 | 0.81 | ✅ |
| dust | 0.245 | 0.245 | 0.247 | ✅ (stays low by design) |

Dust is the interesting row: its response amplitude is among the strongest in the
whole corpus and its severity barely moves, which is exactly what the extent
weighting is for.

![severity distribution](figures/severity.png)

## Ablation

Each stage added to the one above it, same 64 samples:

| configuration | classification | IoU | clean false-positive rate |
| --- | --- | --- | --- |
| single 9×9 window | 0.54 | 0.54 | 0.33 |
| multi-scale pyramid, no grouping | 0.60 | 0.33 | 0.17 |
| + population grouping | **0.96** | **0.56** | 0.17 |
| + directional pooling (full) | **0.96** | **0.56** | 0.17 |

Reading it honestly:

- **Multi-scale halves the false-positive rate** (0.33 → 0.17) — one window cannot
  tell a defect from the wall's own grain.
- **It also drops IoU** (0.54 → 0.33), because without grouping a texture is
  reported as hundreds of separate specks instead of one region.
- **Population grouping is the single biggest contributor**: +36 points of
  classification accuracy, and it recovers the segmentation the multi-scale step
  fragmented.
- **Directional pooling changes nothing measurable on this corpus.** A null
  result, reported as such: the shape descriptors (slenderness and thickness)
  already separate cracks from blobs, so anisotropy is currently redundant. It is
  kept because it is the natural discriminator for elongated *bright* defects
  (sanding marks, joint ridges) that this corpus does not yet contain — but on the
  evidence here it is not earning its place.

## Failure cases

### Real exterior render — the one that matters

A real 4000×2250 photograph from the Mendeley wall-crack dataset: sunlit concrete
render with visible aggregate, staining and a horizontal fracture.

| photograph | what WallScorer reported |
| --- | --- |
| ![real](figures/real_crack_input.png) | ![real result](figures/real_crack_result.png) |

```
Surface: Orange Peel
Severity: High (0.85)
Affected wall: 93.1%
Dominant feature scale: 3 px
Secondary observations: 7 dust particles, 1 uneven plaster region,
                        24 unclassified regions
```

**The crack is not reported.** The description is not *wrong* — that surface
genuinely is coarse and rough over essentially its whole area — but the actionable
finding is missed, and this is the honest headline result on real data.

Why, measured rather than guessed: the detector isolates 1,416 components on that
image, and every long thin one is **bright**-dominated (`dark_share` 0.01 – 0.19
even measured at its own band) — aggregate ridges and a paint smear, not the
fracture. The crack's contrast is not exceptional *relative to the wall's own
texture*, which is precisely what a wall-relative threshold measures. A human
reads that crack from its **continuity over a long distance**, and continuity is
not something a pooling pyramid plus per-component geometry can express.
Recovering it needs linear grouping across components — the clearest direction for
V2, and a real limit of V1 rather than a tuning issue.

The dominant-scale map is worth looking at here, because the crack *is* faintly
traceable in it as a fine-scale line. The pyramid sees something; it is the rule
engine, working per isolated component, that cannot assemble it into a fracture:

![real scale map](figures/real_crack_scale.png)

### The rest

**A crack running through orange peel is not called a crack.** In mixed samples
the fracture is found and segmented, but its contrast gets claimed by a coarse
band once the surrounding texture has been peeled away, so it exceeds the crack
rule's `max_scale` and is reported as an *unclassified region*.

**Very faint texture over a large area.** Thresholds are computed relative to the
wall itself, so when a defect covers a large share of the frame it starts to
*become* the norm and the cut rises with it. Low-amplitude orange peel is detected
but under-segmented.

**Dust IoU is low by construction.** A top-hat response around a 3-pixel speck is
inevitably wider than the speck, so pixel precision looks poor even when every
speck is found — hence component recall.

**Shadow edges suppress rather than fabricate.** Near a hard shadow boundary the
local band is wide, so the normalizer divides by a large number and *misses*
defects there instead of inventing them. A safe failure direction, but a real one.

**Pixels are not millimetres.** A 17 px crack is not a 3 mm crack. WallScorer V1
measures **visual surface severity, not engineering structural severity**. Given
camera calibration, distance or depth, the same components convert to millimetres
— that would be V2.

Other known-hard inputs: printed wallpaper patterns, glare, wall corners, screw
heads and outlets, very dark walls, motion blur, heavy JPEG artefacts.

## What is not measured yet

The tables above are **synthetic-only**, and the gap to real photographs is real —
see the exterior-render case above. A *labelled* real-data evaluation — for example
the BD3 experiment of checking that median severity(major crack) exceeds median
severity(minor crack) without ever showing the detector those labels — is the
obvious next step and is **not** included in these numbers.
