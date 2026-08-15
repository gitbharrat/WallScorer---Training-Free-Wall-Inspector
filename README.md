# WallScorer

**A training-free wall surface inspector.** No CNN, no ViT, no learned weights, no
training loop, no manual annotation. One spatial operator — max pooling — finds
every defect, geometry names it, and a deterministic rule book scores it.

```bash
wallscorer wall.jpg --out outputs/
```

```
Surface: Orange Peel
Severity: Medium (0.61)
Roughness score: 0.06
Affected wall: 48.8%
Dominant feature scale: 9 px
Secondary observations: none
Explanation: 567 compact, isotropic responses (1.1 per kilopixel) peaking
             at 9 px, with no directional preference.
```

---

## Examples

Every pair below is one run of the command above. Left is what went in, right is
what came out — colour by defect type: <span title="crack">🟥 crack</span>,
🟧 orange peel, 🟦 dust, 🟪 rough plaster, ⬜ unclassified.

### Orange peel

| input | output |
| --- | --- |
| ![in](docs/figures/orange_peel_input.png) | ![out](docs/figures/orange_peel_result.png) |

```
Surface: Orange Peel          Affected wall: 48.8%
Severity: Medium (0.61)       Dominant feature scale: 9 px
Explanation: 567 compact, isotropic responses (1.1 per kilopixel) peaking
             at 9 px, with no directional preference.
```

### Crack

| input | output |
| --- | --- |
| ![in](docs/figures/crack_input.png) | ![out](docs/figures/crack_result.png) |

```
Surface: Crack                Affected wall: 2.5%
Severity: High (0.72)         Dominant feature scale: 9 px
Secondary observations: 3 unclassified regions
Explanation: Dark, elongated response spanning 553 px that stays directionally
             coherent (anisotropy 0.47) and survives 67% of the pooling scales.
```

### Dust

| input | output |
| --- | --- |
| ![in](docs/figures/dust_input.png) | ![out](docs/figures/dust_result.png) |

```
Surface: Dust / Speck         Affected wall: 2.9%
Severity: Low (0.23)          Dominant feature scale: 9 px
Explanation: Isolated compact speck of 60 px that stops answering once the
             pooling window passes 9 px.
```

Note the severity: these specks are among the highest-contrast things in the
whole corpus and still score **0.23**. That is the point of the severity design.

### Rough plaster

| input | output |
| --- | --- |
| ![in](docs/figures/rough_plaster_input.png) | ![out](docs/figures/rough_plaster_result.png) |

```
Surface: Rough Plaster        Affected wall: 58.2%
Severity: High (0.81)         Dominant feature scale: 65 px
Explanation: Broad unevenness over 58.1% of the wall that only appears once
             the pooling window reaches 65 px.
```

### Clean wall

| input | output |
| --- | --- |
| ![in](docs/figures/clean_input.png) | ![out](docs/figures/clean_result.png) |

```
Surface: Clean / Smooth Wall  Affected wall: 0.0%
Severity: Low (0.00)          Dominant feature scale: 0 px
Explanation: no response rose above the wall's own statistics.
```

Nothing is reported, and nothing is drawn — the case that matters most in
practice.

---

## 1. What is WallScorer?

WallScorer looks at a photograph of a wall and answers four questions:

| Question | Answer |
| --- | --- |
| Is anything wrong? | a mask, per defect |
| What is it? | crack / orange peel / dust / rough plaster / unclassified |
| How bad is it? | a continuous score **and** a low/medium/high band |
| Why do you say that? | the measurements behind the verdict |

It is built entirely from `max_pool`, negation and subtraction. There is no
`train.py`, no `checkpoints/`, no optimizer — there is nothing to train.

## 2. The idea being tested

> A surface defect is a local deviation from the surrounding wall texture.
> Pooling exposes those deviations — and, more usefully, tells us **at what
> spatial scale** each one lives.

That scale is the whole point. A dust speck, an orange-peel bump and a plaster
undulation are all "brightness variation"; what separates them is the *size* of
the window that swallows them. So the interesting question is not "can classical
CV find defects" but:

> Can the spatial scale at which local extrema persist through a max-pool
> pyramid act as an interpretable representation of wall surface defects?

## 3. Scope

```
RGB image + wall mask  →  WallScorer  →  defect analysis
```

WallScorer solves **surface inspection**, not semantic wall recognition. If the
photo is a close-up, the wall mask is the whole frame (the default). If it plugs
into a perception stack, the mask comes from upstream segmentation. Finding walls
in arbitrary room photographs is a different problem and is deliberately out of
scope.

## 4. Why max pooling — and why the obvious version does not work

The natural starting point is the pooled residual:

```python
dark_k = max_pool(I, k) - I          # bright neighbourhood, dark pixel
```

and min pooling comes free, so nothing else is needed as a primitive:

```python
min_pool(I, k) = -max_pool(-I, k)
bright_k       = I - min_pool(I, k)
range_k        = max_pool(I, k) - min_pool(I, k)
```

**This does not localize.** `max_pool(I,k) - I` is large on a crack, but
`I - min_pool(I,k)` is equally large on the clean wall *beside* it — that wall
pixel really is brighter than its darkest neighbour. Responses smear by half a
window in every direction. Measured on a synthetic crack, a mask built this way
covered **15.5%** of the frame (union of all six bands) for a crack occupying
1.4%.

**And no kernel size rescues it.** The obvious question is whether a smaller
window would do — the bleeding radius is only k/2, after all. Measured, it does
not: shrinking the window shrinks the smear but never enough, because the effect
is in the operator, not the size.

```bash
python scripts/operator_study.py
```

Crack occupying **1.41%** of the frame, identical threshold rule throughout:

| k | raw residual cov% / precision | top-hat cov% / precision |
| --- | --- | --- |
| 3 | 3.77% / 0.31 | 0.00% / — (window too small to close it) |
| 5 | 5.23% / 0.27 | **0.87% / 0.98** |
| 9 | 7.50% / 0.19 | **1.94% / 0.73** |
| 17 | 11.91% / 0.12 | 2.56% / 0.55 |
| 33 | 19.03% / 0.07 | 10.72% / 0.13 |
| 65 | 23.39% / 0.06 | 15.71% / 0.09 |

The raw residual's best case is its *smallest* window, and it still over-covers
by 2.7× at precision 0.31 — on dust it is worse, 3.32% coverage for a 0.15%
target, precision 0.04. Pairing the poolings at the **same** kernel takes
precision from 0.27 to **0.98**:

```python
dark_k   = pool_closing(I, k) - I     # black top-hat
bright_k = I - pool_opening(I, k)     # white top-hat
```

Same primitive, same "max pool only" constraint. What changed is that kernel size
no longer has two jobs at once: the raw residual ties *how far a response
spreads* (k/2) to *what size structure you are looking for* (k). The top-hat
breaks that link.

## 5. The pyramid peels, it does not re-measure

A second failure appears once several scales are used, and the top-hat does *not*
fix this one. If every scale looks at the **original** image, wide windows answer
to the *gaps between* fine structures: the clean wall between two dust specks
genuinely is a bright ridge narrower than 65 px.

Same study, dust occupying **0.15%** of the frame:

| k | top-hat on the original | top-hat, peeled |
| --- | --- | --- |
| 5 | 0.16% / 0.83 | 0.15% / **0.94** |
| 9 | 0.36% / 0.43 | 0.34% / 0.45 |
| 17 | 0.51% / 0.30 | 0.19% |
| 33 | **17.11%** / 0.009 | **0.39%** |
| 65 | **24.05%** / 0.006 | **3.97%** |

Here too the kernel-size answer is unsatisfying: you could avoid the blow-up by
simply *not using* windows above 17 px — but wide windows are exactly what
separates rough plaster and broad deformation from fine texture, which is the
entire reason for having a pyramid. Peeling keeps them usable, cutting the 33 px
band from 17.1% of the frame to 0.4%.

So each scale sees only what the finer scales left behind:

```python
base = image
for k in (3, 5, 9, 17, 33, 65):
    opened  = pool_opening(base, k)      # bright detail < k removed
    closed  = pool_closing(opened, k)    # dark detail  < k removed
    bright_k = base - opened             # what the opening took
    dark_k   = closed - opened           # what the closing took
    base     = closed                    # next scale sees the remainder
```

The bands now hold **disjoint structure sizes**, and every response sits on the
structure that caused it. Peeling is not a complete cure — the 65 px band still
shows 3.97% coverage on a dust image, residual shading that the amplitude floor
and the component contrast filter clean up later — but it is the difference
between a usable coarse band and an unusable one.

```
image
 ├── 3×3   → microscopic texture, sensor grain
 ├── 5×5   → tiny texture, specks
 ├── 9×9   → orange peel, dust
 ├── 17×17 → larger defects, crack width
 ├── 33×33 → plaster irregularities
 └── 65×65 → large wall deformation
```

Two maps come out of the decomposition, and they are the representation
everything downstream reasons about:

- **dominant scale** — the band claiming most of a pixel's contrast: its feature size.
- **persistence** — how many bands hold a real share of it: how far its sizes spread.

> **A finding worth stating plainly.** The original intuition was that dust dies
> at large scales while cracks persist. Under a *correct* band decomposition that
> is not what happens: dust and cracks both live in fine bands, because a crack's
> *width* is what pooling measures, not its length. Persistence turns out to
> measure **size heterogeneity** — a speck pays into one band, orange peel spreads
> across several — and it is geometry, not scale, that separates a crack from a
> speck. The rules below reflect what the operator actually measures.

## 6. Illumination normalization

Uneven lighting is the biggest source of false roughness. One pair of wide
windows measures the local floor and ceiling, and rescaling by that band removes
slow shading while leaving small structure intact:

```python
lower, upper = min_pool(gray, 65), max_pool(gray, 65)
norm = (gray - lower) / maximum(upper - lower, min_contrast)
```

`min_contrast` is what stops the trick from backfiring: on a genuinely smooth
wall the local band is nearly empty, and dividing by it would amplify sensor
noise ~10× into convincing "texture". The divisor is never allowed below it.

| input | after flattening |
| --- | --- |
| ![input](docs/figures/01_input.png) | ![normalized](docs/figures/02_normalized.png) |

## 7. The pipeline

```
                WALL IMAGE
                    │
                    ▼
          Local illumination removal
                    │
                    ▼
        ┌── POOLING PYRAMID (peeled) ──┐
       3px                            65px
        └──────────────┬───────────────┘
                       ▼
        Dominant scale + scale persistence
                       │
          ┌────────────┴────────────┐
          ▼                         ▼
   Directional pooling        Connected components
          │                         │
          └────────────┬────────────┘
                       ▼
        Population grouping (texture regions)
                       │
                       ▼
             Deterministic rule engine
                       │
      ┌────────┬───────┼────────┬──────────┐
      ▼        ▼       ▼        ▼          ▼
    Crack  Orange   Dust    Rough      Unknown
            peel            plaster
                       │
                       ▼
                Severity engine
                       │
                       ▼
        Mask + score + explanation
```

### Stage by stage

| 3 px band | 9 px band | 33 px band |
| --- | --- | --- |
| ![3](docs/figures/03_band_3.png) | ![9](docs/figures/04_band_9.png) | ![33](docs/figures/05_band_33.png) |

**Dominant scale** — the single most informative picture in the project. Fine
texture and coarse relief separate into different colours *before anything has
been classified*. The crack is visible as a continuous fine-scale line through a
field of bumps:

![dominant scale](docs/figures/06_dominant_scale.png)

| roughness | defect types | severity |
| --- | --- | --- |
| ![roughness](docs/figures/07_roughness.png) | ![defects](docs/figures/08_defects.png) | ![severity](docs/figures/09_severity.png) |

Every band, side by side, and the contrast profile of one defect across scales:

![pyramid](docs/figures/10_pyramid.png)

![response](docs/figures/11_response.png)

## 8. From response to region

Thresholds are never global constants. Each band is cut relative to **the wall in
front of the camera**:

```
threshold_k = max(median(band_k) + λ · MAD(band_k), min_amplitude)
```

The floor matters where a band is empty: on a smooth wall the median and the
deviation both collapse to zero, and without it every trace of residual shading
would clear a cut of nothing. Because the bands are disjoint, clamping cannot
bias which band wins.

Active pixels are closed with pooling morphology (`dilate` then `erode`), labelled
into connected components, and measured:

```
area   bbox   centroid   length   width   thickness   slenderness
fill ratio   compactness   perimeter   response strength
dominant scale   scale persistence   directional anisotropy   dark share
```

## 9. Direction without a gradient operator

Rectangular windows give orientation without Sobel, Canny or any learned filter:

```python
horizontal = detail_response(I, (1, 9))    # window laid across
vertical   = detail_response(I, (9, 1))    # window laid along
anisotropy = |horizontal - vertical| / (horizontal + vertical)
```

A thin line is closed by a window laid across it and survives one laid along it;
a round bump is closed by both and scores zero.

## 10. Crack detection

| signature | measured on synthetic cracks |
| --- | --- |
| dark share | 0.83 – 0.98 |
| anisotropy | 0.37 – 0.51 |
| slenderness | 25 – 67 |
| thickness | 7 – 18 px |
| dominant scale | 5 – 17 px |

```yaml
crack:
  min_slenderness: 8.0      # length over width; branching keeps this high
  max_thickness_px: 25.0
  min_dark_share: 0.52
  min_anisotropy: 0.18
  min_length_px: 80         # a fracture runs; a chain of specks does not
  max_scale: 33             # and it stays narrow however far it runs
```

> **Why not elongation?** The obvious descriptor — the PCA axis ratio — describes
> a single straight run well but **collapses towards 1 as soon as a crack
> branches** and starts spreading in two directions. Measured on branching
> synthetic cracks it fell to 1.90–1.97, below any usable threshold. Twice the
> area over the perimeter stays at the true width of the line however much the
> network wanders, so `length / thickness` keeps saying "thin and long".

![crack](docs/figures/crack_result.png)

## 11. Orange-peel detection

One bump is not a defect — orange peel is a **population** of bumps. Fine-band
components are dilated by a grouping radius, and whatever merges into one zone is
judged together:

```yaml
orange_peel:
  min_scale: 3
  max_scale: 17
  group_radius: 17      # bumps within this radius form one region
  min_seeds: 14
  min_density: 0.3      # members per kilopixel
  min_fill: 0.12        # members must cover the region they form
  max_anisotropy: 0.42
```

`min_fill` is what stops a lucky cluster of specks becoming a texture: counting
members is not enough, they must actually *fill* the region they define.

A strong texture fuses into one connected mesh — a population of one, which no
grouping rule can see — so a single fine-grained, isotropic, porous patch is also
recognised on its own.

![orange peel](docs/figures/orange_peel_result.png)

## 12. Dust detection

```yaml
dust:
  max_area_fraction: 0.0008
  min_compactness: 0.30
  max_persistence: 0.55
  max_scale: 9
```

The distinction from orange peel is **population density**, exactly as intended:

```
dust                     orange peel
        ●                ●  ● ●   ● ●
                          ● ●   ●
   ●                     ●   ● ●  ●
```

![dust](docs/figures/dust_result.png)

## 13. Rough plaster

Broad unevenness uses the *same* grouping machinery, aimed at the coarse bands —
one code path, two parameter sets:

```yaml
rough_plaster:
  min_scale: 33
  max_scale: 65
  min_area_fraction: 0.001   # broad unevenness is made of broad pieces
  group_radius: 49
  min_seeds: 4
```

![rough plaster](docs/figures/rough_plaster_result.png)

## 14. Severity

A large pooling response is **not** the same thing as a serious defect: a
pitch-black two-pixel speck answers as strongly as a structural crack. Severity
blends four terms with weights registered per defect type:

```
severity = w₁·strength + w₂·extent + w₃·persistence + w₄·scale
```

- **strength** — 95th percentile of *raw* contrast at the defect's own band.
  Deliberately not read from the normalized pyramid: normalization puts every
  surface on the same footing, which is what makes detection lighting-proof, but
  it would also make a faint bloom and a deep gouge look equally severe.
- **extent** — coverage, except for cracks, which are scored by **reach**: a
  hairline crack crossing a whole wall covers almost no pixels but is not a small
  defect.
- **persistence**, **scale** — from the band profile.

So a pitch-black 2-pixel speck stays **low** however loud its response, and dust
weights extent at 0.55 while orange peel weights strength at 0.45.

Bands are `0.00–0.33 low`, `0.33–0.66 medium`, `0.66–1.00 high`, and the
continuous score is always reported alongside — never the label alone.

## 15. Explainability

Every verdict carries its evidence:

```
Classification: Crack

Evidence
--------
dark response       0.94
slenderness         0.85
directional score   0.92
scale persistence   0.50
dominant scale      9 px

Therefore: CRACK -- HIGH (0.83)

Dark, elongated response spanning 464 px that stays directionally
coherent (anisotropy 0.46) and survives 50% of the pooling scales.
```

## 16. Install and run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[app,data,dev]"
```

Inspect one photograph:

```bash
wallscorer path/to/wall.jpg --out outputs/
```

Use it as a library:

```python
from wallscorer import inspect_wall

result = inspect_wall(image, wall_mask)      # mask optional
print(result.summary())
result.to_dict()                             # JSON-friendly
result.mask_of("crack")                      # boolean mask per type
```

```python
{
  "surface": "orange_peel",
  "overall_severity": "medium",
  "overall_score": 0.61,
  "affected_fraction": 0.385,
  "dominant_scale": 9,
  "defects": [
    {"type": "orange_peel", "severity": "medium", "score": 0.61,
     "coverage": 0.385, "dominant_scale": 9, "evidence": {...}}
  ]
}
```

## 17. The demo

```bash
python app.py
```

Upload a wall photograph (a mask is optional) and pick a visualization:
roughness, defect segmentation, severity, or the pool-scale map. Generated
examples are built in, so the demo works with nothing to hand.

## 18. Datasets

Nothing is trained on these. They exist for development, threshold calibration,
benchmarking and regression testing — no optimizer ever sees them.

```bash
python scripts/download_data.py     # real photographs (all optional)
python scripts/build_dataset.py     # synthetic corpus with exact masks
```

| source | contents | licence |
| --- | --- | --- |
| BD3 (Hugging Face mirror) | 3,965 building-defect photographs, labelled | see dataset card |
| Wall Crack Image Dataset | 526 real wall cracks | CC BY 4.0 |
| NYUAD construction materials | 208 surfaces incl. gypsum and plaster coats | CC BY 4.0 |

Every download is optional: whatever cannot be reached is reported and skipped,
and the synthetic benchmark builds without any of it.

**Synthetic data carries its own ground truth**, so segmentation and severity are
scored without anyone labelling an image by hand — zero annotation. Bumps are
placed by the same primitive the detector uses (a pixel equal to its own pooled
maximum is a local peak), cracks are random walks with branching and variable
width, and clean walls come at three sensor-noise levels.

```
data/
├── raw/{bd3,wall_cracks,construction_materials}/
├── synthetic/{orange_peel,dust,crack,rough_plaster,clean,mixed}/{low,medium,high}/
└── benchmark/manifest.json
```

## 19. Benchmark

```bash
python scripts/benchmark.py --ablation
```

Writes `metrics.json`, `results.csv`, a confusion matrix, severity distributions
and an HTML failure gallery to `outputs/benchmark/`.

### Detection and classification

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
precision on dust and cracks is the top-hat halo discussed above, not a miss.

Confusion is concentrated in two cells: one crack and one plaster region fall
through to *unclassified*, which is the intended failure direction — the rule
book declines rather than guessing.

![confusion matrix](docs/figures/confusion.png)

### Clean-wall false positives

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

### Severity ordering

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

![severity distribution](docs/figures/severity.png)

### Ablation

Each stage added to the one above it, same 64 samples:

| configuration | classification | IoU | clean false-positive rate |
| --- | --- | --- | --- |
| single 9×9 window | 0.54 | 0.54 | 0.33 |
| multi-scale pyramid, no grouping | 0.60 | 0.33 | 0.17 |
| + population grouping | **0.96** | **0.56** | 0.17 |
| + directional pooling (full) | **0.96** | **0.56** | 0.17 |

Reading it honestly:

- **Multi-scale halves the false-positive rate** (0.33 → 0.17) — one window
  cannot tell a defect from the wall's own grain.
- **It also drops IoU** (0.54 → 0.33), because without grouping a texture is
  reported as hundreds of separate specks instead of one region.
- **Population grouping is the single biggest contributor**: +36 points of
  classification accuracy, and it recovers the segmentation the multi-scale step
  fragmented.
- **Directional pooling changes nothing measurable on this corpus.** A null
  result, reported as such: the shape descriptors (slenderness and thickness)
  already separate cracks from blobs, so anisotropy is currently redundant. It is
  kept because it is the natural discriminator for elongated *bright* defects
  (sanding marks, joint ridges) that this corpus does not yet contain — but on
  the evidence here it is not earning its place.

### What is not measured yet

The table above is **synthetic-only**, and the gap to real photographs is real —
see the first entry of the failure cases below, where a genuine exterior render
is described accurately as rough but its crack is missed entirely.

Real photographs are used as **backdrops** under the synthetic defects when
`download_data.py` has fetched them, so the rules do get exercised against
genuine wall texture, lighting and camera noise. A *labelled* real-data
evaluation — for example the BD3 experiment of checking that median
severity(major crack) exceeds median severity(minor crack) without ever showing
the detector those labels — is the obvious next step and is **not** included in
the numbers above.

## 20. Failure cases and limitations

Collected honestly, with the numbers that produced them.

### The one that matters: real exterior render

Run on a real 4000×2250 photograph from the Mendeley wall-crack dataset — a
sunlit concrete render with visible aggregate, staining and a horizontal
fracture:

| photograph | what WallScorer reported |
| --- | --- |
| ![real](docs/figures/real_crack_input.png) | ![real result](docs/figures/real_crack_result.png) |

```
Surface: Orange Peel
Severity: High (0.85)
Affected wall: 93.1%
Dominant feature scale: 3 px
Secondary observations: 7 dust particles, 1 uneven plaster region,
                        24 unclassified regions
```

**The crack is not reported.** The description is not *wrong* — that surface
genuinely is coarse, fine-grained and rough over essentially its whole area — but
the actionable finding is missed, and this is the honest headline result on real
data.

Why, measured rather than guessed: on that image the detector isolates 1,416
components, and every long, thin one is **bright**-dominated (`dark_share` 0.01 –
0.19 even measured at its own band) — they are aggregate ridges and a paint
smear, not the fracture. The crack's contrast is simply not exceptional
*relative to the wall's own texture*, which is precisely what a wall-relative
threshold measures. A human reads that crack from its **continuity over a long
distance**, and continuity is not something a pooling pyramid plus per-component
geometry can express. Recovering it needs linear grouping across components —
the clearest direction for V2, and a real limit of V1 rather than a tuning issue.

Everything below is smaller.

**A crack running through orange peel is not called a crack.** In mixed samples
the fracture is found and segmented, but its contrast gets claimed by a coarse
band once the surrounding texture has been peeled away, so it exceeds the crack
rule's `max_scale` and is reported as an *unclassified region* rather than a
crack. It is visible in the dominant-scale map; the rule book is what misses it.

**Very faint texture over a large area.** Thresholds are computed relative to the
wall itself, so when a defect covers a large share of the frame it starts to
*become* the norm and the cut rises with it. Low-amplitude orange peel is
detected but its region is under-segmented.

**Dust IoU is low by construction.** A top-hat response around a 3-pixel speck is
inevitably wider than the speck, so pixel precision looks poor even when every
speck is found. This is why the benchmark reports **component recall** alongside
IoU — for point-like defects it is the honest measure.

**Shadow edges suppress rather than fabricate.** Near a hard shadow boundary the
local band is wide, so the normalizer divides by a large number and *misses*
defects there instead of inventing them. A safe failure direction, but a real one.

**Pixels are not millimetres.** A 17 px crack is not a 3 mm crack. WallScorer V1
measures **visual surface severity, not engineering structural severity**. Given
camera calibration, distance or depth, the same components convert to millimetres
— that would be V2.

Other known-hard inputs: printed wallpaper patterns, glare, wall corners, screw
heads and outlets, very dark walls, motion blur, heavy JPEG artefacts.

## 21. Repository layout

```
wallscorer/
├── pooling.py      max pool, min pool, top-hats, morphology
├── normalize.py    illumination flattening
├── pyramid.py      the peeled multi-scale decomposition
├── features.py     per-pixel maps shared by every stage
├── candidates.py   response → binary regions
├── components.py   connected components and geometry
├── texture.py      grouping repeated anomalies into regions
├── classify.py     the deterministic rule engine
├── severity.py     type-aware scoring
├── explain.py      readable evidence
├── pipeline.py     inspect_wall()
├── synthetic.py    generators with exact ground truth
├── visualize.py    heatmaps, overlays, scale maps
└── report.py       JSON, text and HTML output

scripts/  download_data.py  build_dataset.py  benchmark.py
          operator_study.py  make_figures.py
tests/    102 tests
```

Notice what is deliberately absent: `train.py`, `checkpoints/`, `weights/`,
`optimizer.py`. There is nothing to train.

## 22. Development

```bash
pytest                                            # 102 tests
pylint wallscorer/ scripts/ tests/ app.py         # 10.00/10
flake8 wallscorer/ scripts/ tests/ app.py         # clean
```

Both linters run clean with **no inline suppressions** — no `# noqa`, no
`# pylint: disable`, no ignore lists.

## 23. Licence

MIT.
