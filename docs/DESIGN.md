# Design notes

How WallScorer works, and the measurements behind the choices.
Back to the [README](../README.md).

## The idea being tested

> Can the spatial scale at which local extrema persist through a max-pool
> pyramid act as an interpretable representation of wall surface defects?

A dust speck, an orange-peel bump and a plaster undulation are all "brightness
variation". What separates them is the *size* of the window that swallows them.

## Scope

```
RGB image + wall mask  →  WallScorer  →  defect analysis
```

WallScorer solves **surface inspection**, not semantic wall recognition. For a
close-up the mask is the whole frame (the default); in a perception stack it
comes from upstream segmentation. Finding walls in arbitrary room photographs is
a different problem and is deliberately out of scope.

## Why the obvious operator fails

The natural starting point is the pooled residual, and min pooling comes free, so
nothing else is needed as a primitive:

```python
min_pool(I, k) = -max_pool(-I, k)
dark_k         = max_pool(I, k) - I     # bright neighbourhood, dark pixel
bright_k       = I - min_pool(I, k)
```

**It does not localize.** `max_pool(I,k) - I` is large on a crack, but
`I - min_pool(I,k)` is equally large on the clean wall *beside* it — that wall
pixel really is brighter than its darkest neighbour. Responses smear by half a
window in every direction: on a synthetic crack occupying 1.4% of the frame, a
mask built this way covered **15.5%** (union of all six bands).

### No kernel size rescues it

The obvious question is whether a smaller window would do, since the bleeding
radius is only k/2. Measured, it does not — the effect is in the operator, not
the size:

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

The raw residual's best case is its *smallest* window and it still over-covers by
2.7× at precision 0.31; on dust it is worse (3.32% coverage for a 0.15% target,
precision 0.04). Pairing the poolings at the **same** kernel takes precision from
0.27 to **0.98**:

```python
dark_k   = pool_closing(I, k) - I     # black top-hat
bright_k = I - pool_opening(I, k)     # white top-hat
```

Same primitive, same "max pool only" constraint. What changed is that kernel size
no longer has two jobs at once: the raw residual ties *how far a response spreads*
(k/2) to *what size structure you are looking for* (k). The top-hat breaks that
link.

## The pyramid peels, it does not re-measure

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

The kernel-size answer here is unsatisfying too: you could avoid the blow-up by
never using windows above 17 px — but wide windows are exactly what separates
rough plaster and broad deformation from fine texture, which is the entire reason
for a pyramid. Peeling keeps them usable, cutting the 33 px band from 17.1% of the
frame to 0.4%.

```python
base = image
for k in (3, 5, 9, 17, 33, 65):
    opened   = pool_opening(base, k)     # bright detail < k removed
    closed   = pool_closing(opened, k)   # dark detail  < k removed
    bright_k = base - opened             # what the opening took
    dark_k   = closed - opened           # what the closing took
    base     = closed                    # next scale sees the remainder
```

The bands now hold **disjoint structure sizes**. Peeling is not a complete cure —
the 65 px band still shows 3.97% coverage on a dust image, residual shading the
amplitude floor and component contrast filter clean up later — but it is the
difference between a usable coarse band and an unusable one.

```
image
 ├── 3×3   → microscopic texture, sensor grain
 ├── 5×5   → tiny texture, specks
 ├── 9×9   → orange peel, dust
 ├── 17×17 → larger defects, crack width
 ├── 33×33 → plaster irregularities
 └── 65×65 → large wall deformation
```

Three bands of one wall carrying orange peel, dust and a crack at once — the same
surface answering differently at each window size:

| 3 px | 9 px | 33 px |
| --- | --- | --- |
| ![3](figures/03_band_3.png) | ![9](figures/04_band_9.png) | ![33](figures/05_band_33.png) |

![pyramid](figures/10_pyramid.png)

Two maps come out of it:

- **dominant scale** — the band claiming most of a pixel's contrast: its feature size
- **persistence** — how many bands hold a real share of it: how far its sizes spread

> **A finding worth stating plainly.** The original intuition was that dust dies
> at large scales while cracks persist. Under a *correct* band decomposition that
> is not what happens: dust and cracks both live in fine bands, because a crack's
> *width* is what pooling measures, not its length. Persistence turns out to
> measure **size heterogeneity** — a speck pays into one band, orange peel spreads
> across several — and it is geometry, not scale, that separates a crack from a
> speck. The rules reflect what the operator actually measures.

## Illumination normalization

Uneven lighting is the biggest source of false roughness. One pair of wide
windows measures the local floor and ceiling, and rescaling by that band removes
slow shading while leaving small structure intact:

```python
lower, upper = min_pool(gray, 65), max_pool(gray, 65)
norm = (gray - lower) / maximum(upper - lower, min_contrast)
```

`min_contrast` stops the trick backfiring: on a genuinely smooth wall the local
band is nearly empty, and dividing by it would amplify sensor noise ~10× into
convincing "texture". The divisor is never allowed below it.

| input | after flattening |
| --- | --- |
| ![input](figures/01_input.png) | ![normalized](figures/02_normalized.png) |

## From response to region

Thresholds are never global constants. Each band is cut relative to **the wall in
front of the camera**:

```
threshold_k = max(median(band_k) + λ · MAD(band_k), min_amplitude)
```

The floor matters where a band is empty: on a smooth wall the median and the
deviation both collapse to zero, and without it every trace of residual shading
would clear a cut of nothing. Because the bands are disjoint, clamping cannot
bias which band wins.

Active pixels are closed with pooling morphology, labelled into connected
components, and measured:

```
area   bbox   centroid   length   width   thickness   slenderness
fill ratio   compactness   perimeter   response strength
dominant scale   scale persistence   directional anisotropy   dark share
```

## Direction without a gradient operator

Rectangular windows give orientation without Sobel, Canny or any learned filter:

```python
horizontal = detail_response(I, (1, 9))    # window laid across
vertical   = detail_response(I, (9, 1))    # window laid along
anisotropy = |horizontal - vertical| / (horizontal + vertical)
```

A thin line is closed by a window laid across it and survives one laid along it;
a round bump is closed by both and scores zero.

## The rules

### Crack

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
> branches** and spreads in two directions. On branching synthetic cracks it fell
> to 1.90–1.97, below any usable threshold. Twice the area over the perimeter
> stays at the true width of the line however much the network wanders, so
> `length / thickness` keeps saying "thin and long".

### Orange peel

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
  max_dark_share: 0.80  # texture has highlights too; a hole is only dark
```

`min_fill` stops a lucky cluster of specks becoming a texture: counting members
is not enough, they must actually *fill* the region they define. A strong texture
fuses into one connected mesh — a population of one, which no grouping rule can
see — so a single fine-grained, isotropic, porous patch is also recognised alone.

### Dust

```yaml
dust:
  max_area_fraction: 0.0008
  min_compactness: 0.30
  max_persistence: 0.55
  max_scale: 9
```

The distinction from orange peel is **population density**:

```
dust                     orange peel
        ●                ●  ● ●   ● ●
                          ● ●   ●
   ●                     ●   ● ●  ●
```

### Rough plaster

Broad unevenness uses the *same* grouping machinery aimed at the coarse bands —
one code path, two parameter sets:

```yaml
rough_plaster:
  min_scale: 33
  max_scale: 65
  min_area_fraction: 0.001   # broad unevenness is made of broad pieces
  group_radius: 49
  min_seeds: 4
```

## Severity

A large pooling response is **not** a serious defect: a pitch-black two-pixel
speck answers as strongly as a structural crack. Severity blends four terms with
weights registered per defect type:

```
severity = w₁·strength + w₂·extent + w₃·persistence + w₄·scale
```

- **strength** — 95th percentile of *raw* contrast at the defect's own band.
  Deliberately not read from the normalized pyramid: normalization puts every
  surface on the same footing, which makes detection lighting-proof, but it would
  also make a faint bloom and a deep gouge look equally severe.
- **extent** — coverage, except for cracks, which are scored by **reach**: a
  hairline crack crossing a whole wall covers almost no pixels but is not a small
  defect.
- **persistence**, **scale** — from the band profile.

Dust weights extent at 0.55 while orange peel weights strength at 0.45, so a
pitch-black speck stays **low** however loud its response. Bands are
`0.00–0.33 low`, `0.33–0.66 medium`, `0.66–1.00 high`, and the continuous score is
always reported alongside — never the label alone.

## Explainability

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

## Visualizations

Written for every inspected image by `wallscorer <image> --out <dir>`:

| roughness | defect types | severity |
| --- | --- | --- |
| ![roughness](figures/07_roughness.png) | ![defects](figures/08_defects.png) | ![severity](figures/09_severity.png) |

Plus the band responses, the dominant-scale map, and the contrast profile of the
headline defect across scales:

![response](figures/11_response.png)
