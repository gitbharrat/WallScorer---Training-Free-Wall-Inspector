"""Why the pooling operator changed, measured rather than argued.

Three ways of asking a window "what is here", scored at every kernel size
against the same ground truth with the same threshold rule:

* raw residual   -- ``max_pool(I,k) - I`` plus ``I - min_pool(I,k)``
* top-hat        -- the same windows paired into an opening and a closing
* peeled top-hat -- the top-hat, but each scale only sees what the finer
                    scales left behind

The question this answers is whether picking a better kernel size would have
been enough on its own.
"""

import argparse

from wallscorer import synthetic as syn
from wallscorer import pyramid as pyr
from wallscorer.config import load_config
from wallscorer.images import prepare, resize_mask, to_gray
from wallscorer.normalize import normalize_illumination
from wallscorer.pooling import local_range, pool_closing, pool_opening
from wallscorer.stats import robust_threshold

CASES = (("crack", 1), ("dust", 1))
HEAD = f"{'k':>3} | {'raw residual':^24} | {'top-hat':^24} | {'peeled top-hat':^24}"
COLS = f"{'':>3} | " + " | ".join([f"{'cov%':>6}{'rec':>8}{'prec':>9}"] * 3)


def raw_span(image, size):
    """The plain pooled residual, which is just the local range."""
    return local_range(image, size)


def tophat_span(image, size):
    """Top-hat responses taken from the original image, without peeling."""
    dark = pool_closing(image, size) - image
    bright = image - pool_opening(image, size)
    return dark + bright


def score(mask, truth):
    """Frame coverage, recall and precision of one binary map."""
    hit = float((mask & truth).sum())
    return (
        float(mask.mean()) * 100.0,
        hit / max(float(truth.sum()), 1.0),
        hit / max(float(mask.sum()), 1.0),
    )


def _row(span, wall, truth, detect):
    """Threshold one response plane and score it."""
    cut = max(robust_threshold(span[wall], detect.mad_lambda), detect.min_amplitude)
    coverage, recall, precision = score(span > cut, truth)
    return f" {coverage:5.2f} {recall:7.2f} {precision:8.3f}"


def study(kind, seed, config):
    """Print the operator comparison for one generated sample."""
    sample = syn.make_sample(kind, "medium", seed=seed)
    rgb, wall = prepare(sample.image, None, config.normalize.long_side)
    truth = resize_mask(sample.mask, rgb.shape[:2])
    norm = normalize_illumination(
        to_gray(rgb),
        config.normalize.illumination_scale,
        config.normalize.min_contrast,
    )
    peeled = pyr.build_pyramid(norm, config.pyramid.scales)
    print(f"\n=== {kind}: ground truth covers {truth.mean() * 100:.2f}% of frame ===")
    print(HEAD)
    print(COLS)
    for index, size in enumerate(config.pyramid.scales):
        planes = (raw_span(norm, size), tophat_span(norm, size), peeled.span[index])
        cells = [_row(plane, wall, truth, config.detect) for plane in planes]
        print(f"{size:3d} |" + " |".join(cells) + " |")


def build_parser():
    """Arguments accepted by the operator study."""
    parser = argparse.ArgumentParser(description="Compare pooling operators.")
    parser.add_argument("--config", help="path to a YAML config file")
    return parser


def main(argv=None):
    """Run the comparison on a crack and on a field of specks."""
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    for kind, seed in CASES:
        study(kind, seed, config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
