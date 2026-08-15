"""Render the figures the README walks through.

Everything here is generated from the procedural samples, so the pictures
in the documentation can always be reproduced from a clean checkout.
"""

import argparse
from pathlib import Path

from PIL import Image

from wallscorer import synthetic as syn
from wallscorer import visualize as viz
from wallscorer.config import load_config
from wallscorer.images import resize_long_side, save_image
from wallscorer.pipeline import inspect_wall

DOCS = Path(__file__).resolve().parent.parent / "docs" / "figures"
STAGE_BANDS = (0, 2, 4)
GALLERY = ("orange_peel", "crack", "dust", "rough_plaster", "clean")
DOC_WIDTH = 640   # figures are shown small; full resolution only bloats the repo
DOC_COLORS = 128  # colour-mapped noise does not compress until it is quantized


def write(path, image):
    """Save a figure small enough to live comfortably in the repository."""
    save_image(path, resize_long_side(image, DOC_WIDTH))
    with Image.open(path) as picture:
        quantized = picture.convert("RGB").quantize(colors=DOC_COLORS)
    quantized.save(path, optimize=True)


def stage_strip(result, folder):
    """One picture per stage of the pipeline, in the order they happen."""
    features = result.features
    write(folder / "01_input.png", features.rgb)
    write(folder / "02_normalized.png", features.norm)
    for slot, band in enumerate(STAGE_BANDS, start=3):
        size = features.pyramid.scales[band]
        picture = viz.band_image(features, band)
        write(folder / f"{slot:02d}_band_{size}.png", picture)
    write(folder / "06_dominant_scale.png", viz.dominant_scale_map(features))
    write(folder / "07_roughness.png", viz.roughness_heatmap(result))
    write(folder / "08_defects.png", viz.defect_overlay(result))
    write(folder / "09_severity.png", viz.severity_overlay(result))
    viz.pyramid_figure(features, folder / "10_pyramid.png")
    if result.dominant is not None:
        viz.response_curve(result.dominant, features, folder / "11_response.png")


def gallery(config, folder):
    """A before-and-after pair for every defect type."""
    lines = []
    for kind in GALLERY:
        sample = syn.make_sample(kind, "medium", seed=11)
        result = inspect_wall(sample.image, None, config)
        write(folder / f"{kind}_input.png", result.features.rgb)
        write(folder / f"{kind}_result.png", viz.defect_overlay(result))
        lines.append(f"{kind}: {result.surface} / {result.overall_severity} "
                     f"({result.overall_score:.2f}) at {result.dominant_scale} px")
    return lines


def build_parser():
    """Arguments accepted by the figure builder."""
    parser = argparse.ArgumentParser(description="Render the README figures.")
    parser.add_argument("--out", default=str(DOCS), help="output folder")
    return parser


def main(argv=None):
    """Render every documentation figure."""
    args = build_parser().parse_args(argv)
    folder = Path(args.out)
    config = load_config()
    sample = syn.mixed_sample(seed=3)
    stage_strip(inspect_wall(sample.image, None, config), folder)
    for line in gallery(config, folder):
        print(line)
    print(f"figures written to {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
