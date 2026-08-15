"""Build the labelled corpus WallScorer is benchmarked on.

Synthetic samples are generated with their exact masks, so segmentation and
severity can be scored without anyone labelling an image by hand.  Real wall
photographs are used as backdrops when ``download_data.py`` has fetched
them, and procedural clean walls stand in when it has not.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from wallscorer import synthetic as syn
from wallscorer.images import load_image, resize_long_side, save_image

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "data"
DEFECTS = ("orange_peel", "dust", "crack", "rough_plaster")
NOISE_LEVELS = (0.004, 0.010, 0.020)
BACKDROP_SIZE = 512


def _backdrops(limit):
    """Real wall photographs to build on, if any were downloaded."""
    folder = DATA_ROOT / "wall_reference"
    if not folder.exists():
        return []
    found = sorted(path for path in folder.rglob("*") if path.suffix.lower() in
                   {".png", ".jpg", ".jpeg"})
    return found[:limit]


def _base_wall(backdrops, index, seed):
    """A clean surface to add a defect to."""
    if not backdrops:
        return syn.clean_wall((BACKDROP_SIZE, BACKDROP_SIZE), seed=seed)
    source = backdrops[index % len(backdrops)]
    return resize_long_side(load_image(source), BACKDROP_SIZE)


def _write_sample(sample, folder, name):
    """Save one image and its ground-truth mask."""
    image_path = folder / f"{name}.png"
    mask_path = folder / f"{name}_mask.png"
    save_image(image_path, sample.image)
    save_image(mask_path, sample.mask.astype(float))
    return image_path, mask_path


def _entry(sample, image_path, mask_path, source):
    """One manifest row."""
    return {
        "image": str(image_path.relative_to(DATA_ROOT)),
        "mask": str(mask_path.relative_to(DATA_ROOT)),
        "kind": sample.kind,
        "level": sample.level,
        "source": source,
        "meta": {key: value for key, value in sample.meta.items()
                 if isinstance(value, (int, float, str))},
    }


def build_defects(count, backdrops):
    """Generate every defect type at every severity level."""
    rows = []
    for kind in DEFECTS:
        for level in syn.LEVELS:
            folder = DATA_ROOT / "synthetic" / kind / level
            for index in range(count):
                seed = abs(hash((kind, level, index))) % 100000
                base = _base_wall(backdrops, index, seed)
                sample = syn.make_sample(kind, level, seed, base=base)
                paths = _write_sample(sample, folder, f"{kind}_{level}_{index:03d}")
                rows.append(_entry(sample, *paths, "synthetic"))
    return rows


def build_clean(count, backdrops):
    """Clean walls, for the false-positive benchmark."""
    rows = []
    folder = DATA_ROOT / "synthetic" / "clean"
    for index in range(count):
        noise = NOISE_LEVELS[index % len(NOISE_LEVELS)]
        if backdrops:
            base = _base_wall(backdrops, index, seed=900 + index)
        else:
            shape = (BACKDROP_SIZE, BACKDROP_SIZE)
            base = syn.clean_wall(shape, seed=900 + index, noise=noise)
        blank = np.zeros(base.shape[:2], dtype=bool)
        sample = syn.Sample(base, blank, "clean", "none")
        paths = _write_sample(sample, folder, f"clean_{index:03d}")
        rows.append(_entry(sample, *paths, "synthetic"))
    return rows


def build_mixed(count):
    """Walls carrying several defect types at once."""
    rows = []
    folder = DATA_ROOT / "synthetic" / "mixed"
    for index in range(count):
        sample = syn.mixed_sample(seed=500 + index)
        paths = _write_sample(sample, folder, f"mixed_{index:03d}")
        rows.append(_entry(sample, *paths, "synthetic"))
    return rows


def write_manifest(rows, path):
    """Store the benchmark manifest and a short breakdown."""
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    for row in rows:
        counts[row["kind"]] = counts.get(row["kind"], 0) + 1
    payload = {"count": len(rows), "by_kind": counts, "samples": rows}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return counts


def build_parser():
    """Arguments accepted by the dataset builder."""
    parser = argparse.ArgumentParser(description="Build the benchmark corpus.")
    parser.add_argument("--per-level", type=int, default=6, help="samples per level")
    parser.add_argument("--clean", type=int, default=18, help="clean wall count")
    parser.add_argument("--mixed", type=int, default=6, help="mixed-defect count")
    return parser


def main(argv=None):
    """Generate the corpus and write ``data/benchmark/manifest.json``."""
    args = build_parser().parse_args(argv)
    backdrops = _backdrops(limit=64)
    origin = f"{len(backdrops)} real backdrops" if backdrops else "procedural walls"
    print(f"building on {origin}")
    rows = build_defects(args.per_level, backdrops)
    rows += build_clean(args.clean, backdrops)
    rows += build_mixed(args.mixed)
    counts = write_manifest(rows, DATA_ROOT / "benchmark" / "manifest.json")
    print(f"wrote {len(rows)} samples: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
