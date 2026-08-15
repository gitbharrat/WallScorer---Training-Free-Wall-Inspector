"""Command line entry point: inspect one wall photograph."""

import argparse
from pathlib import Path

from wallscorer.config import load_config
from wallscorer.explain import format_summary
from wallscorer.pipeline import inspect_file
from wallscorer.report import write_report


def build_parser():
    """Arguments accepted by the ``wallscorer`` command."""
    parser = argparse.ArgumentParser(description="Inspect a wall photograph.")
    parser.add_argument("image", help="path to the wall photograph")
    parser.add_argument("--mask", help="optional wall mask image")
    parser.add_argument("--config", help="path to a YAML config file")
    parser.add_argument("--out", help="folder for masks, overlays and reports")
    return parser


def main(argv=None):
    """Inspect an image, print the summary and optionally write a report."""
    args = build_parser().parse_args(argv)
    result = inspect_file(args.image, args.mask, load_config(args.config))
    print(format_summary(result))
    if args.out:
        write_report(result, args.out, Path(args.image).stem)
        print(f"\nreport written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
