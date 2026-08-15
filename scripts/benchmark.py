"""Score WallScorer against the benchmark corpus.

There is nothing to train, so the benchmark answers two questions instead
of one: does the segmentation land on the defect, and do the deterministic
rules put it in the right box?  A third question matters just as much --
how often a perfectly good wall is accused of something.
"""

import argparse
import csv
import dataclasses
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from wallscorer.classify import DEFECT_KINDS
from wallscorer.components import label_regions
from wallscorer.config import load_config
from wallscorer.images import load_image, resize_mask, save_image
from wallscorer.pipeline import inspect_wall
from wallscorer.report import result_images, write_gallery

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "data"
OUT_ROOT = REPO_ROOT / "outputs" / "benchmark"
LABELS = list(DEFECT_KINDS) + ["clean_wall"]
MIXED_KINDS = ("orange_peel", "dust", "crack")
SURFACE_OF = {"clean": "clean_wall"}


def component_recall(predicted, truth):
    """Share of ground-truth blobs the prediction actually lands on.

    Pixel overlap is the wrong yardstick for point-like defects: a top-hat
    response around a three-pixel speck is inevitably wider than the speck,
    which reads as poor precision even when every speck was found.  Asking
    how many blobs were hit keeps that honest.
    """
    labels, count = label_regions(truth)
    if count == 0:
        return float("nan")
    found = sum(1 for index in range(1, count + 1)
                if (predicted & (labels == index)).any())
    return found / count


def overlap_scores(predicted, truth):
    """Pixel and blob agreement between a prediction and the ground truth."""
    hit = float((predicted & truth).sum())
    union = float((predicted | truth).sum())
    return {
        "iou": hit / union if union else float("nan"),
        "dice": 2.0 * hit / (predicted.sum() + truth.sum() or 1),
        "precision": hit / predicted.sum() if predicted.any() else float("nan"),
        "recall": hit / truth.sum() if truth.any() else float("nan"),
        "component_recall": component_recall(predicted, truth),
    }


def _truth_mask(row, shape):
    """Ground-truth mask for one sample, at the analysed resolution."""
    raw = load_image(DATA_ROOT / row["mask"])[..., 0] > 0.5
    return resize_mask(raw, shape)


def _is_correct(kind, surface):
    """Whether the reported surface matches what was generated.

    A wall carrying three defects at once has no single right answer, so a
    mixed sample counts as correct when the headline names any of them.
    """
    if kind == "mixed":
        return surface in MIXED_KINDS
    return surface == SURFACE_OF.get(kind, kind)


def evaluate_sample(row, config):
    """Inspect one sample and score it against its own ground truth."""
    image = load_image(DATA_ROOT / row["image"])
    result = inspect_wall(image, None, config)
    predicted = result.type_map > 0
    truth = _truth_mask(row, result.shape)
    scores = overlap_scores(predicted, truth)
    scores.update(
        image=row["image"],
        kind=row["kind"],
        level=row["level"],
        predicted=result.surface,
        correct=int(_is_correct(row["kind"], result.surface)),
        severity=result.overall_severity,
        score=round(result.overall_score, 4),
        roughness=round(result.overall_roughness, 4),
        coverage=round(result.affected_fraction, 5),
        defects=sum(result.counts.values()),
    )
    return scores, result


def _mean(values):
    """Mean that ignores samples where a score was undefined."""
    kept = [float(value) for value in values if not np.isnan(value)]
    return round(float(np.mean(kept)), 4) if kept else None


def summarize(rows):
    """Aggregate the per-sample scores by defect type."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["kind"]].append(row)
    report = {}
    for kind, items in sorted(grouped.items()):
        report[kind] = {
            "samples": len(items),
            "classification_accuracy": _mean([item["correct"] for item in items]),
            "iou": _mean([item["iou"] for item in items]),
            "dice": _mean([item["dice"] for item in items]),
            "precision": _mean([item["precision"] for item in items]),
            "recall": _mean([item["recall"] for item in items]),
            "component_recall": _mean(
                [item["component_recall"] for item in items]
            ),
            "mean_severity": _mean([item["score"] for item in items]),
        }
    return report


def clean_wall_report(rows):
    """How often an untouched wall is accused of something."""
    clean = [row for row in rows if row["kind"] == "clean"]
    if not clean:
        return {}
    flagged = [row for row in clean if row["defects"]]
    counted = defaultdict(int)
    for row in flagged:
        counted[row["predicted"]] += 1
    return {
        "clean_images": len(clean),
        "flagged_images": len(flagged),
        "false_positive_rate": round(len(flagged) / len(clean), 4),
        "false_area_fraction": _mean([row["coverage"] for row in clean]),
        "by_predicted_type": dict(counted),
    }


def severity_ordering(rows):
    """Does severity rise with the level a sample was generated at?"""
    ordering = {}
    for kind in sorted({row["kind"] for row in rows} - {"clean", "mixed"}):
        medians = {}
        for level in ("low", "medium", "high"):
            scores = [r["score"] for r in rows if r["kind"] == kind
                      and r["level"] == level]
            if scores:
                medians[level] = round(float(np.median(scores)), 4)
        values = list(medians.values())
        ordering[kind] = {
            "median_by_level": medians,
            "monotonic": bool(all(a <= b for a, b in zip(values, values[1:]))),
        }
    return ordering


def confusion(rows):
    """Counts of true type against reported type."""
    table = {label: defaultdict(int) for label in sorted({r["kind"] for r in rows})}
    for row in rows:
        table[row["kind"]][row["predicted"]] += 1
    return {kind: dict(counts) for kind, counts in table.items()}


def plot_confusion(rows, path):
    """Draw the confusion table as a heat map."""
    truths = sorted({row["kind"] for row in rows})
    grid = np.zeros((len(truths), len(LABELS)))
    for row in rows:
        grid[truths.index(row["kind"]), LABELS.index(row["predicted"])] += 1
    figure, axis = plt.subplots(figsize=(7, 4.2))
    axis.imshow(grid, cmap="Blues")
    axis.set_xticks(range(len(LABELS)), LABELS, rotation=40, ha="right")
    axis.set_yticks(range(len(truths)), truths)
    for (row_index, col_index), value in np.ndenumerate(grid):
        if value:
            axis.text(col_index, row_index, int(value), ha="center", va="center")
    axis.set_xlabel("reported")
    axis.set_ylabel("generated")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def plot_severity(rows, path):
    """Severity score distribution per generated level."""
    figure, axis = plt.subplots(figsize=(6.4, 3.6))
    levels = ["low", "medium", "high"]
    data = [[r["score"] for r in rows if r["level"] == level] for level in levels]
    axis.boxplot([values or [0] for values in data], tick_labels=levels)
    axis.set_ylabel("severity score")
    axis.set_xlabel("generated level")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def _variant(config, **pyramid):
    """A config with a replaced pyramid section."""
    changed = dataclasses.replace(config.pyramid, **pyramid)
    return dataclasses.replace(config, pyramid=changed)


def ablation_configs(config):
    """The staged configurations compared in the ablation study."""
    single = _variant(config, scales=(9,), micro_scales=(9,), macro_scales=(9,))
    blind = dataclasses.replace(
        config,
        texture=dataclasses.replace(
            config.texture,
            orange_peel=dataclasses.replace(config.texture.orange_peel,
                                            min_seeds=10 ** 6),
            rough_plaster=dataclasses.replace(config.texture.rough_plaster,
                                              min_seeds=10 ** 6),
        ),
    )
    flat = dataclasses.replace(
        config,
        rules=dataclasses.replace(
            config.rules,
            crack=dataclasses.replace(config.rules.crack, min_anisotropy=0.0),
        ),
        texture=dataclasses.replace(
            config.texture,
            orange_peel=dataclasses.replace(config.texture.orange_peel,
                                            max_anisotropy=1.0),
            rough_plaster=dataclasses.replace(config.texture.rough_plaster,
                                              max_anisotropy=1.0),
        ),
    )
    return {
        "single 9x9 window": single,
        "multi-scale, no grouping": blind,
        "multi-scale + grouping, no direction": flat,
        "full pipeline": config,
    }


def run(manifest, config, limit=0):
    """Evaluate every sample in the manifest."""
    samples = manifest["samples"][:limit] if limit else manifest["samples"]
    rows, results = [], []
    for index, sample in enumerate(samples, start=1):
        row, result = evaluate_sample(sample, config)
        rows.append(row)
        results.append(result)
        if index % 20 == 0:
            print(f"  {index}/{len(samples)}", flush=True)
    return rows, results


def run_ablation(manifest, config, limit):
    """Score each staged configuration on the same samples."""
    table = {}
    for name, variant in ablation_configs(config).items():
        print(f"ablation: {name}")
        rows, _ = run(manifest, variant, limit)
        defects = [row for row in rows if row["kind"] != "clean"]
        table[name] = {
            "classification_accuracy": _mean([r["correct"] for r in defects]),
            "iou": _mean([r["iou"] for r in defects]),
            "false_positive_rate": clean_wall_report(rows).get(
                "false_positive_rate"
            ),
        }
    return table


def write_csv(rows, path):
    """Store the per-sample scores."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def failure_gallery(rows, results, path, limit=12):
    """An HTML page collecting the samples the rules got wrong."""
    cases = []
    folder = path.parent / "failures"
    for row, result in zip(rows, results):
        if row["correct"] or len(cases) >= limit:
            continue
        name = Path(row["image"]).stem
        shots = []
        for label, image in result_images(result).items():
            target = folder / f"{name}_{label}.png"
            save_image(target, image)
            shots.append((label, f"failures/{target.name}"))
        text = (f"generated: {row['kind']} ({row['level']})\n"
                f"reported: {row['predicted']} -- {row['severity']} "
                f"({row['score']:.2f})\nIoU: {row['iou']:.2f}")
        cases.append({"name": name, "text": text, "images": shots})
    return write_gallery(cases, path, "WallScorer failure cases")


def build_parser():
    """Arguments accepted by the benchmark runner."""
    parser = argparse.ArgumentParser(description="Score the deterministic rules.")
    parser.add_argument("--manifest", default=str(DATA_ROOT / "benchmark" /
                                                  "manifest.json"))
    parser.add_argument("--config", help="path to a YAML config file")
    parser.add_argument("--limit", type=int, default=0, help="cap the sample count")
    parser.add_argument("--ablation", action="store_true", help="run the ablation")
    return parser


def main(argv=None):
    """Run the benchmark and write metrics, plots and galleries."""
    args = build_parser().parse_args(argv)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    config = load_config(args.config)
    print(f"scoring {len(manifest['samples'])} samples")
    rows, results = run(manifest, config, args.limit)
    metrics = {
        "by_kind": summarize(rows),
        "clean_walls": clean_wall_report(rows),
        "severity_ordering": severity_ordering(rows),
        "confusion": confusion(rows),
    }
    if args.ablation:
        metrics["ablation"] = run_ablation(manifest, config, args.limit)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2),
                                           encoding="utf-8")
    write_csv(rows, OUT_ROOT / "results.csv")
    plot_confusion(rows, OUT_ROOT / "confusion.png")
    plot_severity([r for r in rows if r["kind"] != "clean"],
                  OUT_ROOT / "severity.png")
    failure_gallery(rows, results, OUT_ROOT / "failures.html")
    print(json.dumps(metrics["by_kind"], indent=2))
    print(f"\nwritten to {OUT_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
