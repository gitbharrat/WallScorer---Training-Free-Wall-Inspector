"""Writing inspection results to disk."""

import json
from pathlib import Path

from wallscorer import visualize as viz
from wallscorer.explain import defect_report, format_summary
from wallscorer.images import save_image

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>
 body {{ font: 14px/1.5 -apple-system, Segoe UI, sans-serif; margin: 24px;
         background: #14161a; color: #e6e6e6; }}
 h1 {{ font-weight: 600; }}
 .case {{ border-top: 1px solid #333; padding: 18px 0; }}
 .shots {{ display: flex; flex-wrap: wrap; gap: 10px; }}
 .shots figure {{ margin: 0; }}
 .shots img {{ width: 240px; border-radius: 6px; background: #000; }}
 figcaption {{ color: #9aa; font-size: 12px; }}
 pre {{ background: #1d2026; padding: 12px; border-radius: 6px;
        white-space: pre-wrap; }}
</style></head><body>
<h1>{title}</h1>
{body}
</body></html>
"""

CASE = """<div class="case"><h2>{name}</h2><pre>{text}</pre>
<div class="shots">{shots}</div></div>"""


def _prepared(path):
    """Make sure a file's folder exists, then hand the path back."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def result_images(result):
    """The picture set produced for every inspected image."""
    return {
        "original": result.features.rgb,
        "normalized": result.features.norm,
        "roughness": viz.roughness_heatmap(result),
        "dominant_scale": viz.dominant_scale_map(result.features),
        "defects": viz.defect_overlay(result),
        "severity": viz.severity_overlay(result),
    }


def summary_text(result):
    """Headline block followed by the evidence for every defect."""
    blocks = [format_summary(result)]
    for index, defect in enumerate(result.defects, start=1):
        blocks.append(f"[{index:02d}] {defect_report(defect)}")
    if result.hidden:
        blocks.append(f"({result.hidden} further defects not listed)")
    return "\n\n".join(blocks)


def write_report(result, outdir, name="wall"):
    """Save every visualization, the JSON result and the text summary."""
    root = Path(outdir)
    written = []
    for label, image in result_images(result).items():
        path = root / "images" / f"{name}_{label}.png"
        save_image(path, image)
        written.append(path)
    bands = _prepared(root / "images" / f"{name}_pyramid.png")
    viz.pyramid_figure(result.features, bands)
    if result.dominant is not None:
        curve = _prepared(root / "images" / f"{name}_curve.png")
        viz.response_curve(result.dominant, result.features, curve)
    payload = json.dumps(result.to_dict(), indent=2)
    _prepared(root / "reports" / f"{name}.json").write_text(payload, encoding="utf-8")
    _prepared(root / "reports" / f"{name}.txt").write_text(
        summary_text(result), encoding="utf-8"
    )
    return written


def _shots(images):
    """HTML for one case's picture strip."""
    cells = [
        f'<figure><img src="{src}" alt="{label}">'
        f"<figcaption>{label}</figcaption></figure>"
        for label, src in images
    ]
    return "".join(cells)


def write_gallery(cases, path, title="WallScorer gallery"):
    """A standalone HTML page showing each case and its pictures."""
    body = "".join(
        CASE.format(name=case["name"], text=case["text"], shots=_shots(case["images"]))
        for case in cases
    )
    page = PAGE.format(title=title, body=body)
    _prepared(path).write_text(page, encoding="utf-8")
    return Path(path)
