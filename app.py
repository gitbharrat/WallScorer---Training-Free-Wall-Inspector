"""The WallScorer demo: upload a wall photograph, get a surface report."""

import gradio as gr
import numpy as np

from wallscorer import synthetic as syn
from wallscorer.config import load_config
from wallscorer.explain import defect_report, format_summary
from wallscorer.images import to_uint8
from wallscorer.pipeline import inspect_wall
from wallscorer.visualize import (
    defect_overlay,
    dominant_scale_map,
    roughness_heatmap,
    severity_overlay,
)

CONFIG = load_config()
BLURB = (
    "**Training-free surface inspector.** No weights, no dataset, no optimizer: "
    "a multi-scale max-pool pyramid finds the anomalies, geometry names them, "
    "and every verdict comes with the numbers behind it."
)
EXAMPLE_KINDS = ("orange_peel", "crack", "dust", "rough_plaster", "clean")


def _pool_scale_view(result):
    """The dominant-scale map, which reads the pyramid rather than the result."""
    return dominant_scale_map(result.features)


VIEWS = {
    "Defect segmentation": defect_overlay,
    "Severity": severity_overlay,
    "Roughness": roughness_heatmap,
    "Pool scale": _pool_scale_view,
}


def _wall_mask(mask):
    """Read an optional uploaded mask as booleans."""
    if mask is None:
        return None
    data = np.asarray(mask)
    return (data[..., 0] if data.ndim == 3 else data) > 127


def _evidence(result):
    """Evidence blocks for the defects worth reading about."""
    if not result.defects:
        return "No response rose above the wall's own statistics."
    return "\n\n".join(defect_report(item) for item in result.defects[:5])


def inspect(image, mask, view):
    """Run the inspector and fill in every output panel."""
    if image is None:
        return None, "Upload a wall photograph to begin.", ""
    result = inspect_wall(np.asarray(image), _wall_mask(mask), CONFIG)
    picture = VIEWS.get(view, defect_overlay)(result)
    return to_uint8(picture), format_summary(result), _evidence(result)


def example_rows():
    """Generated walls, so the demo works with nothing to hand."""
    view = list(VIEWS)[0]
    return [
        [to_uint8(syn.make_sample(kind, "medium", seed=7).image), None, view]
        for kind in EXAMPLE_KINDS
    ]


def build_demo():
    """Assemble the Gradio interface."""
    return gr.Interface(
        fn=inspect,
        inputs=[
            gr.Image(label="Wall photograph", type="numpy"),
            gr.Image(label="Wall mask (optional)", type="numpy"),
            gr.Dropdown(list(VIEWS), value=list(VIEWS)[0], label="Visualization"),
        ],
        outputs=[
            gr.Image(label="Analysis"),
            gr.Textbox(label="Surface report", lines=8),
            gr.Textbox(label="Why", lines=18),
        ],
        examples=example_rows(),
        cache_examples=False,
        title="WallScorer",
        description=BLURB,
        flagging_mode="never",
    )


def main():
    """Launch the demo."""
    build_demo().launch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
