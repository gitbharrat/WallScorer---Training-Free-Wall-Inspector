"""The public API: clean walls, plaster, reports and configuration."""

import json

import numpy as np
import pytest

from wallscorer import inspect_wall, load_config
from wallscorer import synthetic as syn
from wallscorer.explain import CLEAN, format_summary
from wallscorer.report import result_images, summary_text, write_report

NOISE_LEVELS = (0.004, 0.010, 0.020)


@pytest.mark.parametrize("noise", NOISE_LEVELS)
@pytest.mark.parametrize("seed", (1, 3))
def test_a_clean_wall_reports_nothing(noise, seed):
    """The false-positive case that matters most."""
    wall = syn.clean_wall((512, 512), seed=seed, noise=noise)
    result = inspect_wall(wall)
    assert result.affected_fraction < 0.005
    assert result.overall_severity == "low"


def test_a_clean_wall_is_named_clean():
    """With no defect at all the surface is reported as clean."""
    result = inspect_wall(syn.clean_wall((512, 512), seed=2))
    assert result.surface == CLEAN
    assert result.dominant is None


def test_lighting_alone_is_not_roughness():
    """A strong illumination gradient must not read as texture."""
    ramp = np.linspace(0.35, 0.95, 512, dtype=np.float32)
    lit = np.repeat(np.repeat(ramp[None, :], 512, axis=0)[..., None], 3, axis=2)
    assert inspect_wall(lit).affected_fraction < 0.005


@pytest.mark.parametrize("level", ["medium", "high"])
def test_rough_plaster_is_named_correctly(level):
    """Broad undulation is reported as uneven plaster."""
    sample = syn.make_sample("rough_plaster", level, seed=1)
    result = inspect_wall(sample.image)
    assert result.surface == "rough_plaster"
    assert result.dominant_scale >= 17


def test_a_wall_mask_limits_where_defects_are_reported():
    """Nothing is reported outside the supplied wall mask."""
    sample = syn.make_sample("crack", "high", seed=1)
    mask = np.zeros(sample.image.shape[:2], dtype=bool)
    mask[:120, :120] = True
    result = inspect_wall(sample.image, mask)
    assert not (result.type_map > 0)[300:, 300:].any()


def test_mixed_walls_report_several_defect_types():
    """One wall can carry texture, specks and a fracture at once."""
    sample = syn.mixed_sample(seed=1)
    result = inspect_wall(sample.image)
    assert len(set(result.counts) - {"unknown"}) >= 2


def test_result_serializes_to_json():
    """The result dictionary survives a round trip through JSON."""
    sample = syn.make_sample("orange_peel", "medium", seed=1)
    payload = json.loads(json.dumps(inspect_wall(sample.image).to_dict()))
    assert payload["surface"] == "orange_peel"
    assert payload["defects"][0]["evidence"]


def test_summary_lists_every_headline_field():
    """The printed report answers the questions the demo promises."""
    sample = syn.make_sample("orange_peel", "medium", seed=1)
    summary = format_summary(inspect_wall(sample.image))
    for field in ("Surface", "Severity", "Roughness", "Affected wall",
                  "Dominant feature scale", "Explanation"):
        assert field in summary


def test_every_defect_carries_its_evidence():
    """No verdict is reported without the numbers behind it."""
    sample = syn.make_sample("crack", "high", seed=1)
    result = inspect_wall(sample.image)
    assert all(item.evidence for item in result.defects)
    assert "Evidence" in summary_text(result)


def test_report_writes_the_full_picture_set(tmp_path):
    """Every visualization and both report files reach disk."""
    sample = syn.make_sample("crack", "medium", seed=1)
    result = inspect_wall(sample.image)
    write_report(result, tmp_path, "case")
    for label in result_images(result):
        assert (tmp_path / "images" / f"case_{label}.png").exists()
    assert (tmp_path / "images" / "case_pyramid.png").exists()
    assert (tmp_path / "reports" / "case.json").exists()


def test_config_round_trips_through_yaml(tmp_path):
    """Settings load from disk and fall back to the packaged defaults."""
    path = tmp_path / "custom.yaml"
    path.write_text("detect:\n  min_area_px: 42\n", encoding="utf-8")
    assert load_config(path).detect.min_area_px == 42
    assert load_config(tmp_path / "missing.yaml").detect.min_area_px == 8


def test_analysis_is_deterministic():
    """The same photograph always produces the same verdict."""
    sample = syn.make_sample("orange_peel", "medium", seed=5)
    first = inspect_wall(sample.image).to_dict()
    second = inspect_wall(sample.image).to_dict()
    assert first == second
