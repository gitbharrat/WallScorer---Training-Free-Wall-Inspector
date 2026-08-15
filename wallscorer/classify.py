"""The deterministic rule engine.

Pooling finds the anomalies, geometry names them.  Every rule hands back the
evidence it looked at, so a verdict can always be explained instead of being
asserted.
"""

from wallscorer.stats import saturate

CRACK = "crack"
DUST = "dust"
ORANGE_PEEL = "orange_peel"
ROUGH_PLASTER = "rough_plaster"
UNKNOWN = "unknown"

DEFECT_KINDS = (CRACK, ORANGE_PEEL, DUST, ROUGH_PLASTER, UNKNOWN)

KIND_INDEX = {kind: code for code, kind in enumerate(DEFECT_KINDS, start=1)}

# Bumps catch light on one side and shade on the other, so a texture keeps
# both polarities.  A structure that is only dark is a hole, not a texture.
BALANCED_POLARITY = 0.45
POROUS_FILL = 0.85        # a mesh of bumps leaves gaps; a solid blob does not
BLOBBY_ELONGATION = 3.5   # anything more slender than this is a line


def _is_line_shaped(metrics, rule):
    """Long and thin, and sparse inside its own bounding box."""
    return (
        metrics["length"] >= rule.min_length_px
        and metrics["slenderness"] >= rule.min_slenderness
        and metrics["thickness"] <= rule.max_thickness_px
        and metrics["fill_ratio"] <= rule.max_fill_ratio
    )


def _is_dark_line(metrics, rule):
    """Darker than the wall, directional, and narrow at every scale.

    The cap on dominant scale is what pooling contributes here: a crack is
    a *narrow* structure, so the band that claims its contrast has to be a
    narrow one however far the crack runs.
    """
    return (
        metrics["dark_share"] >= rule.min_dark_share
        and metrics["anisotropy"] >= rule.min_anisotropy
        and metrics["persistence"] >= rule.min_persistence
        and metrics["dominant_scale"] <= rule.max_scale
    )


def is_crack(metrics, rule):
    """Long, thin, dark and directionally coherent."""
    return _is_line_shaped(metrics, rule) and _is_dark_line(metrics, rule)


def is_texture_patch(metrics, rule):
    """A single fine-grained, isotropic, porous patch.

    Grouping handles orange peel that arrives as a crowd of separate bumps,
    but a strong texture fuses into one connected mesh -- a population of
    one, which no grouping rule can see.  The mesh still answers in a fine
    band and still has no direction, so it is recognised on its own.
    """
    return (
        metrics["area_fraction"] >= rule.min_coverage
        and metrics["dominant_scale"] <= rule.max_scale
        and metrics["anisotropy"] <= rule.max_anisotropy
        and metrics["dark_share"] <= BALANCED_POLARITY
        and metrics["fill_ratio"] <= POROUS_FILL
        and metrics["elongation"] <= BLOBBY_ELONGATION
    )


def is_dust(metrics, rule):
    """Tiny, compact and gone by the time the windows grow."""
    return (
        metrics["area_fraction"] <= rule.max_area_fraction
        and metrics["compactness"] >= rule.min_compactness
        and metrics["persistence"] <= rule.max_persistence
        and metrics["dominant_scale"] <= rule.max_scale
    )


def crack_evidence(metrics, rule):
    """Readable scores behind a crack verdict."""
    return {
        "dark response": metrics["dark_share"],
        "slenderness": saturate(metrics["slenderness"], 4.0 * rule.min_slenderness),
        "directional score": saturate(metrics["anisotropy"], 0.5),
        "scale persistence": metrics["persistence"],
        "dominant scale": metrics["dominant_scale"],
    }


def population_evidence(metrics, rule):
    """Readable scores behind a grouped-region verdict."""
    return {
        "population density": saturate(
            metrics["density"], 4.0 * max(rule.min_density, 0.25)
        ),
        "repeated blob count": saturate(
            metrics["bump_count"], 8.0 * rule.min_seeds
        ),
        "directional anisotropy": metrics["anisotropy"],
        "wall coverage": metrics["area_fraction"],
        "dominant scale": metrics["dominant_scale"],
    }


def patch_evidence(metrics, rule):
    """Readable scores behind a single-patch texture verdict."""
    fineness = 1.0 - saturate(metrics["dominant_scale"], 2.0 * rule.max_scale)
    return {
        "microtexture scale": fineness,
        "directional anisotropy": metrics["anisotropy"],
        "porosity": 1.0 - metrics["fill_ratio"],
        "wall coverage": metrics["area_fraction"],
        "dominant scale": metrics["dominant_scale"],
    }


def dust_evidence(metrics, rule):
    """Readable scores behind a dust verdict."""
    return {
        "compactness": metrics["compactness"],
        "particle size": saturate(metrics["area"], 64.0),
        "isolation": 1.0 - saturate(metrics["area_fraction"], rule.max_area_fraction),
        "scale persistence": metrics["persistence"],
        "dominant scale": metrics["dominant_scale"],
    }


def generic_evidence(metrics):
    """Scores reported when no rule claims a component."""
    return {
        "response strength": metrics["strength"],
        "scale persistence": metrics["persistence"],
        "directional anisotropy": metrics["anisotropy"],
        "elongation": saturate(metrics["elongation"], 6.0),
        "dominant scale": metrics["dominant_scale"],
    }


def classify(component, config):
    """Name one component and return the evidence for the verdict."""
    metrics = component.metrics
    peel = config.texture.orange_peel
    if is_crack(metrics, config.rules.crack):
        return CRACK, crack_evidence(metrics, config.rules.crack)
    if is_texture_patch(metrics, peel):
        return ORANGE_PEEL, patch_evidence(metrics, peel)
    if is_dust(metrics, config.rules.dust):
        return DUST, dust_evidence(metrics, config.rules.dust)
    return UNKNOWN, generic_evidence(metrics)
