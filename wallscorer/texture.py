"""Grouping repeated anomalies into regions.

One bump is not a defect.  Orange peel is a *population* of bumps and rough
plaster is a *population* of slow undulations, so both are found the same
way: take the components that sit in the right size band, dilate them by a
grouping radius, and judge whatever merges into a single zone together.  An
isolated speck stays alone and stays dust, while a field collapses into one
region whose member count, density and spread decide the verdict.
"""

import numpy as np
from scipy.ndimage import find_objects

from wallscorer.components import (
    context_metrics,
    describe,
    label_regions,
    with_metrics,
)
from wallscorer.pooling import dilate
from wallscorer.stats import ratio

PIXELS_PER_KILOPIXEL = 1000.0


def population_seeds(components, rule):
    """Components eligible to take part in one kind of population."""
    return [
        item
        for item in components
        if rule.min_area_fraction <= item["area_fraction"] <= rule.max_area_fraction
        and rule.min_scale <= item["dominant_scale"] <= rule.max_scale
    ]


def seed_map(seeds, shape):
    """Union of the seed masks."""
    canvas = np.zeros(shape[:2], dtype=bool)
    for seed in seeds:
        canvas[seed.window] |= seed.local_mask
    return canvas


def group_seeds(seeds, shape, radius):
    """Label the zones formed by seeds that sit within ``radius``."""
    return label_regions(dilate(seed_map(seeds, shape), radius))


def _members_by_zone(seeds, labels):
    """Map each grown zone to the seeds it swallowed."""
    members = {}
    for seed in seeds:
        zone = int(labels[seed.window][seed.local_mask][0])
        members.setdefault(zone, []).append(seed)
    return members


def _population_metrics(members):
    """Describe the population rather than the zone that holds it."""

    def average(key):
        return float(np.mean([member[key] for member in members]))

    return {
        "strength": average("strength"),
        "persistence": average("persistence"),
        "anisotropy": average("anisotropy"),
        "dark_share": average("dark_share"),
        "dominant_scale": float(np.median([m["dominant_scale"] for m in members])),
        "bump_count": float(len(members)),
        "bump_area": average("area"),
    }


def _build_region(zone, window, local, members, features):
    """Zone geometry, measured with the member population's responses."""
    base = describe(zone, window, local, features)
    metrics = {**base.metrics, **_population_metrics(members)}
    covered = sum(member.area for member in members)
    metrics["density"] = ratio(len(members) * PIXELS_PER_KILOPIXEL, metrics["area"])
    metrics["fill"] = ratio(covered, metrics["area"])
    metrics.update(context_metrics(metrics, features))
    return with_metrics(base, metrics)


def is_population(metrics, rule):
    """Whether a zone holds enough repeated, similar anomalies.

    Counting members is not enough on its own.  A handful of specks that
    happen to fall near each other also form a zone, so the members must
    also *fill* it -- real texture covers its region, scattered dust does
    not -- and they must carry both polarities, because relief catches light
    on one side and shades on the other while a speck is only ever dark.
    """
    return (
        metrics["bump_count"] >= rule.min_seeds
        and metrics["density"] >= rule.min_density
        and metrics["fill"] >= rule.min_fill
        and metrics["anisotropy"] <= rule.max_anisotropy
        and metrics["dark_share"] <= rule.max_dark_share
        and metrics["area_fraction"] >= rule.min_coverage
    )


def population_regions(components, features, rule):
    """Return the grouped regions and the components they absorbed."""
    seeds = population_seeds(components, rule)
    if len(seeds) < rule.min_seeds:
        return [], set()
    labels, count = group_seeds(seeds, features.shape, rule.group_radius)
    if count == 0:
        return [], set()
    windows = find_objects(labels)
    regions, absorbed = [], set()
    for zone, members in _members_by_zone(seeds, labels).items():
        window = windows[zone - 1]
        local = labels[window] == zone
        region = _build_region(zone, window, local, members, features)
        if is_population(region.metrics, rule):
            regions.append(region)
            absorbed.update(seed.index for seed in members)
    return regions, absorbed
