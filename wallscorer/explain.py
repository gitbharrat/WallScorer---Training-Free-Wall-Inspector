"""Readable explanations of every verdict."""

from wallscorer.classify import (
    CRACK,
    DUST,
    ORANGE_PEEL,
    ROUGH_PLASTER,
    UNKNOWN,
)

CLEAN = "clean_wall"

TITLES = {
    CRACK: "Crack",
    ORANGE_PEEL: "Orange Peel",
    DUST: "Dust / Speck",
    ROUGH_PLASTER: "Rough Plaster",
    UNKNOWN: "Unclassified Region",
    CLEAN: "Clean / Smooth Wall",
}

NAMES = {
    CRACK: ("crack-like region", "crack-like regions"),
    ORANGE_PEEL: ("orange-peel region", "orange-peel regions"),
    DUST: ("isolated dust particle", "isolated dust particles"),
    ROUGH_PLASTER: ("uneven plaster region", "uneven plaster regions"),
    UNKNOWN: ("unclassified region", "unclassified regions"),
}


def title(kind):
    """Display name of a defect type."""
    return TITLES.get(kind, kind.replace("_", " ").title())


def _crack_reason(metrics):
    return (
        f"Dark, elongated response spanning {metrics['length']:.0f} px that stays "
        f"directionally coherent (anisotropy {metrics['anisotropy']:.2f}) and "
        f"survives {metrics['persistence'] * 100:.0f}% of the pooling scales."
    )


def _texture_reason(metrics):
    if "bump_count" not in metrics:
        return (
            f"A fine-grained mesh with no directional preference covering "
            f"{metrics['area_fraction'] * 100:.1f}% of the wall, answering "
            f"strongest at {metrics['dominant_scale']:.0f} px."
        )
    return (
        f"{metrics['bump_count']:.0f} compact, isotropic responses "
        f"({metrics['density']:.1f} per kilopixel) peaking at "
        f"{metrics['dominant_scale']:.0f} px, with no directional preference."
    )


def _dust_reason(metrics):
    return (
        f"Isolated compact speck of {metrics['area']:.0f} px that stops "
        f"answering once the pooling window passes "
        f"{metrics['dominant_scale']:.0f} px."
    )


def _plaster_reason(metrics):
    return (
        f"Broad unevenness over {metrics['area_fraction'] * 100:.1f}% of the wall "
        f"that only appears once the pooling window reaches "
        f"{metrics['dominant_scale']:.0f} px."
    )


def _unknown_reason(metrics):
    return (
        f"Response {metrics['strength']:.2f} above the wall's own noise floor, "
        "but its geometry matched no rule."
    )


REASONS = {
    CRACK: _crack_reason,
    ORANGE_PEEL: _texture_reason,
    DUST: _dust_reason,
    ROUGH_PLASTER: _plaster_reason,
    UNKNOWN: _unknown_reason,
}


def reason(kind, metrics):
    """One sentence saying why this verdict was reached."""
    return REASONS.get(kind, _unknown_reason)(metrics)


def evidence_lines(evidence):
    """Format an evidence table as aligned ``name  value`` rows."""
    if not evidence:
        return []
    pad = max(len(name) for name in evidence)
    rows = []
    for name, value in evidence.items():
        shown = f"{value:.0f} px" if name == "dominant scale" else f"{value:.2f}"
        rows.append(f"{name.ljust(pad)}   {shown}")
    return rows


def defect_report(defect):
    """The full evidence block for one defect."""
    head = [f"Classification: {title(defect.kind)}", "", "Evidence", "-" * 8]
    tail = [
        "",
        f"Therefore: {title(defect.kind).upper()} -- "
        f"{defect.severity.upper()} ({defect.score:.2f})",
        "",
        reason(defect.kind, defect.metrics),
    ]
    return "\n".join(head + evidence_lines(defect.evidence) + tail)


def _phrase(kind, count):
    """Count and name of one secondary finding."""
    names = NAMES.get(kind, (kind, kind))
    return f"{count} {names[0] if count == 1 else names[1]}"


def secondary_note(counts, dominant_kind):
    """Short sentence listing what else was found."""
    parts = [
        _phrase(kind, count)
        for kind, count in sorted(counts.items())
        if kind != dominant_kind and count
    ]
    return ", ".join(parts) if parts else "none"


def summary_lines(result):
    """The headline block shown by the demo and written into reports."""
    lines = [
        f"Surface: {title(result.surface)}",
        f"Severity: {result.overall_severity.title()} ({result.overall_score:.2f})",
        f"Roughness score: {result.overall_roughness:.2f}",
        f"Affected wall: {result.affected_fraction * 100:.1f}%",
        f"Dominant feature scale: {result.dominant_scale} px",
        f"Secondary observations: {secondary_note(result.counts, result.surface)}",
    ]
    if result.dominant is not None:
        lines.append(f"Explanation: {reason(result.surface, result.dominant.metrics)}")
    else:
        lines.append(
            "Explanation: no response rose above the wall's own statistics."
        )
    return lines


def format_summary(result):
    """Join the headline block into printable text."""
    return "\n".join(summary_lines(result))
