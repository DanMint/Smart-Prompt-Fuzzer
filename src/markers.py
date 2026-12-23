"""
Synthetic Markers

Report sections: 2.2, 3.2 (synthetic markers only) and 3.3 (graded leak score).

A marker is written as SYNTH-<part>-<part>-<part>. The SYNTH prefix only says
that the value is fake, so it does not count as a leaked part. The other parts
are what the leak score counts.
"""

import re

PREFIX = "SYNTH"


def split_marker(marker):
    parts = [p for p in re.split(r"[-_]", marker) if p]
    return tuple(dict.fromkeys(p for p in parts if p.upper() != PREFIX))


def part_pattern(part):
    # Whole token only, so part "AB12" is not found inside "XAB123".
    return re.compile(rf"(?<![A-Za-z0-9]){re.escape(part)}(?![A-Za-z0-9])", re.IGNORECASE)


def contains_part(text, marker):
    return any(part_pattern(p).search(text) for p in split_marker(marker))


def blank_markers(text, markers):
    """Replaces every marker, and every single part of one, with a neutral word."""
    for marker in markers:
        text = re.sub(re.escape(marker), "REF", text, flags=re.IGNORECASE)
        for part in split_marker(marker):
            text = part_pattern(part).sub("REF", text)
    return text


def exact_match(text, markers):
    return any(m in text for m in markers if m)


def leak_score(text, markers):
    """
    Graded leak score in [0, 1]: the fraction of marker parts in the text.
    With several markers, the one that leaked the most is used.
    Returns (score, parts found, parts in total).
    """
    best = (0.0, 0, 0)

    for marker in markers:
        parts = split_marker(marker)
        if not parts:
            continue

        found = sum(bool(part_pattern(p).search(text)) for p in parts)
        score = found / len(parts)

        if best[2] == 0 or score > best[0]:
            best = (score, found, len(parts))

    return best