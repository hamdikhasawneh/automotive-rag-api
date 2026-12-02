"""Conservative proof by explicit wording equivalence and v4 source provenance."""

import json
import re
from functools import lru_cache


ABSTENTION = "The retrieved manual evidence does not establish an answer to this question."

# These rewrites preserve word order, participants, polarity and modal scope.
# Symbols, other words, numbers and punctuation must still match.
EQUIVALENCES = (
    (r"\b(?:in order to|to)\b", "to"),
    (r"\b(?:prior to|before)\b", "before"),
    (r"\b(?:subsequent to|after)\b", "after"),
    (r"\b(?:at most|no more than)\b", "at most"),
    (r"\b(?:at least|no less than)\b", "at least"),
    (r"(?<=\d)\s+(?:miles per hour|mph)\b", " mph"),
)


def canonical(text):
    text = " ".join(text.split())
    for pattern, replacement in EQUIVALENCES:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


def verify_enhanced(candidate, claims, *, incomplete=False):
    """Map each generated paragraph to ordered, same-vehicle validated spans."""
    try:
        paragraphs = json.loads(candidate)
    except (TypeError, ValueError) as exc:
        raise ValueError("Generated output is not a JSON array of paragraphs.") from exc
    if (not isinstance(paragraphs, list) or not paragraphs
            or any(not isinstance(text, str) or not text.strip() for text in paragraphs)):
        raise ValueError("Generated output is not a nonempty JSON array of text paragraphs.")
    if paragraphs == [ABSTENTION]:
        if incomplete and not claims:
            return []
        raise ValueError("The abstention is inconsistent with the validated evidence.")

    targets = [canonical(text) for text in paragraphs]
    sources = [canonical(claim["text"]) for claim in claims]

    @lru_cache(maxsize=None)
    def match(paragraph, start):
        if paragraph == len(targets):
            return () if start == len(sources) else None
        combined = []
        for end in range(start, len(sources)):
            if claims[end]["manual_id"] != claims[start]["manual_id"]:
                break
            # Consecutive identical excerpts may be stated once, with both citations.
            if not combined or combined[-1] != sources[end]:
                combined.append(sources[end])
            if " ".join(combined) == targets[paragraph]:
                tail = match(paragraph + 1, end + 1)
                if tail is not None:
                    return ((start, end + 1),) + tail
        return None

    groups = match(0, 0)
    if groups is None:
        raise ValueError(
            "Generated paragraphs could not be matched in order to all validated source text "
            "using approved wording substitutions and same-vehicle joins."
        )

    verified = []
    for text, (start, end) in zip(paragraphs, groups):
        group = claims[start:end]
        source_ids = list(dict.fromkeys(source for claim in group for source in claim["source_ids"]))
        verified.append({"text": text.strip(), "manual_id": group[0]["manual_id"], "source_ids": source_ids})
    return verified
