"""Prepare validated evidence for enhanced-mode synthesis."""

import re

from answer_support import SAFETY, answer_type, has, sentence_spans
from grounding import requested_parts


PROCEDURE = r"\b(?:activat\w*|deactivat\w*|turn (?:on|off)|switch (?:on|off)|set(?:up|tings)?|configur\w*|menu|steps?|procedure)\b"
INSTRUCTION = r"^(?:To (?:activate|deactivate|enable|disable|turn|configure)\b|Press\b|The feature can be deactivated by pressing\b)"
MENU_PATH = re.compile(r"\s*(?::|(?<=\w))\s*Apps Menu\s*>[^.]*\.?$", re.I)


def needs_synthesis(question, route):
    simple_types = {"action", "count", "distance", "duration", "location", "price", "speed", "torque"}
    parts = requested_parts(question)
    return bool(route["comparison"] or any(answer_type(part) not in simple_types for part in parts))


def prepare_comparison(question, route, claims, evidence):
    claims = [dict(claim, pdf_pages=sorted({
        page for source in claim["source_ids"] for page in evidence[source]["pdf_pages"]
    })) for claim in claims]
    if not route["comparison"] or has(PROCEDURE, question) or answer_type(question) != "description":
        return claims

    groups = {owner: [] for owner in route["manual_ids"]}
    for claim in claims:
        raw = claim["text"]
        pieces = []
        for start, end in sentence_spans(raw, 0, len(raw)):
            sentence = raw[start:end].strip()
            if not sentence:
                continue
            # Remove operating instructions only when they are separate from
            # the documented feature behavior and carry no safety warning.
            if has(INSTRUCTION, sentence) and not has(SAFETY, sentence):
                continue
            trimmed = MENU_PATH.sub("", sentence).strip()
            if trimmed and trimmed != sentence and not trimmed.endswith((".", "!", "?")):
                trimmed += "."
            if trimmed and trimmed not in pieces:
                pieces.append(trimmed)
        if not pieces:
            continue
        group = groups[claim["manual_id"]]
        text = " ".join(pieces)
        duplicate = next((item for item in group if item["text"] == text), None)
        if duplicate:
            duplicate["source_ids"] = list(dict.fromkeys(duplicate["source_ids"] + claim["source_ids"]))
            duplicate["pdf_pages"] = sorted(set(duplicate["pdf_pages"] + claim["pdf_pages"]))
        else:
            group.append(dict(claim, text=text))
    # Give every covered vehicle an early position without imposing a per-
    # vehicle cap that could discard an independently validated feature.
    if any(not groups[c["manual_id"]] for c in claims):
        return claims
    longest = max(map(len, groups.values()), default=0)
    return [group[index] for index in range(longest) for group in groups.values() if index < len(group)]
