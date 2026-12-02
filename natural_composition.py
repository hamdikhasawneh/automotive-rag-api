"""Fact-linked natural prose with local entailment and qualification checks."""

import json
import re
from collections import Counter

from answer_support import has
from routing import _scope, _vehicle_pattern
from semantic_verification import CONTRADICTION, ENTAILMENT, guard, key, quantities, sentences, versions


PROMPT = (
    "Answer the question directly and concisely using the supplied facts. Write natural prose, "
    "combine related statements, and explain documented differences. Return JSON with one "
    "'segments' list. Each segment has 'text' with one factual sentence and 'ids' with "
    "only the fact IDs supporting that sentence. Name the vehicle or the specific "
    "feature in every sentence instead of using an ambiguous pronoun. Explain similarities "
    "and differences with transitions between the documented facts. Put IDs only in ids. "
    "Keep conditions, negations, modality, quantities, safety duties and equipment limits. "
    "Preserve technical names and the distinction between may, could and will. You can paraphrase. Do not infer feature absence or add "
    "technical conclusions, headings, or citations. Cover each requirement and keep important "
    "qualifications. Prevent unnecessary repetition and unsupported conclusions. "
    "The application will display missing requirements and citations."
)


def schema(facts):
    return {
        "type": "object",
        "required": ["segments"],
        "additionalProperties": False,
        "properties": {
            "segments": {
                "type": "array",
                "minItems": 1,
                "maxItems": 12,
                "items": {
                    "type": "object",
                    "required": ["text", "ids"],
                    "additionalProperties": False,
                    "properties": {
                        "text": {"type": "string"},
                        "ids": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 4,
                            "items": {"type": "string", "enum": list(facts)}
                        }
                    }
                }
            }
        }
    }


# Distinguish probability, possibility, ability and obligation. Treat common
# grammatical equivalents alike without treating a new factual predicate as safe.
MARKERS = {
    "negation": r"\b(?:not|never|no|cannot|can['']t|doesn['']t|without)\b",
    "may": r"\b(?:may|might|possible)\b",
    "could": r"\bcould\b",
    "ability": r"\b(?:can|able to)\b",
    "duty": r"\b(?:must|required|responsib\w*|needs? to|hold the steering wheel|do not overly rely)\b",
    "certainty": r"\b(?:will|always|guarantee\w*)\b",
    "conditional": r"\b(?:when|if|unless|while|provided|depending|only|subject to)\b",
    "equipment": r"\b(?:if equipped|when equipped|where equipped|depending on equipment)\b",
}
NUMBERS = {word: str(i) for i, word in enumerate(("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"))}


def markers(text):
    return {name for name, pattern in MARKERS.items() if has(pattern, text)}


def numeric(text):
    text = re.sub(
        r"\b(?:" + "|".join(NUMBERS) + r")\b(?=\s+(?:gap|setting|distance|level|mode|mph|second|minute|hour|mile|foot|feet))",
        lambda m: NUMBERS[m[0].casefold()], text, flags=re.I
    )
    return quantities(text)


def compatible(claim, premise):
    if numeric(claim) - numeric(premise):
        return "Changed or unsupported number or unit."
    generated, source = markers(claim), markers(premise)
    critical = {"negation", "may", "could", "duty", "certainty", "conditional", "equipment"}
    if (generated ^ source) & critical:
        return "A condition, negation, duty, or level of certainty changed."
    return None


def protected(text):
    return bool(numeric(text) or markers(text) & {"negation", "may", "could", "duty", "conditional", "equipment"}
                or has(r"\b(?:take over|brake when necessary|warning|risk)\b", text))


def entailed(score):
    return bool(score and score["entailment"] >= ENTAILMENT and score["contradiction"] <= CONTRADICTION)


def windows(fact):
    atoms = sentences(fact["text"])
    return list(dict.fromkeys(" ".join(atoms[i:j])
                              for i in range(len(atoms))
                              for j in range(i+1, min(i+3, len(atoms))+1)))


def draft_claims(data, facts):
    if not isinstance(data, dict) or set(data) != {"segments"} or not isinstance(data["segments"], list) or not data["segments"]:
        raise ValueError("Invalid natural-answer structure.")
    for seg in data["segments"]:
        if not isinstance(seg, dict) or set(seg) != {"text", "ids"}:
            raise ValueError("Invalid segment structure.")
        text, ids = seg["text"], seg["ids"]
        if not isinstance(text, str) or not text.strip() or not isinstance(ids, list) or not 1 <= len(ids) <= 4:
            raise ValueError("A segment must have non-empty text and cite 1-4 known fact IDs.")
        if any(not isinstance(i, str) or i not in facts for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("Segment cites unknown or duplicate fact IDs.")
        for match in re.finditer(r"\[(F\d+)\]", text):
            if match[1] not in ids:
                raise ValueError("Inline fact reference does not match segment sources.")
        text = re.sub(r"\s*\[F\d+\]", "", text)
        atoms = [atom for part in re.split(r"\n+|;\s+(?=[A-Z])", text)
                 for atom in sentences(part.strip())]
        if len(atoms) != 1:
            raise ValueError("Each factual sentence must carry its own fact IDs.")
        yield atoms[0], ids


def verify(raw, facts, manuals, scorer, record, *, procedure=False):
    pattern, aliases = _vehicle_pattern(list(manuals.values()))
    audit = record["natural_claim_checks"] = []
    segments, covered, previous_steps = [], set(), {}
    for text, ids in draft_claims(json.loads(raw), facts):
        if len(audit) >= 30:
            raise ValueError("Too many factual claims to verify.")
        scope, _, scoped = _scope(text, pattern, aliases, list(manuals))
        owned = {facts[i]["manual_id"] for i in ids}
        if len(owned) != 1:
            if not scoped or len(scope) != 1 or scope[0] not in owned:
                raise ValueError("A sentence in a mixed-vehicle segment lacks unambiguous ownership.")
            ids = [i for i in ids if facts[i]["manual_id"] == scope[0]]
        owner = facts[ids[0]]["manual_id"]
        if not (scoped and scope == [owner]) and not any(
            facts[i].get("feature")
            and has(r"\b" + re.escape(facts[i]["feature"]) + r"\b", text)
            for i in ids
        ):
            raise ValueError("The factual sentence does not name its vehicle or supporting feature.")
        candidates = []
        checked = []
        for i in ids:
            fact = facts[i]
            feature = fact.get("feature", "")
            unsupported_version = versions(text) - versions(feature+" "+fact["text"])
            different = [f["feature"] for f in facts.values() if f["manual_id"] == owner
                         and f.get("feature") and f["feature"] != feature
                         and re.search(r"\b" + re.escape(f["feature"]) + r"\b", text, re.I)
                         and not re.search(r"\b" + re.escape(f["feature"]) + r"\b", fact["text"], re.I)]
            for window in windows(fact):
                reason = ("Unsupported version identifier." if unsupported_version else
                          "A different feature was attributed to this source." if different else
                          compatible(text, window) or guard(text, window, owner, (scope, scoped), paraphrase=True))
                if reason:
                    checked.append({"fact_ids": [i], "premise": window, "rejection": reason})
                else:
                    candidates.append(([i], window, feature))
        # Check pairs of facts from same requirement/feature
        for idx_a, idx_b in ((ids[i], ids[j]) for i in range(len(ids)) for j in range(i+1, len(ids))):
            a, b = facts[idx_a], facts[idx_b]
            if (a["requirement_id"] == b["requirement_id"] and a.get("feature") == b.get("feature")
                    and not versions(text) - versions(a.get("feature","")+" "+a["text"]+" "+b["text"])):
                combined = a["text"] + " " + b["text"]
                if not (compatible(text, combined) or guard(text, combined, owner, (scope, scoped), paraphrase=True)):
                    candidates.append(([idx_a, idx_b], combined, a.get("feature", "")))
        scores = scorer([(f'{manuals[owner]["vehicle"]}. {feature}: {premise}', text)
                         for _, premise, feature in candidates]) if candidates else []
        accepted = []
        for (source, premise, _), score in zip(candidates, scores):
            check = {"fact_ids": source, "premise": premise, "scores": score,
                     "rejection": None if entailed(score) else "MiniLM2 did not establish entailment at the configured thresholds."}
            checked.append(check)
            if not check["rejection"]:
                accepted.append(check)
        audit.append({"text": text, "requested_fact_ids": ids, "checks": checked, "accepted": bool(accepted)})
        if accepted:
            best = max(accepted, key=lambda c: (-len(c["fact_ids"]), c["scores"]["entailment"]))
            if procedure and len(best["fact_ids"]) == 1:
                fact_id = best["fact_ids"][0]
                first = sentences(best["premise"])[0]
                offset = facts[fact_id]["text"].find(first)
                if offset >= 0 and offset < previous_steps.get(fact_id, -1):
                    raise ValueError("The draft reverses the source procedure order.")
                previous_steps[fact_id] = max(offset, previous_steps.get(fact_id, -1))
            covered.update((facts[i]["requirement_id"], facts[i]["dimension"]) for i in best["fact_ids"])
            segments.append((text, best["fact_ids"], owner))
    if not audit or not all(row["accepted"] for row in audit):
        raise ValueError("One or more generated segments failed grounded verification.")
    if covered != {(f["requirement_id"], f["dimension"]) for f in facts.values()}:
        raise ValueError("The draft omitted a supported requirement or comparison dimension.")
    omissions = []
    for i, fact in facts.items():
        related = [text for text, ids, _ in segments if i in ids]
        for atom in sentences(fact["text"]):
            if not protected(atom):
                continue
            matching = [text for text in related if not compatible(atom, text)]
            if any(key(text) == key(atom) for text in matching):
                continue
            if not matching or not any(entailed(s) for s in scorer([(text, atom) for text in matching])):
                omissions.append({"fact_id": i, "qualification": atom})
    record["natural_qualification_omissions"] = omissions
    if omissions:
        raise ValueError("The draft omitted a validated quantity, condition or safety qualification.")
    return segments


def render(segments, facts, manuals, evidence, *, procedure=False):
    body, citations = [], []
    vehicles = len({owner for _, _, owner in segments}) > 1
    for text, ids, owner in segments:
        manual = manuals[owner]
        source_ids = list(dict.fromkeys(s for i in ids for s in facts[i]["source_ids"]))
        pages = sorted({p for src in source_ids for p in evidence[src]["pdf_pages"]})
        label = "p." if len(pages) == 1 else "pp."
        citation = f' [{manual["name"]}, PDF {label} {", ".join(map(str, pages))}]'
        body.append(text + citation)
        for source_id in source_ids:
            unit = evidence[source_id]
            citations.append(dict(manual_id=owner, manual_name=manual["name"], source_id=source_id,
                                  unit_id=unit["unit_id"], pdf_pages=unit["pdf_pages"], claim=text))
    return "\n\n".join(body), citations
