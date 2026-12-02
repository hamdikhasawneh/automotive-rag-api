"""Bounded semantic evidence recovery (one pass, no model generation).

Requirement understanding maps questions to documented feature names. When the
user's wording names no feature, or a requested vehicle/feature ends up without
validated evidence, the deterministic eligibility rules can reject passages
that hybrid retrieval already ranks first. This stage recovers them:

1. Trigger only for a demonstrated gap: a requested vehicle has no validated
   evidence, a heading-free (@discovery) or named-feature requirement is
   unsupported, or a same-vehicle feature comparison covers fewer than two
   features. Broad overview/shared-capability coverage is not "recovered".
2. Relevance (broad): search the requested vehicle's manual with the original
   question through the shared hybrid index and cross-encoder reranker.
3. Display safety (strict): keep only whole, verbatim source sentences from that
   vehicle's manual that the cross-encoder scores as relevant to the question
   and that share a content word with it. Each fact keeps its own passage's
   feature name, pages and source span; nothing is paraphrased or merged
   across vehicles or features.
4. Stop after one pass. If nothing passes, the answer still abstains.
"""
from __future__ import annotations

import re

from answer_support import has, sentence_spans
from answer_presentation import CONDITIONAL_QUESTION, condition_match
from requirements_grounding import (
    GENERIC_HEADINGS, OVERVIEW, SUBJECT_FEATURE, headings, navigation, normalized, overview_dimension,
)

MIN_SCORE = 0.0            # cross-encoder logit; calibrated on positive and negative questions
MAX_UNITS = 4
MAX_SENTENCES = 6
SENTENCE_GROUPS = ["lane", "collision", "lane_change", "traffic", "limits", "following", "assisted"]
STOP = set("what which when where does do did is are was were can could will would should how the a an and or "
           "of to in on for with my me i you your their they them it its this that these those between "
           "about from by vehicle vehicles car system systems feature features help helps compare comparison "
           "difference differences differ".split())
PROCEDURAL_QUESTION = r"\b(?:how do i|how to|turn (?:on|off)|activate|enable|disable|switch (?:on|off)|set up|setting)\b"
INSTRUCTION_START = r"^(?:To |Press|Tap|Select|Switch|Turn|Move|Pull|Push|Hold|Enable|Disable)\b"
ANAPHORA = r"^(?:It|This|These|That|The (?:system|function|feature)|Also|Additionally|At the same time)\b"
CONTINUES = r"^(?:If|When|While|Only|However|Note|Depending)\b"


def _stems(text):
    return {w[:5] for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in STOP}


def _feature(unit, sentence=""):
    subject = re.match(SUBJECT_FEATURE, unit["text"].strip())
    if subject and len(subject[1].split()) >= 2:
        return subject[1]
    names = [h for h in headings(unit) if normalized(h).replace(" ", "") not in GENERIC_HEADINGS]
    if names:
        return names[0]
    # Under a generic layout heading: the feature the sentence names as its subject.
    named = re.match(r"^([A-Z][\w-]*(?:\s[\w-]+){1,6}?)\s+(?:uses|is|lets|allows|works|helps|provides|alerts|"
                     r"warns|adjusts|maintains|supports|detects)\b", sentence)
    return named[1] if named else ""


def _group(sentence, unit):
    for name in SENTENCE_GROUPS:
        if has(OVERVIEW[name], sentence):
            return name
    return overview_dimension(unit) or "documented"


def needs_recovery(question, route, requirements, coverage, facts):
    """Owners whose evidence is missing or incomplete for what was asked."""
    status = {c["requirement_id"]: c["status"] for c in coverage}
    owners = []
    for owner in route["manual_ids"]:
        own = [f for f in facts if f["manual_id"] == owner and not f.get("reference")]
        reqs = [r for r in requirements if r.manual_id == owner]
        unsupported = [r for r in reqs if status.get(r.id) != "supported"
                       and (r.feature == "@discovery" or not r.feature.startswith("@"))]
        if not own or unsupported:
            owners.append(owner)
    if (len(route["manual_ids"]) == 1 and route.get("comparison")
            and has(r"\b(?:differen\w*|compare|versus|vs\.?)\b", question)
            and len({f.get("feature") for f in facts if not f.get("reference")}) < 2):
        owners = list(dict.fromkeys(owners + route["manual_ids"]))   # a requested feature is missing
    return owners


QUANTITY_QUESTION = (r"\bhow (?:many|much|long|far|fast|heavy)\b|"
                     r"\bwhat (?:is|are) the (?:\w+ ){0,3}(pressure|capacity|weight|range|speed|distance|"
                     r"duration|time|price|cost|warranty|torque|number|size|volume)\b")
COMMON_WORDS = set("happen happens happened start starts started want wants need needs tell know mean means "
                   "work works make makes give gives take takes using used get gets keep keeps going goes "
                   "regular version within another toward towards intend intending stay stays maintain".split())
RELATIVE_WINDOW = 3.0       # keep sentences within this cross-encoder margin of the vehicle's best match
HEADING_MIN = 0.45          # embedding similarity for a feature heading to contribute candidate passages
_HEADING_VECTORS: dict = {}


def _base(word):
    for suffix in ("ing", "es", "ed", "ly", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def _undocumented_terms(question, owner, units):
    """Distinctive topic words whose stem occurs nowhere in that vehicle's manual.

    A word counts only if it is a domain term (another manual uses it) or a long,
    non-inflected content word; ordinary verbs and adverbs never block recovery."""
    texts = {}
    for u in units:
        texts.setdefault(u["manual_id"], []).append(u["text"].lower() + " " + u["section"].lower())
    own = " ".join(texts.get(owner, []))
    others = " ".join(" ".join(t) for m, t in texts.items() if m != owner)
    words = {w for w in re.findall(r"[a-z]{5,}", question.lower()) if w not in STOP and w not in COMMON_WORDS}
    missing = []
    for word in words:
        stem = _base(word)[:5]
        if stem in own:
            continue
        if stem in others or (len(word) >= 7 and not word.endswith(("ing", "ly", "ed", "es", "s"))):
            missing.append(word)
    return sorted(missing)


_FEATURE_PHRASES: set = set()
_MANUAL_TEXT: dict = {}


def _unnamed_features(question, owner, units):
    """Feature names the question uses (as named anywhere in the corpus) that this manual never mentions.

    Recovery must not substitute a different feature for one the user named."""
    if not _FEATURE_PHRASES:
        for unit in units:
            for name in headings(unit):
                words = normalized(name).split()
                if 2 <= len(words) <= 5 and normalized(name).replace(" ", "") not in GENERIC_HEADINGS:
                    _FEATURE_PHRASES.add(" ".join(words))
    if owner not in _MANUAL_TEXT:
        _MANUAL_TEXT[owner] = " " + normalized(" ".join(u["text"] + " " + u["section"] for u in units
                                                       if u["manual_id"] == owner)) + " "
    asked = f" {normalized(question)} "
    # An explicit hyphenated noun phrase can name a component even when it
    # appears in no indexed heading.
    named = [p for p in _FEATURE_PHRASES if f" {p} " in asked]
    named.extend(normalized(m[0]) for m in re.finditer(
        r"\b[a-z]+(?:-[a-z]+)+\s+[a-z]{4,}\b", question, re.I)
        if has(r"^\s*(?:does|do|has|have|is|are)\b.*\b(?:have|has|equipped with)\b", question)
        and not has(r"\b(?:hands-free|hands-off|hands-on)\b", m[0]))
    # Keep the most specific names only.
    named = [p for p in named if not any(o != p and f" {p} " in f" {o} " for o in named)]
    return sorted(p for p in named if f" {p} " not in _MANUAL_TEXT[owner])


def _topic(text, route, manuals):
    """Search wording without vehicle names and comparison words, which dilute a single-manual search."""
    for other in route["manual_ids"]:
        for alias in [manuals[other]["vehicle"], manuals[other].get("model") or ""] + list(manuals[other].get("aliases", [])):
            if alias and len(alias) > 2:
                text = re.sub(r"\b" + re.escape(alias) + r"(?:'s)?\b", " ", text, flags=re.I)
    text = re.sub(r"\b(?:compare|comparison|differences?|different|differ|between|versus|vs\.?)\b", " ", text, flags=re.I)
    return " ".join(re.sub(r"\s+[,.]|\band\s+(?=and\b)", " ", text).split())


def _parts(question, route):
    """Independently searchable parts: each side of a same-vehicle comparison."""
    if len(route["manual_ids"]) != 1 or not has(r"\b(?:differen\w*|compare|versus|vs\.?)\b", question):
        return [question]
    pieces = re.split(r"\b(?:different from|differ from|compared (?:to|with)|versus|vs\.?|\band\b)\b", question, flags=re.I)
    pieces = [p for p in (p.strip(" ,?.") for p in pieces) if len(p.split()) >= 2]
    return [question] + pieces[:2] if len(pieces) >= 2 else [question]


def _heading_units(topic, owner, index):
    """Passages under the vehicle's own feature headings that best match the topic (embedding similarity)."""
    owned = [u for u in index.units if u["manual_id"] == owner and not navigation(u) and not u.get("issues")]
    names = {}
    for unit in owned:
        for name in headings(unit):
            if 2 <= len(name.split()) <= 6 and normalized(name).replace(" ", "") not in GENERIC_HEADINGS:
                names.setdefault(name, []).append(unit)
    if not names:
        return []
    missing = [n for n in names if n not in _HEADING_VECTORS]
    if missing:
        vectors = index.embedder.encode(missing, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        _HEADING_VECTORS.update(zip(missing, vectors))
    query = index.embedder.encode([topic], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)[0]
    best = sorted(((float(_HEADING_VECTORS[n] @ query), n) for n in names), reverse=True)[:2]
    return [u for score, name in best if score >= HEADING_MIN for u in names[name][:4]]


def _segments(unit):
    """Complete sentences of a passage; a list introduction ("...:") is joined with its items."""
    raw = unit["text"]
    end = min(unit.get("usable_end", len(raw)), len(raw))
    spans = [(a, b) for a, b in sentence_spans(raw, 0, end) if raw[a:b].strip()]
    segments, i = [], 0
    while i < len(spans):
        a, b = spans[i]
        text = raw[a:b].strip().lstrip("●•■ ").strip()
        if text.endswith(":"):
            items, j = [], i + 1
            while j < len(spans):
                item = raw[spans[j][0]:spans[j][1]].strip().lstrip("●•■ ").strip()
                items.append(item.rstrip(";"))
                j += 1
                if item.endswith((".", "!", "?")) and not (j < len(spans) and raw[spans[j][0]:spans[j][1]].lstrip()[:1] in "●•"):
                    break
            if items:
                segments.append((a, spans[j - 1][1], text + " " + "; ".join(items)))
                i = j
                continue
        segments.append((a, b, text))
        i += 1
    return [(a, b, " ".join(t.split())) for a, b, t in segments]


def _complete(text):
    return (len(text.split()) >= 5 and text[:1].isupper() and text[-1] in ".!?"
            and len(re.findall(r"\b[A-J](?=[A-Z][a-z])", text)) < 2)


def recover(question, route, requirements, coverage, facts, evidence, index, manuals):
    """One recovery pass. Returns (new_facts, new_evidence, audit)."""
    owners = needs_recovery(question, route, requirements, coverage, facts)
    audit = {"triggered_for": owners, "candidates": {}, "accepted": {}, "blocked": {}}
    if not owners:
        return [], {}, audit
    procedural = has(PROCEDURAL_QUESTION, question)
    quantity = re.search(QUANTITY_QUESTION, question, re.I)
    by_id = {u["unit_id"]: u for u in index.units}
    names = " ".join(" ".join([m["vehicle"], m.get("model") or "", m["name"]] + list(m.get("aliases", [])))
                     for m in manuals.values()).lower()
    new_facts, new_evidence = [], {}
    for owner in owners:
        manual = manuals[owner]
        missing_terms = [w for w in _undocumented_terms(_topic(question, route, manuals), owner, index.units)
                         if w not in names]
        if missing_terms:
            audit["blocked"][owner] = f"not documented in this manual: {', '.join(missing_terms)}"
            continue
        unnamed = _unnamed_features(_topic(question, route, manuals), owner, index.units)
        if unnamed:
            audit["blocked"][owner] = f"named feature not described in this manual: {', '.join(unnamed)}"
            continue
        vehicle_words = _stems(" ".join([manual["vehicle"], manual.get("model") or "", manual["name"]]))
        wanted = _stems(question) - vehicle_words
        # Each independently identified part is searched and scored against its
        # own wording, so one side of a comparison cannot crowd out the other.
        parts = _parts(question, route)
        units, queries = [], []                                       # (unit, query)
        for part in parts:
            topic = _topic(part, route, manuals) or part
            queries.append(topic)
            result = index.retrieve({"query": topic, "manual_ids": [owner], "comparison": False})
            ranked = [by_id[c["unit_id"]] for c in result.get("candidate_scores", []) if c["unit_id"] in by_id]
            for unit in ranked[:MAX_UNITS + 2] + _heading_units(topic, owner, index):
                if all(unit is not u or q != topic for u, q in units):
                    units.append((unit, topic))
        audit.setdefault("queries", {})[owner] = queries
        audit["candidates"][owner] = list(dict.fromkeys(u["unit_id"] for u, _ in units))
        rows = []                                                     # (unit, segment index, segments, query)
        for unit, query in units:
            if unit["manual_id"] != owner or navigation(unit) or unit.get("issues"):
                continue
            segments = _segments(unit)
            for i, (_, _, text) in enumerate(segments):
                if not _complete(text) or (not procedural and has(INSTRUCTION_START, text)):
                    continue
                if not wanted & _stems(unit["section"] + " " + text):
                    continue                                          # no lexical anchor
                rows.append((unit, i, segments, query))
        if not rows:
            continue
        pairs = [(query if len(parts) > 1 else question, f"{manual['vehicle']} | {u['section']}: {segs[i][2]}")
                 for u, i, segs, query in rows]
        scores = [float(s) for s in index.reranker.predict(pairs, batch_size=8, show_progress_bar=False)]
        best = {}
        for score, row in zip(scores, rows):
            best[row[3]] = max(best.get(row[3], score), score)
        kept, seen_rows = [], set()
        for query in queries:
            floor = max(MIN_SCORE, best.get(query, MIN_SCORE) - RELATIVE_WINDOW)
            part_rows = sorted(((s, r) for s, r in zip(scores, rows) if r[3] == query and s >= floor),
                               key=lambda x: -x[0])[:MAX_SENTENCES]
            for s, r in part_rows:
                ident = (r[0]["unit_id"], r[1])
                if ident not in seen_rows:
                    seen_rows.add(ident)
                    kept.append((s, r))
        if has(CONDITIONAL_QUESTION, question):
            # A listed condition that matches the question is kept deterministically:
            # long list blocks score poorly with the cross-encoder.
            for s, r in zip(scores, rows):
                ident = (r[0]["unit_id"], r[1])
                if ident not in seen_rows and condition_match(question, r[2][r[1]][2]):
                    seen_rows.add(ident)
                    kept.append((s, r))
        kept = [(s, r[:3]) for s, r in kept]
        if quantity:
            attribute = quantity.group(1)
            stating = [r for _, r in kept if re.search(r"\d", r[2][r[1]][2])
                       and (not attribute or re.search(r"\b" + attribute, r[2][r[1]][2], re.I))]
            if not stating:
                audit["blocked"][owner] = "the question asks for a value and no relevant sentence states it"
                continue
        audit["accepted"][owner] = [(round(s, 2), r[2][r[1]][2][:90]) for s, r in kept]
        chosen = {}
        for _, (unit, i, segments) in kept:
            picks = chosen.setdefault(unit["unit_id"], (unit, segments, set()))[2]
            picks.add(i)
            if i and re.match(SUBJECT_FEATURE, segments[0][2]):
                picks.add(0)                                          # the passage's defining sentence
            if i and has(ANAPHORA, segments[i][2]):
                picks.add(i - 1)                                      # the sentence it refers to
            if i + 1 < len(segments) and has(CONTINUES, segments[i + 1][2]):
                picks.add(i + 1)                                      # an attached condition
        # A compatible operating-condition block belongs to its exact parent
        # feature. Bring it along even when a short defining sentence outranks it.
        parents = {normalized(u["section"].split(" / ")[0]) for u, _, _ in chosen.values()}
        if route.get("comparison") or has(r"\b(?:differen\w*|compare|versus|vs\.?)\b", question):
            parents.update(normalized(evidence[s]["section"].split(" / ")[0])
                           for f in facts if f["manual_id"] == owner
                           for s in f["source_ids"] if s in evidence)
            for unit in index.units:
                section = unit["section"].split(" / ")
                if (unit["manual_id"] != owner or len(section) < 2 or unit.get("issues")
                        or navigation(unit) or normalized(section[0]) not in parents
                        or not has(r"available when|prerequisites|operating conditions", section[-1])
                        or not has(r"\bhands (?:are|must be|need to be) on the steering wheel\b", unit["text"])):
                    continue
                segments = _segments(unit)
                chosen.setdefault(unit["unit_id"], (unit, segments, set()))[2].update(range(len(segments)))
        # Join a same-page continuation only when it expressly names the
        # parent feature. An operating mode can be documented there.
        for unit, _, _ in list(chosen.values()):
            parent = normalized(unit["section"].split(" / ")[0])
            order = unit.get("order")
            if not parent or order is None or order+1 >= len(index.units):
                continue
            next_unit = index.units[order+1]
            if (next_unit["manual_id"] != owner or next_unit["pdf_pages"] != unit["pdf_pages"]
                    or next_unit.get("issues") or navigation(next_unit)
                    or normalized(next_unit["section"]).replace(" ", "") not in GENERIC_HEADINGS
                    or f" {parent} " not in f" {normalized(next_unit['text'])} "):
                continue
            segments = _segments(next_unit)
            picks = {i for i, (_, _, t) in enumerate(segments)
                     if has(r"\bmode\b", t) and has(r"\b(?:provides?|assist\w*|warn\w*)\b", t)
                     and not has(INSTRUCTION_START, t)}
            if picks:
                chosen.setdefault(next_unit["unit_id"], (next_unit, segments, set()))[2].update(picks)
        for unit_id, (unit, segments, picks) in chosen.items():
            key = next((k for k, u in evidence.items() if u["unit_id"] == unit_id), None)
            if key is None:
                key = f"R{len(evidence) + len(new_evidence) + 1}"
                new_evidence[key] = unit
            # Equipment scope applies to every capability in this source
            # passage, even if the qualifier itself scores poorly.
            equipment = re.search(r"\bIf equipped\.", unit["text"][:unit.get("usable_end", len(unit["text"]))], re.I)
            by_group = {}
            for i in sorted(picks):
                a, b, text = segments[i]
                if (not _complete(text) and not has(r"\bhands (?:are|must be|need to be) on the steering wheel\b", text)
                        or (not procedural and has(INSTRUCTION_START, text))):
                    continue
                by_group.setdefault(_group(text, unit), []).append((a, b, text))
            for group, parts in by_group.items():
                if equipment and not any(has(r"\bif equipped\b", t) for _, _, t in parts):
                    parts.append((*equipment.span(), equipment[0]))
                text = " ".join(t for _, _, t in parts)
                if has(r"available when|operating conditions", unit["section"].rsplit(" / ", 1)[-1]):
                    text = unit["section"].rsplit(" / ", 1)[-1].rstrip(":") + ": " + text.rstrip(".") + "."
                if any(f["text"] == text and f["manual_id"] == owner for f in facts + new_facts):
                    continue
                new_facts.append(dict(
                    manual_id=owner, requirement_id=f"RX-{owner}", source_ids=[key],
                    source_spans=[(a, b) for a, b, _ in parts], pdf_pages=unit["pdf_pages"], text=text,
                    feature=_feature(unit, parts[0][2]), dimension=group, reference=False, recovered=True))
    return new_facts, new_evidence, audit


