"""Question-aware presentation of validated facts (deterministic; no model calls).

Controlled synthesis selects and validates source sentences. This stage decides
how those sentences are communicated for the question type:

* yes/no questions start with the answer stated by a matching source sentence;
* "difference between X and Y" questions open with a relationship that the
  sources establish (for example, driver-initiated versus automatic action);
* small multi-vehicle comparisons of one capability use an attribute table;
* broad overviews keep descriptions, key conditions and safety duties but leave
  out procedures such as cancellation lists and settings menus;
* shared-capability questions summarise documented overlap per vehicle.

Every displayed sentence, clause or table cell is copied from a validated fact
or from the same source passage that supports it, with its page citation.
Only labels, headings and connective phrases are added. When a builder cannot
apply safely it returns None and the controlled answer is used unchanged.
"""
from __future__ import annotations

import re
from collections import Counter

from answer_support import has, sentence_spans
from controlled_synthesis import DIMENSIONS, compact_comparison
from evidence_preparation import MENU_PATH
from requirements_grounding import GENERIC_HEADINGS, normalized

FUNCTION_WORDS = {"on", "and", "the", "in", "of", "to", "for", "or", "at", "with"}
VOCAB: Counter = Counter()
PDF_PATHS: dict[str, str] = {}
UNITS: list = []
GROUP_ORDER = ["lane", "lane_change", "traffic", "following", "limits", "assisted", "collision"]

YES_NO = r"^\s*(?:does|do|is|are|can|could|will|would|has|have|should)\b"
NEGATED = r"\b(?:not|never|cannot|can't|doesn't|won't|no longer)\b"
QUALIFIED = r"\b(?:may|might|can|could|if|when|only|unless|until|depending|above|below|up to)\b"
SAFETY = (r"\b(?:death|serious injury|not an automated|responsib\w*|must stay attentive|"
          r"monitored at all times|pay (?:careful )?attention|overreliance|do not replace|"
          r"take over|watch where)\b")
PROCEDURE = (r"^(?:to |press|tap|select|switch|turn|move|pull|push|enable|disable|how to)|"
             r"\b(?:settings? menu|in the settings|menu\b|can be (?:enabled|deactivated|switched)|"
             r"press(?:ed)? the|turn signal lever|cancel\w*|hands-on request|take over request|"
             r"resume|symbol appears|light elements|steering wheel is firmly gripped|hands-on requests?|"
             r"hands back on the steering wheel)\b")
CONDITION = (r"\d+\s*(?:mph|km/h)|\bonly\b|\bnot designed\b|\b(?:does|will|is) not\b|\bcannot\b|"
             r"\bprerequisites?\b|\bavailable\b|\b(?:two|three|four|five|six)\b|\d")
DESCRIBES = (r"\b(?:alerts?|warns?|detects?|supports?|provides?|maintains?|assists?|helps?|allows?|"
             r"lets|adjusts?|keeps?|centering|operated|uses|improves|linked)\b")
ACTION_NOUNS = {r"\bbrak\w*": "braking", r"\bsteer\w*": "steering", r"\bstop\w*": "stopping",
                r"\baccelerat\w*": "acceleration", r"\blane change\w*": "the lane change"}
SUBJECT = r"^(?:The (?:function|system|feature)|This (?:function|system|feature)|It)\b"

# Comparable attributes, by capability group. A cell is filled only from a
# sentence of that vehicle's validated evidence that states the attribute.
ATTRIBUTES = {
    "following": [
        ("Following distance", r"\b(?:gap settings?|different distances|preselected range|set distance|following distance)\b"),
        ("Speed range", r"\d+\s*(?:to|-)\s*\d+\s*mph\b"),
        ("Stopping and restart", r"\b(?:complete stop|until it stops|starts? again|restart\w*|stop and go)\b"),
        ("Lane centering", r"\blane cent(?:er|re)\w*\b"),
        ("Speed adaptation", r"\b(?:speed limit|road geometry|navigation route|curve)\b"),
    ],
    "lane": [
        ("Lane-departure warning", r"\b(?:warn\w*|alert\w*|notif\w*)\b[^.]{0,120}\b(?:lane|road|drift\w*|depart\w*|deviat\w*)\b|"
                                   r"\b(?:drift\w*|depart\w*|deviat\w*)\b[^.]{0,120}\b(?:warn\w*|alert\w*|notif\w*|buzzer)\b"),
        ("Steering correction", r"\bsteering intervention\b|\bsteer\w* (?:your vehicle )?back\b"),
        ("Lane centering / position", r"\b(?:maintain\w*|keep\w*|toward|actively)\b[^.]{0,60}\b(?:cent(?:er|re|ering)|lane position)\b|"
                                      r"\blane centering\b|\bcentering the vehicle\b"),
        ("Operating conditions", r"\d+\s*mph|\bonly (?:on|when|available)\b|\bavailable when\b|\bprerequisites?\b"),
    ],
}
NOT_DESCRIBED = "Not described in the supplied guide"       # overview: computed over the whole manual
RETRIEVED_GAP = "Not stated in the retrieved passages"      # tables: only what was retrieved is known


# --------------------------------------------------------------------------
# Setup and text cleanup

def configure(units, manuals):
    VOCAB.clear()
    for unit in units:
        VOCAB.update(w.lower() for w in re.findall(r"[A-Za-z]+", unit["text"]))
    PDF_PATHS.update({m["manual_id"]: m.get("path", "") for m in manuals})
    UNITS[:] = units


def _split_glued(match):
    word = match[0]
    if VOCAB.get(word.lower(), 0) > 1:
        return word
    for i in range(len(word) - 2, 2, -1):
        head, tail = word[:i], word[i:]
        if tail.lower() in FUNCTION_WORDS and VOCAB.get(head.lower(), 0) >= 3:
            return f"{head} {tail}"
    for i in range(2, 4):
        head, tail = word[:i], word[i:]
        if head.lower() in FUNCTION_WORDS and VOCAB.get(tail.lower(), 0) >= 3:
            return f"{head} {tail}"
    return word


def pre_clean(text):
    """Artifacts removed before sentence splitting (they hide sentence boundaries)."""
    text = MENU_PATH.sub("", text)                                   # settings menu paths
    text = re.sub(r"\s*\((?:P|p)\.\s?\d+\)", "", text)            # internal page pointers
    text = re.sub(r"(?<=[a-z]) [A-H] (?=[a-z])", " ", text)          # figure call-out letters
    text = re.sub(r"[■●•]\s*", "", text)
    # A sentence whose full stop was lost before "The feature/system/function".
    text = re.sub(r"(?<=[A-Za-z]) (?=The (?:feature|system|function) )", ". ", text)
    return text


def clean(text):
    """Presentation-only cleanup of PDF extraction artifacts."""
    text = pre_clean(text)
    text = re.sub(r"\b[A-Za-z]{6,}\b", _split_glued, text)          # glued words
    # An inline sub-heading joined to the sentence it introduces ("X function; Even if ...").
    text = re.sub(r"^(?:[A-Z][\w’'-]*)(?: [\w’'-]+){1,8}; (?=(?:Even if|If|When|While|The|This)\b)", "", text)
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    text = re.sub(r"\s*\(?\bif equipped\b\)?\.?\s*$", "", text, flags=re.I)
    return " ".join(text.split())


def _pdf_sentence(unit, sentence):
    """Re-read a sentence whose control-icon words were lost, from the original PDF block."""
    path = PDF_PATHS.get(unit["manual_id"])
    if not path:
        return sentence
    try:
        import pymupdf as fitz
        with fitz.open(path) as doc:
            blocks = doc[unit["pdf_page"] - 1].get_text("blocks")
    except Exception:
        return sentence
    words = sentence.split()
    head, tail = " ".join(words[:6]), " ".join(words[-5:])
    for block in blocks:
        flat = " ".join(block[4].split())
        if head in flat and tail in flat:
            found = flat[flat.index(head): flat.index(tail) + len(tail)]
            if len(found.split()) - len(words) <= 4:
                return found
    return sentence


def sentences_of(text, unit=None):
    """Clean, complete sentences of a source text, repairing split sentences."""
    out = []
    text = pre_clean(text)
    for start, end in sentence_spans(text, 0, len(text)):
        sentence = text[start:end].strip()
        if not sentence:
            continue
        if re.match(r"^[a-z]", sentence):
            head = (unit or {}).get("sentence_head")
            if not head or start > 0:
                continue                                              # isolated fragment
            sentence = f"{head} {sentence}"
        if unit and has(r"\b(?:press|tap|push)(?: and release)? the (?:press|tap|push)\b", sentence):
            sentence = _pdf_sentence(unit, sentence)
        if len(re.findall(r"\b[A-J](?=[A-Z][a-z])", sentence)) >= 2:
            continue                                                  # display legend (A..., B...)
        sentence = clean(sentence)
        if not sentence or not sentence[-1] in ".!?" or len(sentence.split()) < 3:
            continue
        if has(r"\bthe following\b[^.!?]*[.:]$", sentence) and not has(r":\s*\S", sentence):
            continue                                                  # list not present
        out.append(sentence)
    return out


def _key(sentence):
    return set(re.findall(r"[a-z0-9]+", sentence.lower()))


def dedupe(sentences):
    kept = []
    for sentence in sentences:
        words = _key(sentence)
        duplicate = next((i for i, other in enumerate(kept)
                          if len(words & _key(other)) / max(1, len(words | _key(other))) >= 0.7), None)
        if duplicate is None:
            kept.append(sentence)
        elif len(sentence) > len(kept[duplicate]):
            kept[duplicate] = sentence
    return kept


# --------------------------------------------------------------------------
# Facts, labels and citations

def _unit(fact, evidence):
    return next((evidence[s] for s in fact["source_ids"] if s in evidence), None)


def fact_sentences(fact, evidence):
    text = re.sub(r"^" + re.escape(fact.get("feature") or "\0") + r"\s*:\s*", "", fact["text"], flags=re.I).rstrip()
    if text and text[-1] not in ".!?":
        text += "."                                                   # validated span; source lacks a full stop
    return sentences_of(text, _unit(fact, evidence))


def display_name(feature):
    feature = re.sub(r"^(?:Cruise Control Lever|Switching .*? on/off:?)\s+", "", feature or "").strip(" .:*")
    if feature.isupper():
        small = {"and", "or", "with", "of", "the", "to", "for", "in"}
        words = feature.lower().split()
        feature = " ".join(w if (w in small and i) else w.capitalize() for i, w in enumerate(words))
    return feature


def label_for(fact, evidence):
    """Name the feature the sentence describes; prefer the subject the source names."""
    first = next(iter(fact_sentences(fact, evidence)), "")
    named = re.match(r"^(?:The )?(?!(?:When|If|While|As|Even|Additionally|Also|Once)\b)"
                     r"((?:[A-Z][\w-]*\s){0,4}[A-Z][\w-]*)(?:\s+\([^)]*\))?\s+"
                     r"(?:is|lets|allows|supports|automatically|adjusts|alerts|detects|provides|improves|warns|uses|works)\b",
                     first)
    if named and len(named[1].split()) >= 2:
        return named[1]
    name = display_name(fact.get("feature"))
    if name and name[0].islower():
        # A text label such as "...deactivated in the Settings:" is not a feature name.
        unit = _unit(fact, evidence) or {}
        sections = [s.strip(" .:*") for s in unit.get("section", "").split(" / ") if s.strip(" .:*")]
        name = display_name(sections[0]) if sections and sections[0][:1].isupper() else ""
    return name


def citation(manual, pages):
    pages = sorted(set(pages))
    return f"[{manual['name']}, PDF {'p.' if len(pages) == 1 else 'pp.'} {', '.join(map(str, pages))}]"


def position(fact, evidence):
    unit = _unit(fact, evidence) or {}
    return unit.get("order", 0), min(fact.get("pdf_pages") or [0])


def with_subject(sentence, name):
    """Replace a generic subject ("The function") with the feature it belongs to."""
    if has(SUBJECT, sentence):
        return re.sub(SUBJECT, name, sentence, count=1)
    return sentence


def owner_label(manual, name, qualified=False):
    vehicle = manual["vehicle"]
    shown = name if name.lower().startswith(vehicle.lower()) else f"{vehicle} {name}" if name else vehicle
    return shown + (" (if equipped)" if qualified else "")


def equipped(fact):
    return has(r"\bif equipped\b", fact["text"])


# --------------------------------------------------------------------------
# Yes/no

def _stem(word):
    word = word.lower()
    word = {"keep": "maintain", "keeps": "maintain", "kept": "maintain", "centred": "center", "centre": "center",
            "centered": "center", "centering": "center"}.get(word, word)
    for suffix in ("ically", "ally", "ing", "ed", "ly", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


STOP = set("does do is are can could will would has have should the a an my your its it vehicle car "
           "system feature function on in to of for and or by with from this that their".split())


def yes_no(question, facts, manuals, evidence):
    if not has(YES_NO, question) or len({f["manual_id"] for f in facts.values()}) != 1:
        return None
    owner = next(iter(facts.values()))["manual_id"]
    names = " ".join([manuals[owner]["vehicle"], manuals[owner].get("model") or ""] +
                     [f.get("feature") or "" for f in facts.values()])
    excluded = {_stem(w) for w in re.findall(r"[A-Za-z]+", names)} | STOP
    predicate = {_stem(w) for w in re.findall(r"[A-Za-z]+", question)} - excluded
    if not predicate:
        # "Does <vehicle> have <feature>?": the guide describing it is the answer.
        documented = [f for f in facts.values() if not f.get("reference") and f.get("feature")]
        if not documented or not has(r"\b(?:have|has|come with|offer|include)\b", question):
            return None
        fact = sorted(documented, key=lambda f: position(f, evidence))[0]
        body = fact_sentences(fact, evidence)
        if not body:
            return None
        name = display_name(fact.get("feature"))
        lead = (f"**Yes.** The {manuals[owner]['vehicle']} guide describes {name}"
                f"{' (if equipped)' if equipped(fact) else ''}. {citation(manuals[owner], fact['pdf_pages'])}")
        rest = [" ".join(dedupe(fact_sentences(f, evidence))) + " " + citation(manuals[owner], f["pdf_pages"])
                for f in sorted(documented, key=lambda f: position(f, evidence)) if fact_sentences(f, evidence)]
        return lead + "".join("\n\n" + r for r in rest)
    matches = []
    for key, fact in facts.items():
        for sentence in fact_sentences(fact, evidence):
            stems = {_stem(w) for w in re.findall(r"[A-Za-z]+", sentence)}
            hit = predicate & stems
            if len(hit) >= min(2, len(predicate)) and len(hit) / len(predicate) >= 0.6:
                matches.append((len(hit), sentence, key))
    if not matches:
        return None
    negative = [m for m in matches if has(NEGATED, m[1])]
    positive = [m for m in matches if not has(NEGATED, m[1])]
    if negative and positive and max(m[0] for m in negative) == max(m[0] for m in positive):
        return None                                                   # conflicting evidence
    best = max(matches, key=lambda m: m[0])
    _, sentence, key = best
    fact = facts[key]
    name = owner_label(manuals[owner], label_for(fact, evidence))
    verdict = "No." if has(NEGATED, sentence) else (
        "Yes, under documented conditions." if has(QUALIFIED, sentence) else "Yes.")
    lead = f"**{verdict}** {with_subject(sentence, name)} {citation(manuals[owner], fact['pdf_pages'])}"
    rest = []
    for other_key, other in sorted(facts.items(), key=lambda kv: position(kv[1], evidence)):
        body = [s for s in fact_sentences(other, evidence) if s != sentence]
        if body:
            rest.append(" ".join(dedupe(body)) + " " + citation(manuals[owner], other["pdf_pages"]))
    if not rest:
        return lead
    first = rest[0]
    if verdict == "No.":
        # Lower-case only a common opening word, never a feature name.
        first = "Instead, " + (first[0].lower() + first[1:] if re.match(r"^(?:The|It|This|A|An)\b", first) else first)
    return lead + "\n\n" + first + "".join("\n\n" + r for r in rest[1:])


# --------------------------------------------------------------------------
# Conditional questions ("what happens if ...")

CONDITIONAL_QUESTION = r"\bwhat (?:happens|will happen|would happen|occurs)\b|^\s*if\b.*\bwhat\b|\bwhat does .* do (?:if|when)\b"
LIST_INTRO = r"(?:in|under) the following (?:situations|conditions|cases),?\s*(.+?):\s*(.+)$"


def _asked_condition(question, names=""):
    return ({_stem(w) for w in re.findall(r"[A-Za-z]+", question)} - STOP
            - {_stem(w) for w in re.findall(r"[A-Za-z]+", names)}
            - {"happen", "operat", "operate", "what", "if", "i", "while", "when", "me", "we", "will", "would"})


def _listed_condition(asked, text):
    """(score, outcome, item, item count) for the list item in `text` best matching the asked condition."""
    text = re.sub(r"^.*?(?=\b(?:In|Under) the following\b)", "", text, flags=re.S)
    match = re.search(LIST_INTRO, pre_clean(" ".join(text.split())), re.I | re.S)
    if not match:
        return None
    outcome, body = match[1].strip(" ,"), match[2]
    items = [i.strip(" .") for i in re.split(r";\s*|\s+(?=When\b)|\s+(?=If the system detects\b)", body) if i.strip(" .")]
    best = None
    for item in items:
        hit = asked & {_stem(w) for w in re.findall(r"[A-Za-z]+", item)}
        score = len(hit) / max(1, len(asked))
        if len(hit) >= 2 and score >= 0.5 and (best is None or score > best[0]):
            best = (score, outcome, item, len(items))
    return best


def condition_match(question, text):
    """True when `text` is a condition list containing the condition the question asks about."""
    return bool(_listed_condition(_asked_condition(question), text))


def conditional_focus(question, facts, manuals, evidence):
    """State the outcome the source gives for the specific condition asked about."""
    if not has(CONDITIONAL_QUESTION, question) or len({f["manual_id"] for f in facts.values()}) != 1:
        return None
    owner = next(iter(facts.values()))["manual_id"]
    names = " ".join([manuals[owner]["vehicle"]] + [f.get("feature") or "" for f in facts.values()])
    asked = _asked_condition(question, names)
    best = None
    for fact in facts.values():
        found = _listed_condition(asked, fact["text"])
        if found and (best is None or found[0] > best[0]):
            best = found + (fact,)
    if not best:
        return None
    _, outcome, item, _, fact = best
    item = re.sub(r"^(?:When|If)\s+", "", item)
    cite = citation(manuals[owner], fact["pdf_pages"])
    return f"If {item[0].lower() + item[1:]}, {outcome}. {cite}"


# --------------------------------------------------------------------------
# Difference between two features of one vehicle

def feature_difference(question, facts, manuals, evidence):
    if not has(r"\bdifferen\w+\b|\bcompare\b|\bversus\b|\bvs\.?\b", question):
        return None
    owners = {f["manual_id"] for f in facts.values()}
    features = list(dict.fromkeys(display_name(f.get("feature")) for f in facts.values() if f.get("feature")))
    if len(owners) != 1 or len(features) < 2:
        return None
    if len(features) > 2:
        # Keep the two features the question asks about (best name overlap).
        asked = {_stem(w) for w in re.findall(r"[A-Za-z]+", question)}
        features = sorted(features, key=lambda n: -len(asked & {_stem(w) for w in re.findall(r"[A-Za-z]+", n)}))[:2]
    owner = owners.pop()
    manual = manuals[owner]
    parts, mode, hands = [], {}, {}
    for name in features:
        group = [f for f in facts.values() if display_name(f.get("feature")) == name]
        sentences = dedupe([s for f in group for s in fact_sentences(f, evidence)])
        if not sentences:
            return None
        if len(sentences) > 4:
            sentences = _select(sentences)                            # overview-level detail per feature
        text = " ".join(sentences)
        automatic = any(has(r"\bautomatic\w*\b|\bmay activate\b|\bsystem determines\b", s) and not has(NEGATED, s)
                        for s in sentences)
        driver = has(r"\b(?:does not|doesn't) automatically\b", text) or has(r"\bpedal is pressed\b|\bdriver press", text)
        mode[name] = "driver" if driver else "automatic" if automatic else ""
        full = " ".join(f["text"] for f in group)
        hands[name] = ("free" if has(r"\bhands-(?:free|off)\b|take your hands off", full) else
                       "on" if has(r"\bhands (?:are|must be|need to be) on the steering wheel\b", full) else "")
        hands_on = next((f for f in group if has(r"\bhands (?:are|must be|need to be) on the steering wheel\b",
                                                 f["text"])), None)
        if hands_on and not has(r"\bhands (?:are|must be|need to be) on the steering wheel\b", text):
            text += " " + hands_on["text"]
        pages = [p for f in group for p in f["pdf_pages"]]
        parts.append(f"**{name}:** {text} {citation(manual, pages)}")
    opening = ""
    if sorted(mode.values()) == ["automatic", "driver"]:
        joined = " ".join(f["text"] for f in facts.values())
        action = next((noun for pattern, noun in ACTION_NOUNS.items() if has(pattern, joined)), "the action")
        opening = f"The main difference is how {action} is initiated."
        parts.sort(key=lambda p: 0 if mode[p.split(":**")[0][2:]] == "driver" else 1)
    elif sorted(hands.values()) == ["free", "on"]:
        on = next(n for n in features if hands[n] == "on")
        free = next(n for n in features if hands[n] == "free")
        opening = (f"The main difference is whether your hands must stay on the steering wheel: {on} is available "
                   f"when your hands are on the wheel, while {free} allows hands-free driving under the conditions below.")
        parts.sort(key=lambda p: 0 if p.startswith(f"**{on}:**") else 1)
    return "\n\n".join(([opening] if opening else []) + parts)


# --------------------------------------------------------------------------
# Comparison table for one capability across a few vehicles

def _continuations(unit):
    """The same-page passage that continues a feature under a generic layout heading."""
    index = unit.get("order")
    if index is None or index + 1 >= len(UNITS):
        return []
    following = UNITS[index + 1]
    if (following["manual_id"] == unit["manual_id"] and following["pdf_page"] == unit["pdf_page"]
            and normalized(following["section"]).replace(" ", "") in GENERIC_HEADINGS
            and not following.get("issues")):
        return [following]
    return []


RELATED_GROUPS = {"lane": {"lane", "assisted", "traffic"}, "following": {"following", "assisted"}}


def _pool(owner, facts, evidence, groups=None):
    """Sentences of a vehicle's validated facts plus the same supporting passages."""
    pool, seen = [], set()
    for fact in sorted((f for f in facts.values() if f["manual_id"] == owner and not f.get("reference")
                        and (groups is None or f["dimension"] in groups)),
                       key=lambda f: position(f, evidence)):
        units = [evidence[s] for s in fact["source_ids"] if s in evidence]
        units += [c for u in units for c in _continuations(u)]
        for unit in units:
            if unit["unit_id"] in seen:
                continue
            seen.add(unit["unit_id"])
            for sentence in sentences_of(unit["text"][: unit.get("usable_end", len(unit["text"]))], unit):
                pool.append((sentence, unit["pdf_pages"]))
        for sentence in fact_sentences(fact, evidence):
            pool.append((sentence, fact["pdf_pages"]))
            LABELS.setdefault((owner, sentence), label_for(fact, evidence))
        for unit in units:
            for sentence in sentences_of(unit["text"][: unit.get("usable_end", len(unit["text"]))], unit):
                label = label_for(fact, evidence)
                if has(r"\b(?:adaptive cruise control with lane centering|active lane centering)\b", sentence):
                    named = re.search(r"\badaptive cruise control with lane centering\b", sentence, re.I)
                    if named:
                        label = named[0].title().replace(" With ", " with ")
                LABELS.setdefault((owner, sentence), label)
    return [(s, p) for s, p in dict((s, p) for s, p in pool).items()]


LABELS: dict = {}          # sentence -> feature it belongs to (filled by _pool, per answer)


def _cell(pool, pattern, owner, numeric=False, labelled=False):
    # Procedure steps describe how to operate a feature, not what it does.
    pool = [(re.split(r":?\s*Apps Menu\s*>", s, maxsplit=1, flags=re.I)[0], p)
             if has(r"\bdifferent distances\b", s) else (s, p) for s, p in pool]
    hits = [(s, p) for s, p in pool if has(pattern, s)
            and not has(r"^(?:To |Press|Tap|Select|Enable|Make sure|Switch)\b|\b\d\.\s+[A-Z]|\bSetup:|"
                        r"\bsettings? menu\b|\bApps Menu\b|\bmenu\b", s)]
    if not hits:
        return None
    if numeric:
        values = sorted({m.group(0) for s, _ in hits for m in re.finditer(
            r"(?:approx\.\s*|approximately\s*)?\d+\s*(?:to|-)\s*\d+\s*mph", s)})
        return "; ".join(values), sorted({x for _, p in hits for x in p}), hits
    # One sentence per cell: prefer the one stating a quantity, then the shortest.
    hits.sort(key=lambda h: (not has(r"\d|\b(?:one|two|three|four|five|six)\b", h[0]), len(h[0])))
    if labelled:
        # A vehicle with several relevant features: one sentence per feature, named.
        by_label = {}
        for s, p in hits:
            by_label.setdefault(LABELS.get((owner, s), ""), (s, p))
        if len([label for label in by_label if label]) > 1:
            chosen = [(label, value) for label, value in by_label.items() if label][:2]
            text = "; ".join(f"{label}: {compact_comparison(s)}" if label else compact_comparison(s)
                             for label, (s, _) in chosen)
            return text, sorted({x for _, (__, p) in chosen for x in p}), [value for _, value in chosen]
    sentence, pages = hits[0]
    sentence = re.sub(r",?\s+by (?:pressing|using|selecting) [^.]*", "", compact_comparison(sentence))
    sentence = re.sub(r"^You can (?:choose|select) from", "Choice of", sentence)
    if has(r"\b(?:starts? again|until it stops)\b", sentence):
        # Stopping and restarting are stated in consecutive sentences.
        sentence = " ".join(dedupe([s for s, _ in hits if has(r"\b(?:starts? again|until it stops)\b", s)]))
    return sentence, sorted(pages), [(hits[0][0], pages)]


def _table_cell(value, pages, hits=None):
    return f"{value} (p. {', '.join(map(str, pages))})".replace("|", "/")


def capability_status(sentence):
    """Only unqualified system behavior can support an unqualified summary."""
    if has(NEGATED, sentence):
        return "negative"
    if has(r"^\s*(?:the driver (?:must|should|can|may|operates?|steers?)|you (?:must|should)|"
           r"check |hold |keep (?:your|both)|operate )", sentence):
        return "driver"
    if has(QUALIFIED, sentence):
        return "conditional"
    return "positive"


def capability_table(question, route, facts, manuals, evidence, requirements=None):
    owners = [o for o in route["manual_ids"] if any(f["manual_id"] == o for f in facts.values())]
    groups = {f["dimension"] for f in facts.values() if not f.get("reference")}
    if not (route.get("comparison") and 2 <= len(owners) <= 3):
        return None
    if any(req.feature.startswith("@overview") for req in requirements or []):
        return None                                                   # broad overviews use the capability map
    # The capability every compared vehicle documents; other groups only add detail.
    group = next(iter(groups)) if len(groups) == 1 else next(
        (g for g in ATTRIBUTES if all(any(f["manual_id"] == o and f["dimension"] == g for f in facts.values())
                                      for o in owners)), None)
    attributes = ATTRIBUTES.get(group)
    if not attributes:
        return None
    LABELS.clear()
    pools = {o: _pool(o, facts, evidence, RELATED_GROUPS.get(group)) for o in owners}
    rows, documented = [], {}
    used_pages = {owner: set() for owner in owners}
    displayed = {o: [] for o in owners}
    for name, pattern in attributes:
        cells = {o: _cell(pools[o], pattern, o, numeric=name == "Speed range", labelled=group == "lane")
                 for o in owners}
        if not any(cells.values()):
            continue
        for o, cell in cells.items():
            if cell:
                displayed[o].extend(s for s, _ in cell[2])
                used_pages[o].update(cell[1])
        documented[name] = [o for o, cell in cells.items() if cell and any(
            capability_status(s) == "positive" for s, _ in cell[2])]
        rows.append(f"| {name} | " + " | ".join(_table_cell(*cells[o]) if cells[o] else RETRIEVED_GAP
                                                  for o in owners) + " |")
    if len(rows) < 2:
        return None
    vehicles = [manuals[o]["vehicle"] for o in owners]
    names = {o: ", ".join(dict.fromkeys(
        LABELS.get((o, sentence), "") for sentence in displayed[o]
        if LABELS.get((o, sentence), ""))) for o in owners}
    header = "| Attribute | " + " | ".join(
        f"{manuals[o]['vehicle']}<br>{names[o]}" + (" (if equipped)" if any(equipped(f) for f in facts.values()
                                                                          if f["manual_id"] == o) else "")
        for o in owners) + " |"
    divider = "|---|" + "---|" * len(owners)
    shared = [n for n, who in documented.items() if len(who) == len(owners) and n != "Operating conditions"]
    single = {n: who[0] for n, who in documented.items() if len(who) == 1
              for label, pattern in attributes if label == n
              and all(not any(has(pattern, sentence) and capability_status(sentence) == "conditional"
                              for sentence, _ in pools[o])
                      for o in owners if o != who[0])}
    both = "Both" if len(owners) == 2 else f"All {len(owners)}"
    listing = lambda items: (", ".join(items[:-1]) + " and " + items[-1]) if len(items) > 1 else items[0]
    if group == "following":
        opening = (f"{both} vehicles' guides describe adaptive cruise control that keeps a set distance "
                   f"to the vehicle ahead.")
    else:
        opening = f"{both} guides describe {DIMENSIONS.get(group, ('', ''))[0].lower()}."
    if shared:
        readable = {"Lane centering / position": "lane centering or lane-position keeping"}
        opening += (f" {both} also document "
                    f"{listing([readable.get(n, n.lower()) for n in shared if n != 'Following distance'] or ['the following distance'])}"
                    f", but the details differ.")
    if single:
        phrases = {"Following distance": "following-distance settings", "Speed range": "an operating speed range",
                   "Stopping and restart": "stopping and restart behaviour", "Lane centering": "lane centering",
                   "Speed adaptation": "automatic speed adaptation", "Lane-departure warning": "a lane-departure warning",
                   "Steering correction": "steering correction", "Lane centering / position": "lane centering or lane-position keeping",
                   "Operating conditions": "operating conditions"}
        by_owner = {}
        for name, owner in single.items():
            by_owner.setdefault(owner, []).append(phrases.get(name, name.lower()))
        opening += " " + " ".join(
            f"In the retrieved passages, only the {manuals[o]['vehicle']} guide states {listing(n)}."
            for o, n in by_owner.items())
    note = (f"*“{RETRIEVED_GAP}” means the passages found for this question do not state it — not that the "
            f"guide or the vehicle lacks it.*")
    sources = "Sources: " + "; ".join(
        citation(manuals[o], used_pages[o])[1:-1] for o in owners if used_pages[o]) + "."
    return "\n\n".join([opening, "\n".join([header, divider] + rows), note, sources])


# --------------------------------------------------------------------------
# Broad overview between vehicles

def _select(sentences):
    """Overview detail: description, key conditions and safety duties; no procedures."""
    description, conditions, safety = [], [], []
    for index, sentence in enumerate(sentences):
        sentence = re.sub(r"^(?:Also|Additionally|In addition|Therefore),\s+(\w)", lambda m: m[1].upper(), sentence)
        if (has(r"^(?:This|These|It|That|At the same time|In this case)\b", sentence) and index
                and sentences[index - 1] not in description + conditions):
            continue                                                  # refers to an omitted sentence
        if has(r"^prerequisites?:", sentence):
            # Keep the operating limits from a prerequisite list, not its settings steps.
            items = [i.strip() for i in re.split(r";\s*", sentence.split(":", 1)[1]) if i.strip()]
            kept = [i for i in items if has(r"\d+\s*mph", i)] or items[:1]
            conditions.append("Prerequisites include: " + kept[0][0].lower() + kept[0][1:].rstrip(".") + ".")
            continue
        procedural = has(PROCEDURE, sentence) or has(r"\bsee [^.]*\bpage\b|\brequest\b", sentence)
        duty = has(r"death|serious injury|responsib|must stay attentive|monitored at all times|do not replace", sentence)
        if procedural and not duty:
            continue
        if has(r"^[A-Z][\w -]{2,40}:\s+\S", sentence) and not has(r"^note:", sentence):
            description.append(sentence)                              # a labelled sub-function
        elif has(SAFETY, sentence):
            safety.append(sentence)
        elif has(CONDITION, sentence) and (index or description):
            conditions.append(sentence)
        elif (index == 0 or has(DESCRIBES, sentence)) and len(description) < 3:
            description.append(sentence)
    safety.sort(key=lambda s: 0 if has(r"death|serious injury", s) else 1 if has(r"not an automated", s) else 2)
    conditions.sort(key=lambda s: not has(r"\d", s))
    chosen = dedupe(description + conditions[:2] + safety[:2])
    # Present the chosen sentences in the manual's own order.
    def source_index(text):
        words = _key(text)
        return max(range(len(sentences)), key=lambda i: len(words & _key(sentences[i])), default=0)
    return sorted(chosen, key=source_index)


def _contrast(group_items, manuals):
    """A source-stated contrast: one vehicle affirms the verb another vehicle negates."""
    if len(group_items) != 2:
        return None
    (owner_a, items_a), (owner_b, items_b) = group_items
    for (neg_owner, neg_items), (pos_owner, pos_items) in (((owner_a, items_a), (owner_b, items_b)),
                                                           ((owner_b, items_b), (owner_a, items_a))):
        for name_n, sentences_n in neg_items:
            for sentence_n in sentences_n:
                verb = re.search(r"\b(?:does|do|will|is) not (\w+)", sentence_n)
                if not verb:
                    continue
                stem = verb[1][:6]
                for name_p, sentences_p in pos_items:
                    for sentence_p in sentences_p:
                        if has(NEGATED, sentence_p) or not has(r"\b" + re.escape(stem) + r"\w*\b", sentence_p):
                            continue
                        clause = next(c for c in re.split(r",\s+(?:and\s+)?|;\s+", sentence_p) if has(stem, c))
                        clause = clause.strip().rstrip(".")
                        clause = clause[0].lower() + clause[1:]
                        negative = with_subject(sentence_n, owner_label(manuals[neg_owner], name_n))
                        if not negative.lower().startswith(manuals[neg_owner]["vehicle"].lower()):
                            continue
                        return (f"**Key difference:** in {owner_label(manuals[pos_owner], name_p)}, {clause}, "
                                f"whereas {negative}")
    return None


GROUP_CAPABILITY = {"following": "automatic following-distance control", "lane": "lane-departure warning",
                    "collision": "automatic emergency braking"}


def _missing_cell(owner, group, facts, manuals, evidence, requirements, coverage):
    """Say precisely why a vehicle has no entry for a capability group."""
    capability = GROUP_CAPABILITY.get(group)
    if capability:
        within = [f for f in facts.values() if f["manual_id"] == owner and not f.get("reference")
                  and capability in _capabilities(f)]
        if within:                                                    # documented inside another feature
            fact = within[0]
            return (f"Described within {label_for(fact, evidence)} "
                    f"(p. {', '.join(map(str, fact['pdf_pages']))})"), True
    sought = [req for req in (requirements or []) if req.manual_id == owner
              and req.feature in {"@overview:" + group, "@" + group}]
    status = {c["requirement_id"]: c["status"] for c in (coverage or [])}
    if sought and any(status.get(req.id) != "supported" for req in sought):
        return "Not established from the retrieved passages", False
    return NOT_DESCRIBED, False


_ACTS = r"\b(?:perform\w*|steer\w*|brak\w*|maintain\w*|decelerat\w*|accelerat\w*|intervention|centering)\b"
_WARNS = r"\b(?:warns?|warning|alerts?|indicator|lights up|notif\w*|monitor\w*)\b"


def _clause(sentence, pattern):
    """The clause stating the pattern, keeping any conditional qualifier that follows it."""
    parts = re.split(r",\s+(?:i\.e\.,\s+)?|;\s+|\s+—\s+", sentence.rstrip("."))
    for i, part in enumerate(parts):
        if has(pattern, part):
            following = parts[i + 1] if i + 1 < len(parts) else ""
            if has(r"^(?:if|when|unless|only|while|provided)\b", following):
                part += ", " + following
            return part.strip()
    return sentence.rstrip(".")


def feature_comparison(question, route, facts, manuals, evidence, requirements=None, coverage=None):
    """One capability compared across vehicles, each under its own manufacturer's name."""
    owners = [o for o in route["manual_ids"]]
    present_owners = [o for o in owners if any(f["manual_id"] == o and not f.get("reference") for f in facts.values())]
    if not route.get("comparison") or len(owners) < 2 or len(present_owners) < 1:
        return None
    if len({f["dimension"] for f in facts.values() if not f.get("reference")}) > 1:
        return None
    parts, names, items = [], {}, {}
    for owner in owners:
        own = sorted((f for f in facts.values() if f["manual_id"] == owner and not f.get("reference")),
                     key=lambda f: position(f, evidence))
        if not own:
            continue
        names[owner] = list(dict.fromkeys(label_for(f, evidence) for f in own))
        sentences = _select(dedupe([s for f in own for s in fact_sentences(f, evidence)]))
        if not sentences:
            continue
        items[owner] = (sentences, own)
    if not items:
        return None
    listing = lambda xs: ", ".join(xs[:-1]) + " and " + xs[-1] if len(xs) > 1 else xs[0]
    described = [o for o in owners if o in items]
    label = {o: owner_label(manuals[o], listing(names[o]), any(equipped(f) for f in items[o][1])) for o in described}
    if len(described) == len(owners):
        opening = (("Both guides" if len(owners) == 2 else "All of the compared guides") + " describe this capability"
                   + (", under their own names: " + listing([label[o] for o in described]) + "."
                      if len({variant_name for o in described for variant_name in names[o]}) > 1 else "."))
    else:
        missing = [o for o in owners if o not in items]
        opening = (f"The supplied documents describe {listing([label[o] for o in described])}. For "
                   f"{listing([manuals[o]['vehicle'] for o in missing])}, the retrieved passages do not establish "
                   f"a corresponding feature, which does not mean the vehicle lacks one.")
    parts.append(opening)
    if len(described) == 2:
        a, b = described
        acts = {o: next((s for s in items[o][0] if has(_ACTS, s) and not has(NEGATED, s)), None) for o in described}
        warns = {o: next((s for s in items[o][0] if has(_WARNS, s)), None) for o in described}
        for doer, warner in ((a, b), (b, a)):
            if acts[doer] and warns[warner] and not acts[warner]:
                parts.append(f"**Key difference:** {label[doer]} is described as “{_clause(acts[doer], _ACTS)}”, "
                             f"whereas {label[warner]} is described as warning the driver: "
                             f"“{_clause(warns[warner], _WARNS)}”. The supplied {manuals[warner]['vehicle']} "
                             f"guide does not describe it acting on the vehicle itself.")
                break
        else:
            contrast = _contrast([(o, [(listing(names[o]), items[o][0])]) for o in described], manuals)
            if contrast:
                parts.append(contrast)
    for owner in described:
        sentences, own = items[owner]
        pages = [p for f in own for p in f["pdf_pages"]]
        parts.append(f"- **{label[owner]}:** {compact_comparison(' '.join(sentences))} {citation(manuals[owner], pages)}")
    return "\n\n".join(parts[:-len(described)]) + "\n\n" + "\n".join(parts[-len(described):])


def overview(question, route, facts, manuals, evidence, requirements=None, coverage=None):
    owners = [o for o in route["manual_ids"] if any(f["manual_id"] == o for f in facts.values())]
    if len(owners) < 2 or not route.get("comparison"):
        return None
    groups = {}
    for fact in sorted(facts.values(), key=lambda f: position(f, evidence)):
        if fact.get("reference") or fact["dimension"] not in DIMENSIONS:
            continue
        groups.setdefault(fact["dimension"], {}).setdefault(fact["manual_id"], []).append(fact)
    if len(groups) < 2:
        return None
    # Before any "only" claim, check whether a vehicle's displayed facts already
    # establish the capability inside another feature, and why any gap exists.
    missing = {(g, o): _missing_cell(o, g, facts, manuals, evidence, requirements, coverage)
               for g in groups for o in owners if o not in groups[g]}
    covered = {g: [o for o in owners if o in groups[g] or missing.get((g, o), ("", False))[1]] for g in groups}
    order = sorted(groups, key=lambda g: (len(covered[g]) < len(owners), GROUP_ORDER.index(g)))
    shared = [g for g in order if len(covered[g]) == len(owners)]
    lines = []
    names = lambda gs: ", ".join(DIMENSIONS[g][0].lower() for g in gs[:-1]) + (" and " if len(gs) > 1 else "") + DIMENSIONS[gs[-1]][0].lower()
    if shared:
        lines.append(("Both guides" if len(owners) == 2 else "All of the compared guides")
                     + f" describe {names(shared)}.")
    only, unestablished = {}, {}
    for g in order:
        if g in shared:
            continue
        absent = [o for o in owners if o not in covered[g]]
        if all(missing[(g, o)][0] == NOT_DESCRIBED for o in absent):
            for owner in covered[g]:
                only.setdefault(owner, []).append(g)
        else:
            unestablished.setdefault(tuple(absent), []).append(g)
    for owner, gs in only.items():
        lines.append(f"Only the {manuals[owner]['vehicle']} guide describes {names(gs)}.")
    for absent, gs in unestablished.items():
        lines.append(f"For {', '.join(manuals[o]['vehicle'] for o in absent)}, the retrieved passages do not "
                     f"establish {names(gs)}; that is not evidence the vehicle lacks it.")
    opening = " ".join(lines)
    table = ["| Capability | " + " | ".join(manuals[o]["vehicle"] for o in owners) + " |",
             "|---|" + "---|" * len(owners)]
    body = []
    for g in order:
        cells, items_by_owner = [], []
        for owner in owners:
            group = groups[g].get(owner, [])
            if not group:
                cells.append(missing[(g, owner)][0])
                continue
            features = list(dict.fromkeys(label_for(f, evidence) for f in group))
            cells.append(", ".join(features) + (" (if equipped)" if any(equipped(f) for f in group) else ""))
            items = []
            for feature in features:
                feature_facts = [f for f in group if label_for(f, evidence) == feature]
                selected = _select(dedupe([s for f in feature_facts for s in fact_sentences(f, evidence)]))
                if selected:
                    items.append((feature, selected, feature_facts))
            items_by_owner.append((owner, items))
        table.append(f"| {DIMENSIONS[g][0]} | " + " | ".join(cells) + " |")
        section = [f"**{DIMENSIONS[g][0]}**"]
        contrast = _contrast([(o, [(f, s) for f, s, _ in items]) for o, items in items_by_owner], manuals)
        if contrast:
            section.append(contrast)
        for owner, items in items_by_owner:
            for feature, selected, feature_facts in items:
                pages = [p for f in feature_facts for p in f["pdf_pages"]]
                label = owner_label(manuals[owner], feature, any(equipped(f) for f in feature_facts))
                section.append(f"- **{label}:** {compact_comparison(' '.join(selected))} {citation(manuals[owner], pages)}")
        body.append("\n".join(section))
    return "\n\n".join([opening, "\n".join(table)] + body)


# --------------------------------------------------------------------------
# Shared capability across many vehicles

def shared_overlap(route, facts, best, by_capability, manuals, evidence, missing_vehicles):
    overlap = max(sorted(by_capability), key=lambda name: len(by_capability[name]), default=None)
    if not overlap or len(by_capability[overlap]) < 2:
        return None
    covered = [o for o in route["manual_ids"] if o in by_capability[overlap]]
    owners = route["manual_ids"]
    group = "following" if overlap == "automatic following-distance control" else None
    attributes = ATTRIBUTES.get(group, [])[:3]
    vehicle_facts = {o: {k: f for k, f in facts.items() if f["manual_id"] == o and not f.get("reference")
                         and f["dimension"] in {group, "assisted"}} for o in covered}
    header = ("| Vehicle | Feature | " + " | ".join(n for n, _ in attributes) + " |") if attributes else "| Vehicle | Feature |"
    rows = [header, "|---|---|" + "---|" * len(attributes)]
    shown_pages = {}
    for owner in covered + [o for o in owners if o not in covered]:
        manual = manuals[owner]
        if owner in covered:
            chosen = best.get(owner) or next(iter(vehicle_facts[owner].values()))
            related = {k: f for k, f in vehicle_facts[owner].items() if f["dimension"] == chosen["dimension"]}
            pool = _pool(owner, related or {"x": chosen}, evidence)
            name = label_for(chosen, evidence) + (" (if equipped)" if equipped(chosen) else "")
            cells = [_cell(pool, pattern, numeric=n == "Speed range") for n, pattern in attributes]
            for cell in cells:
                if cell:
                    shown_pages.setdefault(owner, set()).update(cell[1])
            rows.append(f"| {manual['vehicle']} | {name} | " + " | ".join(
                _table_cell(*c) if c else "—" for c in cells) + " |")
        else:
            reference = next((f for f in best.values() if f["manual_id"] == owner), None)
            note = "Implementation not described in the supplied document"
            if reference:
                mention = next((m.group(0) for s in fact_sentences(reference, evidence)
                                for m in [re.search(r"dynamic radar cruise control|adaptive cruise control", s, re.I)] if m), "")
                if mention:
                    note = (f"{mention[0].upper() + mention[1:]} is referenced as a prerequisite for "
                            f"{label_for(reference, evidence)} (p. {', '.join(map(str, reference['pdf_pages']))}); "
                            f"its implementation is not described")
                    shown_pages.setdefault(owner, set()).update(reference["pdf_pages"])
            rows.append(f"| {manual['vehicle']} | {note} |" + " |" * len(attributes))
    vehicles = lambda os: ", ".join(manuals[o]["vehicle"] for o in os)
    opening = (f"The supplied documents do not establish any driver-assistance capability for all "
               f"{len(owners)} vehicles. The closest documented overlap is **{overlap}**, described for "
               f"{len(covered)} of {len(owners)} ({vehicles(covered)}).")
    if missing_vehicles:
        opening += (f" For {', '.join(missing_vehicles)}, the supplied document does not describe it, "
                    f"which does not mean the vehicle lacks it.")
    others = []
    for name, who in sorted(by_capability.items(), key=lambda kv: -len(kv[1])):
        if name == overlap:
            continue
        ordered = [o for o in owners if o in who]
        pages = {o: sorted({p for f in facts.values() if f["manual_id"] == o and not f.get("reference")
                            and name in _capabilities(f) for p in f["pdf_pages"]}) for o in ordered}
        others.append(f"- **{name[0].upper() + name[1:]}** ({len(ordered)} of {len(owners)}): " + "; ".join(
            f"{manuals[o]['vehicle']} (p. {', '.join(map(str, pages[o]))})" for o in ordered))
        for o in ordered:
            shown_pages.setdefault(o, set()).update(pages[o])
    note = "*“—” means the supplied document does not state that detail.*"
    sources = "Sources: " + "; ".join(citation(manuals[o], sorted(shown_pages[o]))[1:-1]
                                      for o in owners if shown_pages.get(o)) + "."
    parts = [opening, "\n".join(rows), note]
    if others:
        parts.append("**Other partial overlaps**\n" + "\n".join(others))
    return "\n\n".join(parts + [sources])


def _capabilities(fact):
    from requirements_grounding import shared_capabilities
    return shared_capabilities(fact)


# --------------------------------------------------------------------------
# Entry points

def warning_focus(question, facts, manuals, evidence):
    if not has(r"^(?:what|which) warnings?\b", question):
        return None
    blocks = []
    for fact in facts.values():
        unit = _unit(fact, evidence)
        if not unit:
            continue
        sentences = sentences_of(unit["text"][:unit.get("usable_end", len(unit["text"]))], unit)
        selected = [s for s in sentences if has(r"\b(?:warn\w*|alert\w*|prompts?)\b", s)
                    and has(r"\b(?:driver|you|attention|eyes|wheel|respond|display|tone|brak\w*)\b", s)
                    and not has(r"\b(?:subscription|setup|menu|enable)\b", s)]
        if selected:
            blocks.append((" ".join(dedupe(selected)), citation(manuals[fact["manual_id"]], fact["pdf_pages"])))
    unique = sorted(dict.fromkeys(blocks), key=lambda item: has(r"\b(?:eventually|do not respond)\b", item[0]))
    return "\n\n".join(f"{text} {cite}" for text, cite in unique) or None


def present(question, route, facts, manuals, evidence, requirements=None, coverage=None):
    """Return a question-appropriate answer, or None to keep the controlled answer."""
    if not facts:
        return None
    for builder in (conditional_focus, yes_no, feature_difference, warning_focus):
        answer = builder(question, facts, manuals, evidence)
        if answer:
            return answer
    answer = capability_table(question, route, facts, manuals, evidence, requirements)
    if answer:
        return answer
    for builder in (overview, feature_comparison):
        answer = builder(question, route, facts, manuals, evidence, requirements, coverage)
        if answer:
            return answer
    return None


def _novel(sentences, seen):
    """Drop sentences that repeat one already shown earlier in the answer."""
    kept = []
    for sentence in sentences:
        words = _key(sentence)
        if any(len(words & other) / max(1, len(words | other)) >= 0.7 for other in seen):
            continue
        seen.append(words)
        kept.append(sentence)
    return kept


def tidy(answer):
    """Light cleanup of a controlled answer that no builder restructured."""
    lines, seen = [], []
    for line in answer.split("\n\n"):
        citations = re.findall(r"\s*\[[^\]]+, PDF pp?\. [^\]]+\]", line)
        body = line
        for c in citations:
            body = body.replace(c, " \0" + c.strip() + "\0")
        parts = [p for p in body.split("\0") if p.strip()]
        out = []
        for part in parts:
            if part.startswith("["):
                out.append(part)
                continue
            label = re.match(r"^\s*(\*\*[^*]+\*\*\s*)", part)
            prefix = label[1] if label else ""
            text = part[len(prefix):] if label else part
            if not text.strip():
                out.append(prefix)                                    # heading or label only
                continue
            sentences = _novel(dedupe(sentences_of(text)), seen)
            out.append(prefix + " ".join(sentences) if sentences else "")
        # A paragraph whose every sentence was a repeat keeps nothing, not a bare label.
        if not any(o.strip() and not o.startswith("[") for o in out) and "[" in line:
            continue
        lines.append(" ".join(o.strip() for o in out if o.strip()))
    return "\n\n".join(l for l in lines if l.strip())
