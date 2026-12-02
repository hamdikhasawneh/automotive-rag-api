"""Enhanced-mode requirement decomposition and source-span coverage."""

from dataclasses import asdict, dataclass
import re

from answer_support import MEASURES, SAFETY, answer_type, has, sentence_spans, terms
from controlled_synthesis import dimension
from evidence_preparation import INSTRUCTION, MENU_PATH
from grounding import display_text, requested_parts


@dataclass(frozen=True)
class Requirement:
    id: str
    manual_id: str
    feature: str
    intent: str
    relationship: str
    query: str
    universal: bool = False

    def record(self):
        return asdict(self)


def normalized(text):
    tokens = re.findall(r"\w+", text.casefold())
    normalized_tokens = []
    for token in tokens:
        if token == "backup":
            normalized_tokens.extend(("back", "up"))
        else:
            normalized_tokens.append({"driving": "drive"}.get(token, token))
    return " ".join(normalized_tokens)


def contains(text, phrase):
    return bool(phrase and f" {normalized(phrase)} " in f" {normalized(text)} ")


def navigation(unit):
    text = unit["text"]
    return ("table of contents" in normalized(unit["section"])
            or text.count("?") >= 3
            or has(r"\.{4,}\s*\d", text))


def repair_continuation_ownership(units):
    """Give a sentence continuation the section of the passage it continues.

    Column and page breaks can split one sentence across PDF blocks. When the
    next block starts in lower case and its predecessor ends mid-sentence, a
    heading detected between them (a neighbouring feature, or a sentence
    fragment read as a nested heading) does not own the continuation. Text and
    source regions are unchanged; only the section ownership is corrected.
    """
    repaired = []
    for index, unit in enumerate(units):
        unit["order"] = index
        if not index:
            continue
        prior = units[index - 1]
        if (prior["manual_id"] != unit["manual_id"] or unit["section"] == prior["section"]
                or unit["pdf_page"] - prior["pdf_page"] not in (0, 1)
                or not re.match(r"^[a-z]", unit["text"].lstrip())):
            continue
        end = prior["text"][:prior.get("usable_end", len(prior["text"]))].rstrip()
        if not end or re.search(r"[.!?:]\W*$", end):
            continue
        unit["section_repaired_from"] = unit["section"]
        # Keep the pieces of the split sentence for display: the
        # predecessor's unfinished tail and any sentence fragment that layout
        # extraction misread as a nested heading.
        lost = unit["section"].rsplit(" / ", 1)[-1] if " / " in unit["section"] else ""
        unit["sentence_head"] = " ".join(
            part for part in (re.split(r"(?<=[.!?])\s+", end)[-1],
                              lost if re.match(r"^[a-z]", lost) else "") if part)
        unit["section"] = prior["section"]
        repaired.append(index)
    return repaired


# Layout, geographic and front-matter labels do not identify components.
GENERIC_HEADINGS = {
    "additionally", "canada", "comfort", "electricvehicleinformation", "function",
    "instrument", "interfaces", "introduction", "limitations", "prerequisites",
    "roadsideassistance", "safetyinformation", "settings", "technology",
    "unclassified", "unitedstates", "warning", "warrantyinformation",
}


def headings(unit):
    result = []
    for section in unit["section"].split(" / "):
        clean = re.sub(r"^\s*\d+\s+", "", section).strip(" .*")
        # A question-form heading names its feature: "What should I know
        # about Lane Change Assist (LCA)?" -> "Lane Change Assist".
        asked = re.match(r"^(?:what (?:should|do) i (?:need to )?know about|what is)\s+(?:the\s+)?(.+?)\s*\??\**$",
                         clean, re.I)
        abbreviation = None
        if asked:
            named = asked[1].strip(" .*?")
            trailing = re.search(r"\s*\(([A-Z]{2,6})\)$", named)
            abbreviation = trailing[1] if trailing else None
            clean = re.sub(r"\s*\([A-Z]{2,6}\)$", "", named)
        # A documented abbreviation names the same feature as its heading:
        # "LTA (Lane Tracing Assist)" and "Lane Change Assist (LCA)".
        leading = re.match(r"^([A-Z]{2,6})\s+\([^()]+\)$", clean)
        trailing = re.match(r"^[A-Z][^()]+\s+\(([A-Z]{2,6})\)$", clean)
        abbreviation = abbreviation or (leading[1] if leading else trailing[1] if trailing else None)
        if abbreviation and not clean.endswith((":", "?")):
            result.append(abbreviation)
        if clean.endswith((":","?")) or has(r"^(?:how to|before using|when |where |applying |manually releasing )", clean):
            continue
        tokens = normalized(clean).split()
        single_feature = (len(tokens) == 1 and re.fullmatch(r"[a-z][a-z0-9]{3,}", tokens[0])
                          and tokens[0] not in GENERIC_HEADINGS)
        if single_feature or 1 < len(tokens) <= 7:
            result.append(clean)
            match = re.match(r"^[A-Z]{2,6}\s+\(([^()]+)\)$", clean)
            if match:
                result.append(match[1])
            if has(r"^(?:electric|electronic|exterior|automatic)\s+", clean):
                result.append(clean.split(" ", 1)[1])
    result.extend(match[1] for match in re.finditer(
        r"(?:^|[.!?]\s+|\bfunctionality:\s+)([A-Za-z][A-Za-z -]{2,48}):",
        unit["text"],
    ) if 2 <= len(normalized(match[1]).split()) <= 5)
    return result


FAMILY = {
    "following": r"\b(?:adaptive cruise control|adaptive cruise|dynamic radar cruise control)\b",
    "lane": r"\b(?:lane assistance|lane assist)\b",
}
# Section names identify broad capability groups, not proof that two systems
# perform the same operation. Shared claims are checked against the text below.
OVERVIEW = {
    "following": FAMILY["following"] + r"|\b(?:distance control|intelligent cruise control)\b",
    "lane": r"\blane (?:keep\w*|tracing|centr\w*|cent(?:er|ering|re)\b|departure|guidance)\b",
    "collision": r"\b(?:pre[ -]collision|collision (?:warning|assist)|emergency braking)\b",
    "limits": r"\bspeed limit (?:assist\w*|recognition|handling)\b",
    "lane_change": r"\blane change assist\w*\b",
    "traffic": r"\btraffic jam assist\w*\b",
    "assisted": r"\b(?:assisted driving|hands[ -]free driving|driving mode)\b",
}
# Retrieval wording for a broad request's capability group whose internal
# name does not describe what such a passage states. Other groups keep their
# name, which already names the feature.
OVERVIEW_TERMS = {
    "following": "maintains a set speed and distance to the vehicle ahead",
    "lane": "lane keeping steering and lane departure warning alert",
    "collision": "pre-collision alert and automatic emergency braking",
    "limits": "speed limit recognition and set speed adjustment",
}


def requirement_query(req):
    group = req.feature.split(":", 1)[1] if req.feature.startswith("@overview:") else ""
    if group in OVERVIEW_TERMS:
        return f"{req.query} {OVERVIEW_TERMS[group]} {req.intent}"
    return f"{req.query} {req.feature.split(':')[-1].lstrip('@')} {req.intent}"


REFERENCE_ONLY = r"^\W*(?:please )?(?:see|refer to|consult)\b[^.!?]*[.!?]?$"
AUTOMATION = r"\b(?:automat\w*|on its own|by itself|without (?:the driver|me|my))\b"
ACTION_CONCEPTS = {
    "brake": r"\bbrak(?:e|es|ed|ing)\b",
    "steer": r"\bsteer\w*\b",
    "stop": r"\b(?:stop\w*|halt\w*)\b",
    "accelerate": r"\baccelerat\w*\b",
}


SUBJECT_FEATURE = (r"^(?:The )?((?:[A-Z][\w-]*\s){0,4}[A-Z][\w-]*)(?:\s+\([^)]*\))?\s+"
                   r"(?:lets|allows|is|adjusts|maintains|supports|helps|detects|alerts|warns|provides|uses|works)\b")


def overview_dimension(unit):
    if navigation(unit) or unit.get("issues") or has(REFERENCE_ONLY, unit["text"]):
        return None
    # A sub-feature documented under its parent's heading names itself as the
    # subject of the passage ("Distance Control lets you ..."); classify by it.
    subject = re.match(SUBJECT_FEATURE, unit["text"].strip())
    if subject:
        for name, pattern in OVERVIEW.items():
            if has(pattern, subject[1]):
                return name
    for name, pattern in OVERVIEW.items():
        if has(pattern, unit["section"]):
            return name
    return dimension(unit)


def discovery_matches(unit, req):
    """Admit a ranked source only when it establishes the requested action.

    Scope and title/label ownership are mandatory. A mere mention of the
    action or an automatic feature elsewhere in the passage is insufficient.
    """
    if navigation(unit) or unit.get("issues") or unit["manual_id"] != req.manual_id:
        return False
    return bool(discovery_spans(unit, req))


def term_discovery_spans(unit, req):
    """Heading-free sub-feature: one complete sentence states every distinctive question term.

    Vehicle names and question words are excluded; at least two distinctive terms are
    required, so a broad or unsupported question finds nothing.
    """
    vehicle = terms(" ".join(str(unit.get(k) or "") for k in ("vehicle", "model", "manual_name")))
    wanted = terms(req.query) - vehicle - {"active", "work", "feature", "function", "much", "about"}
    if req.universal or len(wanted) < 2:
        return []
    raw = unit["text"]
    end = min(unit.get("usable_end", len(raw)), len(raw))
    return [(a, b) for a, b in sentence_spans(raw, 0, end)
            if raw[a:b].strip().endswith((".", "!", "?")) and re.match(r"^\s*[A-Z]", raw[a:b])
            and wanted <= terms(raw[a:b])][:1]


def discovery_spans(unit, req):
    action = next((pattern for pattern in ACTION_CONCEPTS.values() if has(pattern, req.query)), None)
    if not (action and has(AUTOMATION, req.query)):
        return term_discovery_spans(unit, req)
    # Components named only as what the driver does NOT need to do ("without
    # pressing the brake pedal") do not make the question about that component.
    component_scope = re.sub(r"\bwithout\b[^,.?!]*", "", req.query, flags=re.I)
    if (req.intent != "description" or req.universal or not action
            or not has(AUTOMATION, req.query)
            or has(r"\b(?:parking brake|trailer brake|switch|sensor|pedal|button|warrant\w*)\b", component_scope)):
        return []
    raw = unit["text"]
    end = min(unit.get("usable_end", len(raw)), len(raw))
    automatic_label = lambda t: has(AUTOMATION, t) and has(action, t)
    labels = list(re.finditer(r"(?:^|(?<=[.!?])\s+)([A-Za-z][A-Za-z -]{2,48}):", raw[:end]))
    for i, label in enumerate(labels):
        if not automatic_label(label[1]):
            continue
        stop = labels[i+1].start() if i+1 < len(labels) else end
        text = raw[label.start():stop].strip()
        if text.endswith((".", "!", "?")) and has(
                r"\b(?:can|may|could|will|when|if|activat\w*|appl\w*|engag\w*|does not)\b", text):
            # Keep an attached introductory operating condition when this is
            # one of several functions of the same parent system.
            intro = next(iter(sentence_spans(raw, 0, label.start())), None)
            return ([intro] if intro and has(r"^\s*if\b", raw[slice(*intro)]) else []) + [(label.start(), stop)]
    if automatic_label(unit["section"]):
        return [(a, b) for a,b in sentence_spans(raw, 0, end)
                if raw[a:b].strip().endswith((".", "!", "?")) and has(action, raw[a:b])
                and has(r"\b(?:may|can|could|will|if|when|activat\w*|appl\w*|engag\w*|does not)\b", raw[a:b])]
    return []


def yes_no_lead(question, facts, manuals):
    """A qualified direct answer to a yes/no question about an automatic action.

    The lead repeats one verified, cited source sentence that states the
    requested automatic action, so its documented condition is preserved.
    Negative, multi-vehicle or unrelated evidence produces no lead.
    """
    # The question itself must ask about automatic action. A feature's own name
    # ("Automatic emergency braking") is not such a request: "Does it need the
    # driver to press the pedal before Automatic Emergency Braking..." asks the
    # opposite, so names are removed before checking.
    asked = question
    for name in {f.get("feature") or "" for f in facts.values()} - {""}:
        asked = re.sub(re.escape(name), " ", asked, flags=re.I)
    if (not has(r"^\s*(?:can|could|does|do|will|would|is|are)\b", asked) or not has(AUTOMATION, asked)
            or has(r"\b(?:need|needs|require|requires|have to|has to|must)\b", asked)):
        return ""
    action = next((p for p in ACTION_CONCEPTS.values() if has(p, asked)), None)
    owners = {fact["manual_id"] for fact in facts.values()}
    if not action or len(owners) != 1:
        return ""
    for fact in facts.values():
        text = fact["text"]
        for a, b in sentence_spans(text, 0, len(text)):
            sentence = text[a:b].strip()
            label = re.match(r"^[A-Za-z][A-Za-z -]{2,48}:\s+(?=[A-Z])", sentence)
            sentence = sentence[label.end():] if label else sentence
            if (not sentence.endswith((".", "!", "?")) or not has(action, sentence)
                    or not has(AUTOMATION, sentence)
                    or has(r"\b(?:not|cannot|never|won't|unable)\b", sentence)):
                continue
            pages = fact["pdf_pages"]
            citation = (f"{manuals[fact['manual_id']]['name']}, PDF {'p.' if len(pages) == 1 else 'pp.'} "
                        f"{', '.join(map(str, pages))}")
            answer = ("Yes, under documented conditions." if has(
                r"\b(?:may|might|can|could|if|when|only|unless|until)\b", sentence) else "Yes.")
            return f"**{answer}** {sentence} [{citation}]"
    return ""


def shared_capabilities(fact):
    """Recognize actions stated in the retained, cited fact, not its category."""
    text = fact["text"]
    result = set()
    if fact["dimension"] in {"following", "assisted"} and has(
            r"\b(?:maintain\w*|keep\w*|adjust\w*|control\w*)\b[^.!?]{0,100}\b(?:gap|following distance|distance to|distance from|distance between[^.!?]{0,65}\b(?:ahead|in front))\b", text
    ) and not has(r"\b(?:does not|cannot|will not|do not)\b[^.!?]*\b(?:maintain|keep|control)\b[^.!?]*\bdistance\b", text):
        result.add("automatic following-distance control")
    if fact["dimension"] == "lane" and has(
            r"\b(?:warn\w*|alert\w*)\b[^.!?]{0,100}\b(?:depart\w*|drift\w*|lane)\b|"
            r"\b(?:depart\w*|drift\w*|deviat\w*)\b[^.!?]{0,100}\b(?:warn\w*|alert\w*|vibrat\w*)\b", text):
        result.add("lane-departure warning")
    if fact["dimension"] == "collision" and has(
            r"\bautomatic emergency braking\b[^.!?]*\b(?:may|can|could|will)\b[^.!?]*\b(?:activat\w*|brak\w*)\b", text):
        result.add("automatic emergency braking")
    return result


OPERATION = {
    "apply": r"\b(?:activate|apply|set|engage|turn on|switch on)\b",
    "release": r"\b(?:release|disengage|turn off|switch off)\b",
}


def intents(question):
    if has(r"\b(?:warranty|guarantee period)\b", question):
        return ["warranty"]
    if has(r"\b(?:responsibilit\w*|driver duties|driver obligations)\b", question):
        return ["responsibility"]
    if has(r"\b(?:stop operating|cancel\w*|cease\w*|suspend\w*)\b", question):
        return ["cancellation", "cancellation_prerequisites", "cancellation_override"]
    kind = answer_type(question)
    if kind == "action":
        operations = [name for name, pattern in OPERATION.items() if has(pattern, question)]
        return operations or ["operation"]
    if has(r"\bwhat happens (?:when|if)\b", question):
        return ["response"]
    return [kind]


def variant_key(name):
    """A feature name up to morphological variants of its words (Assist/Assistant/Assistance)."""
    words = re.sub(r"\s*\([^)]*\)", "", normalized(name)).split()
    stems = {"assistant": "assist", "assistance": "assist", "systems": "system", "warnings": "warning",
             "controls": "control", "changing": "change"}
    return " ".join(stems.get(w, w) for w in words if w != "the")


# Plain-language names that identify a capability family in a question.
QUESTION_FAMILY = {
    "following": FAMILY["following"] + r"|\bcruise control\b|\bfollowing[- ]distance\b|\bdistance control\b|\bgap settings?\b",
    "lane": FAMILY["lane"] + r"|\bstay(?:s|ing)? in (?:their|the|its|my|your) lanes?\b|\blane[- ]keeping\b|"
            r"\blane cent(?:er|re|ering)\b|\bposition (?:with)?in (?:a|the|their|its) lane\b|\bdrift\w* (?:out of|from)\b",
}


def understand(question, route, units, semantic=None):
    """Resolve distinct features from headings, including inherited topic on follow-ups.

    `semantic(text, headings)` optionally returns the heading that best matches
    the text (or None); it is used only for comparisons that name no feature.
    """
    vocabulary, owned_phrases = {}, {}
    for unit in units:
        if unit["manual_id"] in route["manual_ids"] and not navigation(unit) and not unit.get("issues"):
            for heading in headings(unit):
                phrase = normalized(heading)
                if " " in phrase or unit["manual_id"] in route["manual_ids"]:
                    vocabulary.setdefault(phrase, heading)
                    owned_phrases.setdefault(unit["manual_id"], {}).setdefault(phrase, heading)
    reqs = []
    for part in requested_parts(question):
        topic = part
        matched = [name for phrase, name in vocabulary.items() if contains(topic, phrase)]
        if not matched and " (previous user topic:" in route["query"]:
            topic = route["query"].split(" (previous user topic:", 1)[1]
            matched = [name for phrase, name in vocabulary.items() if contains(topic, phrase)]
        # A shorter name inside a longer matched name is dropped only when the
        # question never mentions it on its own ("Mode" vs "Mode Plus" both stay
        # when both are asked about).
        def mentioned_alone(name):
            text = f" {normalized(topic)} "
            for other in matched:
                if normalized(other) != normalized(name) and contains(other, name):
                    text = text.replace(f" {normalized(other)} ", " \0 ")
            return f" {normalized(name)} " in text
        matched = [name for name in matched if mentioned_alone(name) or not any(
            normalized(other) != normalized(name) and contains(other, name) for other in matched)]
        family = next((key for key, pattern in QUESTION_FAMILY.items() if has(pattern, topic)), None)
        if family and (len(route["manual_ids"]) > 1 or not matched):
            # A named feature family also covers a single vehicle whose own
            # heading is longer than the user's wording.
            matched = ["@" + family]
        elif not matched and has(r"\blane departure\b", topic):
            matched = ["@lane"]
        elif not matched and contains(topic, "parking brake"):
            matched = ["parking brake"]
        elif not matched and has(r"\b(?:driver assistance|driving assistance|driver aids|safety features)\b", topic):
            matched = ["@overview"]
        relationship = (
            "compare_set" if route["comparison"] and len(route["manual_ids"]) > 1
            else "compare_features" if route["comparison"] and len(matched) > 1
            else "single"
        )
        universal = relationship != "compare_set" and has(
            r"\b(?:every|all|any)\s+(?:vehicles?|models?|collisions?)\b|\balways\b", part
        )
        requested = intents(part)
        if topic != part and has(r"^(?:and|what about|how about)\b", part):
            requested = intents(topic)
        # A comparison that names no documented feature: match the user's
        # description to each vehicle's own feature headings semantically. All
        # requested vehicles must match strongly, or nothing is inferred.
        semantic_names = {}
        if (not matched and semantic and route["comparison"] and len(route["manual_ids"]) > 1
                and not universal):
            semantic_names = {owner: semantic(topic, list(owned_phrases.get(owner, {}).values()))
                              for owner in route["manual_ids"]}
            if not all(semantic_names.values()):
                semantic_names = {}
        for owner in route["manual_ids"]:
            features = matched or ([semantic_names[owner]] if semantic_names else
                                   ["@discovery"] if not universal else [""])
            # Each vehicle's requirement uses the feature name its own manual
            # uses: the user's wording, or the same name up to a morphological
            # variant (Assist / Assistant / Assistance). Distinct names are not merged.
            own = owned_phrases.get(owner, {})
            # A documented abbreviation resolves to its full documented feature
            # name in this vehicle's manual ("LTA" -> "LTA (Lane Tracing Assist)").
            features = [next((heading for phrase, heading in own.items()
                              if phrase != name.lower() and (phrase.startswith(name.lower() + " ")
                                                             or phrase.endswith(" " + name.lower()))), name)
                        if re.fullmatch(r"[A-Z]{2,6}", name) else name for name in features]
            resolved = []
            for name in features:
                if name.startswith("@") or not name or normalized(name) in own:
                    resolved.append(name)
                    continue
                resolved.extend(heading for heading in dict.fromkeys(own.values())
                                if variant_key(heading) == variant_key(name))
            features = [name for name in resolved if name.startswith("@") or not name
                        or normalized(name) in own] or features
            if features == ["@overview"]:
                categories = {overview_dimension(u) for u in units if u["manual_id"] == owner}
                features = ["@overview:" + name for name in OVERVIEW if name in categories] or features
                if "following" not in categories and has(r"\b(?:shared|in common|common to)\b", part):
                    features = features + ["@following"]
            for feature in features:
                for intent in requested:
                    reqs.append(Requirement(f"R{len(reqs)+1}", owner, feature, intent,
                                            relationship, topic if topic == part else route["query"],
                                            universal))
    return reqs


def role(unit, requirement):
    """Primary ownership, or explicit reference usable only as partial/dependent evidence."""
    if unit["manual_id"] != requirement.manual_id or navigation(unit) or unit.get("issues") or has(REFERENCE_ONLY, unit["text"]):
        return ""
    feature = requirement.feature
    section, text = unit["section"], unit["text"]
    if has(r"\bsoftware updat\w*\b", section) and not has(r"\bsoftware updat\w*\b", requirement.query):
        return ""
    if requirement.intent == "responsibility" and has(DUTY, text):
        return "owned"
    if feature.startswith("@overview"):
        if has(r"\b(?:software update|ware update|version)\b", section):
            return ""
        group = overview_dimension(unit)
        return "owned" if group and feature in {"@overview", "@overview:" + group} else ""
    if feature == "@discovery":
        return ""
    if feature in ("@following", "@lane"):
        family = feature[1:]
        if dimension(unit) == family:
            return "owned"
        if family == "lane" and has(r"\b(?:lane tracing assist|lane keeping|lane departure alert)\b", section):
            return "owned"
        if family == "lane" and has(r"\b(?:assisted driving|lane centering)\b", section) and has(
                r"\b(?:actively center\w* the vehicle in the lane|lane centering (?:is|uses|helps|assists|keeps))\b", text):
            return "owned"
        if family == "following" and has(FAMILY[family], section):
            return "owned"
        if family == "following" and has(FAMILY[family], text):
            return "reference"
        return ""
    if feature:
        aliases = {normalized(name) for name in headings(unit)}
        target = normalized(feature)
        lead = normalized(text.split(".", 1)[0])
        # A passage headed by a more specific feature that contains the
        # requested name (e.g. "... Mode Plus" for "... Mode") belongs to it.
        if target not in aliases and any(alias != target and alias.startswith(target + " ") for alias in aliases):
            return ""
        if (target in aliases or (" " in target and contains(section.rsplit(" / ", 1)[-1], feature)
                                  and has(r"^(?:the )?" + re.escape(target) + r"\b", lead))
                or (" " in target and has(
                r"^" + re.escape(target) + r" (?:is|can|allows|supports|lets|helps|uses|detects|warns)\b", lead)
                )
                or (target == "parking brake" and contains(section, feature)
                    and has(r"\b(?:applying|releasing)\b", section))):
            return "owned"
    return ""


DUTY = (r"\b(?:driver (?:is|remains) (?:solely )?responsible|responsibility of the driver|"
        r"driver must|pay (?:careful )?attention|do not overly rely|driver operation is necessary|"
        r"operate .* as necessary|take over|drive safely|driver steers|"
        r"hold the steering wheel and drive|drive the vehicle manually to ensure safety)\b")
QUALIFIER = (SAFETY + r"|\b(?:note:|does not|will not|may not|still need to|if equipped|"
             r"must|cannot|only when|only on|depending on|at all times|brake when necessary)\b")
CONDITION = (r"\b(?:when|while|unless|provided|must|only|under|above|below|maximum|minimum|"
             r"up to|limit\w*|operat\w* conditions|in reverse|is stationary|end of the recorded path)\b")
CANCEL = r"\b(?:cancel\w*|suspend\w*|deactivat\w*|stop\w* operating|no longer met|operation .* ended)\b"


def safety_reservations(requirement, units):
    if requirement.intent != "responsibility":
        return []
    patterns = (
        (r"\bsafety sense\b|\bsafety information\b", r"\bsolely responsible\b|\bdriver is responsible\b"),
        ("", r"\bhold the steering wheel and drive the vehicle manually\b"),
        ("", r"\bdriver must operate the steering wheel, accelerator pedal and brake pedal\b"),
        ("", r"\bdriver steers the vehicle when\b"),
    )
    reserved = []
    for heading, action in patterns:
        unit = next((u for u in units if has(heading,u["section"]) and has(action,u["text"])),None)
        if unit and unit["unit_id"] not in reserved:
            reserved.append(unit["unit_id"])
    return reserved


def owned_units(requirement, units):
    primary = [u for u in units if role(u, requirement) == "owned"]
    references = [u for u in units if role(u, requirement) == "reference"]
    # A generic heading alone does not prove continuity. Require explicit
    # feature identity in the continuation and a same-page owned passage.
    pages = {p for u in primary for p in u["pdf_pages"]}
    continuation = []
    for unit in units:
        if (unit["manual_id"] != requirement.manual_id or navigation(unit) or unit.get("issues")
                or not pages.intersection(unit["pdf_pages"]) or unit in primary):
            continue
        section = normalized(unit["section"])
        if section not in {"function","instrument","instruments controls","unclassified"}:
            continue
        text = unit["text"]
        explicit = any(contains(text, heading) for p in primary for heading in headings(p)
                       if set(unit["pdf_pages"]).intersection(p["pdf_pages"]))
        if requirement.feature == "@following":
            explicit = explicit or has(FAMILY["following"], text)
        if explicit and has(r"\b(?:also|mode|resume|cancel|control|warning)\b", text):
            continuation.append(unit)
    ids = {u["unit_id"] for u in continuation}
    return primary, continuation, [u for u in references if u["unit_id"] not in ids]


def passage_spans(unit, req, *, continuation=False, reference=False):
    """Select spans with explicit facts of the requested type, in owned context."""
    raw = unit["text"]
    end = min(unit.get("usable_end", len(raw)), len(raw))
    if req.universal or has(REFERENCE_ONLY, raw):
        return []
    if req.feature == "@discovery":
        return discovery_spans(unit, req)
    if continuation and req.feature == "@following":
        # Generic layout continuation can contain icon-dependent commands.
        # The explicitly named capability starts at its own sentence.
        named = re.search(r"\bAdaptive cruise control with\b", raw, re.I)
        if named:
            start = named.start()
        else:
            return []
    else:
        start = 0
    if req.feature and not req.feature.startswith("@"):
        label = re.search(r"(?:^|(?<=[.!?])\s+)" + re.escape(req.feature) + r"\s*:", raw, re.I)
        if label:
            start = label.start()
            next_label = re.search(r"[.!?]\s+([A-Z][A-Za-z -]{2,45}):", raw[label.end():end])
            if next_label:
                end = label.end() + next_label.start(1)
    if req.intent == "warranty":
        return [(a, b) for a, b in sentence_spans(raw, start, end)
                if has(r"\bwarrant\w*\b", raw[a:b]) and has(MEASURES["duration"], raw[a:b])
                and (contains(raw[a:b], req.feature) or contains(unit["section"], req.feature))]
    spans = list(sentence_spans(raw, start, end))
    values = [raw[a:b].strip(" •●■*") for a,b in spans]
    section = unit["section"]
    if reference:
        return [span for span,t in zip(spans, values) if has(FAMILY.get(req.feature[1:], r"(?!)"), t)
                and has(r"\b(?:operating|operates?|not available|restricted|restart|resume)\b", t)
                and has(r"\b(?:when|while|if|until|requires?)\b", t)]
    kind = req.intent
    if kind == "response" and has(r"\b(?:ignor\w*|disregard\w*|(?:does|do) not respond|fails? to respond)\b", req.query) and has(r"\b(?:warnings?|alerts?|prompts?)\b", req.query):
        # Keep the complete documented outcome for this trigger. Related
        # cancellation or display text cannot substitute for the outcome.
        return [s for s,t in zip(spans,values)
                if t.endswith((".", "!", "?"))
                and has(r"\bif\b[^.!?]*\b(?:do(?:es)? not respond|fail\w* to respond|ignor\w*|disregard\w*)\b[^.!?]*\b(?:warnings?|alerts?|prompts?)\b",t)]
    if kind in {"apply", "release", "operation"}:
        if contains(section, "parking brake") or contains(req.feature, "parking brake"):
            apply = r"\b(?:to apply the (?:parking )?brake|applying the parking brake)\b"
            release = r"\b(?:to release the (?:electric )?(?:parking )?brake|manually releasing the parking brake|release the electric parking brake)\b"
            if kind == "release" and not has(release, section + " " + raw):
                return []
            if kind == "apply" and not has(apply, section + " " + raw):
                return []
            if has(release, section) or has(apply, section):
                return spans
            start_at = next((i for i,t in enumerate(values)
                             if has(release if kind == "release" else apply, t)), None)
            if start_at is None:
                return []
            return [span for span,t in zip(spans[:start_at+1], values[:start_at+1])
                    if span == spans[start_at] or has(r"\b(?:switch is|ignition|stationary)\b", t)]
        selected = [s for s,t in zip(spans,values) if has(r"\b(?:press|pull|select|switch|turn|hold|open|close|move|lift)\b", t)
                    and (kind == "operation" or has(OPERATION[kind],t))]
        return spans if selected and not has(r"\b(?:unrelated|table of contents)\b", section) else []
    if kind in MEASURES:
        return [s for s,t in zip(spans,values) if has(MEASURES[kind],t)]
    if kind == "cancellation":
        if not has(r"\b(?:driving operations|pedal|steering wheel)\b", section):
            return [s for s,t in zip(spans,values) if has(CANCEL,t) or has(r"\bautomatically be restored\b",t)]
        return []
    if kind == "cancellation_prerequisites":
        return spans if has(r"\boperating conditions\b", section+" "+raw[:120]) and not has(CANCEL, raw[:120]) else []
    if kind == "cancellation_override":
        if has(r"\b(?:accelerator pedal|brake pedal|steering wheel|driving operations)\b", section+" "+raw[:120]) and has(CANCEL,raw):
            return spans
        return []
    if kind == "condition":
        if has(r"\b(?:prerequisites?|operating conditions|available when|temporarily deactivate when|how to activate)\b", section):
            return spans
        return [s for s,t in zip(spans,values) if has(CONDITION,t) and not t.startswith("To activate")]
    if kind == "responsibility":
        chosen = {i for i,t in enumerate(values) if has(DUTY,t)}
        for i in list(chosen):
            if i and has(r"^(?:In this case|The driver must operate)\b",values[i]) and has(
                    r"\b(?:message|warning|indicates|status|necessary)\b",values[i-1]):
                chosen.add(i-1)
        return [span for i,span in enumerate(spans) if i in chosen]
    if kind == "location":
        return [s for s,t in zip(spans,values) if has(r"\b(?:located|on the|under the|behind the|inside)\b",t)]
    if kind in {"count","purpose"}:
        return [s for s,t in zip(spans,values) if has(r"\b(?:\d+|one|two|three|four|five)\b" if kind=="count"
                                                     else r"\b(?:helps?|designed to|in order to)\b",t)]
    selected = []
    if req.feature.startswith("@overview") and not has(
            r"\b(?:maintain\w*|keep\w*|steer\w*|decelerat\w*|accelerat\w*|"
            r"provid\w*|assist\w*|warn\w*|alert\w*|operat\w*|brak\w*)\b", raw):
        return []
    if req.feature.startswith("@overview") and has(
            r"^\W*(?:when a warning|if (?:the system determines that the steering wheel|no operations)|"
            r"situations|temporary cancel|operating conditions|before using|hands off|for safe use)", raw):
        return []
    if has(r"\b(?:available when|temporarily deactivate when|prerequisites?)\b", section):
        return spans
    if has(r"\bdeactivated in the settings\b", section):
        note = re.search(r"\*Note:\s*([^.!?]+[.!?])",raw[:end],re.I)
        return [note.span(1)] if note else []
    # The numbered note marker can prevent the existing sentence splitter
    # from separating a complete quantity from a trailing truncated setting.
    boundary = re.search(r"\.\*\s+The feature is on by default\b", raw[:end], re.I)
    if boundary:
        end = boundary.start() + 1
        spans = list(sentence_spans(raw, start, end))
        values = [raw[a:b].strip(" •●■*") for a,b in spans]
    for span, value in zip(spans, values):
        if not value or has(r"^(?:Apps Menu|The feature is on by default|To (?:activate|deactivate|switch|turn|set|use)|Press |Accelerate to|An indicator|From the controls menu)", value):
            continue
        if req.feature.startswith("@overview") and has(
                r"^(?:To perform|The feature can be (?:deactivated|enabled)|The system will automatically reactivate)\b", value):
            continue
        if has(REFERENCE_ONLY, value) or has(r"^(?:[A-Z](?:Set|Status|Desired|Upcoming|Speed|Current|Vehicle|Lane))", value):
            continue
        if has(INSTRUCTION,value) or has(r"^\d+[.)]\s", value):
            continue
        if req.relationship.startswith("compare") and has(r"\b(?:steering wheel icon|the set speed appears)\b",value):
            continue
        if req.relationship.startswith("compare") and has(r"^(?:You can toggle|The feature can be deactivated by pressing)\b",value):
            continue
        if req.feature.startswith("@overview") and has(r"^You can switch the system on or off by pressing\b",value):
            continue
        if has(r"^To (?:cancel|resume|change)|^to cancel|^NOTE: The set speed",value):
            continue
        if has(r"^[A-Z](?:Set|Status|Desired|Upcoming)\b",value):
            continue
        if not value.endswith((".", "!", "?", "*")) and span == spans[-1] and not has(QUALIFIER,value):
            continue
        selected.append(span)
    return selected


def prepare(requirement, evidence, owned, continued, references):
    facts = []
    ownership = {u["unit_id"] for u in owned}
    links = {u["unit_id"] for u in continued}
    reference_ids = {u["unit_id"] for u in references}
    for source_id, unit in evidence.items():
        uid = unit["unit_id"]
        if uid not in ownership | links | reference_ids:
            continue
        reference = uid in reference_ids
        if reference and ownership:
            continue
        spans = passage_spans(unit, requirement, continuation=uid in links, reference=reference)
        if not spans:
            continue
        text = display_text(unit["text"], spans)
        heading = unit["section"].rsplit(" / ", 1)[-1]
        if has(r"\b(?:available when|temporarily deactivate when|prerequisites?|how to activate)\b", heading):
            text = heading.rstrip(":") + ": " + text
        text = MENU_PATH.sub("",text).strip()
        text = re.sub(r"(?::\s*|\s+)Apps Menu\s*>[^.]*\.", ".", text, flags=re.I)
        text = re.sub(r"\)alerts\b", ") alerts", text)
        text = re.sub(r"\bThedistance\b", "The distance", text)
        text = re.sub(r"(?<=[.!?])\*(?=\s|$)", "", text)
        text = re.sub(r"\s+by pressing the gap control[^.]*\.", ".", text, flags=re.I)
        if requirement.feature.startswith("@overview"):
            text = re.sub(r"\bcan (?:simply )?press (?:the )?[“\"][^”\"]+[”\"] button"
                          r"(?: on the steering wheel)? to (?=[a-z])", "can ", text, flags=re.I)
        if not text:
            continue
        feature = requirement.feature if not requirement.feature.startswith("@") else ""
        if not feature:
            sections = unit["section"].split(" / ")
            if requirement.feature.startswith("@overview"):
                group = overview_dimension(unit)
                section = next((part for part in reversed(sections)
                                if has(OVERVIEW.get(group, r"(?!)"), part)
                                and not has(r"^(?:how|what|when|switching)\b", part)), "")
                if group == "following" and not section:
                    section = sections[-1]
                section = section.strip(" .:*")
            else:
                section = sections[-1].strip(" .*")
            feature = re.sub(r"^\d+\s+", "", section) if uid not in links else ""
        facts.append(dict(text=text, manual_id=unit["manual_id"], source_ids=[source_id],
                          source_spans=spans, pdf_pages=unit["pdf_pages"],
                          feature=feature,
                          dimension="reference" if reference else
                                    (overview_dimension(unit) or "documented") if requirement.feature.startswith("@overview") else
                                    requirement.feature[1:] if requirement.feature.startswith("@") else "documented",
                          requirement_id=requirement.id, reference=reference))
    return facts
