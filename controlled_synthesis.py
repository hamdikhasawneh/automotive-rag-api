"""Source-owned fact preparation, plan validation and deterministic composition."""

import json
import re

from answer_support import SAFETY, answer_type, has, sentence_spans
from evidence_preparation import INSTRUCTION, MENU_PATH, PROCEDURE, prepare_comparison
from grounding import quantity_supported, universal_scope_supported


DIMENSIONS = {
    "following": ("Speed and following distance", r"\badaptive cruise control\b", r"^distance control\b"),
    "traffic": ("Traffic jam assistance", r"(?!)", r""),
    "assisted": ("Coordinated driving assistance", r"(?!)", r""),
    "lane_change": ("Lane change assistance", r"(?!)", r""),
    "lane": ("Lane keeping", r"\blane keeping (?:assistant|system|aid)\b", r"^lane keeping\b"),
    "limits": ("Speed limit handling", r"\bspeed limit assistant\b", r"^speed limit assistant\b"),
    "collision": ("Collision response", r"\b(?:pre-collision assist|forward collision warning|automatic emergency braking)\b", r""),
}
PLAN_PROMPT = (
    "Order the supplied fact IDs to answer the question. Keep IDs in each dimension contiguous "
    "and put shared dimensions first when relevant. Include each ID exactly once. "
    'Return only {"order":["F1", "..."]}, with the actual IDs.'
)


def broad_comparison(question, route):
    return (len(route["manual_ids"]) > 1 and route["comparison"]
            and answer_type(question) == "description" and not has(PROCEDURE, question)
            and has(r"\b(?:driver assistance|driving assistance|driver aids|safety features)\b", question))


def dimension(unit):
    section = unit["section"].split(" / ", 1)[0]
    text = unit["text"].strip()
    if " / " in unit["section"] or unit.get("issues"):
        return None
    for name, (_, heading, lead) in DIMENSIONS.items():
        if (has(heading, section) and (not lead or has(lead, text)
                                      or name == "following" or (name == "lane" and has(r"^when\b", text)))
                or lead and name == "following" and has(lead, text)):
            return name
    return None


def comparison_targets(question):
    match = re.search(r"\bdifference between (.+?)\s+and\s+(.+?)(?:\s+(?:in|on|for)\s+the\b|[?.!]|$)", question, re.I)
    if not match:
        return ()
    return tuple(part.strip() for part in match.groups())


def contains_target(text, target):
    words = re.findall(r"\w+", target.casefold())
    return bool(words and has(r"\b" + r"[\s-]+".join(map(re.escape, words)) + r"\b", text))


def narrow_comparison_facts(question, evidence, owners):
    targets = comparison_targets(question)
    if not targets or len(owners) != 1:
        return []
    for source_id, unit in evidence.items():
        if (unit["manual_id"] not in owners or unit.get("issues")
                or not all(contains_target(unit["text"], target) for target in targets)):
            continue
        # Each explicitly requested labelled function owns its full contiguous
        # definition, including any negation or attached conditional.
        raw = unit["text"]
        labels = [re.search(r"\b" + re.escape(target) + r"\s*:", raw, re.I) for target in targets]
        if not all(labels) or not all(unit.get("pdf_pages", [])):
            continue
        offsets = sorted(match.start() for match in labels)
        context = re.match(r"If (.+?),\s+the system\b", raw[:offsets[0]], re.I)
        claims = []
        for start, end in zip(offsets, offsets[1:] + [len(raw)]):
            text = raw[start:end].strip()
            feature = text.split(":", 1)[0]
            claims.append(dict(manual_id=unit["manual_id"], source_ids=[source_id],
                               source_spans=[(start, end)], text=text, feature=feature,
                               dimension="comparison", context=context[1] if context else ""))
        return claims
    return []


def profile_facts(question, route, evidence, categories):
    claims = []
    for source_id, kind in categories.items():
        unit = evidence[source_id]
        raw = unit["text"]
        cleaned = []
        spans = []
        for start, end in sentence_spans(raw, 0, min(unit.get("usable_end", len(raw)), len(raw))):
            text = raw[start:end].strip().lstrip("*").strip()
            if not text:
                continue
            if (has(INSTRUCTION, text) or has(r"^(?:To set a cruise speed|to cancel|Accelerate to|An indicator|Refer to|The feature is on by default)", text)) and not has(SAFETY, text):
                continue
            trimmed = MENU_PATH.sub("", text).strip()
            text = trimmed + "." if trimmed and trimmed != text and trimmed[-1] not in ".!?" else trimmed
            text = re.sub(r"\s+by pressing the gap controls[^.]*\.?$", ".", text, flags=re.I)
            text = re.sub(
                r"\bcan (?:simply )?press (?:the )?[“\"][^”\"]+[”\"] button"
                r"(?: on the steering wheel)? to (?=[a-z])",
                "can ", text, flags=re.I,
            )
            text = re.sub(r"\bAdjust (manually|automatically)\s+(?=[A-Z][a-z])",
                          lambda m: m[1].capitalize() + ": ", text)
            text = re.sub(r"(?<=[.!?])\*$", "", text)
            if text:
                cleaned.append(text)
                spans.append((start, end))
        text = " ".join(dict.fromkeys(cleaned))
        text = re.sub(r":\s*[•●]\s*", ": ", text)
        text = re.sub(r"\s*[•●]\s*", "; ", text)
        text = re.sub(r"\bThedistance\b", "The distance", text)
        text = re.sub(r"\)alerts\b", ") alerts", text)
        text = re.sub(r"\.\*\s+The feature is on by default[^.]*$", ".", text, flags=re.I)
        if text and text[-1] not in ".!?":
            text += "."
        source_ids = [source_id]
        if "* " in raw or re.search(r"\.\*\s", raw):
            heading = unit["section"].split(" / ", 1)[0]
            notes = [(key, other) for key, other in evidence.items()
                     if other["manual_id"] == unit["manual_id"]
                     and other["pdf_pages"] == unit["pdf_pages"]
                     and other["section"].split(" / ", 1)[0] == heading
                     and has(r"\*Note:", other["text"])]
            for key, other in notes:
                note = re.search(r"\*Note:\s*([^.!?]+[.!?])", other["text"], re.I)
                if note:
                    text += " " + note[1]
                    source_ids.append(key)
        if text and unit.get("pdf_pages") and universal_scope_supported(question, text, unit["section"]) and quantity_supported(question, text, unit["section"]):
            heading = unit["section"].split(" / ", 1)[0]
            heading = re.sub(r"^\d+\s+", "", heading).rstrip(".* ")
            # Extract feature name from the cleaned text (first "Feature: description" pattern)
            feature_match = re.match(r"^([A-Z][a-zA-Z\s]+?)\s*:", text)
            if feature_match:
                feature = feature_match[1].strip()
            else:
                feature = heading.title() if heading.isupper() else heading
            claims.append(dict(text=text, manual_id=unit["manual_id"], source_ids=source_ids,
                               source_spans=spans, dimension=kind, feature=feature))
    return claims


def make_facts(question, route, claims, evidence):
    prepared = prepare_comparison(question, route, claims, evidence)
    return {
        f"F{index}": dict(claim, dimension=claim.get("dimension", "documented"))
        for index, claim in enumerate(prepared, 1)
    }


def default_plan(facts):
    groups = {}
    for fact_id, fact in facts.items():
        groups.setdefault(fact["dimension"], []).append(fact_id)
    return [
        {"dimension": name, "relationship": relationship(facts, ids), "fact_ids": ids}
        for name, ids in groups.items()
    ]


def relationship(facts, ids):
    return "shared_topic" if len({facts[key]["manual_id"] for key in ids}) > 1 else "documented"


def validate_plan(raw, facts):
    plan = json.loads(raw)
    if not isinstance(plan, dict) or set(plan) != {"order"} or not isinstance(plan["order"], list):
        raise ValueError("The planner did not return a fact order.")
    ids = plan["order"]
    if any(not isinstance(key, str) for key in ids) or len(ids) != len(facts) or set(ids) != set(facts):
        raise ValueError("The plan contains unknown, duplicate, or missing fact IDs.")
    # Order each dimension by its first occurrence and keep the relative
    # order of its facts. The model cannot split or relabel a group.
    return default_plan({key: facts[key] for key in ids})


def plan_schema(facts):
    return {"type": "object", "required": ["order"], "additionalProperties": False, "properties": {
        "order": {"type": "array", "minItems": len(facts), "maxItems": len(facts),
                  "items": {"type": "string", "enum": list(facts)}}
    }}


def format_direct(text, kind):
    if kind == "action":
        introduction, separator, body = text.partition(": ")
        if separator and has(r"^To\b", introduction):
            actions = r"(?:press|select|switch|tap|turn|hold|release|pull|push|choose|enter)\b"
            parts = re.split(
                r"(?<=\.)(?<!\d\.)\s+(?=(?:\d+[.)]\s+)?(?:" + actions + r"|refer\b|see\b))",
                body, flags=re.I,
            )
            steps, notes = [], []
            for part in parts:
                number = re.match(r"^(\d+)[.)]\s+", part)
                if number and int(number[1]) != len(steps) + 1:
                    return text
                action = part[number.end():] if number else part
                if has(r"^" + actions, action) and not notes:
                    steps.append(action)
                elif not number and has(r"^(?:refer|see)\b", action):
                    notes.append(action)
                else:
                    return text
            if len(steps) > 1:
                lines = "\n".join(f"{index}. {step}" for index, step in enumerate(steps, 1))
                return "\n\n".join([introduction + ":", lines, *notes])
    if kind in {"speed", "count", "distance", "duration", "price", "torque"}:
        text = re.sub(r";\s+(?=[A-Z][a-z])", ". ", text)
        text = re.sub(r"\)(?=\s+[A-Z][a-z]*\s)", ").", text)
        if text and text[-1] not in ".!?":
            text += "."
    return text


def presentation_groups(plan, facts, evidence):
    """Place an owner-linked continuation beside its documented feature."""
    shown = {}
    for group in plan:
        for key in group["fact_ids"]:
            fact = facts[key]
            shown[key] = dict(fact, dimension=group["dimension"])
    for key, fact in shown.items():
        if fact["dimension"] != "documented" or fact.get("feature") or not fact.get("requirement_id"):
            continue
        source = [evidence[s] for s in fact["source_ids"]]
        candidates = set()
        for other in shown.values():
            feature = other.get("feature")
            if (other["dimension"] not in DIMENSIONS or not feature
                    or other["manual_id"] != fact["manual_id"]
                    or other.get("requirement_id") != fact["requirement_id"]):
                continue
            name = re.escape(feature)
            # An explicit same-page reference is needed. Generic pronouns
            # and similar wording alone cannot move a passage.
            if any(set(u["pdf_pages"]) & set(other["pdf_pages"])
                   and has(r"\b" + name + r"\b", u["section"] + " " + u["text"])
                   for u in source):
                candidates.add((other["dimension"], feature))
        if len(candidates) == 1:
            fact["dimension"], fact["feature"] = next(iter(candidates))
    return default_plan(shown), shown


def comparison_overview(plan, facts, manuals):
    topics = [("following-distance control" if g["dimension"] == "following" else DIMENSIONS[g["dimension"]][0].lower(),
               {facts[k]["manual_id"] for k in g["fact_ids"]})
              for g in plan if g["dimension"] in DIMENSIONS]
    owners = {f["manual_id"] for f in facts.values() if not f.get("reference")}
    if len(owners) < 2:
        return ""
    shared = [topic for topic, covered in topics if covered == owners]
    specific = [(topic, manuals[next(iter(covered))]["vehicle"]) for topic, covered in topics
                if len(covered) == 1]
    overview = []
    if shared:
        joined = shared[0] if len(shared) == 1 else ", ".join(shared[:-1]) + " and " + shared[-1]
        overview.append(("Both guides" if len(owners) == 2 else "The compared guides")
                        + " describe assistance with " + joined + ".")
    if shared and specific:
        details = [f"{topic} for {vehicle}" for topic, vehicle in specific]
        detail = details[0] if len(details) == 1 else ", ".join(details[:-1]) + " and " + details[-1]
        overview.append("The cited passages also describe " + detail + ".")
    return " ".join(overview)


def compact_comparison(text):
    """Shorten recurring phrasing without changing conditions or modality."""
    text = re.sub(r"\bselect from one of\b", "choose from", text, flags=re.I)
    text = re.sub(r"\bbetween your vehicle and the vehicle in front of you\b", "to the vehicle ahead", text, flags=re.I)
    text = re.sub(r"\bcan be changed in the settings between\b", "can be set to one of", text, flags=re.I)
    text = re.sub(r"\band automatic adaption of the distance depending on\b",
                  "or adjusted automatically depending on", text, flags=re.I)
    text = re.sub(
        r"\bThe vehicle can also adapt the speed to the navigation route\. "
        r"Instances where the speed will be reduced include: ",
        "The vehicle can also adapt speed to the navigation route, reducing speed at points such as ",
        text, flags=re.I,
    )
    text = re.sub(r"\bpoints such as ([A-Z])", lambda m: "points such as " + m[1].lower(), text)
    text = re.sub(r";\s+(Before|In front of)\b", lambda m: "; " + m[1].lower(), text)
    if has(r"allows you to automatically or manually adopt the new speed limit as your new set speed", text):
        # The opening sentence already documents manual adjustment and
        # its trigger. Keep the separate automatic operating condition.
        text = re.sub(r"\b[^.!?]+ offers two modes to adopt new speed limits: Adjust manually "
                      r"When a new speed limit is recognized, the driver can adjust the set speed\. "
                      r"Adjust automatically\s+", " ", text)
    text = re.sub(r"\bAdjust manually\s+(?=When\b)", "Manually: ", text)
    text = re.sub(r"\bAdjust automatically\s+(?=The system\b)", "Automatically: ", text)
    text = re.sub(r"\bdepending on the feature operation mode you select, the system provides\b",
                  "Depending on the selected mode, it provides", text, flags=re.I)
    text = re.sub(r"\bthe system is designed to provide three levels of functionality:",
                  "the system is designed to provide three levels of assistance:", text)
    text = re.sub(
        r"\bWhen you switch the system on and the system detects (.+?) is likely to occur, the system ",
        r"When switched on, if the system detects that \1 is likely, it ",
        text, flags=re.I,
    )
    # Shorten handbook pointers, while retaining the explicit limitation notice.
    text = re.sub(r"Refer to the [^.]+ chapter (?:in|of) your Owner[’']s Manual "
                  r"for (?:safety information, more details and limitations|system operation and limitations)\.",
                  "See the Owner’s Manual for limitations.", text, flags=re.I)
    text = " ".join(text.split())
    return text if not text or text[-1] in ".!?" else text + "."


EQUIPMENT_NOTE = r"\s*\(?\bif equipped\b\)?\.?\s*$"


def source_position(fact, evidence):
    units = [evidence[s] for s in fact["source_ids"] if s in evidence]
    order = min((u["order"] for u in units if "order" in u), default=float("inf"))
    page = min(fact.get("pdf_pages") or [0])
    span = min((s[0] for s in fact.get("source_spans") or []), default=0)
    return order, page, span


def compose(plan, facts, manuals, evidence, *, overview_enabled=True):
    lines, citations = [], []
    vehicles = len({fact["manual_id"] for fact in facts.values()}) > 1
    plan, shown = presentation_groups(plan, facts, evidence)
    overview = comparison_overview(plan, shown, manuals) if overview_enabled else ""
    if overview:
        lines.append(overview)
    for group in plan:
        heading = "Documented context" if group["dimension"] == "reference" else DIMENSIONS.get(group["dimension"], ("", ""))[0]
        if heading:
            prefix = "Shared capability · " if group["relationship"] == "shared_topic" else ""
            lines.append(f"**{prefix}{heading}**")
        statements = []
        context = next((facts[key].get("context") for key in group["fact_ids"] if facts[key].get("context")), None)
        if context:
            statements.append(f"**Situation described:** {context}.")
        last_owner_feature = None
        last_citation = None
        last_text = ""
        ids = group["fact_ids"]
        owners = list(dict.fromkeys(shown[key]["manual_id"] for key in ids))
        # Keep each owner's facts in document reading order.
        ids = [key for owner in owners for key in sorted(
            (key for key in ids if shown[key]["manual_id"] == owner),
            key=lambda key: source_position(shown[key], evidence))]
        qualified = {(shown[key]["manual_id"], shown[key].get("feature")) for key in ids
                     if has(EQUIPMENT_NOTE, shown[key]["text"])}
        for key in ids:
            fact = shown[key]
            manual = manuals[fact["manual_id"]]
            pages = fact["pdf_pages"]
            if not pages or any(evidence[s]["manual_id"] != fact["manual_id"] for s in fact["source_ids"]):
                raise ValueError("A validated fact lacks matching source ownership or pages.")
            page_label = "p." if len(pages) == 1 else "pp."
            citation = f"{manual['name']}, PDF {page_label} {', '.join(map(str, pages))}"
            feature = fact.get("feature")
            text = compact_comparison(fact["text"]) if vehicles and group["dimension"] in DIMENSIONS else fact["text"]
            labels = [manual["vehicle"]] if vehicles else []
            if feature and has(r"^" + re.escape(feature) + r"\s*:", text):
                text = re.sub(r"^" + re.escape(feature) + r"\s*:\s*", "", text, count=1, flags=re.I)
            if feature and not has(r"^" + re.escape(feature) + r"\b", text):
                labels.append(feature)
            owner_feature = (fact["manual_id"], feature)
            # An equipment qualifier belongs to the feature, stated once.
            text = re.sub(EQUIPMENT_NOTE, "", text, flags=re.I).strip() or text
            if owner_feature in qualified and owner_feature != last_owner_feature:
                if labels:
                    labels[-1] += " (if equipped)"
                else:
                    text += " If equipped."
            label = f"**{' — '.join(labels)}:** " if labels else ""
            statement = f"{text} [{citation}]"
            if vehicles and owner_feature == last_owner_feature:
                # When both behaviors have just been defined, the combined
                # mode needs the relationship and its condition only.
                if has(r"\bAlert Mode\b",last_text) and has(r"\bAid Mode\b",last_text):
                    text = re.sub(
                        r"\bThe system can also provide both warning \(vibrating the steering wheel\) "
                        r"and steering assistance \(gently steering your vehicle back into the lane\) "
                        r"while ([^.]+) is selected\.",
                        r"The system can provide both while \1 is selected.", text)
                if citation == last_citation:
                    suffix = f" [{citation}]"
                    statements[-1] = statements[-1].removesuffix(suffix) + " " + text + suffix
                else:
                    statements[-1] += " " + text + f" [{citation}]"
            else:
                statements.append(label + statement)
            last_owner_feature = owner_feature
            last_citation, last_text = citation, text
            for source_id in fact["source_ids"]:
                unit = evidence[source_id]
                citations.append(dict(manual_id=fact["manual_id"], manual_name=manual["name"], source_id=source_id,
                                      unit_id=unit["unit_id"], pdf_pages=unit["pdf_pages"], claim=fact["text"]))
        lines.extend(statements)
    return "\n\n".join(lines), citations
