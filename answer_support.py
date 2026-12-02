"""Validate the requested relation in model-selected, source-owned spans."""
import re

NUM = r"(?:\d+(?:[.,]\d+)*|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|sixty|hundred)"
MEASURES = {
    "price": r"(?:[$£€]\s*\d[\d.,]*|\b(?:USD|EUR|GBP)\s*\d[\d.,]*|\b"+NUM+r"\s*(?:dollars?|euros?|pounds sterling|USD|EUR|GBP)\b|\b(?:free of charge|at no (?:cost|charge)|costs? nothing)\b)",
    "duration": r"\b"+NUM+r"[\s-]*(?:milliseconds?|seconds?|minutes?|hours?|days?|months?|years?)\b",
    "distance": r"\b"+NUM+r"[\s-]*(?:miles?|mi|kilomet(?:er|re)s?|km|met(?:er|re)s?|m|ft|feet|inch(?:es)?)\b(?!\s*(?:/|per)\s*(?:h|hour))",
    "speed": r"\b"+NUM+r"\s*(?:mph|km/h|kph|miles per hour)\b",
    "torque": r"\b"+NUM+r"\s*(?:lb(?:\.?\s*|-)?ft|n[·. ]?m|newton[ -]?meters?)\b",
}
ACTION=r"\b(?:press|pull|push|touch|select|tap|hold|turn|switch|move|lift|grip|release|open|close|insert|place|remove|drive|engage|apply|use|set|choose|enter|depress|connect|disconnect|clean|wipe|slide|rotate|carry|adjust|check|lock|unlock|install|fold|fasten)\b"
CONDITION=r"\b(?:when|while|only (?:if|on|during|with)|before|provided|requires?|must|available|prerequisites?|conditions?|unless|during|if|above|below)\b"
LOCATION=r"\b(?:located|situated|found|stored|mounted|positioned|printed|kept|underneath|beneath|behind|under|beside|next to|to the (?:left|right) of|in front of|attached to|inside)\b|\b(?:in|on|at|near)\s+(?:the |your |a |each )?(?:front|rear|center|centre|glove|dashboard|steering|screen|door|console|panel|handle|trunk|vehicle|driver|passenger|touchscreen|instrument|wallet|compartment|armrest|left|right|side|back|base|bottom|top)\b"
SAFETY=r"\b(?:warning|caution|do not|never|only (?:if|when|during)|must (?:not|be)|if equipped|depending on (?:your |the )?(?:vehicle|equipment))\b"
CAPTION=re.compile(
    r"(?<=[.!?])\s+(?:"
    r"Front\s+[^\n.!?]+?\s+Rear\s+[^\n.!?]+"
    r"|Left\s+[^\n.!?]+?\s+Right\s+[^\n.!?]+"
    r")\s*$"
)
NOISE=set("the and for from your does with how what which where according guide manual provided supplied exact replacement cost costs price much long take many maximum minimum specified value guaranteed guarantee seconds minutes hours miles there would should before after when must true available conditions prerequisites compare owner system vehicle toyota bmw ford bronco cayenne porsche mach land cruiser what that then each does areas amount total can could need number range distance".split())


def has(pattern,text):
    return bool(re.search(pattern,text,re.I))


def terms(text):
    return {w.rstrip("s") for w in re.findall("[a-z]{3,}",text.lower()) if w not in NOISE}


def answer_type(part):
    q=part.lower()
    if has(r"\b(price|cost|costs|charge for|how much.*(?:pay|money|purchase|charge to))\b",q):return "price"
    if has(r"\b(?:torque|tightening specification|how much.*(?:tighten|torque))\b",q):return "torque"
    if has(r"\b(?:how long|how (?:much|many) (?:time|seconds?|minutes?|hours?|days?|years?)|time (?:interval|limit)|duration)\b",q):return "duration"
    if has(r"\b(?:how far|how many (?:miles|kilomet\w+|feet|meters)|driving range|(?:stopping|maximum|minimum) distance)\b",q):return "distance"
    if has(r"\b(?:what speed|how fast|speed (?:limit|threshold)|at which speed|(?:maximum|minimum|operating)\s+(?:\w+\s+){0,3}speed)\b",q):return "speed"
    if has(r"\b(?:how many|number of)\s+",q):return "count"
    if has(r"\bwhere\b",q):return "location"
    if has(r"\b(?:prerequisites?|requirements?|conditions?)\b|^(?:compare )?when\b",q):return "condition"
    if has(r"\b(?:what purpose|why|stated reason)\b",q):return "purpose"
    if has(r"\b(?:how (?:do|can|should|would) (?:i|you|we)|steps?|procedure)\b",q):return "action"
    return "description"


def named_feature(question, section):
    heading = " ".join(re.findall(r"\w+", section.split(" / ", 1)[0].casefold()))
    query = " ".join(re.findall(r"\w+", question.casefold()))
    return len(heading.split()) >= 2 and f" {heading} " in f" {query} "


def typed(sentence, kind, part, section, context):
    if kind=="torque":
        if not has(MEASURES["torque"],sentence):
            return False
        for noun in re.findall(r"\b(?:fender|flare|door|wheel|bolt|panel|clamp|lug)\b",part,re.I):
            if not re.search(r"\b"+re.escape(noun)+r"\w*\b",sentence,re.I):
                return False
        return True
    if kind in MEASURES:
        if not has(MEASURES[kind],sentence):return False
        if kind=="speed":
            bounds = (
                (r"\bmaximum\b", r"\b(?:maximum|up to|no more than|at most|not exceed)\b"),
                (r"\bminimum\b", r"\b(?:minimum|at least|no less than|or above|or higher)\b"),
            )
            if any(has(intent, part) and not has(marker, section+" "+sentence)
                   for intent, marker in bounds):
                return False
        subject=terms(part)
        if subject and not subject & terms(sentence+" "+section):
            if not terms(context) & terms(section):return False
        if kind=="price":
            # A currency amount for another named item is not a price for
            # this item. Allow a subject supplied by a heading for terse prices.
            anchors=subject - set("part parts about sensor's specified replacing quoted list much charged purchase pay".split())
            if anchors and not anchors & terms(sentence):return bool(anchors & terms(section)) and not (terms(sentence)-{"fee","usd","eur","gbp","dollar","euro","charge","listed","unit"})
        return True
    if kind=="count":
        head=re.search(r"\b(?:how many|number of)\s+(?:different |separate )?([\w-]+)",part,re.I)
        if not head:return False
        noun=re.escape(head[1].lower().rstrip("s"))
        candidates=re.findall(r"[a-z]+",part.lower())
        candidates=[word for word in candidates if word not in NOISE and len(word)>=4]
        source_noun=None
        for candidate in reversed(candidates):
            if re.search(r"\b"+re.escape(candidate.rstrip("s"))+r"s?\b",sentence,re.I):
                source_noun=candidate.rstrip("s")
                break
        if source_noun:
            noun=re.escape(source_noun)
        if re.search(r"\b(?:slots|holes|near)\b",sentence,re.I) and re.search(r"\bclips?\b",noun,re.I):
            return False
        return bool(re.search(r"\b"+NUM+r"(?:[- ]+(?!(?:near|for|in|on|of|with|and|the)\b)[a-z-]+){0,3}[- ]+"+noun+r"(?:s|es)?\b",sentence,re.I)
                    or re.search(r"\b"+noun+r"s?\s*[:=]\s*"+NUM+r"\b",sentence,re.I))
    if kind=="location":return has(LOCATION,sentence)
    if kind=="action":
        obj=re.search(r"\b(?:open|close|remove|raise|lower|clean|replace)\s+(?:the |a |my |your )([\w-]+)",part,re.I)
        if obj and not has(r"\b"+re.escape(obj[1])+r"\w*\b",section+" "+sentence):
            return False
        return has(ACTION,sentence)
    if kind=="condition":
        subject=terms(part)
        overlap=subject & terms(sentence)
        if has(r"\bbroken\s+(?:a\s+)?white\s+line\b",part):
            if not has(r"\bbroken\s+(?:a\s+)?white\s+line\b",sentence):
                return False
        return len(overlap)>=2
    if kind=="purpose":return has(r"\b(?:helps? (?:to )?|in order to|to (?:reduce|save|prevent|avoid|maintain|allow|protect)|because|designed to)\b",sentence)
    return True


def sentence_spans(raw,left,right):
    # Preserve abbreviations, decimal numbers and numbered steps.
    start=left
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z■●•])|\s*(?=[●•])",raw[left:right]):
        end=left+m.start()
        if raw[start:end].strip() and not re.search(r"\b(?:e\.g|i\.e|approx|p|\d+)\.$",raw[start:end],re.I):
            segment_start=start
            clause_pattern=r"(?<!^)\s+(?=(?:To\s+(?:accept|decline|reject|unlock|lock|open|close|install|remove|enable|disable|start|stop|cancel)\b))"
            for clause in re.finditer(clause_pattern,raw[start:end],re.I):
                clause_end=start+clause.start()
                if raw[segment_start:clause_end].strip():
                    yield segment_start,clause_end
                segment_start=clause_end+clause.group().count(" ")
            if raw[segment_start:end].strip():
                yield segment_start,end
            start=left+m.end()
    if raw[start:right].strip():
        segment_start=start
        clause_pattern=r"(?<!^)\s+(?=(?:To\s+(?:accept|decline|reject|unlock|lock|open|close|install|remove|enable|disable|start|stop|cancel)\b))"
        for clause in re.finditer(clause_pattern,raw[start:right],re.I):
            clause_end=start+clause.start()
            if raw[segment_start:clause_end].strip():
                yield segment_start,clause_end
            segment_start=clause_end+clause.group().count(" ")
        if raw[segment_start:right].strip():
            yield segment_start,right


def align(part, block, unit, context):
    """Return offsets, never generated facts. Qwen selects the semantic topic;
    these checks veto incompatible answer types and retain attached restrictions."""
    raw=unit["text"]
    kind=answer_type(part)
    if part.lower().startswith("when ") and context.lower().startswith("compare "):
        shared=context.lower().split(" when ",1)[0]
        if shared!="compare" and answer_type(shared)=="description":
            kind="description"
    source=block["text"]
    if has(r"\bguarantee\w*",part) and (not has(r"\bguarantee[ds]?\b",source)
            or has(r"\b(?:not|no|never)\s+(?:a\s+)?guarantee|approximate|estimate",source)):
        return []
    spans=[]
    for left,right in block["spans"]:
        if not has(r"\b(?:diagram|caption|label)\b",part):
            tail=CAPTION.search(raw[left:right])
            if tail:right=left+tail.start()
        spans.extend(sentence_spans(raw,left,right))
    texts=[raw[a:b].strip() for a,b in spans]
    matches=[i for i,t in enumerate(texts) if typed(t,kind,part,block["section"],context)]
    if not matches:return []
    if kind=="action":
        requested_directions = []
        opposite_directions = []
        direction_pairs = (
            (r"\b(?:accept|acceptance)\b", r"\b(?:decline|reject|refuse)\b"),
            (r"\b(?:unlock|unlocked)\b", r"\b(?:lock|locked)\b"),
            (r"\b(?:enable|enable[d]?|activat(?:e|ed|ion))\b", r"\b(?:disable|disable[d]?|deactivat(?:e|ed|ion)|cancel)\b"),
            (r"\b(?:open|opened)\b", r"\b(?:close|closed)\b"),
            (r"\b(?:install|refit)\b", r"\b(?:remove|take off)\b"),
        )
        for first, second in direction_pairs:
            if has(first, part):
                requested_directions.append(first)
                opposite_directions.append(second)
            elif has(second, part):
                requested_directions.append(second)
                opposite_directions.append(first)
        both_directions_requested = bool(
            re.search(r"\b(?:accept.{0,30}(?:decline|reject)|decline.{0,30}accept|unlock.{0,30}lock|lock.{0,30}unlock|open.{0,30}close|close.{0,30}open|enable.{0,30}disable|disable.{0,30}enable|install.{0,30}remove|remove.{0,30}(?:install|refit)|refit.{0,30}remove)\b", part, re.I)
        )
        if opposite_directions and not both_directions_requested:
            matches=[i for i in matches if not any(has(direction,texts[i]) for direction in opposite_directions)
                     or any(has(direction,texts[i]) for direction in requested_directions)]
    if kind=="description":
        restriction_request = has(
            r"\b(?:what containers?|which containers?|must not|may not|not (?:allowed|permitted)|restrictions?|forbidden|prohibited)\b",
            part,
        )
        if restriction_request:
            restricted=[i for i,t in enumerate(texts)
                        if has(r"\b(?:only|never|must not|may not|not allowed|not permitted|forbidden|prohibited|overfull|do not)\b",t)]
            if restricted:
                matches=restricted
    if kind=="description":
        if has(r"\b(?:diagram|caption|label)s?\b",part):
            matches=list(range(len(texts)))
        # A narrowly requested attribute within a bulleted list can stand alone.
        # Use a distinctive part of the question besides the feature name.
        if "●" in source or "●" in raw:
            focus=terms(part)-terms(block["section"])
            scores=[len(focus & terms(t)) for t in texts]
            if max(scores,default=0)>=2 and scores.count(max(scores))==1 and not has(r"\b(?:all|every|list|conditions?|precautions?)\b",part):
                matches=[scores.index(max(scores))]
        if has(r"\b(?:confirm|indicat|signal)\w*",context):
            matches=[i for i in matches if not has(r"\bcan be (?:opened|closed) from\b",texts[i])]
        if has(r"\bwhat happens\b",part):
            # Ignore menu navigation for a requested outcome unless a menu was asked about.
            matches=[i for i in matches if not has(r"\b(?:then select|use the selections|on the touchscreen,? then)\b",texts[i])]
    if kind=="condition":
        if has(r"\b(?:prerequisite|requirements?)\b",block["section"]) and not has(
            r"\b(?:prerequisite|requirement|condition)s?\b",part
        ):
            return []
        matches=[i for i in matches if not has(r"^(?:To (?:perform|activate|change)|Press the|Select the)",texts[i])]
        if has(r"\bwhen\b",part):
            matches=[i for i in matches if not has(r"\beven (?:when|if)\b",texts[i]) and (not has(r"\bre(?:start|open|engage|activate)\w*\b",texts[i]) or has(r"\bre(?:start|open|engage|activate)\w*\b",part))]
    if not matches:return []
    if (unit.get("kind")=="table" or (kind=="action" and re.search(r"\b\d+[.)]\s",source))
            or (kind=="speed" and has(r"\b(?:prerequisites?|requirements?)\b",block["section"]))):
        return list(block["spans"])
    keep=set(matches)
    for i,t in enumerate(texts):
        if has(SAFETY,t) or has(r"^If equipped",t):
            keep.add(i)
        if (i+1 in matches or kind=="action") and has(r"^(?:When|Before|Provided|Unless|Ensure|Make sure)",t):keep.add(i)
        if kind=='condition' and has(r"\b(?:prerequisites?|requirements?)\b",block['section']):
            if not has(r"^To \w+|^Press |^Select ",t):keep.add(i)
        if kind=="location" and i in matches and i and has(r"^(?:It|They|This)\b",t):
            keep.add(i-1)
    return [spans[i] for i in sorted(keep)]
