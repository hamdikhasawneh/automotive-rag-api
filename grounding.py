"""Build selectable, owned excerpts. Offsets always refer to the ingested unit."""
import re
from answer_support import answer_type, named_feature


def requested_parts(question):
    current = question.split(" (previous user topic:")[0]
    return [s.strip(" ,?") for s in re.split(
        r",?\s+and\s+(?=(?:how|what|when|where|why|which|whether|should|does|do I|is it)\b)",
        current, flags=re.I) if s.strip(" ,?")]


def applicable_slots(parts, manuals):
    # Elliptical comparisons can ask one distinct subquestion per vehicle.
    # Only partition when every part names exactly one different vehicle.
    all_slots = {m["manual_id"]: list(range(len(parts))) for m in manuals}
    if len(parts)<2 or len(manuals)<2:
        return all_slots
    owners=[]
    for part in parts:
        matches=[m["manual_id"] for m in manuals if any(
            re.search(r"\b"+re.escape(alias)+r"\b",part,re.I)
            for alias in m.get("aliases",[]))]
        if len(matches)!=1:
            return all_slots
        owners.append(matches[0])
    if set(owners)!=set(all_slots):
        return all_slots
    return {doc:[i for i,owner in enumerate(owners) if owner==doc] for doc in all_slots}


def block_limit(part):
    return 2 if re.search(r"\b(and|both|steps|conditions|warnings|requirements|prerequisites|procedure|list)\b",part,re.I) else 1


def feature_conflict(question, section, available):
    # Only arbitrate between explicit acronym/expansion headings. Generic
    # headings carry no positive or negative feature identity.
    pattern=r"^([A-Z]{2,6})\s*\(([^)]+)\)"
    target=set()
    for b in available:
        m=re.match(pattern,b["section"])
        if m and any(re.search(r"\b"+re.escape(x)+r"\b",question,re.I) for x in m.groups()):
            target.add(m[1])
    m=re.match(pattern,section)
    return bool(target and m and m[1] not in target)


def answers_condition(part,block):
    if not re.search(r"^(?:compare\s+)?when\b",part,re.I):
        return False
    text=block["text"]
    return bool(re.search(r"\b(?:when|only during|provided|only if)\b",text,re.I)
                and len(topic_terms(part) & topic_terms(text))>=2)


def merge_spans(spans):
    out = []
    for a,b in sorted(set(map(tuple, spans))):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(b,out[-1][1]))
        else:
            out.append((a,b))
    return out


def display_text(raw, spans):
    text = " ".join(raw[a:b].strip() for a,b in merge_spans(spans))
    text = re.sub(r"(?<=\w)\s*[●•]\s*", "; ", text)
    text = re.sub(r"(?<=[.!?])\s*[●•]\s*", " ", text)
    return " ".join(re.sub(r"[■●▶•\uf06c]", " ", text).split())


def source_blocks(evidence, question=""):
    blocks = {}
    for src,u in evidence.items():
        raw = u["text"]
        if "unresolved_source_region" in u.get("issues", []):
            continue
        limit = u.get("usable_end", len(raw))
        equip = re.search(r"\bIf equipped[.]?\s*$", raw, re.I)
        if equip:
            limit = min(limit,equip.start())
        body = raw[:limit].rstrip()
        if not body:
            continue
        # Separate explicitly labelled operations, but never split their steps.
        labels = list(re.finditer(
            r"(?<!\S)(?:[A-Z][a-z]+ing|To)\s+[^.!?:]{1,58}:\s*",body))
        starts = sorted({0,*(m.start() for m in labels)})
        ends = starts[1:]+[len(body)]
        intro = (0,starts[1]) if len(starts)>1 and starts[0]==0 and re.search(
            r"\b(?:must|required|only if|before)\b",body[:starts[1]],re.I) else None
        pieces = []
        for a,b in zip(starts,ends):
            para = body[a:b]
            cuts = [a]
            if not (any(m.start()==a for m in labels) or u.get("kind")=="table"
                    or re.search(r"(?:^|\s)\d+[.)]\s",para)):
                # Keep warnings, conditional continuations, pronouns, outcomes,
                # and numbered procedures together. New primary actions start blocks.
                cuts += [a+m.end() for m in re.finditer(
                    r"(?<=[.!?])\s+(?=(?:Press (?:the |once |twice )|The engine restarts|"
                    r"The system automatically activates|The ignition remains|Depending on the vehicle|"
                    r"The feature can be enabled|See Owner|Refer to the)\b)",para)]
                if "●" in para and not re.search(r"(?:all|following) (?:of |conditions|steps)",para,re.I):
                    cuts += [a+m.start() for m in re.finditer(r"(?<=[.!?])\s*●",para)]
            cuts = sorted(set(cuts))
            for x,y in zip(cuts,cuts[1:]+[b]):
                spans = [(x,y)]
                if x>a and re.search(r"(?:^|[.!?]\s+)(?:Before|Only (?:when|if)|Warning:|Prerequisite:|Ensure|Make sure)\b[^.!?]*[.!?]\s*$",raw[a:x],re.I):
                    spans.insert(0,(a,x))
                if intro and a>=intro[1]:
                    spans.insert(0,intro)
                if equip:
                    spans.append(equip.span())
                if raw[x:y].strip():
                    pieces.append(spans)
        for i,spans in enumerate(pieces,1):
            blocks[f"{src}_{i}"] = dict(source_id=src,manual_id=u["manual_id"],
                section=u["section"],spans=spans,text=display_text(raw,spans))
    return blocks


def topic_terms(text):
    stop = set("the and are has its you your they them this that how for about any what which when where after before that this from does must should could for with into about can how many much long take wait any there their guide ford bmw bronco cayenne porsche toyota manual vehicle seconds minutes hours distance miles guaranteed guarantee maximum minimum".split())
    return {w.rstrip("s") for w in re.findall(r"[a-z]{3,}",text.lower()) if w not in stop}


def universal_scope_supported(question, text, section=""):
    universal = bool(re.search(
        r"\b(?:every\s+(?:model|vehicle|mach-e|bronco|bmw|porsche|toyota|cayenne|land cruiser|mustang)|"
        r"each\s+(?:model|vehicle|mach-e|bronco|bmw|porsche|toyota|cayenne|land cruiser|mustang)|"
        r"all models?|all vehicles?|"
        r"across (?:all|every)|universally|for (?:all|every) (?:model|vehicle))\b",
        question,
        re.I,
    ))
    if not universal:
        return True
    scope_text = section + " " + text
    if re.search(
        r"\b(?:factory[- ]set|personal code|wallet card|this (?:vehicle|model|mach-e)|vehicle[- ]specific)\b",
        scope_text,
        re.I,
    ) and not re.search(r"\b(?:applies to all|applies to every|for every|for all|universally)\b", scope_text, re.I):
        return False
    return bool(re.search(
        r"\b(?:all models?|all vehicles?|every (?:model|vehicle)|"
        r"universally|applies to (?:all|every)|for (?:all|every) (?:model|vehicle)|"
        r"across (?:all|every) (?:models?|vehicles?)|(?:for )?(?:every|each) [a-z0-9][a-z0-9 -]*)\b",
        scope_text,
        re.I,
    ))


def quantity_supported(question, text, section="", context=""):
    # For a requested numeric specification require its subject and unit in
    # the same sentence (or the subject in the source heading).
    dimensions = [
        (r"driving range|how far.*(?:charge|battery)",r"range|single.charge|travel",r"miles?|mi|km|kilomet(?:er|re)s?"),
        (r"torque|tightening specification",r"torque|tighten",r"lb[.]?[- ]?ft|n[·. ]?m"),
        (r"how many seconds|how long|time interval",r"time|within|wait|take|seconds?|minutes?|hours?",r"seconds?|minutes?|hours?"),
        (r"temperature in degrees",r"temperature|heat",r"degrees?|°\s*[fc]"),
    ]
    sentences = re.split(r"(?<=[.!?])\s+",text)
    guarantee = bool(re.search(r"\bguarantee\w*",question,re.I))
    if guarantee and not re.search(r"\bguarantee[ds]?\b",text,re.I):
        return False
    for intent,subject,units in dimensions:
        if not re.search(intent,question,re.I):
            continue
        numbers = r"\b(?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten)\s*"
        topics = topic_terms(context+" "+question)
        if not any((not topics or bool(topics & topic_terms(section+" "+s)))
                   and re.search(subject,section+" "+s,re.I)
                   and re.search(numbers+"(?:"+units+r")\b",s,re.I)
                   and not (guarantee and re.search(r"approximate|estimate|not guaranteed",s,re.I))
                   for s in sentences):
            return False
    return True


def materialize(selected,blocks,evidence,route):
    claims,errors=[],[]
    for doc in route["manual_ids"]:
        ids = selected.get(doc,[])
        if not isinstance(ids,list):
            ids=[None]
        by_source={}
        for key in dict.fromkeys(k if isinstance(k,str) else None for k in ids):
            block=blocks.get(key)
            u=evidence.get(block["source_id"]) if block else None
            if not u or doc!=block["manual_id"] or doc!=u["manual_id"]:
                errors.append(dict(manual_id=doc,reason="Invalid block ownership"))
                continue
            if not universal_scope_supported(route.get("query",""),block["text"],block["section"]):
                errors.append(dict(manual_id=doc,reason="Vehicle-specific evidence does not support a universal claim"))
                continue
            if not quantity_supported(route.get("query",""),block["text"],block["section"],route.get("context","")):
                errors.append(dict(manual_id=doc,reason="Requested quantity or guarantee lacks support"))
                continue
            by_source.setdefault(block["source_id"],[]).extend(block["spans"])
        for src,intervals in by_source.items():
            spans=merge_spans(intervals)
            claims.append(dict(text=display_text(evidence[src]["text"],spans),manual_id=doc,
                               source_ids=[src],source_spans=spans))
    return claims,errors


PAIRED_ACTIONS = (
    (r"remov(?:e|al|ing)|tak(?:e|ing) off",r"install(?:ation|ing)?|refit(?:ting)?"),
    (r"unlock(?:ing)?",r"lock(?:ing)?"),
    (r"open(?:ing)?",r"clos(?:e|ing)"),
    (r"activat(?:e|ing|ion)|enabl(?:e|ing)",r"deactivat(?:e|ing|ion)|disabl(?:e|ing)"),
)


def paired_instructions(ids,part,blocks,doc):
    """Recover a complementary labelled action only for the same source and object."""
    output=list(ids)
    paired_request = bool(re.search(
        r"\b(?:remove.{0,40}refit|refit.{0,40}remove|unlock.{0,40}lock|lock.{0,40}unlock|open.{0,40}close|close.{0,40}open|enable.{0,40}disable|disable.{0,40}enable|install.{0,40}remove|remove.{0,40}install|accept.{0,40}(?:decline|reject)|(?:decline|reject).{0,40}accept)\b",
        part,
        re.I,
    ))
    if paired_request:
        for key in list(ids):
            block=blocks.get(key) if isinstance(key,str) else None
            if not block or block["manual_id"]!=doc:
                continue
            selected_objects = re.findall(
                r"(?:To\s+)?(?:remove|install|refit|unlock|lock|open|close|enable|disable|accept|decline|reject)\s+(?:the\s+)?([^.!?:]{1,40})",
                block["text"],
                re.I,
            )
            for candidate,b in blocks.items():
                if b["source_id"]!=block["source_id"] or b["manual_id"]!=doc:
                    continue
                if candidate not in output:
                    candidate_objects=re.findall(
                        r"(?:To\s+)?(?:remove|install|refit|unlock|lock|open|close|enable|disable|accept|decline|reject)\s+(?:the\s+)?([^.!?:]{1,40})",
                        b["text"],
                        re.I,
                    )
                    if selected_objects and candidate_objects and any(
                        obj.casefold().strip()==cand.casefold().strip()
                        for obj in selected_objects for cand in candidate_objects
                    ):
                        output.append(candidate)
    for first,second in PAIRED_ACTIONS:
        patterns=[r"\b(?:"+term+r")\b" for term in (first,second)]
        if not all(re.search(p,part,re.I) for p in patterns):
            continue
        for key in ids:
            block=blocks.get(key) if isinstance(key,str) else None
            if not block or block["manual_id"]!=doc:
                continue
            for original,other in (patterns,patterns[::-1]):
                heading=r"(?:^|[.!?]\s+)(?:To\s+)?(?:the\s+)?"
                suffix=r"\s+(?:the\s+)?([^.!?:]{1,60}):"
                match=re.search(heading+original+suffix,block["text"],re.I)
                if not match:
                    continue
                obj=match[1].casefold()
                for candidate,b in blocks.items():
                    if b["source_id"]!=block["source_id"] or b["manual_id"]!=doc:
                        continue
                    m=re.search(heading+other+suffix,b["text"],re.I)
                    if m and m[1].casefold()==obj and candidate not in output:
                        output.append(candidate)
    return output


def evaluate_selection(selection,parts,blocks,evidence,route,aligner=None):
    blocks=dict(blocks)
    selected={doc:[] for doc in route["manual_ids"]}
    missing=[]
    errors=[]
    for doc in selected:
        for slot in route.get("slots",{}).get(doc,range(len(parts))):
            part=parts[slot]
            entries=selection.get(doc,{})
            ids=entries.get(f"part{slot+1}",[]) if isinstance(entries,dict) else []
            if isinstance(ids,list):
                ids=paired_instructions(ids,part,blocks,doc)
                same_doc=[b for b in blocks.values() if b["manual_id"]==doc]
                ids=[k for k in ids if not isinstance(k,str) or k not in blocks or
                     (not feature_conflict(route.get("query",""),blocks[k]["section"],same_doc)
                      or len(topic_terms(part) & topic_terms(blocks[k]["text"]))>=3)]
                if not ids:
                    # Reuse only already selected evidence from this vehicle when
                    # its condition and subject independently answer the empty slot.
                    ids=[k for values in (entries.values() if isinstance(entries,dict) else []) if isinstance(values,list) for k in values
                         if isinstance(k,str) and k in blocks and blocks[k]["manual_id"]==doc
                         and not feature_conflict(route.get("query",""),blocks[k]["section"],same_doc)
                         and answers_condition(part,blocks[k])][:1]
            if aligner and isinstance(ids,list):
                aligned=[]
                for key in ids:
                    b=blocks.get(key) if isinstance(key,str) else None
                    if not b or b["manual_id"]!=doc:
                        aligned.append(key)
                        continue
                    spans=aligner(part,b,evidence[b["source_id"]],route.get("query",part))
                    if spans:
                        local=f"{key}@{slot}"
                        blocks[local]=dict(b,spans=spans,text=display_text(evidence[b["source_id"]]["text"],spans))
                        aligned.append(local)
                    else:
                        errors.append(dict(manual_id=doc,source=key,part=part,reason="Requested information absent"))
                if not aligned and answer_type(part) in ("condition","purpose"):
                    fallback_keys=[
                        k for k,b in blocks.items()
                        if isinstance(k,str) and b["manual_id"]==doc
                    ]
                    for key in dict.fromkeys(fallback_keys):
                        b=blocks[key]
                        spans=aligner(part,b,evidence[b["source_id"]],route.get("query",part))
                        if spans:
                            local=f"{key}@fallback-{slot}"
                            blocks[local]=dict(b,spans=spans,text=display_text(evidence[b["source_id"]]["text"],spans))
                            aligned.append(local)
                            break
                if answer_type(part) == "speed" and not any(
                        key in blocks and named_feature(part, blocks[key]["section"]) for key in aligned):
                    measured = []
                    for key, block in blocks.items():
                        if block["manual_id"] != doc or not named_feature(part, block["section"]):
                            continue
                        spans = aligner(part, block, evidence[block["source_id"]], route.get("query",part))
                        if spans:
                            measured.append((key, block, spans))
                    if measured:
                        key, block, spans = measured[0]
                        local = f"{key}@measured-{slot}"
                        blocks[local] = dict(block, spans=spans, text=display_text(evidence[block["source_id"]]["text"],spans))
                        aligned = [local]
                ids=aligned
            # Validate each slot before combining. A bad quantity in one slot
            # must not discard supported nonnumeric facts from another.
            checked,issues=materialize({doc:ids},blocks,evidence,dict(manual_ids=[doc],query=part,context=route.get("query","")))
            errors.extend(issues)
            if not checked:
                missing.append(dict(manual_id=doc,part=part))
            elif isinstance(ids,list):
                for key in ids:
                    if isinstance(key,str) and key in blocks and blocks[key]["manual_id"]==doc and quantity_supported(
                            part,blocks[key]["text"],blocks[key]["section"],route.get("query","")):
                        selected[doc].append(key)
    claims,issues=materialize(selected,blocks,evidence,dict(manual_ids=list(selected)))
    return claims,errors+issues,missing
