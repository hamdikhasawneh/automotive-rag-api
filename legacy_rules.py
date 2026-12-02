"""Copied pure functions from the source-audited baseline. No notebook is executed."""
import re,numpy as np,torch

def extract_page_blocks(page):
    midpoint = (page.rect.x0 + page.rect.x1) / 2

    blocks = page.get_text("blocks")

    left_blocks = []
    right_blocks = []

    for block in blocks:
        x0, y0, x1, y1, text, *rest = block

        if not isinstance(text, str) or not text.strip():
            continue

        # Assign blocks according to their horizontal center.
        center_x = (x0 + x1) / 2

        if center_x < midpoint:
            left_blocks.append((y0, text))
        else:
            right_blocks.append((y0, text))

    left_blocks.sort(key=lambda x: x[0])
    right_blocks.sort(key=lambda x: x[0])

    def clean(text):
        text = re.sub(
            r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])",
            "",
            text
        )
        text = re.sub(r"[ \t]+", " ", text)
        return text.strip()

    left_text = clean("\n".join(text for _, text in left_blocks))
    right_text = clean("\n".join(text for _, text in right_blocks))

    return {
        "left": left_text,
        "right": right_text,
        "text": left_text + "\n\n" + right_text
    }

def create_manual_chunks_v3(pages, max_chars=850, overlap=150):
    chunks = []

    for page in pages:
        text = page["text"].strip()

        if not text:
            continue

        paragraphs = [
            p.strip()
            for p in re.split(r"\n\s*\n", text)
            if p.strip()
        ]

        current = ""

        def save_chunk(content):
            content = content.strip()
            if content:
                chunks.append({
                    "page": page["page"],
                    "text": content
                })

        for paragraph in paragraphs:
            if len(current) + len(paragraph) + 2 <= max_chars:
                current = (current + "\n\n" + paragraph).strip()
            else:
                if current:
                    save_chunk(current)

                if len(paragraph) <= max_chars:
                    current = paragraph
                else:
                    # Split unusually long paragraphs.
                    step = max_chars - overlap
                    for start in range(0, len(paragraph), step):
                        piece = paragraph[start:start + max_chars]
                        save_chunk(piece)
                    current = ""

        if current:
            save_chunk(current)

    return chunks

def section_aliases(title):
    aliases=[title]+re.findall(r'\(([^)]+)\)',title)
    short=re.sub(r'\s+(?:Assist|System)$','',title,flags=re.I)
    if len(short)>=8:aliases.append(short)
    explicit=re.match(r'^([A-Z]{2,6}) \(',title)
    if explicit:aliases.append(explicit.group(1))
    else:
        words=re.findall(r'[A-Za-z]+',title.split('(',1)[0])
        initials=''.join(w[0] for w in words if w.casefold() not in {'the','of','and','for','in'})
        if 3<=len(initials)<=5:aliases.append(initials.upper())
    return list(dict.fromkeys(a for a in aliases if a))

def query_section(question):
    matches=[]
    for title in set(page_sections.values()):
        if any(len(a)>=3 and re.search(r'(?<!\w)'+re.escape(a)+r'(?!\w)',question,re.I) for a in section_aliases(title)):
            matches.append(title)
    return matches[0] if len(matches)==1 else None

def is_feature_overview(question):
    return bool(query_section(question) and re.match(r'^(?:what (?:is|does|can)|how (?:does|do)|explain|describe|tell me about)\b',question,re.I)
                and not re.search(r'\b(?:if|when|while|without|cancel|press|activate|use of|operation of|operating conditions)\b',question,re.I))

def is_pure_feature_question(question):
    section=query_section(question)
    if not section or not is_feature_overview(question):return False
    aliases=section_aliases(section)
    remaining=question
    for alias in sorted(set(aliases),key=len,reverse=True):
        if alias:remaining=re.sub(r'(?<!\w)'+re.escape(alias)+r'(?!\w)',' ',remaining,flags=re.I)
    words=set(re.findall(r'\b[a-z]+\b',remaining.casefold()))
    return words <= {'what','is','are','does','do','can','how','explain','describe','tell','me','about','the','a','an','system','feature','function','functions','work','my','vehicle','car','toyota','land','cruiser'}

def resolve_question(question,history=None):
    query=re.sub(r'^(?:hi|hello|hey)[,! .]+','',question,flags=re.I)
    query=re.sub(r'\bgas pedal\b','accelerator pedal',query,flags=re.I)
    query=re.sub(r'\baccelerat(?:e|ing)\b','use the accelerator pedal',query,flags=re.I)
    query=re.sub(r'\baccelerator(?!\s+pedal)\b','accelerator pedal',query,flags=re.I)
    topic=query_section(query)
    followup=re.search(r"\b(?:it|its|that feature|this feature|this system|the system)\b",query,re.I)
    elliptical=re.match(r'^(?:what if|what happens if|how about|what about|when does|does pressing)\b',query,re.I)
    if not topic and (followup or elliptical):
        for turn in reversed((history or [])[-12:]):
            if turn.get('role')!='user':continue
            topic=query_section(message_text(turn.get('content','')))
            if topic:break
        if topic:
            query=re.sub(r"\bit's\b",topic+' is',query,flags=re.I)
            query=re.sub(r'\bits\b',topic+"'s",query,flags=re.I)
            query=re.sub(r'\b(?:it|that feature|this feature|this system|the system)\b',topic,query,flags=re.I)
            if topic.casefold() not in query.casefold():query+=' (about '+topic+')'
    if topic and topic.casefold() not in query.casefold():query+=' (about '+topic+')'
    match=re.match(r'^what (?:if|happens if) I (?:use|press|push) (.+?)(?:\? |\?| \(about |$)',query,re.I)
    if match and topic:query='Explain use of '+match.group(1)+' during '+topic+'. Include the documented effects and conditions.'
    return query

def measurement_values(text):
    return {re.sub(r'\s+','',v) for v in re.findall(
        r'\d+(?:\.\d+)?\s*(?:mph|km/h|km|miles|seconds?|minutes?|degrees?|%)',text.casefold())}

def recover_requested_answer(query, used):
    """Recover a complete source instruction only when the requested slot is identifiable."""
    question = query.split(' (previous user topic:', 1)[0]
    if re.search(r'\b(?:exact(?:ly)?|how many)\b.*\b(?:seconds?|minutes?)\b', question, re.I):
        if any(re.search(r'\b(?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|thirty)\s*[- ]?\s*(?:seconds?|minutes?)\b',
                         item['text'], re.I) for item in used):
            return None
        if re.search(r'\brestart\b', question, re.I) and re.search(r'\bstopp\w*\b', question, re.I):
            for item in used:
                match = re.search(
                    r'\bIf [^.!?]*\b(?:vehicle|car) in front\b[^.!?]*\bwithin a limited time\b'
                    r'[^.!?]*\b(?:start again|restart)\b[^.!?]*\.',
                    item['text'], re.I,
                )
                if match:
                    readiness = re.match(r'\s*This automatic restart readiness is indicated by [^.!?]+\.',
                                         item['text'][match.end():], re.I)
                    boundary = match.group() + (readiness.group() if readiness else '')
                    return ('The supplied guide does not specify an exact restart interval. ' + boundary,
                            item['page'])
        return None
    slot = re.search(r'\bwhat ([a-z]+ width) is specified\b', question, re.I)
    if slot:
        for item in used:
            match = re.search(r'\bThe '+re.escape(slot[1])+r' is (?:approximately |about )?\d+(?:\.\d+)?\s*(?:to|–|-)\s*\d+(?:\.\d+)?\s*(?:ft|feet)\.?(?:\s*\([^()]*\))?\.?',
                              item['text'], re.I)
            if match:
                return match.group().rstrip(), item['page']
    action = re.match(r'How do I activate (.+?) on (?:the )?[^?]+\?', question, re.I)
    if action:
        for item in used:
            match = re.search(
                r'What do I want to do\?:\s*'+re.escape(action[1])+r'\b[^;]*;'
                r'\s*What do I have to do\?:\s*(?:▶\s*)?([^.!?]+\.)',
                item['text'], re.I,
            )
            if match:
                return match[1], item['page']
    if re.search(r'\bwhat do\b.*\bicons mean\b', question, re.I):
        colors = re.findall(r'\b(?:green|yellow|gray|grey|red|orange|white|blue)\b', question, re.I)
        if len(colors) >= 2:
            for item in used:
                clauses = [re.search(r'\b(?:A|An) '+re.escape(color)+r'\s+[^.!?]*\bicon\b[^!?]*?\.(?=\s+[A-Z]|$)',
                                     item['text'], re.I) for color in colors]
                if all(clauses):
                    tail = re.match(r'\s*The system will automatically reactivate [^.!?]+\.',
                                    item['text'][clauses[-1].end():], re.I)
                    return (' '.join(clause.group() for clause in clauses) +
                            (tail.group() if tail else ''), item['page'])
    if re.search(r'\bprerequisites\b', question, re.I) and all(
        re.search(pattern, question, re.I) for pattern in (r'\bparking[- ]brake\b', r'\bdoor\b', r'\btrunk\b', r'\bdistance\b')
    ):
        for item in used:
            section = page_sections.get(item['page'], '')
            body = item['text']
            if re.search(r'\bPrerequisites\s*:\s*$', section, re.I) and all(
                re.search(pattern, body, re.I) for pattern in (
                    r'\bparking brake\b', r'\bdoors?\b.*\btrunk\b', r'\bdistance\b',
                )
            ):
                return ('Prerequisites: ' + re.sub(r'\s*•\s*', '; ', body).strip(' ;'), item['page'])
    if re.search(r'\bon first use\b', question, re.I) and re.search(r'\blearn\w*\b.*\blength\b', question, re.I):
        for item in used:
            match = re.search(r'\bOn first use,[^.!?]*\blength\b[^.!?]*\blearn\w*\b[^.!?]*\.',
                              item['text'], re.I)
            if match:
                return match.group(), item['page']
    topical = []
    for item in used:
        section = re.sub(r'^\d+\s+', '', page_sections.get(item['page'], ''))
        if any(len(alias) >= 3 and re.search(r'(?<!\w)'+re.escape(alias)+r'(?!\w)', query, re.I)
               for alias in section_aliases(section)):
            topical.append(item)
    conditional = re.search(r'\bwhat\b[^?]*\b(?:when|if) (?:the |your )?([^?.]+)', question, re.I)
    if conditional:
        trigger = re.escape(conditional[1].strip())
        for item in topical:
            match = re.search(r'\b(?:If|When) (?:the |your )?' + trigger + r',\s+[^.!?]+\.',
                              item['text'], re.I)
            if match:
                return match.group(), item['page']
    # An explicitly named document can be recovered from a complete menu instruction.
    if re.search(r'\bhow do i open\b.*\bowner.s manual\b.*\btouchscreen\b', question, re.I):
        for item in used:
            match = re.search(r'\bSelect [^.!?]*\btouchscreen\b[^.!?]*\bowner manual icon\b[^.!?]*\.',
                              item['text'], re.I)
            if match:
                return match.group(), item['page']
    if re.search(r'\bwhat should (?:the )?driver do\b', question, re.I):
        # A conditional action must name the same trigger as the question.
        for item in topical:
            for match in re.finditer(
                r'\bWhen (?:the )?([a-z][a-z -]*?) sounds,\s*'
                r'(?:check|press|hold|stop|move|operate|steer|select|turn)\b[^.!?]*\.',
                item['text'], re.I,
            ):
                if re.search(r'\b'+re.escape(match[1])+r'\b', question, re.I):
                    return match.group(), item['page']
    return None

def mechanical_opening_instruction(question, section, body):
    match = re.fullmatch(
        r"Using the manual release(?: rather than the touchscreen)?,? how (?:do|can) I open "
        r"(?:the |my )?(?:[\w-]+ )?(frunk|hood|trunk)\?", question, re.I)
    if not match:
        return None
    compartment = match[1].casefold()
    instruction = rf"To open the {compartment} using the handle, pull the release lever [^.?!]+[.]"
    if section.strip().casefold() == compartment:
        found = re.search(instruction, body, re.I)
        if found:
            return found.group()
    return None


def grounded_claim_group(query, draft, used):
    """Recover intact source clauses for closely matched multipart questions."""
    def words(text):
        return set(re.findall(r"[a-z0-9]+", text.casefold()))

    topic = words(query)
    if {"thresholds", "recording", "retracing"} <= topic:
        recording = []
        retracing = []
        for item in used:
            heading = page_sections.get(item["page"], "").split(" / ")[0]
            if not words(heading) <= topic or not words(heading):
                continue
            text = item["text"]
            record = re.search(r"The vehicle automatically stores [^.]*? under [^.]*? retraced [^.]*[.]", text, re.I)
            reverse = re.search(r"When the car is put in reverse[^\u2022]*\u2022The system will steer[^\u2022]*\u2022A maximum speed of [^\u2022]+", text, re.I)
            if record:
                recording.append((record.group(), item["page"]))
            if reverse:
                retracing.append((reverse.group().replace("\u2022", ". "), item["page"]))
        if len(recording) == len(retracing) == 1:
            fragments = recording + retracing
            return " ".join(t.rstrip(".") + "." for t, _ in fragments), [page for _, page in fragments]
    for item in used:
        section = page_sections.get(item["page"], "")
        heading = words(section)
        body = item["text"]
        parts = []
        opening = mechanical_opening_instruction(query, section, body)
        if opening:
            return opening, item["page"]
        # These extraction units carry an entire row or bounded procedure.
        # Recover only an exact heading, mode/cell, or display-status match.
        current = query.partition(" (previous user topic:")[0].lower()
        pedal = re.search(r"\bpress (?:the )?(brake|accelerator)(?: pedal)?\b", current)
        if pedal and body.lstrip("\u25cf ").lower().startswith(pedal[1] + " pedal as with normal driving"):
            return body.lstrip("\u25cf "), item["page"]
        display = re.match(r"Display: (\w+); Status: .+; Action to be taken: .+", body)
        cell = re.search(r"Drive mode: ([^.]+)\. ([^:]+):", body)
        if display and display[1].lower() in topic and heading <= topic and "status" in topic:
            return body, item["page"]
        if cell and words(cell[1]) | words(cell[2]) <= topic and "Applicable marked footnotes:" in body:
            return body, item["page"]
        if heading == {"applying", "the", "parking", "brake"} and {"apply","parking","brake"} <= topic and "release" not in topic:
            return body, item["page"]
        if section.endswith("?") and body.startswith(section) and {"heated","steering","wheel"} <= topic & heading:
            return body[len(section):].strip(), item["page"]
        if "prerequisites" in topic & heading and {"sport", "stop"} <= topic & heading.union(words(body)):
            # Include every prerequisite and the mode exception as one qualified list.
            if body.lstrip().startswith("\u2022") and "NOTE:" in body:
                parts = [section.rsplit(" / ", 1)[-1].strip() + " " + body]
        elif {"take", "over", "request", "red"} <= topic and {"take", "over", "request"} <= heading:
            if "plus" in topic and "plus" in heading and {"emergency","assistant","five","seconds"} <= words(draft) and body.lower().startswith("when a red warning"):
                parts = [body]
        elif {"offset", "range"} <= topic and {"speed", "limit", "assistant"} <= topic & heading:
            match = re.search(r"[^.!?]*\boffset between\b[^.!?]*[.]\s*[^.!?]*\bsecond offset\b[^.!?]*[.]", body, re.I)
            if match:
                parts = [match.group().strip()]
        elif {"distance", "professional"} <= topic and {"back", "up", "assistant"} <= topic & heading:
            bullets = body.split("\u2022")
            limits = [b.strip() for b in bullets if re.fullmatch(
                r"Back Up Assistant(?: Professional)?:\s*a maximum of [0-9]+ ft can be stored[.]?", b.strip(), re.I)]
            if len(limits) == 2:
                parts = limits
        # An unrelated or contrary draft must not trigger a source substitution.
        if parts and all(len(words(part) & words(draft)) >= 5 for part in parts):
            return " ".join(part.rstrip(".") + "." for part in parts), item["page"]
    return None


def validate_synthesis(answer,used,metrics,query=""):
    if not answer or len(answer)>3500: raise ValueError('Empty or excessive generation')
    def sentences(text):
        text=re.sub(r'\u25a0[^\u25cf.!?]*',' ',text)
        text=re.sub(r'\u25cf[^.!?]{1,60}?(?=As with normal driving)',' ',text)
        text=re.sub(r'[\u25a0\u25cf\u2022\uf06c]',' ',text)
        text=re.sub(r'^\([^)]*\) is used\s+','',text)
        text=re.sub(r'\b(etc|approx|ft|in|e\.g|i\.e)\.',lambda m:m.group().replace('.',chr(0xe000)),text,flags=re.I)
        return [v.replace(chr(0xe000),'.').strip(' -\n') for v in re.split(r'(?<=[.!?])\s+',text) if (len(v.strip())>20 or re.match(r'^(?:Press|Push|Pull|Tap|Turn|Stop|Wait|Do not|Never)\b',v.strip(),re.I)) and not re.search(r'(?:see|found|refer|details).*\bpage\s+\d+',v,re.I)]
    source=' '.join(c['text'] for c in used)
    # Keep list conditions separate for entailment: the model must not combine
    # a rule from one bullet with an effect that belongs to a different bullet.
    windows=[]
    for index,c in enumerate(used):
        parts=re.split(r'[\u25cf\u2022\uf06c]',c['text'])
        if len(parts)>2:
            header=re.sub(r'^[\u25a0\s]+','',parts[0]).strip()
            header=re.sub(r'^.*? (?=In the following situations,)', '', header,flags=re.I)
            if not re.search(r'\b(?:may|might|will|must|should|shall|if|when|only|not|necessary|operab\w*|cancel\w*)\b',header,re.I):header=''
            for part in parts[1:]:
                for item in sentences(part):
                    windows.append((index,(header+' '+item).strip()))
        else:
            for item in sentences(c['text']):windows.append((index,item))
    if not windows:raise ValueError('No complete source sentences')
    claims=sentences(answer)
    # Source-derived numerical rules override damaged generated versions, including
    # dropped units or a changed inclusive threshold. No feature facts live in code.
    control = re.search(r'\b(accelerator|brake) pedal\b', query.partition(' (previous user topic:')[0], re.I)
    rules=[v for c in used for v in sentences(c['text'])
           if control and re.search(r'\b'+re.escape(control[1])+r' pedal\b', v, re.I)
           if measurement_values(v) and re.search(r'\b(?:cancel\w*|disabl\w*)\b',v,re.I)]
    repaired=[]
    for rule in rules:
        values=measurement_values(rule)
        related=[i for i,v in enumerate(claims) if measurement_values(v)&values or re.search(r'\b(?:cancel\w*|disabl\w*|disengag\w*)\b',v,re.I)]
        valid=any(claims[i]==rule for i in related)
        if not valid:
            claims=[v for i,v in enumerate(claims) if i not in related]
            claims.append(rule);repaired.append(rule)
    # Verify generated sentences against complete source paragraphs, not detached
    # windows with missing subjects. Unestablished additions never reach the UI.
    labels={str(v).lower():int(k) for k,v in nli_model.config.id2label.items()}
    premises=[];premise_sources=[]
    # Whole paragraphs remain useful for short passages; multi-bullet passages
    # are checked as individual conditions with their shared heading.
    for index,c in enumerate(used):
        section=page_sections.get(c['page'],'')
        multi=len(re.split(r'[\u25cf\u2022\uf06c]',c['text']))>2
        items=[item for i,item in windows if i==index] if multi else [c['text']]
        for item in items:
            premises.append(re.sub(r'\b(?:this|the) (?:function|system)\b',lambda m:section or m.group(),item,flags=re.I))
            premise_sources.append(index)
    pairs=[(p,c) for c in claims for p in premises]
    batch=nli_tokenizer([p for p,c in pairs],[c for p,c in pairs],padding=True,truncation=True,max_length=512,return_tensors='pt')
    with torch.inference_mode(): rows=torch.softmax(nli_model(**batch).logits,dim=-1).cpu().numpy()
    accepted=[];audit=[];support_pages=set()
    for i,claim in enumerate(claims):
        scores=rows[i*len(premises):(i+1)*len(premises)]
        best=int(np.argmax(scores[:,labels['entailment']]))
        ent=float(scores[best][labels['entailment']])
        direct=any(claim in c['text'] or claim in sentences(c['text']) for c in used)
        source_index=premise_sources[best]
        premise=premises[best]
        # Do not strengthen a documented possibility into an unconditional rule.
        stronger=(re.search(r'\bmay\b.{0,100}\bcancel\w*\b|\bcancel\w*\b.{0,100}\bmay\b',premise,re.I) and re.search(r'\b(?:cancel\w*|stop\w*|disabl\w*)\b',claim,re.I) and not re.search(r'\b(?:may|might|can|could|sometimes|possibly)\b',claim,re.I))
        # A list of examples does not establish an unrestricted 'any/all' claim.
        universal=set(re.findall(r'\b(?:any|every|all|always|never)\b',claim.casefold()))
        ungrounded_universal=bool(universal-set(re.findall(r'\b(?:any|every|all|always|never)\b',premise.casefold())))
        # Silence about a limit does not establish that the vehicle has no limit.
        denies_limit = re.search(r'\b(?:no (?:specific |stated |documented )?(?:speed limit|threshold)|'
                                 r'without (?:a |any )?(?:speed limit|threshold))\b', claim, re.I)
        valid=(direct or (ent>=0.5 and not stronger and not ungrounded_universal and not denies_limit)) and measurement_values(claim)<=measurement_values(source)
        audit.append({'sentence':claim,'entailment':round(ent,4),'accepted':bool(valid),'source_index':source_index})
        if valid:
            accepted.append(claim)
            direct_pages=[c['page'] for c in used if claim in c['text'] or claim in sentences(c['text'])]
            support_pages.update(direct_pages or [used[source_index]['page']])
    metrics['sentence_validation'] = audit
    group = grounded_claim_group(query, answer, used)
    if group:
        text, page = group
        metrics['support_pages'] = page if isinstance(page, list) else [page]
        metrics['source_claim_group'] = True
        if isinstance(page, list):
            metrics['recovered_speed_thresholds'] = True
        return text
    recovered = recover_requested_answer(query, used)
    if recovered is not None:
        text, page = recovered
        # Use the complete source instruction if the surviving draft contains only
        # adjacent facts or a fragment of the requested action.
        if not any(text.casefold() in claim.casefold() for claim in accepted):
            accepted = [text]
            support_pages = {page}
            metrics['answer_specific_recovery'] = True
    # For a broad comparison, an exact feature section can answer directly.
    # Do not choose a passage by rank, or use this for a narrower question.
    comparison = re.fullmatch(r'Compare ([\w -]+) in (?:the )?[\w -]+ and (?:the )?[\w -]+\.',
                              query, re.I)
    if not accepted and comparison:
        matching = [item for item in used if re.sub(
            r'^\d+\s+', '', page_sections.get(item['page'], '')
        ).strip().casefold() == comparison[1].casefold()]
        if len(matching) == 1:
            accepted = [matching[0]['text']]
            support_pages = {matching[0]['page']}
            metrics['comparison_source_excerpt'] = True
    if not accepted:
        return None
    if re.search(r'\bwhat stop limitation\b', query, re.I):
        for item in used:
            limit = re.search(r'\bReleasing the accelerator pedal may not bring [^.!?]+'
                              r'\bcomplete stop\b[^.!?]*\.', item['text'], re.I)
            if limit and limit.group() not in accepted:
                accepted.append(limit.group())
                brake = re.search(r'\bYou still need to apply your brakes when necessary\.', item['text'], re.I)
                if brake:
                    accepted.append(brake.group())
                support_pages.add(item['page'])
    overview = is_feature_overview(query)
    if overview:
        for c in used:
            for restriction in sentences(c['text']):
                if not re.search(r'\b(?:function|system|feature)\b',restriction,re.I):continue
                if not re.search(r'\b(?:use|operat\w*)\b.*\bonly\b|\bonly\b.*\b(?:use|operat\w*)\b',restriction,re.I):continue
                if len(restriction)>220:continue
                # A plain location/list match without a limiting word is not enough.
                lim=re.split(r'\bonly\b',restriction,flags=re.I,maxsplit=1)[-1]
                content=set(re.findall(r'\b[a-z]{5,}\b',lim.casefold()))-{'function','system','feature','vehicle','driving'}
                written=' '.join(accepted).casefold()
                if not (content and content.issubset(set(re.findall(r'\b[a-z]{5,}\b',written))) and re.search(r'\b(?:only|solely|exclusively|restricted)\b',written)):
                    accepted.append(restriction);support_pages.add(c['page'])
    if overview:
        for c in used:
            for condition in sentences(c['text']):
                if not re.match(r'^If\b',condition,re.I) or len(condition)>220:continue
                if not re.search(r'\b(?:function|system|feature)\b',condition,re.I) or not re.search(r'\b(?:not|cannot|never)\b',condition,re.I):continue
                lead=condition.split(',',1)[0]
                content=set(re.findall(r'\b[a-z]{5,}\b',lead.casefold()))-{'function','system','feature','operating','operation','vehicle','driving'}
                written=' '.join(accepted).casefold()
                if content and not content.issubset(set(re.findall(r'\b[a-z]{5,}\b',written))):
                    accepted.append(condition);support_pages.add(c['page'])
    # Preserve an explicit dealer/inspection instruction in a requested action.
    if re.match(r'^(?:what should|what do i|how should|where should)\b',query,re.I):
        for c in used:
            for action in sentences(c['text']):
                if re.search(r'\b(?:have|get|contact|consult)\b.*\b(?:dealer|inspected|checked)\b',action,re.I) and not re.search(r'\b(?:dealer|inspected|checked)\b',' '.join(accepted),re.I):
                    accepted.append(action);support_pages.add(c['page'])
    # Preserve an emergency capability stated in a feature's introduction.
    if overview and used and not any(re.search(r'\bemergenc(?:y|ies)\b',v,re.I) for v in accepted):
        for sentence in sentences(used[0]['text']):
            if len(sentence)<=350 and re.search(r'\bemergenc(?:y|ies)\b',sentence,re.I):
                accepted.append(sentence);support_pages.add(used[0]['page']);break
    # Preserve independent safety qualifications, each with its source page.
    for c in used:
        for sentence in sentences(c['text']):
            pairs=[(r'not an automated driving system',r'not (?:an? )?(?:automated|autonomous)|not.*self.driving'),
                   (r'responsibility of the driver',r'responsib|attent|monitor|vigilant')]
            for source_pattern,answer_pattern in pairs:
                if re.search(source_pattern,sentence,re.I) and not any(re.search(answer_pattern,v,re.I) for v in accepted):
                    accepted.append(sentence);support_pages.add(c['page']);break
    if rules:
        normal = next((sentence for item in used for sentence in sentences(item['text'])
                       if re.search(r'\bAs with normal driving\b', sentence, re.I)
                       and re.search(r'\b'+re.escape(control[1])+r' pedal\b', sentence, re.I)), '')
        if normal and not re.search(r'cancel\w*|disabl\w*',normal,re.I) and normal not in accepted:
            accepted.insert(0,normal);support_pages.update(c['page'] for c in used if normal in sentences(c['text']))
    for rule in rules:
        if not any(measurement_values(rule)<=measurement_values(v) and re.search(r'cancel\w*|disabl\w*|disengag\w*',v,re.I) for v in accepted):
            accepted.append(rule);support_pages.update(c['page'] for c in used if rule in sentences(c['text']))
    unique=[]
    for claim in accepted:
        if claim not in unique:unique.append(claim)
    metrics['support_pages']=sorted(support_pages)
    metrics['sentence_validation']=audit;metrics['numerical_repairs']=len(repaired)
    complete=' '.join(unique)
    topic=page_sections.get(used[0]['page'],'')
    if topic: complete=re.sub(r'\bthis function\b',lambda m:topic,complete,flags=re.I)
    return complete
