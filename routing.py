"""Resolve vehicle scope before the existing shared-index shortlist."""
import html
import re


_ALL = re.compile(
    r"\b(?:all (?:the )?(?:(?:five|other|remaining)(?: vehicles| manuals| guides| cars)?"
    r"|vehicles|manuals|guides|cars)|every (?:vehicle|manual|guide|car)|"
    r"each (?:vehicle|manual|guide|car)|which vehicles|across the (?:vehicles|manuals))\b",
    re.I,
)
_COMPARE = re.compile(r"\b(compare|versus|vs|differences?|both|across)\b", re.I)
_FOLLOW_UP = re.compile(
    r"^(?:and\b|what (?:if|happens if|about)\b|how about\b|when does\b|does pressing\b)"
    r"|\b(?:it|its|they|them|their|that feature|this system|that vehicle|those vehicles)\b",
    re.I,
)
_EXCLUDE = re.compile(
    r"\b(?:except(?: for)?|excluding|other than|but not|not|without|instead of|exclude|omit)"
    r"\s+(?:the\s+)?$", re.I,
)
_LIST_SEPARATOR = re.compile(r"\s*(?:,\s*)?(?:(?:and|or)\s+)?(?:the\s+)?", re.I)
_UNSUPPORTED = (
    r"(?:ford[ -]+)?mustang(?![ -]+mach[ -]+e\b)(?:[ -]+(?:gt(?:500|350)?|"
    r"dark horse|ecoboost|shelby))?"
    r"|(?:ford[ -]+)?(?:bronco[ -]+sport(?![ -]+(?:drive[ -]+)?mode\b)|f[ -]?150)"
    r"|ford[ -]+(?:ranger|explorer|escape|edge|expedition|maverick|fusion|focus)"
    r"|(?:toyota[ -]+)?(?:camry|corolla|rav4|highlander|prius|tacoma|tundra|4runner)"
    r"|porsche[ -]+911|(?:porsche[ -]+)?(?:macan|taycan|panamera|boxster|cayman)"
)


def _vehicle_pattern(manuals):
    aliases = {}
    for manual in manuals:
        brand = manual['vehicle'].split()[0].lower()
        for alias in {brand, manual['vehicle'].lower(), *manual['aliases']} - {'mustang'}:
            aliases.setdefault(alias, set()).add(manual['manual_id'])
    names = sorted(aliases, key=len, reverse=True)
    supported = [
        r'\b' + re.escape(name).replace(r'\ ', r'[ -]+').replace(r'\-', r'[ -]+') + r'\b'
        for name in names
    ]
    # Only identify these other models when the name includes its brand or is distinctive.
    pattern = re.compile(
        rf'\b(?P<unsupported>{_UNSUPPORTED})\b|(?P<supported>{"|".join(supported)})',
        re.I,
    )
    return pattern, {re.sub(r'[ -]+', ' ', a): ids for a, ids in aliases.items()}


def _scope(question, pattern, aliases, manual_ids):
    included, excluded = set(), set()
    broad_mentions = []
    unsupported = False
    previous_end = 0
    negated = False
    for match in pattern.finditer(question):
        gap = question[previous_end:match.start()]
        negated = bool(_EXCLUDE.search(gap) or (negated and _LIST_SEPARATOR.fullmatch(gap)))
        previous_end = match.end()
        if match.lastgroup == 'unsupported':
            unsupported |= not negated
            continue
        name = re.sub(r'[ -]+', ' ', match.group().lower())
        owners = aliases[name]
        if not negated and len(owners) > 1:
            broad_mentions.append(owners)
        else:
            (excluded if negated else included).update(owners)
    named = included.copy()
    for owners in broad_mentions:
        if not named.intersection(owners) or _COMPARE.search(question) or _ALL.search(question):
            included.update(owners)
    exhaustive = bool(_ALL.search(question))
    explicit = included | excluded
    if unsupported:
        return [], explicit, True
    if exhaustive or excluded or included:
        selected = included if included else set(manual_ids)
        return [doc for doc in manual_ids if doc in selected - excluded], explicit, True
    return manual_ids, explicit, False


def _vehicle_only_follow_up(question, pattern):
    remainder = pattern.sub('', question)
    return bool(re.fullmatch(
        r'(?:what about|how about|and)(?:\s+(?:for|in|on|the|a))*[\s?!.]*',
        remainder.strip(), re.I,
    ))


def message_text(value):
    if isinstance(value,str): return html.unescape(value)
    if isinstance(value,list): return ' '.join(message_text(v) for v in value)
    if isinstance(value,dict): return message_text(value.get('text',value.get('content','')))
    return ''


def conversational_reply(message):
    text=' '.join(str(message or '').casefold().replace(chr(8217),"'").split()).rstrip('!.,? ')
    greetings={'hello','hi','hey','good morning','good afternoon','good evening'}
    if text in greetings:
        return "Hi! How can I help with your vehicle today?"
    if re.fullmatch(r"(?:(?:hi|hello|hey)[,!. ]+)?(?:how are you(?: doing| today)?|how(?:'s| is) it going|how do you do)",text):
        return "I'm here and ready to help! What would you like to know about your vehicle?"
    if text in {"what's up",'whats up','what is up',"what's going on",'what is going on','sup'}:
        return "Not much! I'm here to help with your vehicle. What would you like to know?"
    if text in {'thanks','thank you','thanks a lot','thank you very much','thank you so much'}:
        return "You're welcome! Let me know if you have another question."
    if text in {'bye','goodbye','see you','see you later'}: return 'Goodbye! Drive safely.'
    if text in {'what can you do','what can you help me with','help'}:
        return 'I can explain features, operating conditions, warnings, and instructions from the five supplied vehicle manuals.'
    return None


def resolve(question, history, manuals):
    """Return the manual shortlist scope and a bounded, contextual retrieval query."""
    query = ' '.join(str(question).split())
    manual_ids = [manual['manual_id'] for manual in manuals]
    pattern, aliases = _vehicle_pattern(manuals)
    scope, explicit, scoped = _scope(query, pattern, aliases, manual_ids)
    comparison = bool(_COMPARE.search(query) or _ALL.search(query))
    vehicle_switch = bool(scope and scoped and _vehicle_only_follow_up(query, pattern))
    if vehicle_switch or (not scoped and _FOLLOW_UP.search(query)):
        # Keep the nearest scope and look through short follow-ups for the original topic.
        scope_found = scoped
        anchor = latest = None
        for turn in reversed(history or []):
            if turn.get('role') != 'user':
                continue
            prior = ' '.join(message_text(turn.get('content')).split())
            if not prior or conversational_reply(prior):
                continue
            prior_scope, _, prior_scoped = _scope(prior, pattern, aliases, manual_ids)
            if not scope_found:
                scope = prior_scope
                scope_found = prior_scoped
                comparison |= bool(_COMPARE.search(prior) or _ALL.search(prior))
            if prior_scoped and prior_scope and _vehicle_only_follow_up(prior, pattern):
                continue
            if prior_scoped or not _FOLLOW_UP.search(prior):
                if prior_scope:
                    anchor = prior if prior_scope == scope else pattern.sub('the vehicle', prior)
                break
            if latest is None:
                latest = prior
        if anchor or latest:
            contexts = [anchor[:500]] if anchor else []
            if latest:
                contexts.append(latest[:250])
            query += ' (previous user topic: ' + '; '.join(contexts) + ')'
        scoped = scope_found
    query = re.sub(r'\bgas pedal\b', 'accelerator pedal', query, flags=re.I)
    query = re.sub(r'\baccelerat(?:e|ing)\b', 'use the accelerator pedal', query, flags=re.I)
    return {
        'query': query,
        'manual_ids': scope,
        'explicit_manual_ids': [doc for doc in manual_ids if doc in explicit],
        'comparison': comparison or (len(scope) > 1 and (scoped or scope != manual_ids)),
    }
