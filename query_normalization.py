"""Context-aware normalization of misspelled automotive terminology (no LLM calls).

Runs before vehicle routing. Vocabulary is derived once from the indexed corpus:
vehicle names/aliases (manual registry), abbreviation-expansion pairs written in
the manuals themselves ("LTA (Lane Tracing Assist)"), feature-heading words and
corpus word frequencies. Nothing here is a hand-written typo map.

Decisions:
  corrected  - one candidate is supported by spelling, ownership and context;
  clarify    - several candidates stay plausible; the user is asked to choose;
  unchanged  - nothing suspicious, or no justified correction.
"""
from __future__ import annotations

import re
import time
from collections import Counter

from requirements_grounding import GENERIC_HEADINGS, headings, navigation, normalized

# Widely used automotive abbreviations that are valid even when the supplied
# manuals do not document them; they are never "corrected".
KNOWN_ABBREVIATIONS = set("""ABS ESC ESP TCS AEB ACC LKA LKAS BSM BSD BLIS RCTA HUD EV PHEV HEV GPS USB TPMS
AWD 4WD RWD FWD MPH KMH PDF SUV OK USA US UK ADAS VIN DTC OBD EPB HSA HDC CVT DCT LED HID PCM PCS""".split())
CLARIFY_MARKER = "Did you mean"
NOTICE_PREFIX = "Interpreting"
ASSUME_MARKER = "You may be referring to"          # conditional interpretation (not confirmed)
CONFIDENT_MARKER = "You are likely referring to"   # confident correction
CONTINUE_MARKER = "I'll continue with"             # interpretation confirmed by the user
OPERATIONAL = (r"\b(?:how (?:do|can|should) i|how to|turn (?:it )?(?:on|off)|switch (?:it )?(?:on|off)|activate|"
               r"deactivate|disable|enable|override|cancel|reset|what should i do|what do i do|in an emergency)\b")
PRONOUN = r"\b(?:its|it|this feature|that feature|this system|that system)\b"
AFFIRM = (r"^(?:yes|yeah|yep|yup|yea|correct|right|exactly|sure|indeed|that'?s (?:right|correct|it|what i meant)|"
          r"that is (?:right|correct|what i meant)|i did|yes please)\b")
NEGATE = (r"^(?:no|nope|nah|not really|wrong|incorrect|that'?s not (?:it|right|what i meant)|"
          r"that is not (?:it|right|what i meant)|i (?:didn'?t|did not) mean)\b")
FROM_HISTORY = object()   # normalize(): no session state, read pending state from the visible conversation


def has_operational(text):
    return bool(re.search(OPERATIONAL, text, re.I))


def has_pronoun(text):
    return bool(re.search(PRONOUN, text, re.I))


def _plain(text):
    return " ".join(text.replace("’", "'").lower().split())


def _strip_reply(text, pattern):
    """Remove leading affirm/negate phrases; return the rest (an added question, if any)."""
    rest = _plain(text)
    while True:
        m = re.match(pattern + r"[\s,.!;:—–-]*", rest)
        if not m or not m.group():
            return rest.strip(" ,.!?;:—–-")
        rest = rest[m.end():]
CONTEXT_STOP = set("""what is are was were does do did how can could will would should the a an of in on at to for
with and or my me i you your this that it its when while which who why where about vehicle car please tell explain
mean means meaning""".split())


def dl_distance(a, b, limit=3):
    """Damerau-Levenshtein (optimal string alignment) distance with early exit."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    previous2, previous = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        current = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                current[j] = min(current[j], previous2[j - 2] + 1)
        if min(current) > limit:
            return limit + 1
        previous2, previous = previous, current
    return previous[-1]


def _allowed_edits(word):
    """Length-sensitive edit budget: short words get none, long words up to two."""
    n = len(word)
    return 0 if n < 4 else 1 if n < 8 else 2


class QueryNormalizer:
    # Context decision thresholds (cross-encoder logits are not probabilities;
    # these are separation rules tuned on a development set, see the report).
    MIN_TOP = -6.0          # context must not contradict the chosen term
    MIN_MARGIN = 3.0        # and must clearly separate it from other candidates

    def __init__(self, units, manuals, reranker=None):
        started = time.perf_counter()
        self.reranker = reranker
        self.manuals = {m["manual_id"]: m for m in manuals}
        self.words = Counter(w.lower() for u in units for w in re.findall(r"[A-Za-z][A-Za-z'-]*", u["text"]))
        self.caps = {w for u in units for w in re.findall(r"\b[A-Z][A-Z0-9]{1,6}\b", u["text"] + " " + u["section"])}
        # Vehicle vocabulary from the manual registry (names, models, aliases).
        self.vehicle_words = {}
        for m in manuals:
            for name in [m["vehicle"], m.get("model") or ""] + list(m.get("aliases", [])):
                for word in re.findall(r"[a-z][a-z0-9]+", name.lower()):
                    if len(word) >= 4:
                        self.vehicle_words.setdefault(word, set()).add(m["manual_id"])
        # Abbreviations documented in the manuals, with expansion, owner and a description.
        self.abbreviations = {}
        pair_a = re.compile(r"\b([A-Z]{2,6})\s*\(([A-Z][A-Za-z]+(?:[ -][A-Za-z]+){1,5})\)")
        pair_b = re.compile(r"\b([A-Z][A-Za-z]+(?:[ -][A-Z][A-Za-z]+){1,5})\s*\(([A-Z]{2,6})\)")
        for u in units:
            text = u["section"] + " " + u["text"]
            found = [(a, e) for a, e in pair_a.findall(text)] + [(a, e) for e, a in pair_b.findall(text)]
            for abbr, expansion in found:
                initials = "".join(w[0] for w in re.split(r"[ -]+", expansion) if w).upper()
                if not initials.startswith(abbr[0]):
                    continue                                          # not an expansion of this abbreviation
                entry = self.abbreviations.setdefault((abbr, u["manual_id"]), {"expansion": expansion, "text": ""})
                if not entry["text"] and not navigation(u) and not u.get("issues") and (
                        abbr in u["section"] or expansion.lower() in u["section"].lower()):
                    entry["text"] = " ".join(re.split(r"(?<=[.!?])\s+", u["text"])[:2])[:400]
        # Words of documented feature names (headings), for full-name corrections.
        self.feature_words = Counter()
        self.single_features = {}                                     # one-word feature names -> (form, owners)
        cased = Counter(w for u in units for w in re.findall(r"[A-Za-z]{6,}", u["text"]))
        for u in units:
            for name in headings(u):
                if normalized(name).replace(" ", "") in GENERIC_HEADINGS:
                    continue
                for word in re.findall(r"[A-Za-z]{4,}", name):
                    self.feature_words[word.lower()] += 1
                if re.fullmatch(r"[A-Za-z]{6,}", name.strip()) and not self.words.get(name.lower(), 0) > 50:
                    key = name.strip().lower()
                    forms = [(n, w) for w, n in cased.items() if w.lower() == key]
                    form = max(forms)[1] if forms else name.strip()
                    self.single_features.setdefault(key, (form, set()))[1].add(u["manual_id"])
        self.build_seconds = time.perf_counter() - started

    # ------------------------------------------------------------------ helpers
    def _known_word(self, word):
        """Corpus words and their ordinary inflections are never corrected."""
        w = word.lower()
        if self.words.get(w, 0) >= 1 or w in self.vehicle_words:
            return True
        for suffix in ("ing", "ed", "es", "er", "ly", "s", "d"):
            if w.endswith(suffix) and len(w) - len(suffix) >= 3:
                base = w[: -len(suffix)]
                if base in self.words or base + "e" in self.words or base[:-1] in self.words:
                    return True
        return False

    def _scope(self, question):
        """Vehicles named in the question (exact or within one edit of a vehicle word)."""
        owners = set()
        for word in re.findall(r"[A-Za-z][A-Za-z0-9-]+", question.lower()):
            for vw, ids in self.vehicle_words.items():
                if word == vw or (len(word) >= 5 and dl_distance(word, vw, 1) <= 1):
                    owners |= ids
        return owners

    def _context(self, question, token):
        words = [w for w in re.findall(r"[A-Za-z]+", question.replace(token, " "))
                 if w.lower() not in CONTEXT_STOP and w.lower() not in self.vehicle_words]
        return " ".join(words)

    # ------------------------------------------------------------------ main
    def normalize(self, question, history=None, pending=FROM_HISTORY):
        """`pending` is the session's structured pending interpretation (or None).
        Without session state it is read from the visible conversation, and
        pronoun follow-ups are carried from the previous answer (fallback)."""
        started = time.perf_counter()
        result = {"original_question": question, "normalized_question": question, "suspicious": [],
                  "candidates": {}, "corrections": [], "status": "unchanged", "reason": "", "notice": ""}
        stateless = pending is FROM_HISTORY
        if stateless:
            pending = pending_from_history(history or [])
        follow = self._clarification_reply(question, pending, history or [], stateless)
        if follow:
            result.update(follow)
            result["seconds"] = time.perf_counter() - started
            return result
        owners = self._scope(question)
        text = question
        notices, abbr_notices = [], []
        # 1. Abbreviations: all-caps tokens the corpus never uses.
        for token in dict.fromkeys(re.findall(r"\b[A-Z]{2,6}\b", question)):
            if token in self.caps or token in KNOWN_ABBREVIATIONS:
                continue
            result["suspicious"].append(token)
            candidates = [(a, owner, entry) for (a, owner), entry in self.abbreviations.items()
                          if len(token) in (len(a), len(a) + 1) and len(a) >= 3 and dl_distance(token, a, 1) <= 1
                          and (not owners or owner in owners)]
            # One expansion per abbreviation within the scope.
            unique = {}
            for a, owner, entry in candidates:
                unique.setdefault(a, (owner, entry))
            result["candidates"][token] = [f"{a} ({e['expansion']})" for a, (_, e) in unique.items()]
            if not unique:
                continue
            context = self._context(question, token)
            scored = self._score(context, unique) if context and self.reranker else []
            result["candidates"][token] = [(f"{a} ({e['expansion']})", s) for a, s, e in scored] or result["candidates"][token]
            confident = False
            if context and scored:
                top, second = scored[0], scored[1] if len(scored) > 1 else None
                margin = top[1] - (second[1] if second else self.MIN_TOP - self.MIN_MARGIN)
                confident = top[1] >= self.MIN_TOP and margin >= self.MIN_MARGIN
            if confident and len(unique) == 1 and self._conflict(context, top[0], owners):
                confident = False                                     # one spelling candidate, but context fits another feature
            if confident:                                             # A. existing confident correction
                text = re.sub(r"\b" + token + r"\b", top[0], text)
                result["corrections"].append({"from": token, "to": top[0], "expansion": top[2]["expansion"],
                                              "score": round(top[1], 2), "margin": round(margin, 2)})
                abbr_notices.append(f"You are likely referring to **{top[0]} ({top[2]['expansion']})**.")
                continue
            if len(unique) > 1:                                       # C. genuine ambiguity
                pool = {a: (None, e) for a, _, e in scored[:3]} if scored else unique
                return self._clarify(result, token, pool, "candidates not separated by context"
                                     if context else "no descriptive context to choose between candidates", started)
            # B. A single credible candidate: a conditional answer, unless the
            # question is an operating/safety instruction or its context points
            # to a different documented feature.
            abbr, (owner, entry) = next(iter(unique.items()))
            if has_operational(question):
                return self._clarify(result, token, unique, "operating instruction: feature identity must be confirmed", started)
            if not entry.get("text"):
                return self._clarify(result, token, unique, "candidate has no documented description to answer from", started)
            conflict = self._conflict(context, abbr, owners, strict=True) if context and self.reranker else None
            if conflict:
                result["conflict"] = conflict
                return self._clarify(result, token, unique, f"context points to {conflict['feature']}", started)
            text = re.sub(r"\b" + token + r"\b", abbr, text)
            result["assumption"] = {"from": token, "to": abbr, "expansion": entry["expansion"], "owner": owner,
                                    "score": round(scored[0][1], 2) if scored else None}
            abbr_notices.append(f"The supplied manuals do not identify a feature called “{token}”. "
                                f"{ASSUME_MARKER} **{abbr} ({entry['expansion']})** — if so:")
        # 2. Words: unknown words close to a vehicle name or a feature-name word.
        for match in list(re.finditer(r"(?<![A-Za-z])[A-Za-z]{4,}(?![A-Za-z])", text)):
            word = match.group()
            if word.isupper() or self._known_word(word):
                continue
            result["suspicious"].append(word)
            fix = self._word_fix(word, text, match)
            if fix:
                fixed = fix if not word[0].isupper() or fix[0].isupper() else fix[0].upper() + fix[1:]
                text = text[:match.start()] + fixed + text[match.end():] if text[match.start():match.end()] == word \
                    else re.sub(r"\b" + re.escape(word) + r"\b", fixed, text)
                result["corrections"].append({"from": word, "to": fixed})
                notices.append(f"“{word}” as “{fixed}”")
        parts = [f"*{n}*" for n in abbr_notices]
        if notices:
            parts.append(f"*{NOTICE_PREFIX} " + "; ".join(notices) + ".*")
        if result.get("assumption"):
            result.update(normalized_question=text, status="assumed", notice="\n\n".join(parts),
                          reason="single credible candidate; context does not contradict it")
        elif result["corrections"]:
            result.update(normalized_question=text, status="corrected", reason="spelling and context support one term",
                          notice="\n\n".join(parts))
        else:
            carried = self._carry(question, history or []) if stateless else None
            if carried:
                result.update(carried)
            elif result["suspicious"]:
                result["reason"] = "no justified correction"
        result["seconds"] = time.perf_counter() - started
        return result

    GENERIC_CONTEXT = set("system systems feature features function functions mode modes assist assistant "
                          "help helps work works use used thing about tell".split())

    def _conflict(self, context, abbr, owners, strict=False):
        """Another documented feature that the question's context fits better.

        Generic words ("system", "feature") carry no evidence either way. With
        strict=True (conditional answers) any better-fitting feature counts;
        otherwise it must win by the existing separation margin."""
        context = " ".join(w for w in context.split() if w.lower() not in self.GENERIC_CONTEXT)
        if not context:
            return None
        features = {}
        for (a, owner), entry in self.abbreviations.items():
            if (not owners or owner in owners) and len(a) >= 3:
                features.setdefault(a, (owner, entry))
        if abbr not in features or len(features) < 2:
            return None
        scored = self._score(context, features)
        own = next(s for a, s, _ in scored if a == abbr)
        best = scored[0]
        if best[0] != abbr and (best[1] > own if strict else best[1] >= self.MIN_TOP and best[1] - own >= self.MIN_MARGIN):
            return {"feature": f"{best[0]} ({best[2]['expansion']})", "score": round(best[1], 2),
                    "candidate_score": round(own, 2)}
        return None

    def _carry(self, question, history):
        """A pronoun follow-up keeps the feature the previous answer was about."""
        if not has_pronoun(question) or re.search(r"\b[A-Z]{2,6}\b", question) or not history:
            return None
        last = _text(history[-1].get("content")) if history[-1].get("role") == "assistant" else ""
        named = re.search(rf"(?:{ASSUME_MARKER}|{CONFIDENT_MARKER}|{CONTINUE_MARKER}) \*\*([A-Z]{{2,6}}) \(([^)]+)\)\*\*", last)
        if not named:
            return None
        feature = f"{named[1]} ({named[2]})"
        rebuilt = re.sub(r"\bits\b", f"the {feature}", question, count=1, flags=re.I)
        rebuilt = re.sub(r"\b(?:it|this feature|that feature|this system|that system)\b", feature, rebuilt, count=1, flags=re.I)
        return {"normalized_question": rebuilt, "status": "carried", "notice": "",
                "reason": f"pronoun refers to {feature} from the previous answer", "carried_feature": feature}

    def _word_fix(self, word, text, match):
        """A misspelled vehicle name, or a feature-name word next to another feature word."""
        w = word.lower()
        budget = _allowed_edits(w)
        if not budget:
            return None
        vehicle = [(dl_distance(w, v, budget), v) for v in self.vehicle_words]
        vehicle = sorted(c for c in vehicle if c[0] <= budget)
        if vehicle and (len(vehicle) == 1 or vehicle[0][0] < vehicle[1][0]):
            return vehicle[0][1]
        before = re.findall(r"[A-Za-z]+", text[max(0, match.start() - 40):match.start()])
        after = re.findall(r"[A-Za-z]+", text[match.end():match.end() + 40])
        if not any(n.lower() in self.feature_words for n in before[-2:] + after[:2]):
            # A distinctive one-word documented feature name may stand alone:
            # unique closest candidate, owned by a vehicle consistent with the question.
            scope = self._scope(text)
            single = sorted((dl_distance(w, key, budget), key) for key, (_, owners) in self.single_features.items()
                            if not scope or owners & scope)
            single = [c for c in single if c[0] <= budget]
            if single and (len(single) == 1 or single[0][0] < single[1][0]):
                return self.single_features[single[0][1]][0]
            return None                                               # only inside a feature-name phrase
        feature = sorted((dl_distance(w, f, budget), -n, f) for f, n in self.feature_words.items())
        feature = [c for c in feature if c[0] <= budget]
        if feature and (len(feature) == 1 or feature[0][:1] < feature[1][:1]):
            return feature[0][2]
        return None

    def _score(self, context, unique):
        pairs = [(context, f"{a} ({e['expansion']}). {e['text']}") for a, (_, e) in unique.items()]
        scores = self.reranker.predict(pairs, batch_size=8, show_progress_bar=False)
        return sorted(((a, float(s), e) for (a, (_, e)), s in zip(unique.items(), scores)), key=lambda x: -x[1])

    def _clarify(self, result, token, unique, reason, started):
        options = [f"**{a} ({e['expansion']})**" for a, (_, e) in unique.items()]
        listing = options[0] if len(options) == 1 else ", ".join(options[:-1]) + " or " + options[-1]
        result.update(status="clarify", reason=reason,
                      notice=f"“{token}” is not a term used in the supplied manuals. {CLARIFY_MARKER} {listing}?",
                      pending={"kind": "clarify", "token": token, "original": result["original_question"],
                               "options": [[a, e["expansion"]] for a, (_, e) in unique.items()]})
        result["seconds"] = time.perf_counter() - started
        return result

    def _clarification_reply(self, question, pending, history, stateless=True):
        """Handle a reply to a pending clarification or conditional interpretation.

        `pending` comes from the session state (or, without one, from the
        previous assistant message). Unrelated questions return None and are
        processed normally."""
        affirm, negate = bool(re.match(AFFIRM, _plain(question))), bool(re.match(NEGATE, _plain(question)))
        if not pending:
            if (affirm or negate) and len(_strip_reply(question, AFFIRM if affirm else NEGATE).split()) < 3:
                return {"status": "conversation", "reason": "confirmation without a pending interpretation",
                        "notice": "Could you tell me what you'd like to know about the supplied manuals?"}
            return None
        kind, token, original = pending["kind"], pending["token"], pending["original"]
        options = [tuple(o) for o in pending["options"]]
        pending = kind
        reply = _plain(question)
        mentions = lambda a, e: re.search(r"\b" + a.lower() + r"\b", reply) or e.lower() in reply
        # A short reply ("LCA", "Lane Change Assist") or one led by yes/no selects an
        # option; a full question that names a feature is processed as its own question.
        named = [(a, e) for a, e in dict.fromkeys(options) if (len(reply.split()) <= 4 or affirm or negate) and mentions(a, e)]
        if not named and (negate or len(reply.split()) <= 3):        # "No, I meant LCA" / "LCA"
            documented = {a: e["expansion"] for (a, _), e in self.abbreviations.items()}
            named = [(a, e) for a, e in documented.items() if mentions(a, e)]
        named = list(dict.fromkeys(named))
        rest = _strip_reply(question, AFFIRM if affirm else NEGATE) if (affirm or negate) else ""
        if rest and _plain(question).endswith(rest):
            rest = question.strip()[len(question.strip()) - len(rest):] if len(question.strip()) >= len(rest) else rest

        def resolve(abbr, expansion, reason):
            return {"normalized_question": re.sub(r"\b" + token + r"\b", abbr, original), "status": "corrected",
                    "reason": reason, "corrections": [{"from": token, "to": abbr, "expansion": expansion}],
                    "notice": f"*{CONFIDENT_MARKER} **{abbr} ({expansion})**.*", "clarification_of": original}

        if len(named) == 1:                                           # explicit choice (also "No, I meant LCA")
            return resolve(*named[0], "user named the intended feature")
        if pending == "clarify" and affirm:
            if len(options) == 1:
                return resolve(*options[0], "user confirmed the single candidate")
            listing = ", ".join(f"**{a} ({e})**" for a, e in options[:-1]) + f" or **{options[-1][0]} ({options[-1][1]})**"
            return {"status": "clarify", "reason": "confirmation is ambiguous between several candidates",
                    "notice": f"“{token}” could refer to more than one feature. {CLARIFY_MARKER} {listing}? "
                              f"Please name the one you meant."}
        if pending == "assumed" and affirm:
            abbr, expansion = options[0]
            if len(rest.split()) >= 3:                                # "Yes — and what are its conditions?"
                carried = self._carry(rest, history) if stateless else None   # with session state, the
                if carried:                                                   # context resolver resolves "its"
                    carried["reason"] = "confirmed; " + carried["reason"]
                    return carried
                return {"normalized_question": rest, "status": "carried", "notice": "",
                        "reason": "confirmed; follow-up question processed"}
            return {"status": "acknowledged", "reason": "user confirmed the assumed feature",
                    "notice": f"Thanks for confirming — {CONTINUE_MARKER} **{abbr} ({expansion})**. "
                              f"You can ask about how it works, its operating conditions or its limitations."}
        if negate:
            return {"status": "rejected", "reason": "user rejected the interpretation",
                    "notice": f"Understood — I won't assume that “{token}” means "
                              f"{' or '.join(a for a, _ in options)}. Could you give the feature name as it appears in "
                              f"your manual, or describe what the feature does?"}
        return None                                                   # an unrelated question


def pending_from_history(history):
    """Stateless fallback: a pending clarification or conditional interpretation
    announced in the previous assistant message."""
    last = _text(history[-1].get("content")) if history and history[-1].get("role") == "assistant" else ""
    kind = "clarify" if CLARIFY_MARKER in last else "assumed" if ASSUME_MARKER in last else None
    token = re.search(r"“([A-Z]{2,6})”", last)
    options = re.findall(r"\*\*([A-Z]{2,6}) \(([^)]+)\)\*\*", last)
    if not kind or not token or not options:
        return None
    original = next((_text(t.get("content")) for t in reversed(history[:-1]) if t.get("role") == "user"
                     and re.search(r"\b" + token[1] + r"\b", _text(t.get("content")))), "")
    if not original:
        return None
    return {"kind": kind, "token": token[1], "options": [list(o) for o in options], "original": original}


def _text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " ".join(_text(v) for v in value)
    if isinstance(value, dict):
        return _text(value.get("text", value.get("content", "")))
    return ""
