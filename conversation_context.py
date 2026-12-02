"""Session-scoped conversational context: what the user is talking about.

Deterministic Python (no LLM calls, no new models). The state records the
subject of the conversation - documented features and vehicles - so follow-up
questions ("its", "it", "this system", "what happens if ...") are rewritten
into self-contained questions before routing. The state identifies the
referent only; it is never evidence. Every answer is still retrieved and
validated against the manuals.

The state is a plain dict owned by the caller (one per Gradio session). Every
function returns a new dict; shared objects (indexes, models, catalogue) are
read-only.

Resolution precedence:
  1. explicit vehicles/features in the current question;
  2. explicit selections/corrections (replies to a pending question);
  3. a relevant pending clarification;
  4. the established feature/vehicle context;
  5. the existing history-based routing fallback.
"""
from __future__ import annotations

import copy
import re
import time

from query_normalization import AFFIRM, NEGATE, _plain, has_operational
from requirements_grounding import GENERIC_HEADINGS, headings, navigation, normalized
from routing import _scope, _vehicle_only_follow_up, _vehicle_pattern

SINGULAR = r"\b(?:its|it|(?:this|that|the) (?:feature|system|function|assist|assistant|mode))\b"
PLURAL = r"\b(?:their|they|them|(?:these|those|both) (?:features|systems|functions))\b"
DUMMY_IT = (r"\b(?:is|was|isn'?t) it (?:possible|safe|okay|ok|normal|true|necessary|legal|recommended|advisable|"
            r"better|easier|easy)\b|\bit(?:'s| is) (?:possible|safe|okay|ok|normal|true|necessary|recommended|"
            r"advisable|raining|snowing|dark)\b")
OPENER = (r"^(?:and|also|so|then|what about|how about|what if|what happens (?:if|when)|"
          r"what (?:should|do) i do (?:if|when))\b")
COMPARISON = r"\b(?:compare[sd]?|comparison|versus|vs|differ\w*|both|same|similar|than)\b"
WHILE_OPENER =r"^(?:what if|what happens (?:if|when)|what (?:should|do) i do (?:if|when))\b"
# Headings that are instructions or document furniture rather than feature names.
HEADING_STOP = set("to for when the these this a an my your our how what where which with press definition "
                   "displays learn available".split())
DOC_WORDS = set("manual guide features symbols information version tip vehicles".split())
MAX_LOG = 12


def new_state():
    return {"active_vehicles": [], "active_features": [], "pending": None, "rejected": [],
            "last_resolved_question": None, "conversation_scope": None, "resolved_turns": []}


def _single_space(text):
    return " ".join(str(text or "").split())


class ConversationContext:
    def __init__(self, units, manuals, normalizer):
        started = time.perf_counter()
        self.manuals = {m["manual_id"]: m for m in manuals}
        self.order = [m["manual_id"] for m in manuals]
        self.pattern, self.aliases = _vehicle_pattern(manuals)
        # Documented feature identities: "ABBR (Expansion)" pairs from the manuals
        # (the normalizer's registry) plus feature-like section headings.
        catalogue = {}
        for (abbr, owner), entry in normalizer.abbreviations.items():
            if len(abbr) >= 3:
                feature = catalogue.setdefault(abbr, {"key": abbr, "abbreviation": abbr,
                                                      "name": entry["expansion"], "owners": set()})
                feature["owners"].add(owner)
        by_expansion = {normalized(f["name"]): key for key, f in catalogue.items()}
        for unit in units:
            if navigation(unit):
                continue
            for heading in headings(unit):
                name = _single_space(heading)
                pair = re.fullmatch(r"([A-Z]{2,6}) \((.+)\)", name)
                key = (pair[1] if pair and pair[1] in catalogue else name if name in catalogue
                       else by_expansion.get(normalized(name)))
                if key:
                    catalogue[key]["owners"].add(unit["manual_id"])
                elif self._feature_like(name):
                    catalogue.setdefault(normalized(name), {"key": normalized(name), "abbreviation": None,
                                                            "name": name, "owners": set()})["owners"].add(unit["manual_id"])
        self.catalogue = catalogue
        self.patterns = []
        for key, feature in catalogue.items():
            if feature["abbreviation"]:
                self.patterns.append((re.compile(r"\b" + feature["abbreviation"] + r"\b"), key))
            words = re.findall(r"[A-Za-z0-9]+", feature["name"])
            self.patterns.append((re.compile(r"\b" + r"[\s-]*".join(map(re.escape, words)) + r"\b", re.I), key))
        self.build_seconds = time.perf_counter() - started

    # ------------------------------------------------------------------ catalogue
    @staticmethod
    def _feature_like(name):
        if not re.fullmatch(r"[A-Za-z][A-Za-z'’&/ -]*[A-Za-z]", name):
            return False
        words = re.findall(r"[A-Za-z]+", name)
        first = words[0].lower()
        if not 1 <= len(words) <= 5 or first in HEADING_STOP or any(w.lower() in DOC_WORDS for w in words):
            return False
        if len(words) > 1 and first.endswith("ing"):                  # "Using BlueCruise on the road"
            return False
        if len(words) == 1 and len(words[0]) < 5:
            return False
        return normalized(name).replace(" ", "") not in GENERIC_HEADINGS

    def features_in(self, text):
        """Documented features named in the text: [(position, key, surface)], longest match wins."""
        found = sorted(((m.start(), m.end(), key) for rx, key in self.patterns for m in rx.finditer(text)),
                       key=lambda x: (x[0] - x[1], x[0]))
        taken, first = [], {}
        for start, end, key in found:
            if any(start < b and a < end for a, b in taken):
                continue
            taken.append((start, end))
            if key not in first or start < first[key][0]:
                first[key] = (start, text[start:end])
        return sorted((start, key, surface) for key, (start, surface) in first.items())

    def vehicles_in(self, text):
        """(vehicles named, any vehicle named). An unsupported vehicle gives ([], True)."""
        scope, _, scoped = _scope(_single_space(text), self.pattern, self.aliases, self.order)
        return (list(scope) if scoped else []), scoped

    def _entry(self, key, surface, status, **extra):
        f = self.catalogue[key]
        display = f"{f['abbreviation']} ({f['name']})" if f["abbreviation"] else surface
        return {"key": key, "display": display, "abbreviation": f["abbreviation"],
                "name": f["name"] if f["abbreviation"] else surface,
                "manual_ids": [m for m in self.order if m in f["owners"]], "status": status, **extra}

    def _vehicle(self, manual_id, source):
        return {"manual_id": manual_id, "name": self.manuals[manual_id]["vehicle"], "source": source}

    # ------------------------------------------------------------------ state helpers
    def begin(self, state, history):
        """The session state for this turn. An empty conversation has no context."""
        if not history or not isinstance(state, dict):
            return new_state()
        fresh = new_state()
        fresh.update(copy.deepcopy(state))
        return fresh

    def normalizer_pending(self, state):
        """Pending interpretation for the normalizer: a clarification it asked, or an
        assumed (unconfirmed) feature the user may still confirm or reject."""
        pending = state.get("pending")
        if pending and pending.get("kind") == "clarify":
            return pending
        assumed = next((f for f in state["active_features"] if f["status"] == "assumed" and f.get("from")), None)
        if assumed:
            return {"kind": "assumed", "token": assumed["from"], "original": assumed.get("origin", ""),
                    "options": [[assumed["abbreviation"] or assumed["name"], assumed["name"]]]}
        return None

    def routing_history(self, history, state):
        """History for the existing routing fallback, with user turns replaced by
        their resolved form (e.g. "LTS" already interpreted as LTA)."""
        resolved = {original: final for original, final in state.get("resolved_turns", [])}
        return [dict(t, content=resolved.get(_single_space(t.get("content")), t.get("content")))
                if t.get("role") == "user" and isinstance(t.get("content"), str) else t for t in history]

    @staticmethod
    def _scope_label(state):
        features, vehicles = state["active_features"], state["active_vehicles"]
        if len(vehicles) > 1:
            return "comparison"
        if len(features) > 1:
            return "multi_feature"
        if features:
            return "single_feature"
        return "vehicle" if vehicles else None

    def _reject(self, state, features):
        keys = {f["key"] for f in features}
        state["rejected"] = [{"token": f.get("from"), "key": f["key"], "display": f["display"]} for f in features]
        state["active_features"] = [f for f in state["active_features"] if f["key"] not in keys]
        if not state["active_features"]:
            state["active_vehicles"] = [v for v in state["active_vehicles"] if v["source"] == "explicit"]
        state["pending"] = None
        state["conversation_scope"] = self._scope_label(state)
        return state

    def _log(self, state, raw, final):
        state["last_resolved_question"] = final
        state["resolved_turns"] = (state["resolved_turns"] + [[_single_space(raw), final]])[-MAX_LOG:]
        state["conversation_scope"] = self._scope_label(state)

    @staticmethod
    def _reference(question):
        """First referring expression ("it", "its", "this system", "their"), ignoring dummy "it"."""
        dummy = [m.span() for m in re.finditer(DUMMY_IT, question, re.I)]
        best = None
        for pattern, plural in ((SINGULAR, False), (PLURAL, True)):
            for m in re.finditer(pattern, question, re.I):
                if any(a <= m.start() < b for a, b in dummy):
                    continue
                if best is None or m.start() < best[0]:
                    best = (m.start(), m.end(), m.group(), plural)
                break
        return best

    def _rewrite(self, question, features, vehicles, reference, also=False):
        """A self-contained question: the referring expression becomes the feature
        name; the vehicle is added when the question names none. Everything else
        (negation, conditions, numbers, comparison words) is kept verbatim."""
        display = " and ".join(f["display"] for f in features)
        text = question.strip()
        if reference:
            start, end, word, _ = reference
            replacement = f"the {display}" if word.lower() in ("its", "their") else display
            if start == 0:
                replacement = replacement[0].upper() + replacement[1:]
            text = text[:start] + replacement + text[end:]
        else:
            cut = re.search(r"[?.!]*\s*$", text).start()
            joiner = " while using " if re.match(WHILE_OPENER, _plain(text)) else " for "
            text = text[:cut] + joiner + display + text[cut:]
        if vehicles:
            cut = re.search(r"[?.!]*\s*$", text).start()
            text = (text[:cut] + (" and the " if also else " in the ")
                    + " and the ".join(self.manuals[m]["vehicle"] for m in vehicles) + text[cut:])
        return text

    @staticmethod
    def _listing(features):
        names = [f"**{f['display']}**" for f in features]
        return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]

    @staticmethod
    def _mentions(reply, feature):
        names = [feature["name"].lower()] + ([feature["abbreviation"].lower()] if feature["abbreviation"] else [])
        return any(re.search(r"\b" + re.escape(n) + r"\b", reply) for n in names)

    # ------------------------------------------------------------------ replies to a pending reference question
    def reply(self, question, state):
        """Answer to "which feature do you mean?" or to an operating-instruction
        confirmation. Returns None when nothing of this kind is pending."""
        pending = state.get("pending")
        if not pending or pending.get("kind") != "reference":
            return None
        started = time.perf_counter()
        s = copy.deepcopy(state)
        s["pending"] = None
        plain = _plain(question)
        affirm, negate = bool(re.match(AFFIRM, plain)), bool(re.match(NEGATE, plain))
        options = pending["features"]
        short = len(plain.split()) <= 4 or affirm or negate
        named = [f for f in options if short and self._mentions(plain, f)]

        def done(**kw):
            kw.setdefault("question", question)
            kw.setdefault("notice", "")
            return dict(kw, state=s, seconds=time.perf_counter() - started)

        if len(named) == 1 or (affirm and len(options) == 1 and not named):
            chosen = dict(named[0] if named else options[0], status="confirmed")
            s["active_features"] = [chosen]
            vehicles = [v["manual_id"] for v in s["active_vehicles"]]
            final = self._rewrite(pending["original"], [chosen], vehicles, self._reference(pending["original"]))
            self._log(s, question, final)
            return done(status="selected", question=final, reason=f"user selected {chosen['display']}")
        if affirm:
            s["pending"] = pending
            return done(status="clarify", reason="confirmation is ambiguous between several features",
                        notice=f"“{pending['word']}” could refer to more than one feature. Did you mean "
                               f"{self._listing(options)}? Please name the one you meant.")
        if negate and pending.get("confirm"):
            feature = options[0]
            self._reject(s, [feature])
            return done(status="rejected", reason="user rejected the assumed feature",
                        notice=f"Understood — I won't assume that “{feature.get('from')}” means "
                               f"{feature['abbreviation'] or feature['name']}. Could you give the feature name as it "
                               f"appears in your manual, or describe what the feature does?")
        if negate:
            return done(status="clarify", reason="user rejected the offered features",
                        notice="Understood. Which feature do you mean? Please give its name as it appears in the manual.")
        return done(status="unrelated", reason="pending question dropped; processed as a new question")

    # ------------------------------------------------------------------ main resolution
    def resolve(self, raw, question, state, normalization):
        """Resolve the referent of `question` (already spelling-normalized) and
        return the self-contained question plus the updated session state."""
        started = time.perf_counter()
        s = copy.deepcopy(state)
        out = {"status": "none", "question": question, "notice": "", "reason": ""}

        def done(**kw):
            out.update(kw)
            out.update(state=s, seconds=time.perf_counter() - started)
            return out

        status = normalization["status"]
        if status == "clarify":                                       # the normalizer asked the user
            if normalization.get("pending"):
                s["pending"] = normalization["pending"]
            return done(status="pending", reason="clarification asked")
        if status == "conversation":
            return done(status="none", reason="nothing to resolve")
        assumed = [f for f in s["active_features"] if f["status"] == "assumed"]
        if status == "acknowledged":
            for f in assumed:
                f["status"] = "confirmed"
            s["pending"] = None
            return done(status="confirmed", reason="user confirmed the assumed feature")
        if status == "rejected":
            self._reject(s, assumed)
            return done(status="rejected", reason="user rejected the assumed feature")
        s["pending"] = None
        if normalization.get("reason", "").startswith("confirmed"):   # "Yes — and what are its ...?"
            for f in assumed:
                f["status"] = "confirmed"

        features = self.features_in(question)
        vehicles, vehicle_named = self.vehicles_in(question)
        reference = self._reference(question)
        opener = re.match(OPENER, _plain(question))
        active = s["active_features"]
        follow = bool(reference and (not features or reference[0] < features[0][0])) or bool(opener and not features)
        if vehicle_named and not vehicles:                            # an unsupported vehicle: a new question
            follow = False

        # A vehicle-only follow-up ("What about the Porsche?"): same subject, new vehicle.
        if vehicles and not features and active and _vehicle_only_follow_up(_single_space(question), self.pattern):
            s["active_vehicles"] = [self._vehicle(m, "explicit") for m in vehicles]
            self._log(s, raw, question)
            return done(status="vehicle_switch", reason="vehicle changed; feature kept")

        if follow and active:
            # The referring expression keeps the active feature(s); a vehicle named in
            # the question replaces the vehicle scope, or joins it for a comparison
            # ("Compare it with the Bronco", "Does it work the same way in the BMW?").
            carried = active
            added = []                                                # earlier vehicles kept for a comparison
            if vehicles and re.search(COMPARISON, question, re.I):
                added = [v["manual_id"] for v in s["active_vehicles"] if v["manual_id"] not in vehicles]
                vehicles = [m for m in self.order if m in set(added) | set(vehicles)]
            if carried:
                word = reference[2] if reference else "this"
                plural = reference[3] if reference else len(carried) > 1
                if not plural and len(carried) > 1:                   # "it" with several active features
                    s["pending"] = {"kind": "reference", "features": carried, "original": question, "word": word}
                    return done(status="clarify", reason="several active features",
                                notice=f"Which feature do you mean by “{word}”: {self._listing(carried)}?")
                if has_operational(question) and any(f["status"] == "assumed" for f in carried):
                    feature = next(f for f in carried if f["status"] == "assumed")
                    s["pending"] = {"kind": "reference", "features": [feature], "original": question,
                                    "word": word, "confirm": True}
                    return done(status="clarify", reason="operating instruction for an unconfirmed feature",
                                notice=f"Before I give operating instructions, please confirm: by “{word}”, do you "
                                       f"mean **{feature['display']}**? You originally asked about "
                                       f"“{feature.get('from')}”, which the supplied manuals do not use.")
                if vehicles:
                    s["active_vehicles"] = [self._vehicle(m, "explicit") for m in vehicles]
                context_vehicles = added if vehicles else [v["manual_id"] for v in s["active_vehicles"]]
                final = self._rewrite(question, carried, context_vehicles, reference, also=bool(vehicles))
                notice = " ".join(f"*Still assuming “{f.get('from')}” means **{f['display']}** — "
                                  f"say no if you meant something else.*" for f in carried if f["status"] == "assumed")
                self._log(s, raw, final)
                return done(status="followup", question=final, notice=notice,
                            reason=f"“{word}” refers to {' and '.join(f['display'] for f in carried)}")

        if follow and not active and reference and s["rejected"]:
            rejected = s["rejected"][0]
            return done(status="clarify", reason="the only candidate referent was rejected",
                        notice=f"I'm not sure what “{reference[2]}” refers to — you indicated that "
                               f"“{rejected['token']}” does not mean {rejected['display']}. Which feature do you "
                               f"mean? Please give its name as it appears in the manual.")

        if (follow and reference and not active and not s["active_vehicles"]
                and (s["resolved_turns"] or state.get("pending"))):
            # "it" in an ongoing conversation with nothing established to refer to
            # (e.g. a clarification was never answered): ask rather than search every manual.
            word = reference[2]
            options = [self._entry(a, a, "explicit") for a, _ in (state.get("pending") or {}).get("options", [])
                       if a in self.catalogue]
            if options:
                s["pending"] = {"kind": "reference", "features": options, "original": question, "word": word}
                return done(status="clarify", reason="no established referent; earlier candidates offered",
                            notice=f"Which feature do you mean by “{word}”: {self._listing(options)}?")
            return done(status="clarify", reason="no established referent",
                        notice=f"Which feature or vehicle do you mean by “{word}”? Please name it as it appears in the manual.")

        if features and not follow:                                   # an explicit new subject
            entries = []
            for _, key, surface in features:
                status_, extra = self._status(key, normalization)
                entries.append(self._entry(key, surface, status_, **extra))
            final, notice = question, ""
            if vehicles:
                s["active_vehicles"] = [self._vehicle(m, "explicit") for m in vehicles]
            else:
                common = set.intersection(*(set(f["manual_ids"]) for f in entries))
                earlier = [v["manual_id"] for v in s["active_vehicles"] if v["manual_id"] in common]
                if earlier and len(common) > 1:                       # documented for several vehicles:
                    cut = re.search(r"[?.!]*\s*$", final).start()   # keep the vehicle of the conversation
                    names = " and the ".join(self.manuals[m]["vehicle"] for m in earlier)
                    final = final[:cut] + f" in the {names}" + final[cut:]
                    notice = f"*Answering for the {names}, as earlier in this conversation.*"
                    s["active_vehicles"] = [v for v in s["active_vehicles"] if v["manual_id"] in earlier]
                else:
                    s["active_vehicles"] = [self._vehicle(m, "feature") for m in common] if len(common) == 1 else []
            s["active_features"] = entries
            s["rejected"] = []
            self._log(s, raw, final)
            return done(status="explicit", question=final, notice=notice,
                        reason="question names " + ", ".join(e["display"] for e in entries))

        # An independent question (or a follow-up with no established feature):
        # no feature is forced into it; the existing routing fallback applies.
        s["active_features"] = []
        if vehicles:
            s["active_vehicles"] = [self._vehicle(m, "explicit") for m in vehicles]
        elif vehicle_named:
            s["active_vehicles"] = []
        s["rejected"] = []
        self._log(s, raw, question)
        return done(status="independent", reason="no established feature applies")

    @staticmethod
    def _status(key, normalization):
        assumption = normalization.get("assumption")
        if assumption and assumption.get("to") == key:
            return "assumed", {"from": assumption["from"], "origin": normalization.get("original_question", "")}
        corrected = any(c.get("to") == key and c.get("expansion") for c in normalization.get("corrections", []))
        if corrected and normalization.get("clarification_of"):
            return "confirmed", {}
        if corrected:
            return "corrected", {}
        return "explicit", {}
