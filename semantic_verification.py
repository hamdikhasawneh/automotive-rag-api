"""Offline claim-level NLI with independent deterministic grounding checks."""

import json
import re
import time
from collections import Counter
from itertools import combinations

from answer_support import CONDITION, SAFETY, has, sentence_spans, terms
from enhanced_verification import ABSTENTION, canonical
from grounding import PAIRED_ACTIONS
from routing import _scope, _vehicle_pattern


MODEL = "cross-encoder/nli-MiniLM2-L6-H768"
ENTAILMENT = 0.90
CONTRADICTION = 0.05
# Match numbers with optional units. Version identifiers (e.g., "Toyota Safety Sense 3.0")
# are filtered out in quantities() by checking context.
NUMBER = re.compile(r"(?<!\w)[+−-]?\d[\d,.]*(?:\s*(?:mph|km/h|kph|km|miles?|seconds?|minutes?|hours?|%|°[cf]|lbs?|nm)(?!\w))?", re.I)
# Patterns that indicate a version identifier precedes the number
VERSION_CONTEXT = re.compile(r"\b(version|v|safety\s+sense|system|suite|package)\s*$", re.I)
VERSION_ID = re.compile(r"\d+(?:\.\d+)+$")
QUALIFIER = (
    SAFETY.replace("warning|", r"warning(?!\s+(?:lamp|light|indicator)\b)|") + "|" + CONDITION
    + r"|\b(?:not|never|no|cannot|can't|without|only|may|might|can|could|must|should|always|every|all|any|"
      r"guarantee\w*|up to(?=\s+(?:\d|full\b|half\b|one\b|two\b|three\b))|"
      r"at (?:most|least)|depending on|even if|risk|injur\w*|take over)\b"
)
INDICATOR = r"\bwarning\s+(?:lamps?|lights?|indicators?)\b"
STEP = re.compile(r"(^|(?<=[.!?])\s+)(?:step\s+)?\d+[.)]\s+(?=(?:press|select|tap|switch|turn|hold|release|pull|push|choose|enter)\b)", re.I)
RELATION = r"\b(?:appl(?:y|ies)|activates?|controls?|connects?|display(?:s)?|releases?|unlocks?|locks?|opens?|closes?|detects?)\b"
STEP_ACTION = re.compile(
    r"(?:^|[.!?:;,]|\b(?:first|then|next|finally)\b)\s*(?:\d+[.)]\s*)?"
    r"(?:press|select|tap|switch|turn|hold|release|pull|push|choose|enter|navigate to)\b([^.!?:;,]*)",
    re.I,
)


def sentences(text):
    return [text[start:end].strip() for start, end in sentence_spans(text, 0, len(text))]


def key(text):
    return canonical(text).casefold().rstrip(".")


def quantities(text):
    clean = STEP.sub(r"\1", key(text))
    values = []
    for match in NUMBER.finditer(clean):
        value = match.group().rstrip(".,")
        start = match.start()
        # Check if this number is preceded by a version context
        preceding = clean[max(0, start-30):start]
        if VERSION_ID.fullmatch(value) and VERSION_CONTEXT.search(preceding):
            continue  # Skip version identifiers
        values.append(value)
    return Counter(values)


def versions(text):
    output = set()
    clean = key(text)
    for match in NUMBER.finditer(clean):
        value = match.group().rstrip(".,")
        context = VERSION_CONTEXT.search(clean[max(0,match.start()-30):match.start()])
        if context and VERSION_ID.fullmatch(value):
            label = context[1]
            output.add(("version" if label in {"v","version"} else label, value))
    return output


def guard(claim, statement, owner, scopes, *, paraphrase=False):
    manuals, scoped = scopes
    if scoped and (len(manuals) != 1 or owner not in manuals):
        return "Vehicle ownership does not match the source."
    if not paraphrase and quantities(claim) - quantities(statement):
        return "A generated number or unit is absent from the supporting evidence."
    source_atoms = sentences(statement)
    atoms = {key(s) for s in source_atoms}
    if not paraphrase and quantities(claim) and key(claim) not in atoms:
        return "The generated wording changes the relationship of a documented quantity."
    if not paraphrase and has(QUALIFIER, claim) and key(claim) not in atoms:
        return "A condition, negation, safety qualification or certainty marker changed."
    anchored = [atom for atom in source_atoms if len(terms(claim) & terms(atom)) >= 2]
    if not paraphrase and anchored and all(has(QUALIFIER, atom) for atom in anchored) and key(claim) not in atoms:
        return "The relevant source statements require an explicit qualification."
    shared = terms(claim) & terms(statement)
    if len(shared) < 2:
        return "The statement does not retain enough explicit source terms to anchor its relationship."
    for first, second in PAIRED_ACTIONS:
        if ((has(first, claim) and not has(second, claim) and has(second, statement) and not has(first, statement))
                or (has(second, claim) and not has(first, claim) and has(first, statement) and not has(second, statement))):
            return "The generated operation reverses the documented operation."
    source_steps = [terms(match[1]) for match in STEP_ACTION.finditer(statement)]
    generated_steps = [terms(match[1]) for match in STEP_ACTION.finditer(claim)]
    positions = []
    for target in generated_steps:
        matching = [index for index, source in enumerate(source_steps) if len(target & source) >= 2]
        if len(matching) == 1:
            positions.append(matching[0])
    if positions != sorted(positions):
        return "The generated procedure reverses documented steps."
    source_relation = list(re.finditer(RELATION, statement, re.I))
    generated_relation = list(re.finditer(RELATION, claim, re.I))
    if len(source_relation) == len(generated_relation) == 1:
        left, right = source_relation[0], generated_relation[0]
        if (left[0].casefold() == right[0].casefold()
                and terms(statement[:left.start()]) & terms(claim[right.end():])
                and terms(statement[left.end():]) & terms(claim[:right.start()])
                and not terms(statement[:left.start()]) & terms(claim[:right.start()])
                and not terms(statement[left.end():]) & terms(claim[right.end():])
                and not has(r"\bby\b", statement + " " + claim)):
            return "The generated relation exchanges the documented actor and target."
    return None


def parse_answer(candidate):
    candidate = candidate.strip()
    # Archived outputs used JSON arrays. Live responses are plain prose.
    if candidate.startswith(("[\"", "[\n", "[ ", "[]")):
        try:
            paragraphs = json.loads(candidate)
        except ValueError:
            paragraphs = [candidate]
    else:
        paragraphs = re.split(r"\n\s*\n", candidate)
    if (not isinstance(paragraphs, list) or not paragraphs
            or any(not isinstance(p, str) or not p.strip() for p in paragraphs)):
        raise ValueError("Generated output contains no verifiable prose.")
    return paragraphs


class LocalClaimVerifier:
    def __init__(self):
        self.loaded = None

    def score(self, pairs):
        from environment import model_path
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if self.loaded is None:
            path = model_path(MODEL)
            options = dict(local_files_only=True, trust_remote_code=False)
            tokenizer = AutoTokenizer.from_pretrained(path, **options)
            model = AutoModelForSequenceClassification.from_pretrained(path, **options).eval()
            self.loaded = tokenizer, model
        tokenizer, model = self.loaded
        labels = {name.lower(): int(index) for index, name in model.config.id2label.items()}
        results = []
        for start in range(0, len(pairs), 8):
            batch = pairs[start:start + 8]
            encoded = tokenizer([p for p, _ in batch], [c for _, c in batch], padding=True,
                                truncation=False, return_tensors="pt")
            if encoded["input_ids"].shape[1] > 512:
                for pair in batch:
                    length = len(tokenizer(*pair, truncation=False)["input_ids"])
                    results.extend(self.score([pair]) if length <= 512 else [None])
                continue
            with torch.inference_mode():
                scores = torch.softmax(model(**encoded).logits, dim=-1).tolist()
            results.extend({name: row[index] for name, index in labels.items()} for row in scores)
        return results

    def verify(self, candidate, claims, manuals, record, *, incomplete=False):
        started = time.perf_counter()
        try:
            return self._verify(candidate, claims, manuals, record, incomplete)
        finally:
            record["nli_verification_seconds"] = time.perf_counter() - started

    def _verify(self, candidate, claims, manuals, record, incomplete):
        paragraphs = parse_answer(candidate)
        if incomplete and not claims and paragraphs == [ABSTENTION]:
            record["verification_method"] = "deterministic_abstention"
            return []
        if not claims or paragraphs == [ABSTENTION]:
            raise ValueError("The generated response does not match the evidence availability.")

        pattern, aliases = _vehicle_pattern(manuals)
        manual_ids = [manual["manual_id"] for manual in manuals]
        generated = []
        for paragraph in paragraphs:
            annotation = re.match(r"^\[([a-z0-9_]+)\]\s*", paragraph)
            owner = annotation[1] if annotation else None
            if owner and owner not in manual_ids:
                raise ValueError("Unknown generated vehicle attribution.")
            text = paragraph[annotation.end():] if annotation else paragraph
            paragraph_scope, _, paragraph_scoped = _scope(text, pattern, aliases, manual_ids)
            if not owner and paragraph_scoped and len(paragraph_scope) == 1:
                owner = paragraph_scope[0]
            for statement in sentences(text):
                clauses = re.split(r"\s*(?:;|,\s*(?:while|whereas|but)\b)\s*", statement)
                scopes = [_scope(clause, pattern, aliases, manual_ids) for clause in clauses]
                if (len(clauses) == 2 and all(scoped and len(scope) == 1 for scope, _, scoped in scopes)
                        and scopes[0][0] != scopes[1][0] and not owner):
                    statements = [(clause[:1].upper() + clause[1:].rstrip(".") + ".", scoped)
                                  for clause, scoped in zip(clauses, scopes)]
                else:
                    statements = [(statement, _scope(statement, pattern, aliases, manual_ids))]
                for clause, (scope, _, scoped) in statements:
                    if owner and not scoped:
                        scope, scoped = [owner], True
                    if owner and owner not in scope:
                        raise ValueError("Conflicting generated vehicle attribution.")
                    generated.append((clause, (scope, scoped)))

        passages = [sentences(source["text"]) for source in claims]
        if not generated or len(generated) > 24:
            raise ValueError("Generated response exceeds the bounded claim verification workload.")
        audit = record["nli_claims"] = []
        accepted = []
        coverage = set()
        matched = set()
        failed = False
        for claim, scope in generated:
            candidates = []
            claim_terms = terms(claim)

            def add(indices, atoms):
                premise = " ".join(atoms)
                overlap = len(claim_terms & terms(premise))
                if overlap:
                    candidates.append((overlap, indices, atoms, premise))

            for index, atoms in enumerate(passages):
                for start in range(len(atoms)):
                    for end in range(start + 1, min(len(atoms), start + 3) + 1):
                        add((index,), atoms[start:end])
                if len(atoms) > 3:
                    add((index,), atoms)

            # Pair relevant windows when each contributes distinct claim terms.
            singles = sorted(candidates, key=lambda row: (-row[0], len(row[3])))[:12]
            for left, right in combinations(singles, 2):
                i, j = left[1][0], right[1][0]
                if i == j or claims[i]["manual_id"] != claims[j]["manual_id"]:
                    continue
                left_terms, right_terms = claim_terms & terms(left[3]), claim_terms & terms(right[3])
                if left_terms - right_terms and right_terms - left_terms:
                    add((i, j), left[2] + right[2])

            candidates.sort(key=lambda row: (key(row[3]) != key(claim), -row[0], len(row[3])))
            candidates = candidates[:8]
            scores = self.score([(premise, claim) for _, _, _, premise in candidates]) if candidates else []
            checks = []
            for (_, indices, atoms, premise), score in zip(candidates, scores):
                owner = claims[indices[0]]["manual_id"]
                reason = guard(claim, premise, owner, scope)
                if reason is None and score is None:
                    reason = "The supporting context exceeds the NLI token limit."
                elif reason is None and (score["entailment"] < ENTAILMENT or score["contradiction"] > CONTRADICTION):
                    reason = "NLI did not establish entailment at the acceptance thresholds."
                # A broader premise does not imply the answer repeated every
                # condition. Coverage below credits only actual qualified text.
                source_ids = list(dict.fromkeys(s for i in indices for s in claims[i]["source_ids"]))
                checks.append({"source_indices": indices, "source_ids": source_ids, "atoms": atoms,
                               "premise": premise, "scores": score, "rejection": reason})
            owners = {claims[check["source_indices"][0]]["manual_id"] for check in checks
                      if check["rejection"] is None}
            if len(owners) > 1:
                for check in checks:
                    if check["rejection"] is None:
                        check["rejection"] = "Supporting statements have ambiguous vehicle ownership."
            best = max((check for check in checks if check["rejection"] is None),
                       key=lambda check: (len(check["source_indices"]) == 1,
                                          check["scores"]["entailment"]), default=None)
            audit.append({"claim": claim, "checks": checks, "accepted": best is not None})
            if best is None:
                failed = True
                continue
            indices = best["source_indices"]
            coverage.update(indices)
            for index in indices:
                for atom in passages[index]:
                    if (key(atom) == key(claim) or (has(INDICATOR, atom) and atom in best["atoms"]
                            and (best["atoms"] == [atom] or key(atom) in key(claim)))):
                        matched.add((index, key(atom)))
            accepted.append({"text": claim, "manual_id": claims[indices[0]]["manual_id"],
                             "source_ids": best["source_ids"]})
        if failed:
            raise ValueError("One or more generated claims failed evidence-level verification.")
        if coverage != set(range(len(claims))):
            raise ValueError("Generated claims did not cover all validated source passages.")
        if any((index, key(statement)) not in matched for index, atoms in enumerate(passages)
               for statement in atoms if has(QUALIFIER, statement) or has(INDICATOR, statement) or quantities(statement)):
            raise ValueError("Generated answer omitted a validated quantity, condition or safety qualification.")
        record["verification_method"] = "claim_nli_and_deterministic"
        return accepted
