"""Grounded Qwen answer generation with per-claim source validation."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import threading
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Any

import requests

from environment import ROOT, configure

configure()

import torch

from ingest import VERSION as INGEST_VERSION
from ingest import registry
from retrieval import SharedIndex
from routing import resolve, conversational_reply
from answer_support import align, answer_type
from hf_generation import LocalSynthesis
from semantic_verification import LocalClaimVerifier
from evidence_preparation import needs_synthesis
from controlled_synthesis import (
    PLAN_PROMPT, compose, default_plan, format_direct, narrow_comparison_facts, plan_schema, validate_plan,
)
from requirements_grounding import (
    discovery_matches, owned_units, passage_spans, prepare, repair_continuation_ownership, requirement_query,
    safety_reservations,
    shared_capabilities, understand, yes_no_lead,
)
import natural_composition
import answer_presentation as presentation
import evidence_recovery
from query_normalization import QueryNormalizer
from conversation_context import ConversationContext

STATELESS = object()   # ask(): no session state supplied (programmatic callers)


torch.set_num_threads(4)

from grounding import source_blocks, materialize, quantity_supported, requested_parts, evaluate_selection, applicable_slots, block_limit

VERSION = "qwen-source-spans-6-targeted-repair"
MODEL_NAME = "qwen2.5:3b"
MODEL_ENDPOINT = "http://127.0.0.1:11434"
EXPECTED_MANUAL_IDS = {
    "bmw_adas_2024",
    "ford_bronco_2024",
    "ford_mustang_mache_2024",
    "porsche_cayenne_quickstart",
    "toyota_land_cruiser_2027_assistance",
}
CAPABILITY_GROUP = {
    "automatic following-distance control": "following",
    "lane-departure warning": "lane",
    "automatic emergency braking": "collision",
}
MAX_QUESTION_LENGTH = 1200
MAX_CLAIMS = 8
MAX_SOURCES_PER_CLAIM = 3
MAX_PROMPT_BYTES = 24000
ANSWER_PROMPT = """Select verbatim source blocks. Their complete text will be displayed to the user.
For each requested part and vehicle select the smallest sufficient block. Add another only for a necessary condition or step. Reuse a block if it answers two parts.
Distinguish lock from unlock, activation from cancellation, and a reason from a feature description. Include relevant restrictions. Exclude related operations or menus.
Return [] for an unsupported part. Never infer a guarantee from an estimate."""

def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def latest_corpus() -> dict[str, Any]:
    files = sorted((ROOT / "results").glob("ingestion-*.json"))
    if not files:
        raise FileNotFoundError("The isolated ingestion corpus is missing.")
    corpus = json.loads(files[-1].read_text(encoding="utf-8"))
    if corpus.get("version") != INGEST_VERSION:
        raise RuntimeError("The isolated ingestion version changed; rebuild this copy's corpus.")
    current_hashes = [
        (row["manual_id"], row["sha256"]) for row in registry()
    ]
    corpus_hashes = [
        (row["manual_id"], row["sha256"]) for row in corpus["manuals"]
    ]
    if current_hashes != corpus_hashes:
        raise RuntimeError("A source PDF changed; refresh the isolated corpus before answering.")
    if {row["manual_id"] for row in corpus["manuals"]} != EXPECTED_MANUAL_IDS:
        raise RuntimeError("The isolated corpus must contain all five expected manuals.")
    repair_continuation_ownership(corpus["units"])
    return corpus


class Pipeline:
    def __init__(self, planner: str = "ollama", natural: bool = False) -> None:
        # Controlled synthesis is the default composition. The existing
        # natural composition and its verification remain available as an
        # opt-in mode; when it is rejected the controlled answer is shown.
        self.natural = natural
        self.http = requests.Session()
        self.http.trust_env = False
        response = self.http.get(MODEL_ENDPOINT + "/api/tags", timeout=(3, 10))
        response.raise_for_status()
        self.model_record = next(
            (
                model for model in response.json().get("models", [])
                if model.get("name") == MODEL_NAME
            ),
            None,
        )
        if self.model_record is None:
            raise RuntimeError(
                f"Existing local model {MODEL_NAME} is unavailable; no download was attempted."
            )
        self.corpus = latest_corpus()
        self.manuals = self.corpus["manuals"]
        self.manual_by_id = {manual["manual_id"]: manual for manual in self.manuals}
        self.index = SharedIndex(self.corpus)
        presentation.configure(self.index.units, self.manuals)
        self.normalizer = QueryNormalizer(self.index.units, self.manuals, self.index.reranker)
        self.context = ConversationContext(self.index.units, self.manuals, self.normalizer)
        self.lock = threading.RLock()
        self.local_synthesis = LocalSynthesis()
        self.planner = planner
        self.claim_verifier = LocalClaimVerifier()
        self.prompt_sha256 = _sha256(ANSWER_PROMPT)
        self.options = {
            "temperature": 0,
            "num_ctx": 4096,
            "num_thread": 6,
            "num_batch": 128,
        }

    def _generate(
        self,
        question: str,
        route: dict[str, Any],
        evidence: dict[str, dict[str, Any]],
        record: dict[str, Any],
    ) -> dict[str, Any]:
        blocks = source_blocks(evidence)
        passages = "\n".join(f"[{k}] {v['manual_id']} | {v['section']} | {v['text']}" for k,v in blocks.items())
        user_content = f"Current question: {question}\nResolved topic: {route['query']}\n{passages}"
        parts = requested_parts(question)
        user_content += "\nRequested parts:\n" + "\n".join(
            f"part{i}: {part}" for i,part in enumerate(parts,1))
        route["slots"] = applicable_slots(parts, [self.manual_by_id[d] for d in route["manual_ids"]])
        entries = {}
        for doc in route["manual_ids"]:
            ids = [k for k,v in blocks.items() if v["manual_id"] == doc]
            slots = {f"part{i}":{"type":"array","maxItems":min(block_limit(parts[i-1]),len(ids)),
                     "items":{"type":"string",**({"enum":ids} if ids else {})}}
                     for i in (slot+1 for slot in route["slots"][doc])}
            entries[doc] = {"type":"object","properties":slots,"required":list(slots),
                            "additionalProperties":False}
        schema = {"type":"object","properties":entries,"required":list(entries),
                  "additionalProperties":False}
        if len(user_content.encode("utf-8")) > MAX_PROMPT_BYTES:
            raise ValueError("Retrieved passages exceed the bounded generation prompt.")
        payload = {
            "model": MODEL_NAME,
            "stream": False,
            "keep_alive": "2h",
            "messages": [
                {"role": "system", "content": ANSWER_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "options": dict(self.options, num_predict=220),
            "format": schema,
        }
        started = time.perf_counter()
        response = self.http.post(
            MODEL_ENDPOINT + "/api/chat",
            json=payload,
            timeout=(5, 120),
        )
        response.raise_for_status()
        body = response.json()
        elapsed = time.perf_counter() - started
        record.setdefault("inference_calls", []).append({
            "stage": "grounded_answer_generation",
            "seconds": elapsed,
            "model": body.get("model"),
            "prompt_eval_count": body.get("prompt_eval_count"),
            "eval_count": body.get("eval_count"),
            "done_reason": body.get("done_reason"),
            "prompt_sha256": _sha256(user_content),
            "response_sha256": _sha256(body.get("message", {}).get("content", "")),
        })
        if body.get("error") or not body.get("done") or body.get("done_reason") == "length":
            raise ValueError("The local generator returned an incomplete response.")
        result = json.loads(body["message"]["content"])
        if not isinstance(result,dict) or any(not isinstance(result.get(doc),dict) for doc in entries):
            raise ValueError("Invalid per-vehicle selection")
        return result

    def _plan(self, route, facts, record, cancelled):
        user = json.dumps({
            "question": route["query"],
            "dimensions": {
                group["dimension"]: {
                    key: [
                        self.manual_by_id[facts[key]["manual_id"]]["vehicle"],
                        facts[key].get("feature", ""),
                    ] for key in group["fact_ids"]
                } for group in default_plan(facts)
            },
        }, ensure_ascii=False, separators=(",", ":"))
        limit = min(192, max(48, 12 + 6 * len(facts)))
        if getattr(self, "_request_planner", self.planner) == "huggingface":
            return self.local_synthesis.complete(
                PLAN_PROMPT, user, record, cancelled, limit=limit, stage="hf_controlled_planning"
            )
        started = time.perf_counter()
        call = {"stage": "ollama_controlled_planning", "model": MODEL_NAME}
        record["inference_calls"].append(call)
        try:
            response = self.http.post(MODEL_ENDPOINT + "/api/chat", json={
                "model": MODEL_NAME, "stream": False, "keep_alive": "2h",
                "messages": [{"role": "system", "content": PLAN_PROMPT}, {"role": "user", "content": user}],
                "options": dict(self.options, num_predict=limit), "format": plan_schema(facts),
            }, timeout=(5, 75))
            response.raise_for_status()
            body = response.json()
        finally:
            call["seconds"] = time.perf_counter() - started
        call.update(input_tokens=body.get("prompt_eval_count"), output_tokens=body.get("eval_count"),
                    done_reason=body.get("done_reason"))
        for name in ("load_duration", "prompt_eval_duration", "eval_duration"):
            if isinstance(body.get(name), int):
                call[name.replace("_duration", "_seconds")] = body[name] / 1e9
        if body.get("error") or not body.get("done") or body.get("done_reason") == "length":
            raise ValueError("The local planner returned an incomplete response.")
        return body["message"]["content"]

    def _natural(self, question, route, facts, gaps, record, cancelled):
        payload = json.dumps({
            "question": question, "resolved_question": route["query"],
            "facts": {key: {"vehicle": self.manual_by_id[fact["manual_id"]]["vehicle"],
                            "feature": fact.get("feature"),
                            "requirement": fact["requirement_id"], "text": fact["text"],
                            "context_only": fact.get("reference",False)} for key,fact in facts.items()},
            "missing_requirements": [req.id for req in gaps],
        }, ensure_ascii=False)
        if getattr(self, "_request_planner", self.planner) == "huggingface":
            return self.local_synthesis.complete(natural_composition.PROMPT,payload,record,cancelled,
                                                 stage="hf_natural_composition")
        call={"stage":"ollama_natural_composition","model":MODEL_NAME}
        record["inference_calls"].append(call)
        started=time.perf_counter()
        try:
            response=self.http.post(MODEL_ENDPOINT+"/api/chat",json={
                "model":MODEL_NAME,"stream":False,"keep_alive":"2h",
                "messages":[{"role":"system","content":natural_composition.PROMPT},
                            {"role":"user","content":payload}],
                "options":dict(self.options,num_predict=512),
                "format":natural_composition.schema(facts),
            },timeout=(5,180))
            response.raise_for_status()
            body=response.json()
        finally:
            call["seconds"]=time.perf_counter()-started
        call.update(input_tokens=body.get("prompt_eval_count"),output_tokens=body.get("eval_count"),
                    done_reason=body.get("done_reason"))
        raw=body.get("message",{}).get("content","")
        record["raw_natural_answer"]=raw
        if body.get("error") or not body.get("done") or body.get("done_reason")=="length" or not raw:
            raise ValueError("Natural generation did not finish within its token limit.")
        return raw

    SEMANTIC_HEADING_MIN = 0.55

    def _semantic_heading(self, text, headings):
        """Best-matching feature heading for a description, using the existing embedder.

        Only multi-word feature names are candidates, and the match must reach
        SEMANTIC_HEADING_MIN cosine similarity; otherwise None (no inference)."""
        candidates = [h for h in dict.fromkeys(headings)
                      if 2 <= len(h.split()) <= 6 and not h.rstrip().endswith((":", "?"))
                      and not re.search(r"\b(?:prerequisites?|note|warning|settings|how to)\b", h, re.I)]
        if not candidates:
            return None
        cache = self.__dict__.setdefault("_heading_vectors", {})
        missing = [h for h in candidates if h not in cache]
        if missing:
            vectors = self.index.embedder.encode(missing, normalize_embeddings=True, convert_to_numpy=True,
                                                 show_progress_bar=False)
            cache.update(zip(missing, vectors))
        query = self.index.embedder.encode([text], normalize_embeddings=True, convert_to_numpy=True,
                                           show_progress_bar=False)[0]
        scored = sorted(((float(cache[h] @ query), h) for h in candidates), reverse=True)
        self.__dict__.setdefault("_semantic_audit", []).append((text, scored[:3]))
        best, heading = scored[0]
        runner_up = scored[1][0] if len(scored) > 1 else -1.0
        # Accept only a clear, lexically anchored match: one heading must stand
        # out from the rest and share a content word stem with the question.
        stem = lambda w: w.lower()[:5]
        anchored = {stem(w) for w in re.findall(r"[A-Za-z]{4,}", heading)} & {
            stem(w) for w in re.findall(r"[A-Za-z]{4,}", text)}
        if best >= self.SEMANTIC_HEADING_MIN and best - runner_up >= 0.05 and anchored:
            return heading
        return None

    def _cover(self, question, route, record, cancelled, finish):
        started = time.perf_counter()
        requirements = understand(question, route, self.index.units, semantic=self._semantic_heading)
        record["requirements"] = [req.record() for req in requirements]
        evidence, by_unit, candidates, coverage, facts = {}, {}, {}, [], []
        for req in requirements:
            if cancelled():
                return finish("Request cancelled.", "cancelled")
            owned, continued, references = owned_units(req, self.index.units)
            discover = req.feature == "@discovery"
            if discover:
                owned = [unit for unit in self.index.units if discovery_matches(unit, req)]
            eligible = owned + continued + ([] if owned else references)
            linked_ids = {unit["unit_id"] for unit in continued}
            reference_ids = {unit["unit_id"] for unit in references}
            # Prefer units that actually contain the requested relationship;
            # retain scoped context behind them for auditing an unsupported slot.
            preferred = [unit["unit_id"] for unit in eligible if passage_spans(
                unit, req, continuation=unit["unit_id"] in linked_ids,
                reference=unit["unit_id"] in reference_ids)]
            reserved = safety_reservations(req, eligible)
            # A definition question about a named feature reserves the feature's
            # first validated passage in document order: its defining description.
            if (req.intent == "description" and not req.feature.startswith("@")
                    and re.search(r"^\s*(?:what (?:is|are|does)|explain|describe|how does)\b", question, re.I)):
                defining = min((u for u in owned if u["unit_id"] in preferred),
                               key=lambda u: u.get("order", 0), default=None)
                if defining and defining["unit_id"] not in reserved:
                    reserved = [defining["unit_id"]] + list(reserved)
            request_route = dict(route, manual_ids=[req.manual_id], comparison=False,
                                 query=req.query if discover else requirement_query(req),
                                 requirement_unit_ids=[u["unit_id"] for u in eligible],
                                 requirement_support_ids=preferred,
                                 requirement_safety_ids=reserved)
            if discover:
                request_route["requirement_discovery_ids"] = request_route.pop("requirement_unit_ids")
            result = self.index.retrieve(request_route)
            for hit in result.get("candidate_scores", []):
                candidates.setdefault(hit["unit_id"], hit)
            retained = {}
            for unit in result["evidence"].values():
                key = by_unit.setdefault(unit["unit_id"], f"E{len(evidence)+1}")
                evidence[key] = retained[key] = unit
            supported = prepare(req, retained, owned, continued, references)
            facts.extend(supported)
            status = "unsupported" if not supported else (
                "partial" if all(fact["reference"] for fact in supported) else "supported"
            )
            coverage.append(dict(requirement_id=req.id, status=status,
                                 retrieved_unit_ids=[hit["unit_id"] for hit in result.get("candidate_scores", [])],
                                 retained_source_ids=list(retained),
                                 supporting_source_ids=list(dict.fromkeys(
                                     key for fact in supported for key in fact["source_ids"])),
                                 reason=("Only an explicit cross-reference or dependency was documented."
                                         if status == "partial" else
                                         "No retained source established the requested relationship."
                                         if status == "unsupported" else "")))
        record["retrieval_seconds"] = time.perf_counter() - started
        record["retrieval"] = dict(evidence=evidence, candidate_scores=list(candidates.values()),
                                   searched_manuals=route["manual_ids"])
        record["searched_manuals"] = route["manual_ids"]
        record["coverage"] = coverage
        gaps = [req for req, result in zip(requirements, coverage) if result["status"] != "supported"]
        shared_request = len(route["manual_ids"]) > 1 and re.search(
            r"\b(?:shared|in common|common to)\b", question, re.I)
        if not shared_request:
            # Bounded semantic evidence recovery for demonstrated gaps (one pass).
            recovery_started = time.perf_counter()
            recovered, recovered_evidence, audit = evidence_recovery.recover(
                question, route, requirements, coverage, facts, evidence, self.index, self.manual_by_id)
            audit["seconds"] = round(time.perf_counter() - recovery_started, 3)
            record["recovery"] = audit
            if recovered:
                evidence.update(recovered_evidence)
                facts.extend(recovered)
                covered = {f["manual_id"] for f in recovered}
                gaps = [req for req in gaps if req.manual_id not in covered]
        record["accepted_claims"] = facts
        record["missing_parts"] = [req.record() for req in gaps]
        if shared_request:
            by_capability = {}
            for fact in facts:
                if not fact["reference"]:
                    for capability in shared_capabilities(fact):
                        by_capability.setdefault(capability, set()).add(fact["manual_id"])
            owners = set(route["manual_ids"])
            verified_shared = {name for name, supported in by_capability.items() if supported == owners}
            record["shared_capability_coverage"] = {
                name: sorted(supported) for name, supported in by_capability.items()
            }
            if not verified_shared:
                intro = ("The supplied manuals don't establish a specific driver-assistance capability "
                         "shared by every vehicle in the comparison.")
                overlap = max(sorted(by_capability), key=lambda name: len(by_capability[name]), default=None)
                if overlap is None or len(by_capability[overlap]) < 2:
                    record["answer_backend"] = "insufficient_evidence"
                    return finish(intro, "insufficient_evidence", citations=[])
                covered = by_capability[overlap]
                missing = [self.manual_by_id[owner]["vehicle"] for owner in route["manual_ids"]
                           if owner not in covered]
                best = {}
                # Prefer each owner's fact from the capability's own group, so
                # one documented example per vehicle is presented side by side.
                home = CAPABILITY_GROUP.get(overlap)
                for fact in sorted(facts, key=lambda fact: fact["dimension"] != home):
                    if overlap in shared_capabilities(fact) and not fact["reference"]:
                        best.setdefault(fact["manual_id"], fact)
                best = {owner: best[owner] for owner in route["manual_ids"] if owner in best}
                if overlap == "automatic following-distance control":
                    for fact in facts:
                        if fact["reference"] and fact["manual_id"] not in covered:
                            best.setdefault(fact["manual_id"], fact)
                indexed = {f"F{i}": fact for i, fact in enumerate(best.values(), 1)}
                # Use the existing renderer for citation validation, with one
                # documented example per owner and a separate context group.
                plan = default_plan(indexed)
                answer, citations = compose(plan, indexed, self.manual_by_id, evidence, overview_enabled=False)
                record.update(answer_backend="validated_evidence", facts=indexed, answer_plan=plan)
                presented = presentation.shared_overlap(
                    route, {f"A{i}": fact for i, fact in enumerate(facts, 1)}, best, by_capability,
                    self.manual_by_id, evidence, missing)
                if presented:
                    record["presentation"] = "shared_overlap"
                    return finish(presented, "partial_answer", citations=citations)
                return finish(intro + f" **Closest documented overlap:** {overlap} "
                              f"({len(covered)} of {len(owners)}). The supplied evidence does not "
                              f"establish that capability for {', '.join(missing)}.\n\n" + answer,
                              "partial_answer", citations=citations)
            facts = [fact for fact in facts if shared_capabilities(fact) & verified_shared]
            indexed = {f"F{i}": fact for i, fact in enumerate(facts, 1)}
            answer, citations = compose(default_plan(indexed), indexed, self.manual_by_id, evidence)
            record["answer_backend"] = "validated_evidence"
            record["facts"] = indexed
            return finish("**Documented across all requested vehicles:** "
                          + ", ".join(sorted(verified_shared)) + ".\n\n" + answer,
                          "grounded_answer", citations=citations)
        if not facts:
            record["answer_backend"] = "insufficient_evidence"
            if requirements and all(req.intent == "warranty" for req in requirements):
                return finish("The supplied guide does not establish the requested warranty period.",
                              "insufficient_evidence", citations=[])
            return finish("I couldn't establish the requested information from the supplied manuals.",
                          "insufficient_evidence", citations=[])
        indexed = {f"F{i}": fact for i, fact in enumerate(facts, 1)}
        record["facts"] = indexed
        plan = default_plan(indexed)
        focused = len(route["manual_ids"]) == 1 and (
            all(req.intent == "response" for req in requirements)
            or (not gaps and route["comparison"] and bool(
                narrow_comparison_facts(question, evidence, route["manual_ids"])
            ))
        )
        synthesize = not focused and bool(route["comparison"] or needs_synthesis(question, route))
        # The planner only orders dimension groups and owners; each owner's
        # facts are rendered in source order. With one group and one owner
        # its output cannot change the answer, so the call is skipped.
        orderable = (len({f["dimension"] for f in indexed.values()}) > 1
                     or len({f["manual_id"] for f in indexed.values()}) > 1)
        natural = getattr(self, "_request_natural", self.natural)
        procedure = bool(requirements) and all(req.intent in {"operation","apply","release"} for req in requirements)
        # A question-aware presentation is built from the facts alone and does
        # not use the planner's order; when it applies, planning is skipped.
        presented = (presentation.present(question, route, indexed, self.manual_by_id, evidence,
                                          requirements, record.get("coverage"))
                     if synthesize and not natural and not procedure else None)
        if synthesize and presented:
            record.update(planning_succeeded=None, answer_backend="controlled_plan",
                          planning_skipped="The question-aware presentation does not use the plan order.")
        elif synthesize and not orderable:
            record.update(planning_succeeded=None, answer_backend="controlled_plan",
                          planning_skipped="A single group from one vehicle has only one order.")
        elif synthesize:
            try:
                raw_plan = self._plan(route, indexed, record, cancelled)
                record["raw_plan"] = raw_plan
                plan = validate_plan(raw_plan, indexed)
                record.update(planning_succeeded=True, answer_backend="controlled_plan")
            except (ValueError, KeyError, TypeError, RuntimeError, requests.RequestException) as exc:
                record.update(planning_succeeded=False, answer_backend="controlled_fallback",
                              planning_fallback_reason=str(exc))
        else:
            record["answer_backend"] = "validated_evidence"
            if len(set(fact["manual_id"] for fact in facts)) == 1:
                for fact in indexed.values():
                    intent = next((req.intent for req in requirements if req.id == fact["requirement_id"]),
                                  "description")              # recovered evidence answers the question as asked
                    fact["text"] = format_direct(
                        fact["text"], "action" if intent in {"operation","apply","release"} else intent
                    )
        if cancelled():
            return finish("Request cancelled.", "cancelled")
        record["answer_plan"] = plan
        answer, citations = compose(plan, indexed, self.manual_by_id, evidence)
        fallback_backend = record["answer_backend"]
        record["natural_generation_enabled"] = natural
        if synthesize and natural:
            answer, citations = self._verified_natural(question, route, indexed, gaps, record, cancelled,
                                                        evidence, answer, citations, fallback_backend, procedure)
        if cancelled():
            return finish("Request cancelled.", "cancelled")
        if record["answer_backend"] != "verified_natural" and not procedure:
            # Question-aware presentation of the validated facts (deterministic).
            presented = presented or presentation.present(question, route, indexed, self.manual_by_id, evidence,
                                                          requirements, record.get("coverage"))
            if presented:
                record["presentation"] = "restructured"
                answer = presented
            elif not re.search(r"(?m)^\d+\.\s", answer):
                record["presentation"] = "tidied"
                answer = presentation.tidy(answer)
        if not gaps and record["answer_backend"] != "verified_natural" and not answer.startswith(("**Yes", "**No")):
            lead = yes_no_lead(question, indexed, self.manual_by_id)
            if lead:
                answer = lead + "\n\n" + answer
                if record.get("presentation") == "tidied":
                    answer = presentation.tidy(answer)                # drop the body's repeat of the lead
        # Search scope is not answer scope: with no vehicle named and no
        # comparison, manuals that were only searched are not reported as gaps
        # once another manual answers the question.
        if gaps and not route.get("explicit_manual_ids") and not route.get("explicit_scope") \
                and not re.search(r"\b(?:compare|versus|vs|differen\w*|both|all|every|each|which vehicles)\b", question, re.I):
            answered = {fact["manual_id"] for fact in facts if not fact.get("reference")}
            if answered:
                record["searched_without_evidence"] = sorted({req.manual_id for req in gaps} - answered)
                gaps = [req for req in gaps if req.manual_id in answered]
        if gaps:
            missing = []
            for req in gaps:
                vehicle = self.manual_by_id[req.manual_id]["vehicle"]
                feature = {"@following": "adaptive cruise control capabilities",
                           "@lane": "lane assistance", "@overview": "driver assistance"}.get(req.feature, req.feature)
                if req.feature.startswith("@overview:"):
                    feature = req.feature.split(":", 1)[1].replace("_", " ") + " assistance"
                if req.intent == "release":
                    missing.append(f"{vehicle} — how to release the {feature or 'requested component'}")
                else:
                    label = feature or req.intent
                    missing.append(f"{vehicle} — {label}")
            answer += "\n\n**The supplied evidence does not fully establish:** " + "; ".join(dict.fromkeys(missing)) + "."
        return finish(answer, "partial_answer" if gaps else "grounded_answer", citations=citations)

    def _verified_natural(self, question, route, indexed, gaps, record, cancelled,
                          evidence, answer, citations, fallback_backend, procedure):
        try:
            raw = self._natural(question, route, indexed, gaps, record, cancelled)
            record["raw_natural_answer"] = raw
            verification_started = time.perf_counter()
            try:
                paragraphs = natural_composition.verify(
                    raw,indexed,self.manual_by_id,self.claim_verifier.score,record,procedure=procedure
                )
            finally:
                record["natural_verification_seconds"] = time.perf_counter() - verification_started
            answer,citations = natural_composition.render(
                paragraphs,indexed,self.manual_by_id,evidence,
                procedure=procedure,
            )
            record.update(natural_generation_accepted=True,answer_backend="verified_natural")
        except (ValueError,KeyError,TypeError,RuntimeError,requests.RequestException,OSError) as exc:
            record.update(natural_generation_accepted=False,natural_fallback_reason=str(exc),
                          answer_backend="natural_fallback",controlled_answer_backend=fallback_backend)
        return answer, citations

    def _format_answer(
        self,
        route: dict[str, Any],
        evidence: dict[str, dict[str, Any]],
        claims: list[dict[str, Any]],
        insufficient_evidence: bool,
        rejected: list[dict[str, str]],
        *,
        synthesis: bool = False,
        direct_kind: str = "",
    ) -> tuple[str, list[dict[str, Any]], str]:
        if not claims:
            note = (
                "I couldn't establish an answer from the supplied manual passages."
                if not rejected
                else "I couldn't safely verify a claim from the retrieved manual passages."
            )
            return note, [], "insufficient_evidence"

        comparison = route["comparison"] or len(route["manual_ids"]) > 1
        lines = []
        citations = []
        is_list_question = bool(
            re.search(
                r"\b(?:conditions?|prerequisites?|requirements?|steps?)\b",
                route["query"],
                re.I,
            )
        )
        if not synthesis and not comparison and len(claims) > 1 and is_list_question:
            lines.append("The manual lists these conditions:")
        for claim in claims:
            sources = [evidence[source_id] for source_id in claim["source_ids"]]
            pages = sorted({
                page for source in sources for page in source.get("pdf_pages", [])
            })
            if not pages:
                raise ValueError("A generated claim has no PDF page provenance.")
            manual = self.manual_by_id[claim["manual_id"]]
            page_label = "p." if len(pages) == 1 else "pp."
            citation = (
                f"{manual['name']}, PDF {page_label} "
                f"{', '.join(str(page) for page in pages)}"
            )
            text = format_direct(claim["text"], direct_kind) if direct_kind else claim["text"]
            if synthesis:
                lines.append(f"{text} [{citation}]")
            elif comparison:
                lines.append(f"- **{manual['vehicle']}:** {text} [{citation}]")
            elif len(claims) > 1:
                lines.append(f"- {text} [{citation}]")
            else:
                separator = "\n\n" if direct_kind == "action" and "\n" in text else " "
                lines.append(f"{text}{separator}[{citation}]")
            for source_id in claim["source_ids"]:
                unit = evidence[source_id]
                citations.append({
                    "manual_id": claim["manual_id"],
                    "manual_name": unit["manual_name"],
                    "source_id": source_id,
                    "unit_id": unit["unit_id"],
                    "pdf_pages": sorted(set(unit.get("pdf_pages", []))),
                    "claim": claim["text"],
                })

        if synthesis:
            lines = [" ".join(lines)]
        incomplete = insufficient_evidence
        covered_manuals = {claim["manual_id"] for claim in claims}
        if len(route["manual_ids"]) > 1 and covered_manuals != set(route["manual_ids"]):
            incomplete = True
        for doc in route["manual_ids"]:
            if comparison and doc not in covered_manuals:
                lines.append(f"{self.manual_by_id[doc]['vehicle']}: insufficient evidence.")
        if incomplete:
            lines.append(
                "The retrieved passages do not establish every requested detail."
            )
        status = "partial_answer" if incomplete else "grounded_answer"
        return "\n\n".join(lines), citations, status

    def ask(
        self,
        question: str,
        history: list[dict[str, Any]] | None = None,
        cancelled: Any = None,
        persist: bool = True,
        enhanced: bool = False,
        natural: bool | None = None,
        state: Any = STATELESS,
        backend: str | None = None,
    ) -> dict[str, Any]:
        """`natural` requests the optional natural composition for this
        question; None uses the launch default. `state` is the caller's
        session-scoped conversation state (None for a new session); the
        updated state is returned in record["conversation_state"]. Without it,
        conversational context is read from the visible history (fallback).
        `backend` ("ollama" or "huggingface") selects the inference backend for
        planning and natural composition for this request; None uses the
        launch default (--planner). Original v4 generation is Ollama-only."""
        if backend not in (None, "ollama", "huggingface"):
            raise ValueError(f"Unknown inference backend: {backend}")
        with self.lock:
            self._request_natural = self.natural if natural is None else bool(natural)
            self._request_planner = backend or self.planner
            return self._ask(question, history or [], cancelled or (lambda: False), persist, enhanced, state)

    def _ask(
        self,
        question: str,
        history: list[dict[str, Any]],
        cancelled: Any,
        persist: bool,
        enhanced: bool = False,
        state: Any = STATELESS,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        question = " ".join(str(question or "").split())
        record: dict[str, Any] = {
            "question": question,
            "pipeline_version": VERSION,
            "corpus_sha256": self.corpus["corpus_sha256"],
            "model_name": MODEL_NAME,
            "model_digest": self.model_record["digest"],
            "prompt_sha256": self.prompt_sha256,
            "inference_calls": [],
            "requested_backend": getattr(self, "_request_planner", self.planner),
            "answer_backend": "original_fallback" if enhanced else "original_v4",
        }

        def finish(answer: str, status: str, **extras: Any) -> dict[str, Any]:
            record.update(
                answer=answer,
                status=status,
                seconds=time.perf_counter() - started,
                **extras,
            )
            if persist:
                record["record_path"] = self.save_record(record)
            return record

        if not question:
            return finish("Please ask about the supplied vehicle manuals.", "empty")
        if len(question) > MAX_QUESTION_LENGTH:
            return finish("Please shorten your question to 1,200 characters.", "invalid")
        if cancelled():
            return finish("Request cancelled.", "cancelled")
        stateful = state is not STATELESS
        context_state = self.context.begin(state, history) if stateful else None
        if stateful:
            record["conversation_state"] = context_state
        social = conversational_reply(question)
        if social:
            return finish(social,"conversation",citations=[])
        raw_question = question
        if stateful:
            # A reply to "which feature do you mean?" (session state, no LLM calls).
            selection = self.context.reply(question, context_state)
            if selection:
                record["context"] = selection
                record["conversation_state"] = context_state = selection["state"]
                if selection["status"] in ("clarify", "rejected"):
                    status = "clarification" if selection["status"] == "clarify" else "rejected"
                    return finish(selection["notice"], status, citations=[])
                question = selection["question"]
        # Spelling and terminology normalization before routing (no LLM calls).
        if stateful:
            normalization = self.normalizer.normalize(question, history,
                                                      pending=self.context.normalizer_pending(context_state))
        else:
            normalization = self.normalizer.normalize(question, history)
        record["normalization"] = normalization
        notices = []
        if normalization["status"] in ("corrected", "assumed", "carried"):
            question = normalization["normalized_question"]
            if normalization.get("assumption"):
                record["assumed_feature"] = normalization["assumption"]
            if normalization.get("notice"):
                notices.append(normalization["notice"])
        if stateful and record.get("context", {}).get("status") == "selected":
            pass                                                      # already resolved by the user's selection
        elif stateful:
            # Conversational context: rewrite follow-ups into self-contained questions.
            context = self.context.resolve(raw_question, question, context_state, normalization)
            record["context"] = context
            record["conversation_state"] = context_state = context["state"]
            if context["status"] == "clarify":
                return finish(context["notice"], "clarification", citations=[])
            question = context["question"]
            if context.get("notice"):
                notices.append(context["notice"])
        if normalization["status"] in ("clarify", "acknowledged", "rejected", "conversation"):
            # A question back to the user, or a conversational acknowledgement: no retrieval.
            status = "clarification" if normalization["status"] == "clarify" else normalization["status"]
            return finish(normalization["notice"], status, citations=[])
        if question != raw_question:
            record["normalized_question"] = question
        if notices:
            plain_finish = finish

            def finish(answer: str, status: str, **extras: Any) -> dict[str, Any]:
                return plain_finish("\n\n".join(notices) + "\n\n" + answer, status, **extras)
        route = resolve(question, self.context.routing_history(history, context_state) if stateful else history,
                        self.manuals)
        record["route"] = route
        if not route["manual_ids"]:
            names = ", ".join(manual["vehicle"] for manual in self.manuals)
            return finish(f"Please specify one of the indexed manuals: {names}.", "clarification")

        try:
            if enhanced:
                return self._cover(question, route, record, cancelled, finish)
            retrieval_started = time.perf_counter()
            retrieval = self.index.retrieve(route)
            record["retrieval_seconds"] = time.perf_counter() - retrieval_started
            record["retrieval"] = retrieval
            record["searched_manuals"] = list(route["manual_ids"])
            evidence = retrieval.get("evidence", {})
            if not evidence:
                return finish(
                    "The indexed manual passages do not establish an answer to that question.",
                    "insufficient_evidence",
                )
            generated = self._generate(question, route, evidence, record)
            record["selection"] = generated
            claims, rejected, missing = evaluate_selection(generated, requested_parts(question), source_blocks(evidence), evidence, route, aligner=align)
            record["missing_parts"] = missing
            record["accepted_claims"] = claims
            record["rejected_claims"] = rejected
            if cancelled():
                return finish("Request cancelled.", "cancelled")
            answer, citations, status = self._format_answer(
                route,
                evidence,
                claims,
                bool(missing),
                rejected,
            )
            if missing and not claims:
                kind=answer_type(missing[0]["part"])
                detail={"price":"the requested price","duration":"the requested time","count":"the requested count","distance":"the requested distance","speed":"the requested speed"}.get(kind,"that information")
                universal=re.search(
                    r"\b(?:every|each|all models?|all vehicles?|across (?:all|every)|universally)\b",
                    missing[0]["part"],
                    re.I,
                )
                if universal:
                    answer="The supplied manual passages do not establish a universal or every-vehicle answer to this question."
                else:
                    answer=f"The supplied manual passages do not specify {detail}."
            record["citations"] = citations
            return finish(answer, status)
        except (
            requests.RequestException,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
        ) as exc:
            record["error"] = str(exc)
            return finish(
                "I couldn't complete a grounded answer. Please retry or narrow the question.",
                "error",
            )

    @staticmethod
    def save_record(record: dict[str, Any]) -> str:
        results = ROOT / "results"
        results.mkdir(parents=True, exist_ok=True)
        filename = (
            "question-"
            + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "-"
            + uuid.uuid4().hex[:6]
            + ".json"
        )
        path = results / filename
        with path.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2)
        return str(path)
