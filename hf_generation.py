"""Lazy local synthesis over claims already validated by v4."""

import json
import time

import torch

from environment import HF_LLM_DIR


SNAPSHOT = HF_LLM_DIR          # local Qwen2.5-3B-Instruct snapshot (RAG_HF_LLM_DIR; see environment.py)
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
MAX_NEW_TOKENS = 512
SYSTEM_PROMPT = (
    "Answer the user's question directly using only the supplied evidence. Explain relevant facts "
    "and relationships naturally. For comparisons, integrate supported similarities and differences. "
    "Include only information relevant to the question. Preserve technical conditions, quantities, "
    "component relationships, negations and safety qualifications. Do not introduce unsupported "
    "conclusions or interpret missing evidence as feature absence. If the evidence is insufficient, "
    "say so. Return a concise natural-language answer."
)


class LocalSynthesis:
    def __init__(self):
        self.loaded = None

    def generate(self, question, route, claims, record, cancelled):
        user = json.dumps({
            "question": question,
            "resolved_question": route["query"],
            "evidence": [
                {"manual": claim["manual_id"], "text": claim["text"],
                 "source_ids": claim["source_ids"], "pdf_pages": claim["pdf_pages"]}
                for claim in claims
            ],
        }, ensure_ascii=False)
        return self.complete(SYSTEM_PROMPT, user, record, cancelled)

    def complete(self, system, user, record, cancelled, *, limit=MAX_NEW_TOKENS, stage="hf_synthesis"):
        from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria

        if self.loaded is None:
            started = time.perf_counter()
            local = dict(local_files_only=True, trust_remote_code=False)
            tokenizer = AutoTokenizer.from_pretrained(SNAPSHOT, **local)
            if not tokenizer.chat_template:
                raise ValueError("The local tokenizer has no official chat template.")
            model = AutoModelForCausalLM.from_pretrained(
                SNAPSHOT, dtype="auto", use_safetensors=True, **local
            ).eval()
            self.loaded = tokenizer, model
            record["hf_load_seconds"] = time.perf_counter() - started

        tokenizer, model = self.loaded
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        encoded = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(model.device)

        class Cancelled(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return cancelled()

        input_tokens = encoded["input_ids"].shape[-1]
        call = {"stage": stage, "model": MODEL_NAME, "input_tokens": input_tokens}
        record["inference_calls"].append(call)
        started = time.perf_counter()
        try:
            with torch.inference_mode():
                sequence = model.generate(
                    **encoded, do_sample=False, max_new_tokens=limit,
                    stopping_criteria=[Cancelled()],
                )
        finally:
            call["seconds"] = time.perf_counter() - started
        tokens = sequence[0, input_tokens:]
        call["output_tokens"] = len(tokens)
        call["hit_token_limit"] = len(tokens) >= limit
        if cancelled() or call["hit_token_limit"]:
            raise ValueError("Hugging Face generation was interrupted or reached the token cap.")
        return tokenizer.decode(tokens, skip_special_tokens=True)


def verify_synthesis(candidate, claims):
    """Require the full validated spans, in order, with only whitespace changes."""
    paragraphs = json.loads(candidate)
    if not isinstance(paragraphs, list) or len(paragraphs) != len(claims):
        raise ValueError("Generated answer did not preserve the validated evidence items.")
    verified = []
    for paragraph, claim in zip(paragraphs, claims):
        if not isinstance(paragraph, str) or paragraph.split() != claim["text"].split():
            raise ValueError("Generated wording could not be verified against the source spans.")
        verified.append(dict(claim, text=" ".join(paragraph.split())))
    return verified
