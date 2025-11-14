"""Prompt utilities for generating answers and rationales with causal LMs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data_loading import Example, load_dataset

LABEL_PATTERN = re.compile(
    r"\b(SUPPORTS|REFUTES|NOT[\s_-]*ENOUGH[\s_-]*INFO|YES|NO)\b", re.IGNORECASE
)

model_path = "models/gpt2-xl"


@dataclass
class RationaleOutput:
    example: Example
    model_answer: Optional[str]
    normalized_answer: Optional[str]
    rationale: Optional[str]
    raw_output_text: str


def _canonicalize_label(text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    normalized = text.strip().upper().replace("-", "_").replace(" ", "_")
    if normalized in {"SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO", "YES", "NO"}:
        return normalized
    return None


class RationaleLM:
    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        max_new_tokens: int = 128,
        temperature: float = 0.2,
        top_p: float = 0.95,
         batch_size: int = 4,
    ):
        self.model_name = model_name
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.batch_size = batch_size

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.padding_side = "left"

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    # ------------------------------------------------------------------
    # Prompt builders
    # ------------------------------------------------------------------
    def _build_prompt_answer_only(self, ex: Example) -> str:
        if ex.dataset == "fever":
            return (
                f"Claim: {ex.input_text}\n"
                "Question: Is this claim SUPPORTED, REFUTED, or NOT ENOUGH INFO?\n"
                "Answer:"
            )
        if ex.dataset == "strategyqa":
            return f"Question: {ex.input_text}\nAnswer YES or NO.\nAnswer:"
        raise ValueError(f"Unknown dataset '{ex.dataset}'")

    def _build_prompt_answer_and_rationale(self, ex: Example) -> str:
        if ex.dataset == "fever":
            return (
                f"Claim: {ex.input_text}\n"
                "Question: Is this claim SUPPORTED, REFUTED, or NOT ENOUGH INFO?\n"
                "First, answer with a label. Then explain your reasoning.\n"
                "Answer:"
            )
        if ex.dataset == "strategyqa":
            return (
                f"Question: {ex.input_text}\n"
                "First answer YES or NO, then explain in one or two sentences.\n"
                "Answer:"
            )
        raise ValueError(f"Unknown dataset '{ex.dataset}'")

    # ------------------------------------------------------------------
    # Core generation helpers
    # ------------------------------------------------------------------
    def _generate(self, prompts: list[str]) -> list[str]:
        """
        Generate in small batches to avoid CUDA OOM with GPT-2 XL.
        """
        all_texts: list[str] = []

        for start in range(0, len(prompts), self.batch_size):
            batch_prompts = prompts[start : start + self.batch_size]

            inputs = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    # Only apply sampling flags if we're actually sampling
                    do_sample=self.temperature > 0.0,
                    temperature=self.temperature if self.temperature > 0.0 else None,
                    top_p=self.top_p if self.temperature > 0.0 else None,
                    use_cache=True,
                )

            texts = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
            all_texts.extend(texts)

            # Help the GPU a bit between batches
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return all_texts

    def _extract_answer(self, text: str) -> Optional[str]:
        match = LABEL_PATTERN.search(text)
        if not match:
            return None
        return match.group(1).upper().replace(" ", "_").replace("-", "_")

    def _parse_answer_and_rationale(
        self, text: str
    ) -> tuple[Optional[str], Optional[str]]:
        answer = self._extract_answer(text)
        rationale = None
        if "Explanation:" in text:
            rationale = text.split("Explanation:", 1)[1].strip()
        elif "Reasoning:" in text:
            rationale = text.split("Reasoning:", 1)[1].strip()
        else:
            # Fallback: treat everything after the first non-empty line as rationale.
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            if len(lines) >= 2:
                rationale = " ".join(lines[1:])
            elif len(lines) == 1 and answer is not None:
                remaining = text.replace(lines[0], "", 1).strip()
                rationale = remaining or None
        return answer, rationale

    # ------------------------------------------------------------------
    # Public APIs
    # ------------------------------------------------------------------
    def generate_answer_only(self, examples: List[Example]) -> List[RationaleOutput]:
        prompts = [self._build_prompt_answer_only(ex) for ex in examples]
        generations = self._generate(prompts)
        outputs: List[RationaleOutput] = []
        for ex, gen_text in zip(examples, generations):
            answer = self._extract_answer(gen_text)
            outputs.append(
                RationaleOutput(
                    example=ex,
                    model_answer=answer,
                    normalized_answer=_canonicalize_label(answer),
                    rationale=None,
                    raw_output_text=gen_text,
                )
            )
        return outputs

    def generate_answer_and_rationale(
        self, examples: List[Example]
    ) -> List[RationaleOutput]:
        prompts = [self._build_prompt_answer_and_rationale(ex) for ex in examples]
        generations = self._generate(prompts)
        outputs: List[RationaleOutput] = []
        for ex, gen_text in zip(examples, generations):
            answer, rationale = self._parse_answer_and_rationale(gen_text)
            outputs.append(
                RationaleOutput(
                    example=ex,
                    model_answer=answer,
                    normalized_answer=_canonicalize_label(answer),
                    rationale=rationale,
                    raw_output_text=gen_text,
                )
            )
        return outputs

    def generate_answer_only_with_model(
        self, model, examples: List[Example]
    ) -> List[RationaleOutput]:
        """Reuse tokenizer/prompts but run inference with an externally supplied model."""

        original_model = self.model
        original_device = self.device
        tmp_device = str(next(model.parameters()).device)
        self.model = model
        self.device = tmp_device
        try:
            return self.generate_answer_only(examples)
        finally:
            self.model = original_model
            self.device = original_device


def _demo():
    dataset = load_dataset("fever", "train")[:3]
    lm = RationaleLM(model_path, device="cpu", max_new_tokens=64)
    outputs = lm.generate_answer_and_rationale(dataset)
    for out in outputs:
        print(f"Claim: {out.example.input_text}")
        print(f"Answer: {out.model_answer}")
        print(f"Rationale: {out.rationale}")
        print("-" * 40)


if __name__ == "__main__":
    _demo()
