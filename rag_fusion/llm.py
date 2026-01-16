import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from rag_fusion.utils import preview_text

logger = logging.getLogger(__name__)
logger.debug("Loaded module rag_fusion.llm")


@dataclass
class LLMConfig:
    model_path: Path
    n_ctx: int
    n_threads: int
    n_gpu_layers: int
    temperature: float
    top_p: float
    max_tokens: int


class LocalHFClient:
    def __init__(self, config: LLMConfig):
        if not config.model_path.exists():
            raise FileNotFoundError(f"LLM model not found: {config.model_path}")
        self._config = config
        model_dir = self._resolve_model_dir(config.model_path)
        logger.info("Loading local HF model from %s", model_dir)
        self._tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir),
            local_files_only=True,
            use_fast=True,
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        self._model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            local_files_only=True,
            dtype=dtype,
        )
        self._model.to(device)
        self._model.eval()

    def generate(self, prompt: str, stop_sequences: Optional[List[str]] = None) -> str:
        logger.debug("LLM prompt preview: %s", preview_text(prompt))
        inputs = self._tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
        stopping = None
        if stop_sequences:
            stopping = StoppingCriteriaList([_StopOnSequences(stop_sequences, self._tokenizer)])
        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=self._config.max_tokens,
                temperature=self._config.temperature,
                top_p=self._config.top_p,
                do_sample=self._config.temperature > 0,
                eos_token_id=self._tokenizer.eos_token_id,
                stopping_criteria=stopping,
            )
        text = self._tokenizer.decode(output_ids[0], skip_special_tokens=True)
        response = text[len(prompt):].strip()
        if stop_sequences:
            response = _trim_stop_sequences(response, stop_sequences)
        logger.debug("LLM response preview: %s", preview_text(response))
        return response

    def generate_queries(self, prompt: str, num_queries: int) -> List[str]:
        raw = self.generate(prompt, stop_sequences=["<END>"])
        lines = [line.strip(" -0123456789.\t") for line in raw.splitlines() if line.strip()]
        unique: List[str] = []
        for line in lines:
            if "<END>" in line:
                continue
            if line and line not in unique:
                unique.append(line)
        logger.info("Generated %d query variants", len(unique[:num_queries]))
        return unique[:num_queries]

    @staticmethod
    def _resolve_model_dir(model_path: Path) -> Path:
        config_path = model_path / "config.json"
        if config_path.exists():
            return model_path
        snapshots_dir = model_path / "snapshots"
        if snapshots_dir.exists():
            snapshots = [p for p in snapshots_dir.iterdir() if p.is_dir()]
            if snapshots:
                selected = max(snapshots, key=lambda p: p.stat().st_mtime)
                logger.info("Resolved snapshot directory: %s", selected)
                return selected
        return model_path


class _StopOnSequences(StoppingCriteria):
    def __init__(self, sequences: List[str], tokenizer: AutoTokenizer):
        self._sequences = [s for s in sequences if s]
        self._token_seqs = [
            tokenizer.encode(seq, add_special_tokens=False) for seq in self._sequences
        ]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        if input_ids.numel() == 0:
            return False
        for token_seq in self._token_seqs:
            if not token_seq:
                continue
            if len(input_ids[0]) >= len(token_seq):
                if input_ids[0][-len(token_seq):].tolist() == token_seq:
                    return True
        return False


def _trim_stop_sequences(text: str, sequences: List[str]) -> str:
    earliest = None
    for seq in sequences:
        if not seq:
            continue
        idx = text.find(seq)
        if idx != -1:
            earliest = idx if earliest is None else min(earliest, idx)
    if earliest is not None:
        return text[:earliest].strip()
    return text
