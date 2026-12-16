"""AI-text detectors, all run locally on a GPU (or slowly on CPU).

Every detector returns one float per text, oriented so that HIGHER = MORE LIKELY AI.
Thresholds are not applied here: the bench reports AUROC against human-written
samples, which avoids relying on thresholds calibrated for other models.
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32


class RobertaDetector:
    """Supervised classifier. Default: Hello-SimpleAI/chatgpt-detector-roberta (labels Human/ChatGPT)."""

    def __init__(self, model_id: str = "Hello-SimpleAI/chatgpt-detector-roberta", max_len: int = 512):
        self.name = "roberta"
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).to(DEVICE).eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        # Find the "AI" label whatever the checkpoint calls it.
        for key in ("chatgpt", "fake", "ai", "machine", "generated", "label_1"):
            if key in labels:
                self.ai_idx = labels[key]
                break
        else:
            raise ValueError(f"Can't find the AI label in {self.model.config.id2label}")
        self.max_len = max_len

    @torch.no_grad()
    def score(self, text: str) -> float:
        enc = self.tok(text, return_tensors="pt", truncation=True, max_length=self.max_len).to(DEVICE)
        probs = self.model(**enc).logits.softmax(-1)[0]
        return float(probs[self.ai_idx])


def _load_lm(model_id: str):
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=DTYPE).to(DEVICE).eval()
    return tok, model


class FastDetectGPT:
    """Fast-DetectGPT (Bao et al., 2024), analytic sampling discrepancy, one model as
    both reference and scorer. Higher discrepancy = more likely AI."""

    def __init__(self, model_id: str = "EleutherAI/gpt-neo-2.7B", max_len: int = 512):
        self.name = "fast_detectgpt"
        self.tok, self.model = _load_lm(model_id)
        self.max_len = max_len

    @torch.no_grad()
    def score(self, text: str) -> float:
        enc = self.tok(text, return_tensors="pt", truncation=True, max_length=self.max_len).to(DEVICE)
        logits = self.model(**enc).logits[:, :-1].float()
        labels = enc["input_ids"][:, 1:]
        log_probs = logits.log_softmax(-1)
        probs = log_probs.exp()
        ll = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)  # [1, T]
        mean_ref = (probs * log_probs).sum(-1)
        var_ref = (probs * log_probs.square()).sum(-1) - mean_ref.square()
        disc = (ll.sum(-1) - mean_ref.sum(-1)) / var_ref.sum(-1).sqrt()
        return float(disc[0])


class Binoculars:
    """Binoculars (Hans et al., 2024): perplexity / cross-perplexity between an observer
    and a performer model that share a tokenizer. The paper's pair (Falcon-7B and
    Falcon-7B-instruct) needs ~28 GB, so the default is a small Qwen pair that fits a
    16 GB T4. Raw Binoculars is LOWER for AI text; we return its negative."""

    def __init__(self, observer_id: str = "Qwen/Qwen2.5-1.5B",
                 performer_id: str = "Qwen/Qwen2.5-1.5B-Instruct", max_len: int = 512):
        self.name = "binoculars"
        self.tok, self.observer = _load_lm(observer_id)
        _, self.performer = _load_lm(performer_id)
        self.max_len = max_len

    @torch.no_grad()
    def score(self, text: str) -> float:
        enc = self.tok(text, return_tensors="pt", truncation=True, max_length=self.max_len).to(DEVICE)
        obs = self.observer(**enc).logits[:, :-1].float()
        perf = self.performer(**enc).logits[:, :-1].float()
        labels = enc["input_ids"][:, 1:]
        # log-perplexity of the text under the performer
        ppl = torch.nn.functional.cross_entropy(perf.transpose(1, 2), labels).item()
        # cross-perplexity: observer's expected loss under the performer's distribution
        x_ppl = -(perf.softmax(-1) * obs.log_softmax(-1)).sum(-1).mean().item()
        return -ppl / x_ppl


REGISTRY = {"roberta": RobertaDetector, "fast_detectgpt": FastDetectGPT, "binoculars": Binoculars}


def load(names: list[str]):
    return [REGISTRY[n]() for n in names]
