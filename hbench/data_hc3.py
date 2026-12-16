"""Build a bench input file from HC3 (Hello-SimpleAI/HC3): questions answered by both
people and ChatGPT. Pairs human and AI answers to the same questions.

Caveat: the default RoBERTa detector was trained on HC3, so its scores on HC3 are
in-distribution and look better than they would on other text.

python -m hbench.data_hc3 --subset open_qa --n 50 --out data/hc3_open_qa.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from huggingface_hub import hf_hub_download


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--subset", default="open_qa", help="open_qa, finance, medicine, reddit_eli5, wiki_csai")
    p.add_argument("--n", type=int, default=50, help="questions to sample")
    p.add_argument("--min-words", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("data/hc3.jsonl"))
    a = p.parse_args()

    path = hf_hub_download("Hello-SimpleAI/HC3", f"{a.subset}.jsonl", repo_type="dataset")
    with open(path, encoding="utf-8") as f:
        qs = [json.loads(line) for line in f]
    ok = lambda t: len(t.split()) >= a.min_words
    qs = [q for q in qs if any(map(ok, q["human_answers"])) and any(map(ok, q["chatgpt_answers"]))]
    random.Random(a.seed).shuffle(qs)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8") as f:
        for i, q in enumerate(qs[: a.n]):
            h = next(t for t in q["human_answers"] if ok(t))
            c = next(t for t in q["chatgpt_answers"] if ok(t))
            f.write(json.dumps({"id": f"{a.subset}_{i}_h", "label": "human", "text": h.strip()}) + "\n")
            f.write(json.dumps({"id": f"{a.subset}_{i}_ai", "label": "ai", "text": c.strip()}) + "\n")
    print(f"wrote {2 * min(a.n, len(qs))} rows to {a.out}")


if __name__ == "__main__":
    main()
