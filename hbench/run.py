"""Run the bench.

Input: JSONL with one object per line: {"id": "...", "label": "human" | "ai", "text": "..."}

Conditions scored:
  human            human-written originals (the baseline every metric compares to)
  ai               AI-written originals
  ai_rewritten     AI originals after one humanizer edit
  human_rewritten  human originals after the same edit (with --rewrite-human): a control
                   that shows whether editing alone moves detector scores

Outputs in --out:
  items.jsonl   every text with its scores and meaning check
  summary.csv   per detector and condition: mean score, AUROC against human,
                and detection rate at a threshold set to 5% false positives on human text
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import detectors as det
from .meaning import MeaningCheck, length_ratio


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_items(rows: list[dict], rewrite_ai: bool, rewrite_human: bool, backend: str, model: str | None) -> list[dict]:
    items = [{"id": r["id"], "condition": r["label"], "source_id": r["id"], "text": r["text"]} for r in rows]
    targets = [r for r in rows if (r["label"] == "ai" and rewrite_ai) or (r["label"] == "human" and rewrite_human)]
    if not targets:
        return items
    from .rewriter import make_rewriter
    rw = make_rewriter(backend, model)
    for i, r in enumerate(targets, 1):
        res = rw.rewrite(r["text"])
        print(f"[rewrite {i}/{len(targets)}] {r['id']}: {res['status']}")
        if res["text"]:
            items.append({"id": f"{r['id']}__rw", "condition": f"{r['label']}_rewritten",
                          "source_id": r["id"], "text": res["text"], "rewriter_model": res["model"]})
    return items


def add_meaning(items: list[dict]) -> None:
    originals = {it["id"]: it["text"] for it in items if not it["condition"].endswith("_rewritten")}
    mc = MeaningCheck()
    for it in items:
        if it["condition"].endswith("_rewritten"):
            src = originals[it["source_id"]]
            it["similarity"] = mc.similarity(src, it["text"])
            it["length_ratio"] = length_ratio(src, it["text"])


def summarize(df: pd.DataFrame, detector_names: list[str]) -> pd.DataFrame:
    rows = []
    human = df[df.condition == "human"]
    for d in detector_names:
        h = human[d].to_numpy()
        thr = np.quantile(h, 0.95) if len(h) >= 20 else np.nan  # 5% false positives on human text
        for cond, g in df.groupby("condition"):
            s = g[d].to_numpy()
            row = {"detector": d, "condition": cond, "n": len(s), "mean_score": s.mean()}
            if cond != "human" and len(h) and len(s):
                y = np.r_[np.zeros(len(h)), np.ones(len(s))]
                row["auroc_vs_human"] = roc_auc_score(y, np.r_[h, s])
            row["detect_rate_at_5pct_fpr"] = (s > thr).mean() if not np.isnan(thr) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--detectors", default="roberta,fast_detectgpt,binoculars")
    p.add_argument("--no-rewrite", action="store_true", help="score originals only (no API calls)")
    p.add_argument("--rewrite-human", action="store_true", help="also rewrite human texts (control)")
    p.add_argument("--rewriter", choices=["claude", "gemini"], default="claude")
    p.add_argument("--model", default=None, help="model id (default: claude-opus-5-5 or gemini-2.5-flash)")
    a = p.parse_args()

    rows = read_jsonl(a.data)
    items = build_items(rows, rewrite_ai=not a.no_rewrite, rewrite_human=a.rewrite_human,
                        backend=a.rewriter, model=a.model)
    if any(it["condition"].endswith("_rewritten") for it in items):
        add_meaning(items)

    names = a.detectors.split(",")
    for d in names:  # one detector in memory at a time, so a 16 GB GPU is enough
        model = det.REGISTRY[d]()
        for it in items:
            it[d] = model.score(it["text"])
        print(f"[detector] {d} done")
        del model
        if det.DEVICE == "cuda":
            det.torch.cuda.empty_cache()

    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "items.jsonl").open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    summary = summarize(pd.DataFrame(items), names)
    summary.to_csv(a.out / "summary.csv", index=False)
    pd.set_option("display.width", 160)
    print(summary.round(3).to_string(index=False))
    rw = [it for it in items if "similarity" in it]
    if rw:
        sims = np.array([it["similarity"] for it in rw])
        print(f"\nmeaning: mean similarity {sims.mean():.3f}, min {sims.min():.3f} over {len(rw)} rewrites")


if __name__ == "__main__":
    main()
