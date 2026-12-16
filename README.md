# humanizer-self

A research bench that measures how AI-text detectors respond when AI-written text is edited with [blader/humanizer](https://github.com/blader/humanizer) (MIT). It reports how far detection drops, whether meaning survives the edit, and how often detectors flag human writing.

The rewriter makes one editing pass per text and never sees detector scores, so the bench measures ordinary editing, not text tuned to beat a detector.

## Run it in Colab (recommended, nothing installed locally)

Open `notebooks/bench_colab.ipynb` in Colab (File → Open notebook → GitHub → `dragonmonr/humanizer-self`), choose a T4 GPU, add `GEMINI_API_KEY` (free) or `ANTHROPIC_API_KEY` under Secrets, and run all cells.

## What it measures

| Condition | Text |
|---|---|
| `human` | Human-written originals: the baseline |
| `ai` | AI-written originals |
| `ai_rewritten` | AI originals after one humanizer edit |
| `human_rewritten` | Human originals after the same edit (`--rewrite-human`): a control |

Detectors, all local:

| Name | Method | Default model |
|---|---|---|
| `roberta` | Supervised classifier | `Hello-SimpleAI/chatgpt-detector-roberta` |
| `fast_detectgpt` | Fast-DetectGPT, sampling discrepancy | `EleutherAI/gpt-neo-2.7B` |
| `binoculars` | Binoculars, perplexity / cross-perplexity | `Qwen/Qwen2.5-1.5B` + `-Instruct` (smaller than the paper's Falcon-7B pair, so it fits a 16 GB GPU) |

Outputs in `results/<run>/`:
- `summary.csv`: per detector and condition, the mean score, AUROC against human text, and the detection rate at a threshold that flags 5% of human text (needs 20+ human samples).
- `items.jsonl`: every text, its scores, and for rewrites the embedding similarity to the original and the length ratio.

## Command line

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...            # or GEMINI_API_KEY with --rewriter gemini; --no-rewrite skips the rewriter
python -m hbench.data_hc3 --subset open_qa --n 50 --out data/hc3_open_qa.jsonl
python -m hbench.run --data data/hc3_open_qa.jsonl --out results/hc3 --rewrite-human
```

Your own data: JSONL lines of `{"id", "label": "human"|"ai", "text"}` (see `data/format_example.jsonl`). Match topics and lengths between the human and AI rows, or the detectors pick up topic differences.

## Caveats

- The RoBERTa detector was trained on HC3, so its HC3 results are in-distribution and optimistic. Use another dataset to test it fairly.
- The Binoculars model pair differs from the paper's, so its absolute scores differ. AUROC doesn't depend on a threshold.
- Embedding similarity is a rough meaning check. Read a sample of rewrites yourself.
- Use: detector evaluation and false-positive research. Don't use it to pass off AI-written work as your own.
