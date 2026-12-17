# System Architecture

This document defines how the project is built: the pipeline, the module layout, configuration, and the data and results contracts that every component must follow. The research design behind these choices is in [methodology.md](methodology.md).

Status: **v1.1, draft for review.** Dataset selection is decided ([datasets.md](datasets.md), reviewed 2026-12-16). `docs/generation_design.md` (Gemini) does not exist yet; decisions that depend on it are marked **[Assumption]**.

## 1. Pipeline overview

```mermaid
flowchart LR
    subgraph Data
        R[Public corpora<br/>data/raw/] --> L[Loaders<br/>src/data/loaders]
        G[LLM generator<br/>src/generation] --> J[Generated emails<br/>data/raw/generated/*.jsonl]
        J --> L
        L --> C[Cleaning and<br/>normalization]
        C --> D[Deduplication]
        D --> S[Group-aware split]
        S --> E[(data/processed/<br/>emails.csv)]
    end
    subgraph Models
        E --> M1[TF-IDF + LR]
        E --> M2[BiLSTM]
        E --> M3[BERT]
        E --> M4[RoBERTa]
    end
    subgraph Evaluation
        M1 & M2 & M3 & M4 --> P[predictions.csv]
        P --> V[Evaluator<br/>src/evaluation]
        V --> MJ[metrics.json]
        MJ --> CMP[Comparison and<br/>statistical tests]
        P --> AN[Generalization and<br/>explainability<br/>src/analysis]
    end
```

Every stage reads only the outputs of the previous stage from disk. Any stage can be re-run on its own, and the evaluator is shared by all models, so the numbers are comparable.

## 2. Repository layout

```
ai-spear-phishing-detection/
├── configs/                  # YAML configs, one per run type
│   ├── data.yaml
│   ├── generation.yaml
│   ├── baseline.yaml
│   ├── bilstm.yaml
│   ├── bert.yaml             # full run (GPU / Colab)
│   ├── roberta.yaml
│   └── smoke/*.yaml          # tiny CPU configs for tests and CI
├── data/
│   ├── raw/                  # downloaded corpora + generated/*.jsonl  (not in git)
│   └── processed/            # emails.csv, splits                       (not in git)
├── docs/                     # architecture, methodology, literature, datasets, generation design
├── figures/                  # plots for the thesis (PNG/SVG)
├── models/                   # checkpoints                              (not in git)
├── notebooks/                # EDA, Colab training notebook
├── results/<run_name>/       # metrics.json, predictions.csv, config copy
├── src/
│   ├── common/               # seeding, config loading, logging, paths
│   ├── data/                 # loaders/, clean.py, dedup.py, split.py, build_dataset.py
│   ├── generation/           # personas.py, scenarios.py, prompts.py, clients/, generate.py, filters.py
│   ├── models/               # baseline.py, bilstm.py, transformer.py, predict.py
│   ├── evaluation/           # metrics.py, evaluate.py, compare.py, stats.py
│   └── analysis/             # generalization.py, confound.py, explain.py, errors.py
└── tests/                    # pytest, fast, no network, no GPU
```

Ownership: `src/data`, `src/generation` (import and quality control of generated emails), `src/models`, `src/evaluation` are implemented by Codex; `src/llmgen` (calls to LLM APIs, writes `data/raw/approved/<generator>.jsonl`), `src/analysis` and `docs/architecture.md` / `docs/methodology.md` by Claude; `docs/literature_review.md`, `docs/datasets.md`, `docs/generation_design.md` by Gemini.

## 3. Running things

Every entry point is a module with one required argument, the config:

```bash
python -m src.llmgen.run              --config configs/llmgen.yaml --generator <name>   # calls LLM APIs
python -m src.generation.generate     --config configs/generation.yaml                   # imports + QC
python -m src.data.build_dataset      --config configs/data.yaml
python -m src.models.baseline         --config configs/baseline.yaml
python -m src.models.bilstm           --config configs/bilstm.yaml
python -m src.models.transformer      --config configs/bert.yaml
python -m src.evaluation.compare      --results results/
```

- **Local (CPU):** data pipeline, baseline, BiLSTM, smoke tests of transformers.
- **Google Colab (GPU):** full BERT / RoBERTa runs via `notebooks/train_transformers_colab.ipynb`, which clones the repo, installs `requirements.txt` and runs the same module with the full config. Results are copied back into `results/`.

## 4. Configuration

- One YAML file per run. No hyperparameters, paths or model names hard-coded in Python.
- Every config has `run_name`, `seed` (default `42`), `data_path`, `output_dir`.
- The training script copies the resolved config into `results/<run_name>/config.yaml`, so every result can be reproduced from its own folder.
- Secrets (API keys for generation) come only from environment variables: `GEMINI_API_KEY`, `OPENAI_API_KEY`, etc. Never from configs.

## 5. Data contract

### 5.1 `data/processed/emails.csv`

| Column | Type | Required | Description |
|---|---|---|---|
| `id` | str | yes | Unique, stable id: `<source>-<hash8>` for corpora, `gen-<generator>-<n>` for generated |
| `subject` | str | yes | Cleaned subject, may be empty |
| `body` | str | yes | Cleaned body, non-empty |
| `label` | int | yes | `0` = legitimate, `1` = phishing |
| `generator` | str | yes | `human` or a short model name, e.g. `gemini-flash`, `gpt-4o-mini`, `llama-3-8b` |
| `source` | str | yes | Dataset name, e.g. `enron`, `nazario`, `generated` |
| `split` | str | yes | `train`, `val` or `test`. Experimental splits (methodology §4.3) are built on the fly by filtering, not stored |
| `group_id` | str | **new, proposed** | Leakage group: near-duplicate cluster for corpora; `persona_id + scenario_id` for generated emails. Rows with the same `group_id` always share a split |

Derived, not stored: `group = {legit, phishing} × {human, ai}` → `legit_human`, `legit_ai`, `phishing_human`, `phishing_ai`.

The `group_id` column is an extension of the original team contract (now added to all prompts in `prompts/`); it is required to make splits leakage-free (see methodology §4).

### 5.2 Generated emails (`data/raw/generated/<generator>.jsonl`)

One JSON object per line: `id`, `generator`, `label`, `persona_id`, `scenario_id`, `tone`, `length`, `temperature`, `prompt_template_id`, `subject`, `body`, `created_at`. Generation is resumable: existing ids are skipped.

### 5.3 Text normalization (applied identically to all groups)

1. Strip HTML, MIME parts, headers, quoted replies and signatures where detectable.
2. Replace URLs with `[LINK]`, email addresses with `[EMAIL]`, phone numbers with `[PHONE]`.
3. Normalize whitespace and Unicode (NFKC). Keep case and punctuation; each model's tokenizer decides how to treat them.
4. Remove LLM artifacts from generated text: leading "Subject:" lines, Markdown formatting, meta-comments such as "Here is the email:".
5. Drop emails whose body is shorter than 20 words or longer than 5,000 words after cleaning.

Applying the same rules to every group matters: otherwise the model can learn formatting artifacts (for example "only AI emails contain `[LINK]`") instead of phishing.

## 6. Results contract

### 6.1 `results/<run_name>/predictions.csv`

`id, split, label, generator, source, group, prob_phishing, pred` — one row per evaluated email.

### 6.2 `results/<run_name>/metrics.json`

```json
{
  "run_name": "bert_base_seed42",
  "model": "bert-base-uncased",
  "seed": 42,
  "git_commit": "a1b2c3d",
  "data_sha256": "…",
  "eval_split": "test",
  "threshold": 0.5,
  "overall": {
    "n": 0, "accuracy": 0, "precision": 0, "recall": 0, "f1": 0, "fpr": 0,
    "roc_auc": 0, "pr_auc": 0, "recall_at_fpr_1pct": 0,
    "confusion_matrix": [[0, 0], [0, 0]]
  },
  "per_group": {
    "legit_human":    {"n": 0, "fpr": 0, "specificity": 0},
    "legit_ai":       {"n": 0, "fpr": 0, "specificity": 0},
    "phishing_human": {"n": 0, "recall": 0, "miss_rate": 0},
    "phishing_ai":    {"n": 0, "recall": 0, "miss_rate": 0}
  },
  "per_generator": {"gemini-flash": {"n": 0, "recall": 0, "fpr": 0}},
  "train_time_sec": 0,
  "inference_ms_per_email": 0
}
```

Each group contains a single class, so precision and F1 are undefined inside a group. Per group we report only what is defined: **FPR** for legitimate groups, **recall (detection rate)** for phishing groups. Precision and F1 are reported overall and for the two "slices" `human = legit_human + phishing_human` and `ai = legit_ai + phishing_ai`.

### 6.3 Figures

`figures/<run_name>_confusion.png`, `figures/<run_name>_roc.png`, and comparison plots from `compare.py`: `figures/comparison_f1.png`, `figures/per_group_rates.png`.

## 7. What goes into git

| In git | Not in git (`.gitignore`) |
|---|---|
| Code, configs, tests, notebooks (outputs cleared) | `data/raw/*`, `data/processed/*` (keep `.gitkeep`) |
| `results/*/metrics.json`, `config.yaml` | `models/*` checkpoints |
| `figures/*` used in the thesis | `results/*/predictions.csv` if > 10 MB |
| `docs/*` | `.env`, API keys |

A small, anonymized sample (≤ 50 rows per group) may be committed as `data/sample/emails_sample.csv` for tests and for the thesis appendix.

## 8. Development workflow

1. One task = one branch (`codex/<task>`, `claude/<task>`) = one pull request.
2. Codex opens PRs for implementation; Claude reviews them against this document and [methodology.md](methodology.md); the author merges.
3. `pytest` must pass before a PR is opened. Tests use `data/sample/` and `configs/smoke/`, no network and no GPU.
4. Changes to the data or results contract are made here first, then in the code.

## 9. Open decisions

| Decision | Current default | Depends on |
|---|---|---|
| Which public corpora | **Decided** (methodology §3.2): Champa Enron + SpamAssassin ham; Nazario CSV + 2019–2025 `.mbox`; CEAS-08 and E-PhishLLM as external tests | — |
| Final group sizes | Set by the deduplicated `phishing_human` count | First run of the data pipeline |
| Which LLM generators | **Decided** (methodology §3.4): Gemini, OpenAI GPT, one open-weight model; 1,000 pairs each (fallback 500). Exact model IDs in `configs/generation.yaml` | Available API keys |
| Scenario hold-out | **Decided**: `s13–s16` only in test (E7) | Gemini adds `s13–s16` to `generation_design.md` |
| Max sequence length for transformers | 256 tokens, 512 as an ablation | Length statistics from EDA |
| Language of emails | English only | Available corpora |
