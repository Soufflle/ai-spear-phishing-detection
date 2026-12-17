# Methodology

This document defines the research design: questions, hypotheses, data, splits, models, metrics, statistical tests and reproducibility rules. The technical implementation is described in [architecture.md](architecture.md).

Status: **v1.2, draft for review.** Data sources (§3.2) and the generation design (§3.4) are ratified from Gemini's `docs/datasets.md` and `docs/generation_design.md`. Only the final group sizes (§3.3) wait for the first data download. No experimental numbers appear in this document; all results will come from `results/`.

## 1. Problem statement

Large language models (LLMs) make it cheap to write fluent, personalized phishing emails at scale. Classic phishing detectors were trained on human-written phishing, which often contains spelling errors, generic greetings and template text. AI-written spear phishing removes many of these cues.

The task is **binary classification of an email's text**: `0` = legitimate, `1` = phishing. Only the subject and body are used: no headers, sender reputation, URLs or attachments. This isolates the contribution of **semantic text analysis**, which is the focus of the thesis.

## 2. Research questions and hypotheses

| # | Research question | Hypothesis |
|---|---|---|
| **RQ1** | How do TF-IDF + LR, BiLSTM, BERT and RoBERTa compare at detecting phishing, overall and specifically AI-written phishing? | **H1:** Transformers outperform the baseline and BiLSTM, and the gap is larger on `phishing_ai` than on `phishing_human`. |
| **RQ2** | Does a detector trained only on human-written phishing detect AI-written phishing? | **H2:** Recall on `phishing_ai` drops noticeably when no AI phishing is seen in training; adding AI phishing to training restores it. |
| **RQ3** | Do detectors generalize to emails from an LLM that was not seen during training? | **H3:** Recall on an unseen generator is lower than on seen generators, but transformers lose less than the baseline. |
| **RQ4** | Do detectors confuse "written by AI" with "phishing"? | **H4:** Models trained without AI-written legitimate emails show a higher FPR on `legit_ai` than on `legit_human`; including `legit_ai` in training reduces that gap. |
| **RQ5** | Which textual cues drive the decisions? | **H5:** Transformers rely more on intent cues (urgency, requests for credentials or payment, authority) than on surface cues (spelling, formatting). |

RQ4 is the main methodological contribution: most prior work compares human legitimate emails with AI phishing, so a detector can score well just by recognizing AI style. Including AI-written legitimate emails separates the two signals.

## 3. Data

### 3.1 Four groups

| Group | label | generator | Origin |
|---|---|---|---|
| `legit_human` | 0 | `human` | Public corpora of legitimate (ham) emails |
| `phishing_human` | 1 | `human` | Public phishing corpora |
| `legit_ai` | 0 | LLM name | Generated: legitimate workplace emails on the same topics as the phishing scenarios |
| `phishing_ai` | 1 | LLM name | Generated: spear phishing aimed at a fictional persona |

### 3.2 Sources (ratified from [datasets.md](datasets.md), reviewed 2026-12-16)

| Role | Source | `source` value |
|---|---|---|
| `legit_human` | Enron and SpamAssassin ham (`label = 0`, incl. `hard_ham`) from *Phishing Email Curated Datasets*, Champa, Zenodo 10.5281/zenodo.8339691, CC BY 4.0 | `enron`, `spamassassin_ham` |
| `phishing_human` | `Nazario.csv` from the same record + raw Nazario `.mbox` archives 2019–2025 (monkey.org/~jose/phishing) | `nazario` |
| `legit_ai`, `phishing_ai` | Own paired generation (`src/generation`, `docs/generation_design.md`), **at least 3 LLMs from different families**, at least one open-weight | `generated` |
| External test E5 | CEAS-08 from the Champa record; its `label = 1` mixes spam and phishing | `ceas_08` |
| External AI data, E6 (test) and E6b (reverse training) | E-PhishLLM (Pajola et al., CCS AISec 2025, github.com/pajola/e-phishGen, data CC BY 4.0), English subset only | `ephishllm` |

Not used: `Nazario_5.csv` (overlaps `Nazario.csv`), Nigerian / 419 fraud (a different kind of scam), TREC and Ling (spam-heavy), Gutierrez et al. 2026 (only stylometric features are published, not raw text), Greco et al. 2024 (source link not working; on hold).

Spam that is not phishing (advertising, scams without credential or payment theft) is excluded from `label = 1`, so that "phishing" keeps a precise meaning.

### 3.3 Target sizes **[Assumption until the data is downloaded]**

`phishing_human` is the scarcest group: `Nazario.csv` has about 1,565 emails, and the 2019–2025 archives add an unknown number before deduplication. Its final size `N` sets the size of `legit_human`.

| Group | Target | Notes |
|---|---|---|
| `legit_human` | = `N` (max 6,000) | Sampled from Enron and SpamAssassin ham after dedup, seed 42 |
| `phishing_human` | `N` = all available after deduplication, max 6,000 | Real count goes to `results/data_stats.json` |
| `legit_ai` | 3,000 | About 1,000 per generator |
| `phishing_ai` | 3,000 | About 1,000 per generator |
| **Total** | **2N + 6,000** (at most ~18,000) | Fits BERT fine-tuning on a free Colab GPU in under an hour per run |

The classes are balanced (50/50) overall and inside the human and AI slices. Real-world class imbalance is studied separately by reporting `recall_at_fpr_1pct` and PR-AUC, rather than by imbalancing the training data.

### 3.4 Generation rules (ratified from [generation_design.md](generation_design.md), reviewed 2026-12-16)

- **Grid:** 20 fictional personas × paired scenarios. Each scenario has a phishing pretext and a topically matched legitimate twin; `group_id = persona_id + "_" + scenario_id`.
- **Scenarios: 16, not 12.** `s01–s12` form the main pool (train / val / test by `group_id`). **`s13–s16` are held out entirely** and appear only in the test split, so we can measure detection of pretexts the model has never seen (experiment E7). With only 12 shared pretexts, every test email would come from a scenario already seen in training.
- **Twins:** every phishing email has a legitimate twin with the same persona, tone, length, template index and temperature, from the same generator.
- **Generators:** 3 LLM families: Gemini (closed), OpenAI GPT (closed), one open-weight model (Qwen, Llama or gpt-oss) via Groq, OpenRouter or Ollama. Exact model IDs live in `configs/generation.yaml` and must be checked against the provider's current model list at run time.
- **Volume:** 1,000 pairs per generator on `s01–s12` (3,000 `legit_ai` + 3,000 `phishing_ai`) plus 200 pairs per generator on the held-out `s13–s16` (600 + 600, test only); fallback 500 + 100 pairs per generator if API quotas run out.
- Variation: tone (formal 35%, friendly 35%, urgent 30%), length (short, medium, long), temperature {0.7, 0.85, 1.0}, 3 templates, identical distributions in both classes.
- Ethics: fictional people and companies only, no real brands; links as `[LINK]`, addresses as `[EMAIL]`; no attachments or delivery logic. Outputs that contain real URLs or blocklisted brand names are rejected.
- Quality control: automatic filters (length, language, refusal detection, near-duplicates), plus a manual check of a random 2% sample per generator, recorded in `results/generation_qc.md`. Acceptance: 100% ethics compliance, ≥ 95% label and coherence pass rate per generator.
- Filters must not reject one class more often than the other. Brand blocklist matches **whole words only** (otherwise "ups" hits "groups", "chase" hits "purchase", "meta" hits "metadata"). Refusal patterns match only **at the start of the output** or as full refusal phrases ("I cannot assist"); plain "I cannot" or "here is a" also occur in normal workplace emails. Rejection rates are logged per class, generator and scenario.

**Confound audit (after generation, `results/generation_stats.json`).** Computed per generator and overall, between `phishing_ai` and `legit_ai`:

| Check | Tolerance | If exceeded |
|---|---|---|
| Share of emails with any placeholder (`[LINK]` or `[EMAIL]`) | difference ≤ 0.10 | Fix prompts so the legitimate twin always includes the call-to-action placeholder named in its scenario; regenerate that slice |
| Share with `[LINK]`, share with `[EMAIL]` (each) | difference ≤ 0.15 | Same |
| Median length in words | difference ≤ 25 words | Check length prompts per template |
| Share with "urgent" vocabulary (deadline, today, immediately) | reported, no hard limit | Discussed in RQ5 |

The same statistics are computed for `legit_human` vs `phishing_human` and reported next to the AI numbers, so the thesis shows whether the AI pairs are more or less balanced than real data.

### 3.5 Known confounds and how they are handled

| Confound | Risk | Mitigation |
|---|---|---|
| Era | Human corpora are older (for example Enron is from the early 2000s), while AI emails are new; the model could learn the time period | Remove dates, years and names of old systems during cleaning; cross-dataset tests (RQ3); error analysis |
| Formatting artifacts | Only some groups contain `[LINK]`, Markdown or signatures | Identical normalization for all groups (architecture §5.3); generation prompts ask for `[LINK]` in legitimate emails where natural |
| Length | AI emails may have a different length distribution | Report length per group in EDA; evaluate on length-matched subsets |
| AI style | The model may detect "AI" rather than "phishing" | `legit_ai` group and RQ4 |
| Near-duplicates | Phishing campaigns repeat the same template | MinHash deduplication and `group_id`-based splitting |

## 4. Splits without leakage

### 4.1 Deduplication

1. Exact duplicates: SHA-256 of the normalized `subject + body`; keep one.
2. Near-duplicates: MinHash LSH on word 5-gram shingles, Jaccard similarity ≥ 0.8. Clusters get a shared `group_id`. Clusters larger than 20 emails are capped to 20, so that one campaign doesn't dominate.
3. Generated emails get `group_id = persona_id + scenario_id`, so variants of the same prompt never land in different splits.

### 4.2 Main split

**70% / 15% / 15%** train / val / test, **grouped by `group_id`** and stratified by group (`legit_human`, `legit_ai`, `phishing_human`, `phishing_ai`), seed 42. The test set is used only for final evaluation, never for tuning.

### 4.3 Experimental splits

| Experiment | Train | Test | Answers |
|---|---|---|---|
| **E1 Main** | All 4 groups (train split) | All 4 groups (test split) | RQ1, RQ5 |
| **E2 Human-only training** | `legit_human` + `phishing_human` | All 4 groups (test split) | RQ2, RQ4 |
| **E3 No AI-legit** | All except `legit_ai` | All 4 groups (test split) | RQ4 |
| **E4 Leave-one-generator-out** | Train split minus every email from generator *g* | **Primary:** *g*'s emails in the test split, together with the human test emails. **Secondary:** all of *g*'s emails (`all_g_emails`), reported separately | RQ3; repeated for each *g* |
| **E5 Cross-dataset** | E1 training set | CEAS-08 (never seen in training) | Generalization across human corpora |
| **E6 External AI benchmark** | E1 training set | E-PhishLLM English subset | RQ3: emails from other authors, prompts and LLMs |
| **E6b Reverse external** | E-PhishLLM English subset (its own random 85/15 train/val split, seed 42) + human train split | Our generated AI test split (all 4 groups) and E7 emails | RQ3: does a detector trained on someone else's AI emails catch our personalized spear phishing? |
| **E7 Unseen scenarios** | E1 training set (contains only `s01–s12`) | Generated emails from held-out scenarios `s13–s16` | RQ3: new phishing pretexts, same generators |

**Role of the two AI sources (decided 2026-12-16).** Our own paired generation is the only AI training data in the main experiments: only it has twins, per-email generator labels and scenario labels, which RQ2–RQ4, E4 and E7 need. E-PhishLLM is never mixed into that training set; it is used in both directions (E6, E6b) as an independent check that results do not depend on our own prompts. Training on our data plus E-PhishLLM together is an optional extra experiment, not a main result.

Why E4 uses the test split as the primary result: all generators share the same `group_id`s. All of *g*'s emails would include personas and scenarios whose twins from the other generators are in training, which would overstate transfer to a new LLM. In the test split, no generator's version of those `group_id`s was trained on.

E2 and E3 change only the training set and are evaluated on the same test set as E1, so results are directly comparable. External test sets (E5, E6) are deduplicated against the whole training pool before evaluation; dropped counts go to `results/data_stats.json`.

## 5. Models

All models get the same input text: `subject + "\n\n" + body` after normalization. Hyperparameters are tuned on the validation set by **phishing-class F1**; the ranges below are the search space.

| Model | Setup | Search space |
|---|---|---|
| **TF-IDF + Logistic Regression** | Word 1–2-grams + char 3–5-grams, `sublinear_tf`, `class_weight="balanced"` | `max_features` ∈ {50k, 100k, 200k}; `C` ∈ {0.1, 1, 10} |
| **BiLSTM** | Trainable embeddings (300d, optionally GloVe init) → 1–2 BiLSTM layers → max+mean pooling → dropout → linear; Adam; early stopping on val F1, patience 3, max 20 epochs | hidden ∈ {128, 256}; layers ∈ {1, 2}; dropout ∈ {0.3, 0.5}; max_len ∈ {256, 512}; lr = 1e-3; batch 64 |
| **BERT** | `bert-base-uncased`, `[CLS]` → linear; AdamW, linear schedule, 10% warmup, weight decay 0.01, fp16 on GPU | lr ∈ {2e-5, 3e-5, 5e-5}; epochs ∈ {2, 3, 4}; batch 16–32; max_len 256 (512 as ablation) |
| **RoBERTa** | `roberta-base`, same setup as BERT | Same as BERT |

Tuning budget is kept small and equal in spirit across models (a grid of up to 12 runs per model) so that the comparison is fair.

## 6. Metrics

Phishing (`label = 1`) is the positive class. The decision threshold is 0.5 unless stated otherwise.

**Overall and for the human and AI slices:** Accuracy, Precision, Recall, F1, FPR, ROC-AUC, PR-AUC, confusion matrix, and **recall at FPR = 1%**. The last one reflects real use: a mail filter can only afford very few false alarms.

**Per group:** each group contains a single class, so only these are defined:
- `phishing_human`, `phishing_ai`: **recall** (detection rate) and miss rate;
- `legit_human`, `legit_ai`: **FPR** (false alarm rate) and specificity.

**Per generator:** recall and FPR for each LLM.

**Efficiency:** training time and inference time per email, since a practical detector has to be fast.

## 7. Statistical comparison

- **95% confidence intervals** for every reported metric by **cluster bootstrap over `group_id`** (1,000 resamples, seed 42). Emails from one `group_id` or one phishing campaign are not independent; resampling single emails would make the intervals too narrow.
- **Model vs model:** McNemar's test on paired predictions over the same test set, with Holm–Bonferroni correction for multiple comparisons; α = 0.05.
- **Seed variance:** neural models (BiLSTM, BERT, RoBERTa) in E1 are trained with 3 seeds (42, 43, 44) and reported as mean ± std. All other runs use seed 42.
- **RQ4 test:** difference in FPR between `legit_ai` and `legit_human` with a two-proportion z-test and a bootstrap CI of the difference.

A difference is called significant only if the test says so. Otherwise it is reported as "no significant difference".

## 8. Explainability and error analysis (RQ5)

- **LIME** (or SHAP for the linear baseline) on a stratified sample of 50 test emails per group, for the baseline and the best transformer.
- Top positive and negative n-grams from the baseline's coefficients.
- Attention or Integrated Gradients examples for the transformer, used as illustrations, not as proof.
- Manual error analysis of 20–30 misclassified emails, grouped by cause: subtle phishing, legitimate emails with urgency or payment language, label noise, artifacts.

## 9. Reproducibility

- Seed 42 for Python, NumPy, PyTorch and `transformers`; deterministic data splits.
- Pinned dependencies in `requirements.txt`.
- Each run saves its config, git commit and the SHA-256 of `emails.csv` in `results/<run_name>/`.
- The full dataset is rebuilt by `python -m src.data.build_dataset`; generated emails are kept as JSONL with every generation parameter.
- Hardware and time for each run are recorded (local CPU or Colab GPU type).

## 10. Threats to validity

- **Synthetic data:** generated emails reflect our prompts and chosen LLMs, not real attackers. Mitigation: several generators, several templates, leave-one-generator-out (E4).
- **Outdated human corpora:** human phishing and ham come from older years. Mitigation: confound handling (§3.5) and cross-dataset tests (E5).
- **English only:** results may not transfer to Russian or Kazakh emails.
- **Text only:** real filters also use headers, URLs and sender reputation; our numbers describe text-only detection.
- **Label noise** in public corpora: checked during error analysis.

## 11. Ethics

Generated phishing emails are used only as training and test data for a detector. They contain only fictional people and organizations, no working links or attachments, and are not sent to anyone. The generated dataset is published, if at all, only in this form, with the generation code and an explicit statement of purpose.

## 12. Open questions for the author

1. Thesis language (English or Russian), which affects Gemini's drafts.
2. Budget for LLM API calls for generation (decides which generators and how many emails).
3. Whether to include non-English emails (Russian or Kazakh) as an extra experiment.
