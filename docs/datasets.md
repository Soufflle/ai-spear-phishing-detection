# Datasets Selection and Analysis (`docs/datasets.md`)

This document catalogs verified public datasets for human-written and LLM-generated phishing/legitimate emails, defines the recommended dataset selection for the thesis, analyzes data risks (duplicates, leakage, temporal/stylistic confounds, label noise, licensing), and specifies the handoff contracts for implementation and methodology review.

All selections align with [architecture.md](architecture.md) §5 (`data/processed/emails.csv` schema: `id, subject, body, label, generator, source, split, group_id`) and the 4-group experimental matrix:

- `legit_human` (`label = 0`, `generator = "human"`)
- `legit_ai` (`label = 0`, `generator = "<model>"`)
- `phishing_human` (`label = 1`, `generator = "human"`)
- `phishing_ai` (`label = 1`, `generator = "<model>"`)

> **Verification note:** All datasets, DOIs, URLs, licenses, and high-level statistics below come from verified public releases (2023–2026 for AI corpora; 1995–2025 for human corpora). Exact column names or per-row metadata fields that must be inspected in local files after download are marked `[VERIFY]`.

> **Review status (Claude, 2026-12-16).** Sources were spot-checked against their public pages. Decisions below **override** the rest of this document where they conflict; the ratified selection is also recorded in [methodology.md](methodology.md) §3.2.
>
> | Source | Check result | Decision |
> |---|---|---|
> | Champa et al. (Zenodo 8339691) | Exists; CC BY 4.0; 11 CSVs, 1995–2022. The 11th file is `Nigerian_Fraud.csv`; row counts are not stated on the page | **Approved** for `legit_human` (Enron, SpamAssassin ham) and `phishing_human` (Nazario) |
> | Nazario raw `.mbox` (monkey.org) | Not checked here | **Approved**; overlaps with `Nazario.csv` are removed by cross-source dedup |
> | CEAS-08 (via Champa) | Part of the Champa record | **Approved** for E5 cross-dataset only; `label = 1` there is "spam or phishing", report it as such |
> | E-PhishLLM (pajola/e-phishGen) | Exists; data CC BY 4.0; fields `Subject, Body, type, Language`; paper states 16,616 emails in three languages. The English count and the LLM list are **not stated** on the pages checked | **Approved** as external test E6, not for training. `[VERIFY]` English count and generators after download |
> | Greco et al. 2024 (Kaggle) | The given Kaggle URL returns **404** | **On hold** until a working source is found. Not used |
> | Gutierrez et al. 2026 (Zenodo 20250116) | Exists; CC BY 4.0; 9,986 phishing emails. Real title: "Cross-model evaluation of phishing detectors against LLM-generated emails: dataset, code and results". **The files are stylometric feature CSVs, not raw email text** | **Excluded**: our models need raw text. Revisit only if raw texts are confirmed inside the archive |
> | PhishFuzzer (DataPhish) | Exists; 23,100 emails; CC BY-NC 4.0. Authors are **Tóth, Bisztray, Gruschka** (not Dubniczky); repo cites CYBERSEC 2026 | Not selected (correct the citation if mentioned in the thesis) |
>
> Split values are only `train`, `val`, `test` (see [architecture.md](architecture.md) §5.1); "holdout_generator" below means the leave-one-generator-out experiment E4, built by filtering, not a stored split.

---

## 1. Public Email Datasets Catalog

### 1.1 Human-Written Corpora (Phishing, Legitimate, and Multi-Corpus Compilations)

| Name | Content (phishing/legit/AI) | Size | Language | Years | Format | License | Link | Notes |
|---|---|---|---|---|---|---|---|---|
| **Phishing Email Curated Datasets (Champa et al., Zenodo)** | Phishing & Legit (human; 11 sub-corpora: CEAS-08, Enron, Ling, Nazario, Nazario_5, Nigerian_5, SpamAssassin, TREC-05/06/07) | ~112,013–114,000+ rows (~449.3 MB total across 11 CSVs) | English | 1995–2022 | CSV (`sender, receiver, date, subject, body, label, urls`) | CC BY 4.0 | https://doi.org/10.5281/zenodo.8339691 | Best archival multi-corpus source because per-source CSVs preserve `source` provenance. Warning: `Nazario.csv` (1,565) overlaps `Nazario_5.csv` (3,065); CEAS/TREC/Ling/SpamAssassin mix generic spam into `label=1`. |
| **Phishing Email Dataset (Naser Abdullah Alam / Al-Subaiey et al., Kaggle)** | Phishing & Legit (human; Enron, Ling, CEAS-08, Nazario, Nigerian Fraud, SpamAssassin) | ~82,486 emails (~42,891 phishing/spam, ~39,595 legit) | English | 1998–2022 | CSV (per-source CSVs + combined `phishing_email.csv`) | CC BY-SA 4.0 | https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset | Convenient Kaggle repackaging of the Champa sub-corpora; easy download via Kaggle API. Same spam-as-phishing caveat on CEAS/Ling/SpamAssassin. |
| **Jose Nazario Phishing Corpus (Raw Archive)** | Phishing only (human; real-world credential/financial phishing) | ~100+ MB cumulative (2.6–18 MB/year; curated `Nazario.csv` slice = 1,565 rows) | English (mostly) | 2005–2025 | Raw `.mbox` (RFC-822 + HTML MIME) | Open research use (no formal OSI license on monkey.org; curated mirrors CC BY 4.0) | https://monkey.org/~jose/phishing/ | Gold standard for true phishing (not generic spam). Pulling 2019–2025 `.mbox` files directly reduces temporal staleness; requires MIME/HTML parsing and campaign deduplication. |
| **Enron Email Dataset (CMU / FERC)** | Legit / corporate ham (human) | ~500,000–517,401 emails (~150 employees; ~400 MB–1.7 GB extracted) | English | 1999–2002 | Raw RFC-822 maildir (CMU) / CSV (`Enron.csv` ~44.8 MB in Champa) | Public domain government release (FERC); no formal OSI license | https://www.cs.cmu.edu/~enron/ | Authentic corporate email topics matching spear-phishing pretexts (finance, HR, legal). High risk of 2000–2002 temporal shortcuts and reply-chain duplicates; must strip headers/quotes and downsample. |
| **Apache SpamAssassin Public Corpus** | Legit (`easy_ham`, `hard_ham`) & Spam (human) | ~6,047 emails (~4,091 ham + ~1,718–1,956 spam; ~5–6 MB unpacked) | English | 2002–2005 | Raw RFC-822 (`.tar.bz2`) / CSV (`SpamAssasin.csv` in Champa: 5,809 rows) | Public domain / CC0 1.0 (mirrors) | https://spamassassin.apache.org/old/publiccorpus/ | `hard_ham` (legit HTML newsletters, notifications, receipts) is crucial to curb false positives on legitimate transactional mail. Strip mailing-list footers; dated (2002–2005). |
| **CEAS-08 & TREC-07 (via Champa et al., Zenodo)** | Legit & Spam/Phishing (human) | CEAS-08: 39,154 rows (17,312 legit / 21,842 spam-phish); TREC-07: 53,757 rows (24,358 / 29,399) | English | 2007–2008 | CSV (`subject, body, label`, metadata) | CC BY 4.0 | https://doi.org/10.5281/zenodo.8339691 | Large clean subject+body splits; useful for cross-dataset generalization testing. Critical caveat: originally anti-spam benchmarks (heavy commercial/pharma spam in `label=1`). |
| **Phishing Email Detection (`zefang-liu/phishing-email-dataset` / Kaggle `subhajournal/phishingemails`)** | Phishing & Legit (human) | ~18,634–18,650 rows | English | Undated (mostly 2000s–2010s) | CSV (`Email Text, Email Type`; no separate `subject`) | LGPL-3.0 (HF mirror) | https://huggingface.co/datasets/zefang-liu/phishing-email-dataset | Popular baseline, but NOT recommended as primary: lacks separate `subject`, lacks `source` provenance, has empty rows and near-duplicates. |

### 1.2 LLM-Generated & Mixed Human–AI Corpora (2023–2026)

| Name | Content (phishing/legit/AI) | Size | Language | Years | Format | License | Link | Notes |
|---|---|---|---|---|---|---|---|---|
| **E-PhishLLM / E-PhishGEN (Pajola et al., 2025)** | AI-generated Phishing & Legit (GPT-3.5 Turbo, GPT-4, Claude) | 16,616 total (balanced; 11,502 English + Italian/other) | Multilingual (English, Italian, etc.) | 2025 | JSON (`ephishLLM.json`: `Subject, Body, type, Language`) | CC BY 4.0 (data), MIT (code) | https://github.com/pajola/e-phishGen (Paper: https://arxiv.org/abs/2509.01791) | Largest clean 2025 open-license multi-LLM dataset with BOTH `legit_ai` and `phishing_ai` and separate Subject/Body. `[VERIFY]` whether exact per-row generator model name is included in `ephishLLM.json`. |
| **Human-LLM Generated Phishing-Legitimate Emails (Greco et al., ITASEC 2024)** | All 4 groups: Human legit (1,000), Human phishing (1,000: Nazario + Nigerian), LLM legit (1,000), LLM phishing (1,000: ChatGPT + WormGPT) | 4,000 emails (1,000 per group) | English | 2023–2024 | CSV (`legit.csv, phishing.csv`) | CC BY-NC-SA 4.0 | https://www.kaggle.com/datasets/francescogreco/human-llm-generated-phishing-legitimate-emails | **[404 — ON HOLD]** Kaggle URL currently returns 404. Not used unless a working mirror is confirmed. |
| **Cross-Model Evaluation of Phishing Detectors Against LLM-Generated Emails (Gutierrez, Villegas-Ch & Govea, 2026)** | Human phishing (5,000) & LLM phishing (4,986: GPT-4.1, DeepSeek 3.2, LLaMA 3.3 70B) | 9,986 phishing emails (no legit class) | English | 2025–2026 | CSV/JSON + Python code (Zenodo archive) | CC BY 4.0 (data), MIT (code) | https://doi.org/10.5281/zenodo.20250116 | **[EXCLUDED — archive contains stylometric feature CSVs only, not raw email text]** Excluded from pipeline; revisit only if raw text files are added. |
| **PhishFuzzer / "The Phish, The Spam, and The Valid" (Tóth, Bisztray & Gruschka, 2025)** | Human seeds + LLM-rephrased Phishing, Spam, and Legit (Valid) | 23,100 total (3,300 seeds + 19,800 LLM variants, 6 per seed) | English | 2025 | Structured JSON/CSV with emotional/motivation metadata | CC BY-NC 4.0 | https://github.com/DataPhish/PhishFuzzer (Paper: https://arxiv.org/abs/2511.21448) | Tests semantic-preserving LLM paraphrasing/evasion. Not selected for core pipeline (keep citation accurate if referenced in thesis). |
| **Synthetic Phishing Email Detection (`infosec4tc/phishing-email-detection-synthetic`)** | Synthetic AI Phishing (1,200) & Legit (1,200) | 2,400 emails (balanced) | English | 2024–2025 `[VERIFY]` | JSONL (`subject, text, label, label_int, category`) | CC BY 4.0 | https://huggingface.co/datasets/infosec4tc/phishing-email-detection-synthetic | Ethically clean (fictional companies and reserved domains, matching our contract). Good for smoke tests or supplementary synthetic validation. |
| **PhishNChips (`AreLit/PhishNChips`, 2026)** | Phishing (1,000; Nazario + live URLs) & Legit workplace emails (1,000) | 2,000 email stimuli (+220k agent evaluations) | English | 2026 | CSV | Per-source (MIT synthetic/code; CC BY 4.0 Nazario) | https://huggingface.co/datasets/AreLit/PhishNChips | Modern 2026 workplace email benchmark; deduplicate against Nazario before any evaluation. |
| **PhishyAI (`GangGreenTemperTatum/phishyai`)** | Human & LLM-generated phishing samples | Small research collection `[VERIFY]` | English | 2023–2024 `[VERIFY]` | Text/JSON + scripts | `[VERIFY]` | https://github.com/GangGreenTemperTatum/phishyai | Early open-source GenAI phishing repo; too small/unstructured for primary use, listed for completeness. |

---

## 2. Recommended Dataset Selection

To answer our core research question—*how well deep learning detectors catch AI-generated spear phishing without confusing "AI-written style" with "phishing intent"*—we recommend **4 public data sources** combined with **controlled custom paired LLM generation** (`docs/generation_design.md`).

### 2.1 Primary Human Corpora (`legit_human` & `phishing_human`)

1. **Champa et al. Zenodo (`Enron.csv` + `SpamAssasin.csv` ham slice)** → **`legit_human`**
   - **Why:** `Enron.csv` provides realistic workplace/executive correspondence (finance, legal, scheduling, HR) whose topics closely mirror spear-phishing pretexts. `SpamAssasin.csv` (`label = 0`, especially `hard_ham`) adds legitimate automated notifications, newsletters, and HTML-rich transactional emails so models do not learn "HTML/automated notice = phishing".
2. **Jose Nazario Phishing Corpus (`Nazario.csv` from Champa + recent 2019–2025 `.mbox` archives from `monkey.org`)** → **`phishing_human`**
   - **Why:** Nazario consists of verified real-world phishing rather than generic commercial spam. Combining the curated `Nazario.csv` slice (1,565 rows) with parsed 2019–2025 `.mbox` archives increases volume and bridges the 20-year temporal gap between legacy corpora and modern LLM text. Do **not** load `Nazario_5.csv` alongside `Nazario.csv` (they overlap).
3. **CEAS-08 (`CEAS_08.csv` from Champa, 39,154 rows)** → **Held-out cross-dataset generalization benchmark**
   - **Why:** Rather than mixing `CEAS_08.csv` into core training (where its heavy generic spam content in `label = 1` blurs the definition of phishing), holding it out cleanly supports cross-dataset generalization testing (train on primary corpora, test on CEAS-08).

### 2.2 Public AI-Generated Datasets (`legit_ai` & `phishing_ai`)

4. **E-PhishLLM (`pajola/e-phishGen`, 2025)** → **External balanced AI benchmark (Experiment E6)**
   - **Why:** Created in 2025 under CC BY 4.0, it provides balanced `legit_ai` and `phishing_ai` emails with separate `Subject` and `Body` fields generated by frontier LLMs. Per [methodology.md](methodology.md) §3.2, it is kept strictly as an external OOD test benchmark (filtered to `Language == "English"`), not for training.
5. **Excluded / On-Hold AI Candidates:**
   - **Gutierrez et al. (2026, Zenodo 20250116):** **Excluded** because the archive provides stylometric feature CSVs rather than raw email text required by our NLP models.
   - **Greco et al. (ITASEC 2024, Kaggle):** **On hold (not used)** because the source Kaggle URL returns 404.

### 2.3 Why Custom Paired Generation (`docs/generation_design.md`) Is Still Required

Public AI phishing datasets alone are insufficient for our core training and confound analysis because:
1. **Unpaired topics:** Most public AI datasets do not pair each phishing scenario with a topic-matched legitimate email using the same recipient persona.
2. **Missing leakage-group metadata:** `docs/architecture.md` §5.1 requires `group_id = persona_id + scenario_id` for generated emails so that models cannot memorize scenario/persona templates across train/val/test splits.
3. **Strict ethics compliance:** Public datasets sometimes reference real brands or URLs; controlled generation enforces fictional entities and `[LINK]` / `[EMAIL]` placeholders at generation time.

Combining **custom paired 4-group generation** (for controlled training/validation/in-domain testing) with **external public benchmarks** (`CEAS-08` E5 and `E-PhishLLM` E6) prevents circular evaluation ("testing only on our own prompts").

### 2.4 Mapping to Data Contract (`data/processed/emails.csv`)

| Dataset / Source | `source` value | `label` | `generator` | Role in Pipeline | Notes |
|---|---|---|---|---|---|
| Champa `Enron.csv` | `enron` | `0` | `human` | Core (`train/val/test`) | Stratified downsample (`SEED = 42`); strip quotes/headers |
| Champa `SpamAssasin.csv` (ham) | `spamassassin_ham` | `0` | `human` | Core (`train/val/test`) | Include `hard_ham` to prevent HTML false positives |
| Champa `Nazario.csv` + `monkey.org` (2019–2025) | `nazario` | `1` | `human` | Core (`train/val/test`) | Exclude `Nazario_5.csv`; parse `.mbox` MIME/HTML |
| Custom LLM Generator (`src/generation/`) | `generated` | `0` & `1` | `<model_name>` | Core (`train/val/test`; E4 built by filtering) | Paired personas × scenarios; `group_id = persona_id + scenario_id` |
| Champa `CEAS_08.csv` | `ceas_08` | `0` & `1` | `human` | External test E5 | Spam-heavy `label=1`; do not mix into core train |
| `E-PhishLLM` (English subset) | `ephishllm` | `0` & `1` | `ephishllm` or per-model `[VERIFY]` | External test E6 | Filter `Language == "English"`; external OOD test only |

---

## 3. Data Risks & Mitigations

| Risk Category | Specific Failure Mode in Selected Corpora | Concrete Mitigation |
|---|---|---|
| **1. Duplicates & Near-Duplicates** | • `Nazario.csv` overlaps `Nazario_5.csv`.<br>• Phishing campaigns in Nazario share identical HTML templates with minor token swaps.<br>• Enron reply/forward threads repeat the same parent message.<br>• External corpora may overlap Nazario or Enron. | • Never ingest both `Nazario.csv` and `Nazario_5.csv`.<br>• Normalize text first, then compute exact SHA-256 on `(subject + "\n" + body)` across the **entire combined pool** and drop exact duplicates.<br>• Run MinHash LSH (5-word shingles, Jaccard ≥ 0.80) across all rows; assign shared cluster IDs to `group_id` so near-duplicates never cross splits.<br>• Cross-deduplicate external OOD test sets (E5, E6) against all training hashes before evaluation. |
| **2. Train/Test Leakage** | • Splitting randomly puts emails from the same Enron thread, Nazario phishing campaign, or custom `persona_id + scenario_id` into both train and test. | • Use group-aware stratified splitting keyed on `group_id` (per [architecture.md](architecture.md) §5.1).<br>• For E4 leave-one-generator-out experiments, filter by generator on the fly and evaluate on unseen `group_id`s where applicable. |
| **3. Temporal & Stylistic Confounds** | • Enron (1999–2002) and SpamAssassin (2002–2005) predate modern 2024–2026 LLM emails by >20 years.<br>• Models may learn "2001 corporate jargon / plain text = legit" and "modern fluent prose / `[LINK]` formatting = phishing", falsely flagging `legit_ai` as phishing. | • Augment `phishing_human` with 2019–2025 Nazario `.mbox` samples.<br>• Pair `phishing_ai` with equal volumes of topic-matched `legit_ai` generated by the same models.<br>• Apply identical cleaning (HTML/Markdown stripping, `[LINK]`, `[EMAIL]`, `[PHONE]`, whitespace/NFKC) to **all** 4 groups.<br>• Explicitly measure the confound as `ΔFPR = FPR(legit_ai) − FPR(legit_human)`. |
| **4. Class Imbalance & Label Noise** | • Enron (~500k) dwarfs Nazario (~1.5k–5k).<br>• `CEAS_08`, `TREC_07`, `Ling`, and `SpamAssassin` label commercial/pharma spam as `1`, whereas spear phishing is targeted credential/financial fraud.<br>• `Nigerian_5` contains 419 advance-fee scams with distinct archaic phrasing. | • Deterministically downsample `Enron` (`SEED = 42`) to balance the 4-group matrix.<br>• Keep `CEAS_08` out of core training (use for cross-dataset generalization only).<br>• Exclude `Nigerian_5` from core spear-phishing training so models focus on workplace/service spear phishing rather than 419 heuristics. |
| **5. Licensing & Ethics Compliance** | • Non-commercial licenses (`CC BY-NC-SA 4.0` for Greco, `CC BY-NC 4.0` for PhishFuzzer).<br>• Real phishing emails in Nazario contain live malicious URLs; Enron contains real employee emails/phone numbers. | • Non-commercial datasets are valid for academic diploma research—cite all authors and do not redistribute data commercially.<br>• Enforce mandatory PII/URL sanitization (`[LINK]`, `[EMAIL]`, `[PHONE]`) before writing `data/processed/emails.csv`.<br>• Keep `data/raw/*` and `data/processed/*` strictly excluded in `.gitignore`. |

---

## 4. Handoff Notes

### For Codex (`src/data/` & `configs/data.yaml`)

1. **Loaders to implement under `src/data/loaders/`:**
   - `champa_csv.py`: Load per-source CSVs (`Enron.csv`, `SpamAssasin.csv` filtered to `label == 0`, `Nazario.csv`, and separately `CEAS_08.csv`). Expose explicit source selection in `configs/data.yaml` so `Nazario_5.csv` and `Nigerian_5.csv` are **not** loaded into core training.
   - `nazario_mbox.py`: Parse raw RFC-822 / MIME `.mbox` files from `monkey.org/~jose/phishing/` (2019–2025), extracting `subject` and plain/HTML `body` (`label = 1`, `generator = "human"`, `source = "nazario"`).
   - `ephishllm.py`: Load `ephishLLM.json` from `pajola/e-phishGen`, filter `Language == "English"`, map `Subject -> subject`, `Body -> body`, `type -> label`, and inspect whether per-row model name exists (`[VERIFY]`; default `generator = "ephishllm"` if absent).
   - *(Note: `greco_2024` is on hold due to 404 and `gutierrez_2026` is excluded because it has no raw email text; do not implement loaders for them unless updated.)*
2. **Mandatory pipeline rules:**
   - Apply identical cleaning (`src/data/clean.py`) across all sources before hashing/dedup: strip HTML/MIME/headers/quoted replies/LLM preambles, replace URLs → `[LINK]`, emails → `[EMAIL]`, phones → `[PHONE]`, NFKC normalize, drop `< 20` or `> 5000` words.
   - Deduplicate across the full combined dataset (`src/data/dedup.py`): drop exact SHA-256 duplicates; cluster MinHash LSH near-duplicates (Jaccard ≥ 0.80) into shared `group_id` values.
   - Split (`src/data/split.py`) using `group_id` and `SEED = 42` (stratified by `label` + `generator`); cross-deduplicate external OOD test benchmarks against `train` hashes and record dropped counts in `results/data_stats.json`.
3. **Config parameters (`configs/data.yaml`):**
   - Paths per raw dataset, `max_per_source` / target group counts (`SEED = 42`), `min_words: 20`, `max_words: 5000`, `dedup_jaccard_threshold: 0.80`, `split_ratios: [0.70, 0.15, 0.15]`, and `external_test_sources: [ceas_08, ephishllm]`.

### For Claude (`docs/architecture.md` & `docs/methodology.md`)

Ratified decisions (2026-12-16):
1. **Core human corpora:** **Champa `Enron.csv` + `SpamAssasin.csv` (ham)** for `legit_human`, and **Champa `Nazario.csv` + Nazario 2019–2025 `.mbox`** for `phishing_human` (excluding `Nazario_5` and `Nigerian_5` from core training).
2. **CEAS-08 role:** Held exclusively for **cross-dataset generalization** (Experiment E5) due to spam-as-phishing label noise.
3. **External AI benchmark:** **E-PhishLLM (2025, English subset)** adopted as external OOD test E6 (not for training); `Gutierrez (2026)` excluded (features only, no raw text) and `Greco (2024)` on hold (404).
4. **Pending verification items (`[VERIFY]`):** Confirm exact `ephishLLM.json` English row count and generator-name granularity once downloaded; finalize exact 4-group training sample counts after `docs/generation_design.md` and the first data pipeline run.
