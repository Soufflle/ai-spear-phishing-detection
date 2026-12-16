# Building the email datasets

Use Python 3.11 from the repository root. Keep the input files in `data/raw/`
with the original names listed in [the manifest](../configs/data.yaml).
The build reads local files only. Treat archived emails as untrusted content.
Keep these files out of live mail systems and avoid opening CSVs in a spreadsheet
because cell values originate from untrusted messages.

| Files | Source and use |
|---|---|
| `Enron.csv`, `SpamAssasin.csv`, `Nazario.csv`, `CEAS_08.csv` | [Champa, Phishing Email Curated Datasets](https://doi.org/10.5281/zenodo.8339691), CC BY 4.0. Only class 0 from Enron and SpamAssassin, class 1 from Nazario. Both CEAS classes are reserved for E5. |
| `phishing-2019` through `phishing-2025` (no file extension) | [José Nazario's mailbox collection](https://monkey.org/~jose/phishing/), [CC BY 4.0](https://monkey.org/~jose/phishing/README.txt). The loader reads only the preferred MIME text body and subject. |
| `ephishLLM.json` | [Pajola et al., E-PhishGen, AISec 2025](https://github.com/pajola/e-phishGen/tree/ce620041d56b164d0152c8723ac6d77c5d1f0a94), CC BY 4.0. E6 uses only records tagged `en`. The original file has no per-message generator field. |

All three sources are transformed for research. Retain attribution and
[license information](https://creativecommons.org/licenses/by/4.0/) when citing them.
The repository tracks only code, configuration, hashes and aggregate statistics.

```shell
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.data.build_dataset --config configs/data.yaml
```

The tests generate small, inert records in temporary directories. They need
neither the archives nor network access. The full run writes the following files.

| Path | Purpose |
|---|---|
| `data/processed/emails.csv` | Core train, validation and test splits with stable IDs and leakage groups |
| `data/processed/ceas_08.csv` | E5 test only. Class 1 combines spam and phishing, so its detection rate has a different interpretation. |
| `data/processed/ephishllm.csv` | E6 test only. The generator value `ephishllm` identifies the benchmark. |
| `results/data_stats.json` | Input and output SHA-256 hashes, code revision, eligible counts after source selection, cleaning and deduplication losses, split and group counts |
| `results/data/config.yaml` | Configuration used by the build |

## Source artifacts

The same rule applies to every source before masking or length filtering.
After HTML extraction, reject bodies without any uppercase letters when at
least 5% of whitespace tokens are standalone periods, commas or at signs.
The threshold corresponds to one such token per 20 words including punctuation.
Check the original casing before adding uppercase placeholders. Standard
attached punctuation does not contribute. The rule changes the source mixture,
so report `by_source` alongside aggregate label counts.

Remove mailbox metadata records, transport header lines and forwarding routes.
Mask spaced contacts, corpus organization and location codes and recipient
aliases in both fields. `filter_reasons_by_source` counts the first failed
gate per eligible record. `audit_by_label` uses the exported subject and
body, counts each marker at most once per row, and divides by all rows of
the same label. Header checks require a colon to distinguish ordinary prose.
The same report is nested under each external dataset.

## Processing and leakage checks

- Normalize text, filter by length and retain English. Lingua's low-accuracy
  mode estimates language for unlabeled corpora. E6 uses its supplied metadata.
  Language detection and personal-data masking are heuristic. Treat outputs as sensitive.
- Match exact subject/body pairs by SHA-256. For near matches, prefix filtering
  retrieves candidate pairs, followed by Jaccard verification on hashed word
  5-grams from the body at a threshold of 0.80. Connected components include
  transitive matches. The default cap keeps one row per component. Discard
  components with contradictory labels.
- Compare each benchmark to the full cleaned core pool before downsampling.
  Drop overlapping benchmark components without changing the core selection.
  The two benchmarks are evaluated independently.
- Set each human class size to the deduplicated phishing count capped at
  6,000. Fail if there are too few legitimate records to match. Sample the
  AI slice to the smaller class size up to its cap, preserving generator
  proportions. See `deduplicated_core_by_group` for counts before sampling
  and `group_totals` for final counts. Assign whole groups with seed 42
  to approximate 70/15/15 per label and generator. Large groups can shift ratios.
  The four E7 scenarios and any additional configured holdouts are test only.
  Their groups do not consume the main quota. Duplicate-linked groups stay together.
- To include approved generated data, add a source named `generated` with format
  `generated_jsonl` and an explicit list of `paths`. Required fields are
  `id`, `generator`, `persona_id`, `scenario_id`, `subject`, `body` and integer
  `label`. A shared persona and scenario links all variants across generators.
  The default build has only human examples in the core pool.
