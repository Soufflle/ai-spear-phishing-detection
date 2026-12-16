# Offline corpus preparation

This command imports previously labeled, anonymized study records. It runs
locally without provider calls, credentials or message delivery. It does not
author email content. The generator field identifies the original source.

## Run from the repository root

```shell
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.generation.generate --config configs/smoke/generation.yaml
python -m src.generation.generate --config configs/generation.yaml
```

The smoke run uses four inert test descriptions in two pairs. Its outputs stay
in `data/raw/smoke/` and `results/smoke/`. Its labels exercise the software
only. The study loader rejects the fixture source.

## Input and output

Use one approved local JSONL file per source under `data/raw/approved/`.
The file stem must match the record's `generator`. Input follows the twelve
fields in the architecture's JSONL contract. A record's existing ID is stable.
The two class labels share the same recipient and scenario codes, tone, length,
temperature and template suffix. The importer rejects ambiguous pair keys.
It processes the existing pairs in a reproducible order using seed 42.

A clean run writes accepted pairs to `data/raw/generated/<generator>.jsonl`.
Repeat runs rebuild the duplicate index from saved files. Identical IDs are
skipped and different content for the same ID causes an error. Use one writer
at a time. A malformed saved line stops the run to prevent unnoticed data loss.
A complete line left alone by an interrupted write can be joined with its
missing partner on a later run. Check `unpaired_saved` before using the output.

For the data build, include only reviewed exports via the explicit
`generated_jsonl` source described in [the data guide](../../data/README.md).
Each exported group ID combines the original codes, for example `p01_s01`.
Related groups can share one internal split key after cross-group deduplication.
Only the main study codes p01–p20 and s01–s12 are accepted. The reserved
scenarios s13–s16 are excluded. CEAS-08 and E-PhishLLM remain external tests.

## Quality reports

- `results/generation_stats.json` records validation outcomes, class counts,
  duplicate and incomplete pair events, and parity checks. Validation rates
  refer to the current input. Parity refers to saved rows. Null parity means
  one or both classes are absent. The human comparison is available when
  `data/processed/emails.csv` exists. It excludes all non-core sources.
- `results/generation_qc.md` lists IDs for manual review, sampled at 2% per
  source and class rounded up. Review the corresponding records locally.
  The checklist starts blank. Automated checks do not certify anonymization,
  factual labels or suitability for training. Keep all exports private.
- When no approved input or prior exports exist, the study run reports zero
  imported records and an empty review queue. It never substitutes smoke data.
