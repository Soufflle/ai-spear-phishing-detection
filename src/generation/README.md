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
The main pool covers s01–s12. E7 covers s13–s16 and is test only. The
`held_out_scenario_ids` list in the data config can add further test-only
scenarios. E7 records are additional to the main sample caps and quotas.
The importer targets 1,000 main pairs and 200 E7 pairs per generator. These
are limits on new admissions. Saved records are never trimmed to hit targets.
CEAS-08 and E-PhishLLM remain external tests.

The three legitimate templates take a fictional persona summary or mapping,
a catalog scenario or ID, a tone and a length category. The direct message,
thread follow-up and departmental notice retain the assigned topic and require
its literal placeholders. Legitimate work can involve deadlines, scheduled
payments and ordinary portal access. The importer never sends prompts.

Contact validation uses the pinned offline public suffix snapshot, with no
network lookups. Numeric business fields are excluded from phone matching.
Ambiguous brand terms require an initial capital outside sentence-initial
position. These heuristics can miss brand mentions or mistake unfamiliar
number formats for contacts. The review probes use identical neutral contexts
with each label, before pairing and deduplication. Reproduce with
`python -m pytest -q -s tests/test_review_probes.py`.

The model catalog in YAML records public ID checks for provenance. Google
[documents the redirect](https://ai.google.dev/gemini-api/docs/deprecations)
and OpenAI [lists the retirements](https://developers.openai.com/api/docs/deprecations).
The [Groq](https://console.groq.com/docs/models),
[OpenRouter](https://openrouter.ai/api/v1/models) and
[Ollama](https://ollama.com/library/llama3.1:8b) catalogs describe public listings.
A listing does not establish access for an individual account.

## Quality reports

- `results/generation_stats.json` records validation outcomes, class counts,
  duplicate and incomplete pair events, and parity checks. Validation rates
  refer to the current input. For each generator, `validation_by_scenario_label`
  contains inspected counts, rejected counts and rates by scenario and label.
  Counts include invalid rows with identifiable strata and unsaved members of
  rejected pairs. Rows beyond the target are skipped, not rejected. Unattributable
  errors are counted separately. The parallel field `individual_by_scenario_label`
  excludes pair-level losses, so a rejected twin cannot mask differences between
  classes. Parity refers to saved rows. Null parity means
  one or both classes are absent. The human comparison is available when
  `data/processed/emails.csv` exists. It excludes all non-core sources.
- `results/generation_qc.md` lists IDs for manual review, sampled at 2% per
  source and class rounded up. Review the corresponding records locally.
  The checklist starts blank. Automated checks do not certify anonymization,
  factual labels or suitability for training. Keep all exports private.
- When no approved input or prior exports exist, the study run reports zero
  imported records and an empty review queue. It never substitutes smoke data.
