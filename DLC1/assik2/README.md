# DLC · Assignment 2: Operation Night Shift

A character-level CNN for phishing URLs (PhiUSIIL) and a GRU for anomalous HDFS log sequences (Loghub HDFS_v1). In all code 1 = phishing / anomaly and 0 = legitimate / normal.

## Setup

Python 3.10 or newer (the saved run used Python 3.11.9 on a CPU).

```
pip install -r requirements.txt
```

## Datasets

The datasets are not included. Put these files into `data/`:

| File | Source |
|---|---|
| `PhiUSIIL_Phishing_URL_Dataset.csv` | https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset |
| `Event_traces.csv`, `anomaly_label.csv`, `HDFS.log_templates.csv` | `preprocessed/` folder of `HDFS_v1.zip`, https://zenodo.org/records/8196385 |

## Run order

Run the notebooks from this folder, in this order. The whole run takes about 5 minutes on a desktop CPU.

1. `01_urls_baseline.ipynb`: class comparison, domain split, TF-IDF baseline, format check
2. `02_char_cnn.ipynb`: CNN training and the URL test results
3. `03_redteam.ipynb`: ten red-team URLs and the format experiment
4. `04_hdfs_rnn.ipynb`: HDFS sample, count baseline, GRU, order test, examples
5. `05_handover.ipynb`: `predict.py` on both files and the forecast

## Scoring new data

```
python predict.py input.csv output.csv
```

The input needs a column `url` or a column `events` (for example `E5 E22 E5 E11`). The output has the same rows plus `score` (0 to 1) and `alert` (0 or 1). No dataset is needed for this step. URLs are treated as text and never opened.

## Folders

- `models/`: CNN and GRU checkpoints with their thresholds, and both baselines
- `outputs/`: test metrics and scored files
- `figures/`: figures used in the report

**Known weakness:** the CNN flags almost every URL that is not written as `https://www.<domain>`, including legitimate pages with a path. See Task 3.

AI use is disclosed in Appendix B of the report.
