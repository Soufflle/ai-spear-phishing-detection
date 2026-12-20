# DLC · Assignment 1: Intrusion detection on CIC-IDS2017

Binary network-flow classification (BENIGN = 0, any attack = 1) on CIC-IDS2017. The project compares Logistic Regression, HistGradientBoosting and a residual PyTorch MLP on day-based Train / Validation / Test splits.

## Project files

| File | Purpose |
|---|---|
| `Assignment1.ipynb` | Main notebook: explanations, results, figures and error analysis (Parts A–D) |
| `prepare.py` | Part A: sampling, data audit, feature drops, deduplication and day-based 70/15/15 split |
| `benchmark.py` | Parts B–D: preprocessing, tuning, the MLP, threshold selection, multi-seed runs, timing and the shift test |
| `report.py` | Part D: summary table, learning curves, confusion matrices and three error cases |
| `subset.csv.gz` | The 50,000-flow CIC-IDS2017 sample used in the run |
| `results/` | Saved outputs (see below) |
| `environment.yml`, `requirements.txt` | Conda environment and pip requirements |

Saved outputs in `results/`:

- `audit.csv`, `raw_counts.csv`, `counts.csv`, `manifest.csv`: feature audit with the keep/drop decision for each feature, class counts before and after cleaning, and the source file and row of every flow used.
- `trials.csv`, `curves.csv`, `benchmark.csv`, `summary.csv`, `scores.csv`: hyperparameter trials, training curves, thresholds and metrics, timing and test scores.
- `learning.png`, `confusion.png`, `cases.csv`: learning curves, confusion matrices and the error cases.

## How to run

In Anaconda Prompt, go to the folder that contains `environment.yml` and run:

```
conda env create -f environment.yml
conda activate dlc1
jupyter lab Assignment1.ipynb
```

In the notebook choose **Run → Run All**. To run without Jupyter, use the same environment and run the scripts in this order:

```
python prepare.py
python benchmark.py
python report.py
```

Running the scripts overwrites the files in `results/`. `sample.pkl` and `standardized.npy` are intermediate files that the scripts create locally. Do not replace them with files from elsewhere. To view the saved results, open the notebook without running it.

The saved run used Linux, Python 3.12.14 and PyTorch 2.16.0+cpu on a single CPU thread. On other versions or hardware, numbers, the selected error cases and timings may differ. The written analysis refers to the saved run.

## Data

`subset.csv.gz` contains 50,000 CIC-IDS2017 flows. The column headers and attack names are normalized, and each flow keeps its source file name and row number. To rebuild the sample from the original data, extract the eight CSV files from the [Kaggle mirror](https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset) into `data/` and run `prepare.py`. SHA256 of the archive: `51c868a526d3ad493ca0cdd6630d9cb608b6818c19a5bb883c017bf3ad48b666`.

Source: [Canadian Institute for Cybersecurity, UNB](https://www.unb.ca/cic/datasets/ids-2017.html). I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani. *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization.* ICISSP 2018.

## Test results (Friday)

| Model | PR-AUC (AP) | Precision | Recall | FPR | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.876 | 0.698 | 0.895 | 0.146 | 0.843 | 0.870 |
| HistGradientBoosting | 0.835 | 0.998 | 0.531 | 0.0005 | 0.806 | 0.856 |
| MLP (3 seeds, mean ± std) | 0.908 ± 0.030 | 0.819 ± 0.031 | 0.777 ± 0.063 | 0.065 ± 0.012 | 0.861 ± 0.028 | 0.891 ± 0.021 |

Full table with timing and parameter count: `results/summary.csv`.

## AI use disclosure

- OpenAI Codex prepared the code and analysis, ran the scripts and checked that the splits do not overlap.
- Anthropic Claude (Claude Code) translated this README into English, added code comments without changing the logic, and published the commits.
- The GitHub accounts Soufflle and kanyewest812 belong to the same owner.
- Before submission, the student should record which results they checked and what they edited.

## Submission

Submit one upload per team (up to two students). Each student defends individually, in English. The deadline is in Moodle.
