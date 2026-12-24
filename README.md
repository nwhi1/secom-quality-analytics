# SECOM Quality Analytics

An end-to-end analysis of semiconductor manufacturing sensor data, built to practice Python, PostgreSQL and Power BI. The goal is to find out which production runs fail quality control, and to present the results in a dashboard that a non-technical reader can use.

**Status: in progress.** The data-cleaning stage is finished. The database, SQL analysis, modeling and dashboard stages are planned.

## Roadmap

- [x] Explore the data and clean it with Python (`src/clean_data.py`)
- [ ] Design a PostgreSQL schema and load the cleaned data
- [ ] SQL analysis (weekly fail rate, rolling averages, out-of-control sensor readings)
- [ ] Fail prediction model (imbalanced classification with a time-based split)
- [ ] Power BI dashboard connected to PostgreSQL
- [ ] Cost-of-poor-quality analysis (using assumed costs)

## Dataset

The [SECOM dataset](https://archive.ics.uci.edu/dataset/179/secom) from the UCI Machine Learning Repository.

- 1,567 production runs, from 19 July to 17 October 2008
- 590 anonymous sensor readings per run (the columns have no names)
- A `Pass/Fail` label: 1,463 passes (-1) and 104 fails (1), a fail rate of about 6.6%

## Data-quality findings

**1. Timestamps were corrupted (day and month swapped).**
The raw file contains dates from January to December 2008, but rows are listed in the order the runs happened, and a January date sitting between two July runs is impossible. For example, one run follows a run at `2008-07-31 20:18` and is labelled `2008-01-08 02:02`. Its true date is 1 August.

Any row whose "day" is 12 or less was read as month/day instead of day/month, so day and month were swapped. Rows with a day above 12 could not be misread and were fine. Swapping them back makes the whole file chronological and puts all runs between 19 July and 17 October 2008. This is an inference from the evidence, not something I could confirm with the data source.

Effect on the monthly fail rate:

| Month (corrected) | Runs | Fail rate |
|---|---|---|
| July | 63 | 22.2% |
| August | 555 | 9.2% |
| September | 590 | 2.9% |
| October | 359 | 6.1% |

Before the repair, the same data showed twelve months with meaningless rates.

**2. 116 sensor columns are constant.** Every non-missing value is the same (112 hold `0`). They carry no information about pass or fail, so they are dropped.

**3. 28 sensor columns are more than 50% empty.** They are dropped. The 50% threshold is a judgement call, and the dropped columns are not the same as the constant ones.

After cleaning, 448 columns remain: 446 sensors plus `Time` and `Pass/Fail`.

## Cleaning steps (`src/clean_data.py`)

1. Load the raw CSV
2. Repair the swapped dates, then check that the rows are in chronological order and that only months 7 to 10 appear
3. Drop constant columns
4. Drop columns with more than 50% missing values
5. Fill the remaining blanks with KNN imputation (k = 5), after standardising the sensors, and then scale back to the original units

`Time` and `Pass/Fail` are excluded from imputation. `Time` is not a measurement, and including the label `Pass/Fail` would leak the answer into the inputs.

## Limitations

- **Imputation leakage:** the KNN imputer is fit on the whole dataset, so information from later runs can influence the values filled into earlier ones. In the modeling stage, imputation will be fit on the training period only, inside a scikit-learn pipeline.
- **Date repair is an inference.** It is validated by the data becoming chronological and falling in the expected period, but it could not be checked against the original source.
- **Anonymous sensors:** without sensor names, feature selection can't use domain knowledge.

## Setup

Requires Python 3.12.

```bash
git clone <this-repo-url>
cd secom-quality-analytics
python -m venv venv
source venv/Scripts/activate      # Windows (Git Bash); on macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
python src/clean_data.py
```

The cleaned file is written to `data/processed/secom_clean.csv` (this folder is not committed, because the script regenerates it).

## Project structure

```
secom-quality-analytics/
├── data/
│   └── uci-secom.csv          # raw data, never edited
├── notebooks/
│   └── 01_exploration.ipynb   # exploration
├── src/
│   └── clean_data.py          # cleaning pipeline
├── sql/                       # planned
├── powerbi/                   # planned
├── requirements.txt
└── README.md
```

## Data source

UCI Machine Learning Repository, SECOM dataset. All credit for the data goes to its original authors.
