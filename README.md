# Spotter Freight Rate Prediction Assessment

Machine Learning Engineer hiring assessment for Spotter. Predict freight load rates from historical labeled load data (`data/train_test.csv`) and generate final predictions for `data/validation.csv` and the fixed December 2025 sensitivity curve (`data/december_chart_inputs.csv`).

See [`docs/freight-rate-ml-assessment-1.png`](docs/freight-rate-ml-assessment-1.png) for the full assessment instructions.

## Project Structure

```text
spotter-freight-rate-assessment/
├── data/
│   ├── train_test.csv
│   ├── validation.csv
│   ├── validation_predictions_template.csv
│   └── december_chart_inputs.csv
├── docs/
│   └── freight-rate-ml-assessment-1.png
├── src/                    # Reserved for ML pipeline code
├── outputs/                # Reserved for generated prediction files
├── scorer_results/         # Created when score.py is run
├── score.py                # Official validation & December chart scorer
├── requirements.txt        # Core scorer dependencies
├── README.md
├── .gitignore
└── .venv/                  # Local Python virtual environment (gitignored)
```

## Environment Setup

This project uses Python 3.11+ with a local virtual environment (`.venv`).

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Scorer Usage

Verify the scoring script CLI:

```bash
python score.py --help
```

Once final predictions are generated (in a later phase), run:

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The scorer validates both CSV files and generates `scorer_results/candidate_december.png`.

## Deliverables Checklist

- GitHub repository containing solution code, dependencies, and run instructions
- `validation_predictions.csv` (`load_id,predicted_rate`, 12,000 rows)
- PDF or DOCX report covering validation approach, data split strategy, and `candidate_december.png`
- 2–3 minute Loom walkthrough
