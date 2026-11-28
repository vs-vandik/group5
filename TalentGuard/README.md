# TalentGuard

TalentGuard is a **Shiny for Python** web app for exploring employee attrition patterns and illustrating an attrition risk model. It uses the fictional IBM HR Analytics dataset; it is a demonstration, not a tool for decisions about real employees.

## Run locally

Run these commands from the repository root (`group5`). Python 3.10 or newer is required.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r TalentGuard/requirements.txt
.\.venv\Scripts\python.exe -m shiny run --reload --launch-browser TalentGuard/app.py
```

### macOS or Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r TalentGuard/requirements.txt
.venv/bin/python -m shiny run --reload --launch-browser TalentGuard/app.py
```

The app is served locally by Shiny. Stop it with `Ctrl+C`. To run without automatically opening a browser, omit `--launch-browser`.

If you already have a virtual environment, activate it and install the requirements with:

```bash
python -m pip install -r TalentGuard/requirements.txt
python -m shiny run --reload --launch-browser TalentGuard/app.py
```

## Pages

| Page | What it does |
|---|---|
| **Home** | Summarizes the sample data and links to the other pages. |
| **HR Overview** | Shows workforce KPIs and attrition breakdowns, with shared filters for department, job role, age group, gender, and marital status. |
| **Attrition Predictor** | Estimates a profile’s risk, shows single-feature comparisons against a typical profile, and suggests retention conversation topics. |
| **Workforce Insights** | Compares leavers and stayers, explores group combinations, and demonstrates a downloadable ranked risk list from the sample data. |
| **Model Performance** | Shows held-out metrics and charts, compares candidate models, lets you explore thresholds, and can retrain the model. |

## Project structure

```text
group5/
├── TalentGuard/
│   ├── app.py                  # Shiny app entry point and top-level navigation
│   ├── pages/                  # Shiny modules for the five pages and shared UI
│   ├── src/                    # Data preparation, model, prediction, and charts
│   ├── data/                   # Cleaned fictional IBM HR sample
│   ├── models/                 # Saved model bundle
│   ├── www/                    # Static CSS and favicon served by Shiny
│   └── requirements.txt        # Python dependencies
└── .venv/                      # Local virtual environment (created by setup steps)
```

## Model and data

The app uses the fictional IBM HR Analytics Employee Attrition sample: 1,470 records, including 237 recorded leavers. The cleaned CSV is `TalentGuard/data/employee_attrition.csv`. Constant columns and the employee identifier are removed; an age group band is added.

The training script compares logistic regression, random forest, and gradient boosting using 5-fold cross-validation on a training split. It selects an alert threshold using out-of-fold predictions, evaluates the selected model on a held-out test split, and saves the bundle to `TalentGuard/models/attrition_model.joblib`.

To retrain, run the command from the `TalentGuard` directory so Python can resolve the `src` package.

```bash
# macOS or Linux, from the repository root
cd TalentGuard
../.venv/bin/python -m src.train_model
```

```powershell
# Windows PowerShell, from the repository root
Set-Location TalentGuard
..\.venv\Scripts\python.exe -m src.train_model
```

If the saved model is missing or cannot be loaded, the app attempts to train and save a replacement when it starts.

## Deployment

This repository does not include a deployment configuration. The app must be run with Shiny for Python on a host that supports Python web applications and the dependencies in `requirements.txt`. The previous Streamlit Community Cloud instructions did not apply to this app.

## Limitations and responsible use

- The dataset is fictional and small, so its patterns illustrate the app rather than describe a real workforce.
- The model captures associations, not causes. Its feature comparisons are what-if changes to one input at a time, not causal explanations.
- The “Employees to watch” page scores records from this historical dataset; it is an interface demonstration, not a future forecast.
- Attributes including age, gender, and marital status are present in the analysis/model. Do not use these sample predictions for hiring, firing, promotion, pay, or other decisions about people.
