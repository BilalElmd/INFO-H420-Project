# INFO-H420 — Responsible AI Project (Adult dataset)

Study of an ML pipeline that predicts whether a person earns `>50K` on the **Adult** dataset (UCI),
through the lens of responsible data science: sustainability, fairness, privacy, explainability.

The pipeline is built with **Dagster** (one asset per step) and the results are shown in a **Streamlit** app.

## Dataset

- Source: [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult) (CC BY 4.0 license)
- Direct link: https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data
- A copy is included in the repo (`data/raw/`). The first Dagster asset (`raw_adult`) reads it,
  and downloads it from UCI only if it is missing.

## Prerequisites

- **Python 3.11+**
- **Node.js 18+** (for the Green Software Foundation's Impact Framework, step 2)
- **[Ollama](https://ollama.com/download)** with the **`llama3.2`** model (step 7, local LLM, ~2 GB on disk,
  runs on CPU, no GPU needed). **We assume it is installed and running**: the step 7 page of the
  Streamlit app writes its explanations live with it. The Dagster pipeline itself does not need it.

## Setup (once)

All commands are run from the repository root (Windows, PowerShell).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
npm install
```

### Local LLM for step 7 (Ollama)

1. Install Ollama from https://ollama.com/download (Windows installer). It starts a background server
   on `http://localhost:11434` and stays in the system tray.
2. Download the model (once, ~2 GB):
   ```powershell
   ollama pull llama3.2
   ```

## How to run

1. Activate the environment and run the Streamlit app (it only reads the saved results, it never retrains):
   ```powershell
   .venv\Scripts\Activate.ps1
   streamlit run app/streamlit_app.py
   ```

2. *(Optional)* Re-materialize the assets. All outputs are already in the repo (`data/processed/` and
   `artifacts/`), so this is not needed to use the app. A full run takes about an hour, mostly
   `sci_energy` (step 2 energy measurement, ~45 min). To run it anyway, start Dagster, open
   http://localhost:3000 and click **Assets > Materialize all**:
   ```powershell
   dagster dev
   ```
## Pipeline
![Pipeline diagram](dagster_pipeline.png)

## Section checklist

| # | Section | Status |
|---|---------|--------|
| 0 | **Download Dataset**: download `adult.data` | ✅ |
| 1 | **Classification**: preprocessing, binarize Age, train/val/test split, train *the classifier*, evaluate on the test set | ✅ |
| 2 | **Sustainability**: SCI = ((E·I)+M)/R for training (Provider boundary) and inference (Consumer boundary), averaged over 100 loops; define R, document I and M; carbon-aware simulation in time and/or location (GSF Impact Framework manifest), discuss trade-offs | ✅ |
| 3 | **Fairness**: Age and Sex as protected attributes; pick a metric, apply a mitigation → *fair classifier*; report the metric for both | ✅ |
| 4 | **Privacy**: Age×Sex crosstab; local differential privacy on Age and Sex (several ε) → private dataset; estimated crosstab + errors; same split as (1) → *private classifier*; impact on performance | ✅ |
| 5 | **Privacy and Fairness**: same metric and mitigation as (3) → *private+fair classifier*; audit with the real Age/Sex values, compare with the fair classifier | ✅ |
| 6 | **Explainability**: confident-but-wrong predictions of the private classifier, explain them; is the noise on Age/Sex responsible? | ✅ |
| 7 | **Explainability and LLMs**: natural language interface to an explainability method (SHAP, rewritten by `llama3.2` running locally in Ollama, every text checked for faithfulness) | ✅ |
| 8 | **Free Exploration**: interesting insights from a responsible data science perspective | ☐ |
| — | **Report**: short, with justification of choices and assumptions | ☐ |
