# INFO-H420 — Responsible AI Project (Adult dataset)

Study of an ML pipeline that predicts whether a person earns `>50K` on the **Adult** dataset (UCI),
through the lens of responsible data science: sustainability, fairness, privacy, explainability.

**Deadline: report + supporting files to be uploaded to UV ("Project") by December 10.**
The project counts for 30% of the final grade (6/20).

## Dataset

- Source: [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult) (CC BY 4.0 license)
- Direct link: https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data
- The dataset is not versioned in this repo: download it locally.

## How to run

All commands are run from the repository root (Windows, PowerShell).

1. Create the virtual environment (once):
   ```
   python -m venv .venv
   ```
2. Activate it (in every new terminal):
   ```
   .venv\Scripts\activate
   ```
3. Install the dependencies (once):
   ```
   pip install -e .
   ```
4. Run the Dagster pipeline, then open http://localhost:3000 and click **Assets > Materialize all**:
   ```
   dagster dev
   ```
   Outputs are written to `data/processed/` and `artifacts/`.
5. Run the Streamlit app:
   ```
   streamlit run app/streamlit_app.py
   ```

## Section checklist

| # | Section | Status |
|---|---------|--------|
| 0 | **Download Dataset**: download `adult.data` | ✅ |
| 1 | **Classification**: preprocessing, binarize Age, train/val/test split, train *the classifier*, evaluate on the test set | ✅ |
| 2 | **Sustainability**: SCI = ((E·I)+M)/R for training (Provider boundary) and inference (Consumer boundary), averaged over 100 loops; define R, document I and M; carbon-aware simulation in time and/or location, discuss trade-offs | ☐ |
| 3 | **Fairness**: Age and Sex as protected attributes; pick a metric, apply a mitigation → *fair classifier*; report the metric for both | ☐ |
| 4 | **Privacy**: Age×Sex crosstab; local differential privacy on Age and Sex (several ε) → private dataset; estimated crosstab + errors; same split as (1) → *private classifier*; impact on performance | ☐ |
| 5 | **Privacy and Fairness**: same metric and mitigation as (3) → *private+fair classifier*; audit with the real Age/Sex values, compare with the fair classifier | ☐ |
| 6 | **Explainability**: confident-but-wrong predictions of the private classifier, explain them; is the noise on Age/Sex responsible? | ☐ |
| 7 | **Explainability and LLMs**: natural language interface to an explainability method (small local LLM, e.g. [LM Studio](https://lmstudio.ai)) | ☐ |
| 8 | **Free Exploration**: interesting insights from a responsible data science perspective | ☐ |
| — | **Report**: short, with justification of choices and assumptions | ☐ |

## Choices to fix (reused in sections 3 to 6)

- Age binarization threshold: `age >= 35` → 1 (close to the median of 37; most balanced Age×Sex groups)
- Sex encoding: `Male` → 1, `Female` → 0
- Train/val/test split and random seed: 60/20/20, stratified on (income, age_bin, sex_bin), seed 42
- Base model (*the classifier*): one-hot encoding + `HistGradientBoostingClassifier`, hyper-parameters chosen on the validation set
- Fairness metric and mitigation method: _TBD_
- LDP mechanism and ε values: _TBD_

## Conventions

- Do not commit the dataset, LLM model files, or `.env` files.
