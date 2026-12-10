# INFO-H420 — Responsible AI Project (Adult dataset)

Study of an ML pipeline that predicts whether a person earns `>50K` on the **Adult** dataset (UCI),
through the lens of responsible data science: sustainability, fairness, privacy, explainability.

**Deadline: report + supporting files to be uploaded to UV ("Project") by December 10.**
The project counts for 30% of the final grade (6/20).

## Dataset

- Source: [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult) (CC BY 4.0 license)
- Direct link: https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data
- The dataset is not versioned in this repo: the first Dagster asset (`raw_adult`) downloads it.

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
3. Check that the server answers and that the model is listed:
   ```powershell
   ollama list
   ```
   ```powershell
   curl.exe http://localhost:11434/v1/models
   ```
   If nothing answers, start the server by hand with `ollama serve` (or open the Ollama app).

Why this setup: the explanations contain personal data (age, sex, origin, income), so the LLM runs
locally and nothing leaves the machine. Python talks to Ollama through its OpenAI-compatible API with
the `openai` package (already in `pyproject.toml`), so no API key is needed.

The address and the model name are in `src/config.py` (`LLM_BASE_URL`, `LLM_MODEL`). To use another
model, pull it (e.g. `ollama pull qwen2.5:3b`) and change `LLM_MODEL`. To use
[LM Studio](https://lmstudio.ai) instead, load a model there, start its local server and set
`LLM_BASE_URL = "http://localhost:1234/v1"` and `LLM_MODEL` to the model name shown by LM Studio.

## How to run

1. In every new terminal, activate the environment and point Dagster to its local folder:
   ```powershell
   .venv\Scripts\Activate.ps1
   $env:DAGSTER_HOME = "$PWD\.dagster"; New-Item -ItemType Directory -Force .dagster | Out-Null
   ```
2. Start Dagster, open http://localhost:3000 and click **Assets > Materialize all**:
   ```powershell
   dagster dev
   ```
   Outputs are written to `data/processed/` and `artifacts/`.
   The full run takes about an hour, mostly `sci_energy` (step 2 energy measurement, ~45 min).
   It only needs to run once: the other assets reuse its saved result.
   Step 7 only adds `shap_test` (SHAP of every test person, ~10 s); the texts are not pre-generated.
3. Run the Streamlit app (it only reads `artifacts/`, it never retrains):
   ```powershell
   streamlit run app/streamlit_app.py
   ```
   The step 7 page needs **Ollama running with `llama3.2`**: when you pick a person, the explanation is
   written live (~30 s on a laptop CPU, then kept in memory, so picking the same person again is instant).

If Dagster was already open when the code changed, click **Reload definitions** in its UI.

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

## Main choices (all in `src/config.py`, reused in sections 3 to 7)

- Age binarization threshold: `age >= 35` → 1 (close to the median of 37; most balanced Age×Sex groups)
- Sex encoding: `Male` → 1, `Female` → 0
- Train/val/test split and random seed: 60/20/20, stratified on (income, age_bin, sex_bin), seed 42
- Base model (*the classifier*): one-hot encoding + `HistGradientBoostingClassifier`, hyper-parameters chosen on the validation set
- Sustainability: E measured with codecarbon, SCI scenarios computed with the GSF Impact Framework
- Fairness metric and mitigation method: equal opportunity (TPR gap), fairlearn `ThresholdOptimizer`
- LDP mechanism and ε values: randomized response on Age and Sex, ε ∈ {0.1, 0.5, 1, ln 3, 2, 5}
- Explainability: SHAP (TreeExplainer) on the private classifier at ε = ln 3; confident-but-wrong = probability ≥ 0.9 for the wrong class
- Explainability + LLM: Python turns the 5 largest SHAP contributions into facts in words, `llama3.2` (Ollama, temperature 0)
  only rephrases them, and a rule-based checker flags misread probabilities, invented factors/numbers and wrong directions

## Conventions

- Do not commit `data/`, `artifacts/`, `.dagster/`, `.venv/`, `node_modules/`, LLM model files, or `.env` files.
