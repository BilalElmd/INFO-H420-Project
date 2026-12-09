"""Steps 5-7: placeholders that switch on as soon as their artifacts exist.

Each block checks its own artifact folder (see data_loader.STEPS). While a folder is
empty, the block says what will appear; once files land, it lists them, ready for the
real view to be written in this module.
"""
import streamlit as st

import data_loader as D
import styles as S

BLOCKS = [
    (5, "Private + fair audit",
     "Fair classifier retrained on private data, audited with the true age and sex.",
     "privacy_fairness"),
    (6, "Confident errors & SHAP",
     "Wrong but confident private predictions, explained with SHAP, plus a counterfactual on true age / sex.",
     "explainability"),
    (7, "Local explanation copilot",
     "SHAP explanations rephrased by a small local LLM (Ollama or LM Studio). No data leaves the machine.",
     "llm"),
]


def render(ctx: dict) -> None:
    S.header("Steps 5 to 7", "Audit & XAI", "Each block switches on once its artifacts exist.")
    status = {s["step"]: s["done"] for s in D.step_status()}
    cols = st.columns(3, gap="small")
    for col, (step, title, text, folder) in zip(cols, BLOCKS):
        with col:
            path = D.A / folder
            if status.get(step):
                files = ", ".join(sorted(p.name for p in path.iterdir())[:6])
                S.html(S.kpi_card(f"Step {step}", title, "", "",
                                  f"Artifacts found: {S.mono(files)}. Detailed view still to write."))
            else:
                S.html(S.empty_state(
                    f"Step {step} · {title}",
                    f"{text}<br><br>Waiting for files in {S.mono(f'artifacts/{folder}/')}."))
