"""Steps 5 to 7: not done yet. Each page stays empty until its artifacts exist.

The page checks its own artifact folder (see data_loader.STEPS). While the folder is empty
it says what will appear there; once files land, it lists them, ready for the real view.
"""
import data_loader as D
import styles as S

STEPS = {
    5: ("Privacy and Fairness", "privacy_fairness",
        "Fair classifier retrained on the private data, then audited with the true age and sex."),
    6: ("Explainability", "explainability",
        "Wrong but confident predictions of the private classifier, explained with SHAP, plus a "
        "counterfactual on the true age / sex."),
    7: ("Explainability and LLMs", "llm",
        "SHAP explanations rephrased by a small local LLM (Ollama or LM Studio). No data leaves the machine."),
}


def _render(step: int) -> None:
    title, folder, text = STEPS[step]
    S.header(f"Step {step}", title)
    done = {s["step"]: s["done"] for s in D.step_status()}.get(step)
    if done:
        files = ", ".join(sorted(p.name for p in (D.A / folder).iterdir())[:6])
        S.html(S.empty_state("Artifacts found, view still to write", f"Files: {S.mono(files)}."))
    else:
        S.html(S.empty_state("Not done yet", f"{text}<br><br>Waiting for files in "
                                             f"{S.mono(f'artifacts/{folder}/')}."))


def render_step5(ctx: dict) -> None:
    _render(5)


def render_step6(ctx: dict) -> None:
    _render(6)


def render_step7(ctx: dict) -> None:
    _render(7)
