"""Step 6: explainability of the private classifier.

Three questions, one section each:
    (1) Where is the private classifier wrong but highly confident (probability >= 0.9)?
    (2) Why? SHAP explanations, global and for one person (computed at epsilon = ln 3).
    (3) Is the noise on age / sex responsible? Same people with their REAL age / sex.

Everything is read from artifacts/explainability/ (Dagster group `explainability`):
    confident_wrong_summary.csv, confident_wrong.csv          step 6.1, every epsilon
    shap_importance.csv, shap_confident_wrong.csv            step 6.2, epsilon = ln 3
    noise_counterfactual_summary.csv, noise_counterfactual.csv step 6.3, every epsilon
"""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

import data_loader as D
import styles as S
from src import config as C

AGE = {0: f"<{C.AGE_THRESHOLD}", 1: f"≥{C.AGE_THRESHOLD}"}
SEX = {0: "Female", 1: "Male"}
FEATURE_LABELS = {"age_bin": "age (declared)", "sex_bin": "sex (declared)"}


def _row(df, eps: float):
    rows = df[np.isclose(df["epsilon"], round(eps, 2))]
    return rows.iloc[0] if len(rows) else None


def _eps_selector() -> float:
    """Privacy budget chosen on this page only (it does not affect the other pages)."""
    grid = D.epsilons()
    default = min(grid, key=lambda e: abs(e - 1.1))   # ln 3, the course's example budget
    return st.select_slider("Privacy budget ε of the private classifier", options=grid, value=default,
                            format_func=D.eps_label, key="xai_eps",
                            help="Sections 1 and 3 follow this choice. SHAP (section 2) is computed "
                                 "at ε = ln 3, the course example.")


# --------------------------------------------------------------------------- 1 · confident and wrong
def _confident_wrong(summary, cases, eps: float) -> None:
    S.section(f"1 · Wrong but highly confident · ε = {D.eps_label(eps)}",
              f"Test people for whom the private classifier gives ≥ {C.CONFIDENCE_THRESHOLD:.0%} "
              "to the wrong class.")
    r = _row(summary, eps)
    if r is None:
        return
    S.card_grid([
        S.kpi_card("Confident and wrong", S.num(r["n_confident_wrong"]), "people",
                   desc=f"out of {S.num(r['n_wrong'])} errors on {S.num(r['n_test'])} test people"),
        S.kpi_card("Earn >50K, predicted ≤50K", S.num(r["n_FN"]), "FN",
                   desc=f"{S.num(r['n_FP'])} the other way round (FP)"),
        S.kpi_card("Age or sex flipped by the noise", S.pct(r["flip_rate_confident_wrong"]), "",
                   desc=f"vs {S.pct(r['flip_rate_all_test'])} of all test people"),
    ])
    sub = cases[np.isclose(cases["epsilon"], round(eps, 2))].sort_values("confidence", ascending=False).head(10)

    def declared(true_v, decl_v, labels):
        text = labels[int(decl_v)]
        return f'<span class="ra-flip">{text}</span>' if int(true_v) != int(decl_v) else text

    rows = []
    for c in sub.to_dict("records"):
        rows.append([S.num(c["row_id"]), ">50K" if c["y"] == 1 else "≤50K", S.pct(c["proba"]),
                     S.pct(c["confidence"]),
                     declared(c["age_bin_real"], c["age_bin"], AGE), declared(c["sex_bin_real"], c["sex_bin"], SEX),
                     c["marital-status"], S.num(c["education-num"]), c["occupation"], S.num(c["hours-per-week"])])
    S.table([("row_id", True), ("Real income", False), ("P(>50K)", True), ("Confidence", True),
             ("Declared age", False), ("Declared sex", False), ("Marital status", False),
             ("Education", True), ("Occupation", False), ("Hours", True)], rows)
    S.html('<p class="ra-stat-note" style="margin-top:0.6rem">10 most confident errors. Declared age / sex '
           'that differ from the real value (flipped by the noise) are highlighted.</p>')


# --------------------------------------------------------------------------- 2 · SHAP
def _shap_global(importance) -> None:
    imp = importance.sort_values("all_test")
    labels = [FEATURE_LABELS.get(f, f) for f in imp["feature"]]
    fig = go.Figure()
    for col, name, color in (("all_test", "All test people", S.BASELINE),
                             ("confident_wrong", "Confident and wrong", S.WARN)):
        fig.add_trace(go.Bar(
            y=labels, x=imp[col], name=name, orientation="h", marker_color=color,
            hovertemplate=f"{name}<br>%{{y}}: %{{x:.3f}}<extra></extra>"))
    S.style_fig(fig, height=420)
    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text="mean |SHAP| (log-odds)", tickformat=".1f")
    S.show_fig(fig, "xai_shap_global")


def _shap_local(local, cases) -> None:
    ids = local["row_id"].tolist()
    rid = st.selectbox("Person (row_id), confident-and-wrong at ε = ln 3", ids, index=0, key="xai_person")
    person = local[local["row_id"] == rid].iloc[0]
    info = cases[(np.isclose(cases["epsilon"], round(C.XAI_EPSILON, 2))) & (cases["row_id"] == rid)].iloc[0]

    contrib = person[C.FEATURES].astype(float).sort_values(key=abs)
    labels = [f"{FEATURE_LABELS.get(f, f)} = {_value(info, f)}" for f in contrib.index]
    colors = [S.WARN if v > 0 else S.BASELINE for v in contrib]
    fig = go.Figure(go.Bar(
        y=labels, x=contrib.values, orientation="h", marker_color=colors,
        text=[f"{v:+.2f}" for v in contrib.values], textposition="outside",
        textfont=dict(family=S.FONT_MONO, size=11, color=S.TEXT),
        hovertemplate="%{y}<br>SHAP %{x:+.3f}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=S.DECOR, width=1))
    S.style_fig(fig, height=420, legend=False)
    lim = float(contrib.abs().max()) * 1.35
    fig.update_xaxes(title_text="SHAP value (log-odds): > 0 pushes to >50K, < 0 to ≤50K", range=[-lim, lim])
    S.show_fig(fig, "xai_shap_local")

    real = ">50K" if info["y"] == 1 else "≤50K"
    flipped = []
    if info["age_flipped"]:
        flipped.append(f"age (real {AGE[int(info['age_bin_real'])]})")
    if info["sex_flipped"]:
        flipped.append(f"sex (real {SEX[int(info['sex_bin_real'])]})")
    noise = ("declared " + " and ".join(flipped) + " flipped by the noise") if flipped else "age and sex not flipped"
    S.html(f'<p class="ra-stat-note" style="margin-top:0.6rem">Model: P(&gt;50K) = {S.pct(person["proba"])}; '
           f'real income {real}; {noise}. Bars add up from the average score '
           f'({person["base_value"]:.2f}) to this prediction.</p>')


def _value(info, feature: str) -> str:
    v = info[feature]
    if feature == "age_bin":
        return AGE[int(v)]
    if feature == "sex_bin":
        return SEX[int(v)]
    return f"{v:g}" if isinstance(v, (int, float, np.integer, np.floating)) else str(v)


def _shap(importance, local, cases) -> None:
    S.section("2 · Why? SHAP explanations · ε = ln 3",
              "SHAP splits a prediction into one contribution per feature (course slides 28-46).")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        S.html('<p class="ra-stat-note">Global: average weight of each feature.</p>')
        _shap_global(importance)
    with c2:
        S.html('<p class="ra-stat-note">Local: why the model was wrong for one person.</p>')
        _shap_local(local, cases)


# --------------------------------------------------------------------------- 3 · noise
def _noise(cf_summary, cf, eps: float) -> None:
    S.section(f"3 · Is the noise responsible? · ε = {D.eps_label(eps)}",
              "Same model, same people, but with their REAL age and sex: does the prediction change?")
    r = _row(cf_summary, eps)
    if r is None:
        return
    S.card_grid([
        S.kpi_card("Confident errors fixed", f"{S.num(r['n_fixed_by_real_values'])} / {S.num(r['n_confident_wrong'])}", "",
                   desc=f"{S.num(r['n_with_flipped_answer'])} of them had a flipped age or sex"),
        S.kpi_card("Change of P(>50K)", S.pct(r["mean_abs_proba_change"]), "on average",
                   desc=f"max {S.pct(r['max_abs_proba_change'])}"),
        S.kpi_card("All errors fixed", f"{S.num(r['n_wrong_fixed_by_real_values'])} / {S.num(r['n_wrong'])}", "",
                   desc="borderline cases close to 50% only"),
    ])
    sub = cf[np.isclose(cf["epsilon"], round(eps, 2))]
    fig = go.Figure()
    for flipped, name, color in ((False, "Age and sex not flipped", S.BASELINE),
                                 (True, "Age or sex flipped", S.WARN)):
        s = sub[sub["any_flipped"] == flipped]
        fig.add_trace(go.Scatter(
            x=s["proba"], y=s["proba_real"], mode="markers", name=name,
            marker=dict(size=8, color=color, line=dict(color=S.BG, width=1)),
            customdata=s["row_id"],
            hovertemplate="row_id %{customdata}<br>declared values: %{x:.3f}"
                          "<br>real values: %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="No change",
                             line=dict(color=S.DECOR, width=1, dash="dot"), hoverinfo="skip"))
    fig.add_hline(y=0.5, line=dict(color=S.MUTED, width=1, dash="dash"),
                  annotation_text="decision threshold 0.5", annotation_position="top left",
                  annotation_font=dict(color=S.MUTED, size=11))
    S.style_fig(fig, height=380)
    fig.update_xaxes(title_text="P(>50K) with the declared (noisy) age / sex", range=[0, 1], tickformat=".1f")
    fig.update_yaxes(title_text="P(>50K) with the real age / sex", range=[0, 1], tickformat=".1f")
    S.show_fig(fig, "xai_counterfactual")
    S.html('<p class="ra-stat-note" style="margin-top:0.6rem">One point per confident-and-wrong person. Points on '
           'the diagonal: the real age / sex change nothing. A fixed error would cross the 0.5 line.</p>')


def render(ctx: dict) -> None:
    S.header("Step 6", "Explainability",
             "Why is the private classifier sometimes wrong but sure of itself, and is the noise to blame?")
    summary, cases = D.xai_cw_summary(), D.xai_cw()
    importance, local = D.xai_importance(), D.xai_local()
    cf_summary, cf = D.xai_cf_summary(), D.xai_cf()
    if any(x is None for x in (summary, cases, importance, local, cf_summary, cf)):
        S.html(S.empty_state(
            "No results yet", "Step 6 assets have not been materialised.",
            "dagster asset materialize -m src.definitions --select confident_wrong,shap_explanations,"
            "noise_counterfactual"))
        return

    eps = _eps_selector()
    _confident_wrong(summary, cases, eps)
    _shap(importance, local, cases)
    _noise(cf_summary, cf, eps)

    S.takeaways([
        (S.WARN, "About 85 confident errors at every ε, ~90% of them people earning >50K with a "
                 "'typically ≤50K' profile: not married, low education, manual job, foreign origin."),
        (S.WARN, "SHAP: marital status dominates; age and sex carry only ~9% of these explanations."),
        (S.GOOD, "Giving back the real age and sex fixes none of the confident errors and moves the "
                 "probability by under 1 point on average: the noise is not responsible."),
        (S.BAD, "native-country weighs 3× more in the confident errors: the model is confidently wrong "
                "on some people of foreign origin."),
    ])
