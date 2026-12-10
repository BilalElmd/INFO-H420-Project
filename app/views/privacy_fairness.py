"""Step 5: privacy + fairness. The fairness mitigation of step 3 applied to the private classifier.

The deployer only knows the DECLARED (randomized) age and sex, so the per-group thresholds are
learned and applied with the declared groups. An auditor then measures fairness with the REAL
age and sex. Everything is read from artifacts/privacy_fairness/ (Dagster group
`privacy_fairness`):
    audit_summary.csv            one row per (model, epsilon): accuracy, F1, TPR gaps
    comparison_by_group.parquet  per real group metrics, same format as step 3 (+ epsilon)
    private_fair_thresholds.csv  thresholds learned on the declared groups, per epsilon
Step-3 models (classifier, fair classifier) have an empty epsilon.

Layout: (1) method, (2) TPR gap vs epsilon for all models, (3) zoom on the epsilon chosen with
the slider of this page, (4) summary table, takeaways.
"""
import math

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import data_loader as D
import styles as S


def _models() -> dict:
    """Model key -> (label, colour). A function: colours depend on the theme of this run."""
    private_fair = S.ACCENT if S.THEME == "light" else "#38BDF8"
    return {
        "classifier": ("Baseline", S.BASELINE),
        "fair_classifier": ("Fair", S.GOOD),
        "private_classifier": ("Private", S.WARN),
        "private_fair_classifier": ("Private + fair", private_fair),
    }


def _short(group: str) -> str:
    """'younger (<35) women' -> '<35 women' (same as the Fairness page)."""
    return (group.replace("younger (<", "<").replace("older (>=", "≥").replace(")", "")
                 .replace("  ", " ").strip().capitalize())


def _log_eps_axis(fig: go.Figure, eps_values) -> None:
    # On a log axis ln 3 (≈ 1.1) sits on top of 1, so it gets a marker but no tick label.
    ticks = [e for e in eps_values if abs(e - math.log(3)) > 0.01]
    fig.update_xaxes(type="log", title_text="ε (per attribute)", tickvals=ticks,
                     ticktext=[f"{e:g}" for e in ticks], tickangle=0)


def _ref(summary, model: str):
    """Row of a step-3 model (no epsilon)."""
    return summary[(summary["model"] == model) & summary["epsilon"].isna()].iloc[0]


def _at_eps(summary, model: str, eps: float):
    rows = summary[(summary["model"] == model) & np.isclose(summary["epsilon"], round(eps, 2))]
    return rows.iloc[0] if len(rows) else None


# --------------------------------------------------------------------------- 1 · method
def _method() -> None:
    S.section("1 · What is compared",
              "Same fairness metric and mitigation as step 3, applied to the private classifier of step 4.")
    S.method([
        ("Metric", "Equal opportunity: among people who really earn >50K, each age × sex group should be "
                   "detected at the same rate. TPR gap = best group − worst group (0 = fair)."),
        ("Private + fair", "Private classifier + one threshold per group (ThresholdOptimizer), learned on the "
                           "private validation set with the DECLARED age and sex: the deployer knows nothing else."),
        ("Audit", "The auditor measures the TPR gap on the test set with the REAL age and sex, "
                  "and compares with the fair classifier of step 3."),
    ])


# --------------------------------------------------------------------------- 2 · gap vs epsilon
def _gap_curve(summary, eps: float) -> None:
    S.section("2 · TPR gap measured by the auditor, for every ε",
              "Real age × sex groups, test set. Dotted lines: step-3 models without privacy. Lower = fairer.")
    models = _models()
    fig = go.Figure()
    for model in ("private_classifier", "private_fair_classifier"):
        name, color = models[model]
        sub = summary[summary["model"] == model].sort_values("epsilon")
        fig.add_trace(go.Scatter(
            x=sub["epsilon"], y=sub["TPR_gap_age_x_sex"], mode="lines+markers", name=name,
            line=dict(color=color, width=2), marker=dict(size=8),
            customdata=sub["accuracy"],
            hovertemplate=f"{name}<br>ε = %{{x:.2f}}<br>TPR gap = %{{y:.3f}}"
                          "<br>accuracy = %{customdata:.3f}<extra></extra>"))
    for model in ("classifier", "fair_classifier"):
        name, color = models[model]
        fig.add_hline(y=float(_ref(summary, model)["TPR_gap_age_x_sex"]),
                      line=dict(color=color, width=1.5, dash="dot"),
                      annotation_text=f"{name} (no privacy)", annotation_position="top left",
                      annotation_font=dict(color=S.MUTED, size=11))
    fig.add_vline(x=eps, line=dict(color=S.DECOR, width=1))
    S.style_fig(fig, height=360)
    _log_eps_axis(fig, sorted(summary["epsilon"].dropna().unique()))
    fig.update_yaxes(title_text="TPR gap, age × sex (real groups)", tickformat=".2f", rangemode="tozero")
    S.show_fig(fig, "pf_gap_vs_eps")


# --------------------------------------------------------------------------- 3 · zoom on one epsilon
def _eps_selector() -> float:
    """Privacy budget chosen on this page only (it does not affect the other pages)."""
    grid = D.epsilons()
    default = min(grid, key=lambda e: abs(e - 1.1))   # ln 3, the course's example budget
    return st.select_slider("Privacy budget ε (per attribute)", options=grid, value=default,
                            format_func=D.eps_label, key="pf_eps",
                            help="Smaller ε = more noise on the declared age and sex. Section 3 and the "
                                 "vertical line in section 2 follow this choice.")


def _kpis(summary, eps: float) -> None:
    fair = _ref(summary, "fair_classifier")
    priv = _at_eps(summary, "private_classifier", eps)
    pf = _at_eps(summary, "private_fair_classifier", eps)
    if priv is None or pf is None:
        return
    S.card_grid([
        S.kpi_card("TPR gap · private + fair", f"{pf['TPR_gap_age_x_sex']:.3f}", "",
                   S.delta(pf["TPR_gap_age_x_sex"] - fair["TPR_gap_age_x_sex"], ".3f", "down", " vs fair"),
                   f"Fair classifier {fair['TPR_gap_age_x_sex']:.3f}"),
        S.kpi_card("Effect of the mitigation", f"{pf['TPR_gap_age_x_sex'] - priv['TPR_gap_age_x_sex']:+.3f}", "",
                   desc=f"Private + fair vs private ({priv['TPR_gap_age_x_sex']:.3f}): negative = it helps"),
        S.kpi_card("Gap seen with declared groups", f"{pf['TPR_gap_age_x_sex_declared']:.3f}", "",
                   desc=f"What the deployer would believe; the real gap is {pf['TPR_gap_age_x_sex']:.3f}"),
        S.kpi_card("Accuracy · private + fair", f"{pf['accuracy']:.3f}", "",
                   S.delta(pf["accuracy"] - fair["accuracy"], ".3f", "up", " vs fair", tol=0.004),
                   f"Fair classifier {fair['accuracy']:.3f}"),
    ])


def _groups_chart(by_group, eps: float) -> None:
    """TPR of each real group: fair (no privacy) vs private and private + fair at this epsilon."""
    fig = go.Figure()
    sel = by_group[by_group["grouping"] == "age_x_sex"]
    for model, (name, color) in _models().items():
        if model == "classifier":
            continue
        if model == "fair_classifier":
            sub = sel[(sel["model"] == model) & sel["epsilon"].isna()]
        else:
            sub = sel[(sel["model"] == model) & np.isclose(sel["epsilon"], round(eps, 2))]
        fig.add_trace(go.Bar(
            x=[_short(g) for g in sub["group"]], y=sub["TPR"], name=name, marker_color=color,
            customdata=sub["n"], text=[f"{v:.2f}" for v in sub["TPR"]], textposition="outside",
            textfont=dict(family=S.FONT_MONO, size=11, color=S.TEXT),
            hovertemplate=f"{name}<br>%{{x}}<br>TPR = %{{y:.3f}}<br>n = %{{customdata:,}}<extra></extra>"))
    S.style_fig(fig, height=340)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="true positive rate (real group)", tickformat=".1f", range=[0, 1])
    S.show_fig(fig, "pf_groups")


def _thresholds_chart(th, fair_th, eps: float) -> None:
    """Mean threshold per group: learned on declared groups (this epsilon) vs fair classifier."""
    fig = go.Figure()
    models = _models()
    sub = th[np.isclose(th["epsilon"], round(eps, 2))]
    for df, (name, color) in ((fair_th, models["fair_classifier"]), (sub, models["private_fair_classifier"])):
        mean = df["p0"] * df["threshold0"] + df["p1"] * df["threshold1"]
        fig.add_trace(go.Bar(
            x=[_short(g) for g in df["group"]], y=mean, name=name, marker_color=color,
            text=[f"{v:.2f}" for v in mean], textposition="outside",
            textfont=dict(family=S.FONT_MONO, size=11, color=S.TEXT),
            hovertemplate=f"{name}<br>%{{x}}<br>mean threshold %{{y:.3f}}<extra></extra>"))
    fig.add_hline(y=0.5, line=dict(color=S.BASELINE, width=1.5, dash="dot"),
                  annotation_text="baseline 0.5", annotation_position="top left",
                  annotation_font=dict(color=S.MUTED, size=11))
    S.style_fig(fig, height=340)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="mean decision threshold", range=[0, 0.8], tickformat=".1f")
    S.show_fig(fig, "pf_thresholds")


def _zoom(summary, by_group, th, fair_th, eps: float) -> None:
    S.section(f"3 · Zoom on ε = {D.eps_label(eps)}",
              "Left: detection rate of each REAL group. Right: thresholds learned on the declared groups; "
              "the more noise, the closer they get to each other, so the mitigation fades.")
    _kpis(summary, eps)
    S.html('<div style="height:0.5rem"></div>')
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        _groups_chart(by_group, eps)
    with c2:
        if th is not None and fair_th is not None:
            _thresholds_chart(th, fair_th, eps)


# --------------------------------------------------------------------------- 4 · table
def _table(summary, eps: float) -> None:
    S.section("4 · All models", "TPR gaps with the real groups, plus the gap the deployer would see with "
                                "the declared groups.")
    models = _models()
    rows = []
    for r in summary.itertuples():
        name = models[r.model][0]
        e = "–" if np.isnan(r.epsilon) else D.eps_label(r.epsilon)
        cells = [name, e, f"{r.TPR_gap_age_x_sex:.3f}", f"{r.TPR_gap_age_x_sex_declared:.3f}",
                 f"{r.TPR_gap_age:.3f}", f"{r.TPR_gap_sex:.3f}", f"{r.accuracy:.3f}"]
        bold = not np.isnan(r.epsilon) and np.isclose(r.epsilon, round(eps, 2))
        rows.append([f"<strong>{c}</strong>" for c in cells] if bold else cells)
    S.table([("Model", False), ("Epsilon", False), ("TPR gap age × sex", True), ("Declared groups", True),
             ("TPR gap age", True), ("TPR gap sex", True), ("Accuracy", True)], rows)
    S.html('<p class="ra-stat-note" style="margin-top:0.6rem">Groups are small (60 young women earn >50K in '
           'the test set): differences of about 0.05 are within noise. Read the trends.</p>')


def render(ctx: dict) -> None:
    S.header("Step 5", "Privacy and Fairness",
             "The fairness mitigation of step 3 on the private classifier, audited with the real age and sex.")
    summary, by_group = D.pf_summary(), D.pf_by_group()
    if summary is None or by_group is None:
        S.html(S.empty_state(
            "No results yet", "Step 5 assets have not been materialised.",
            "dagster asset materialize -m src.definitions --select private_fair_classifiers,"
            "privacy_fairness_audit"))
        return

    _method()
    eps = _eps_selector()
    _gap_curve(summary, eps)
    _zoom(summary, by_group, D.pf_thresholds(), D.fair_thresholds(), eps)
    _table(summary, eps)

    S.takeaways([
        (S.GOOD, "ε = 5: privacy changes nothing; the mitigation works as in step 3 (gap ≈ 0.16 vs 0.18)."),
        (S.WARN, "Strong noise makes the private classifier fairer on its own (gap 0.28 → 0.08 at ε = 0.1): "
                 "the declared age is unreliable, so the model stops using it."),
        (S.BAD, "But the mitigation fades: thresholds learned on mixed-up groups become almost equal and hit "
                "the wrong people; at ε ≤ ln 3 it does not help."),
        (S.BAD, "Measuring fairness with the declared groups is misleading: only an audit with the real "
                "values tells whether a private model is fair."),
    ])
