"""Step 4: local differential privacy (randomized response) on Age and Sex.

Each person keeps their true bit with probability p = e^ε / (1 + e^ε), else reports the
opposite (age and sex separately, total budget 2ε). The analyst only sees noisy answers and
de-biases the Age × Sex counts; a private classifier is trained on the noisy data.

Everything shown here is read from files produced by the Dagster `privacy` group:
    artifacts/privacy/true_crosstab.csv, crosstab_estimation.csv, crosstab_error_summary.csv,
    private_classifier_metrics.csv, and data/processed/private/adult_private_eps_*.parquet.
In the CSVs ε is rounded to 2 decimals (ln 3 -> 1.1), so filters use np.isclose.

Page order follows the brief: (1) true crosstab, (2) private data for the ε chosen on this
page, (3) crosstab estimated from private data + error, (4) private classifier vs baseline.
The private classifier is evaluated on the private test set only (noisy age / sex).
"""
import math

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import data_loader as D
import styles as S
from src import config as C

AGE = {0: f"<{C.AGE_THRESHOLD}", 1: f"≥{C.AGE_THRESHOLD}"}
SEX = {0: "Female", 1: "Male"}
METRICS = {"accuracy": "Accuracy", "f1": "F1", "roc_auc": "ROC AUC", "balanced_accuracy": "Balanced acc."}


def _series() -> dict:
    """Same colour = same series in every chart of the page. A function, not a constant:
    the colours depend on the theme picked for this run."""
    return {"true": ("True", S.BASELINE), "noisy": ("Noisy (raw count)", S.WARN), "estimated": ("Estimated", S.GOOD)}


def _p(eps: float) -> float:
    """Probability of answering truthfully under randomized response."""
    return math.exp(eps) / (1 + math.exp(eps))


def _log_eps_axis(fig: go.Figure, eps_values) -> None:
    # On a log axis ln 3 (≈ 1.1) sits on top of 1, so it gets a marker but no tick label.
    ticks = [e for e in eps_values if abs(e - math.log(3)) > 0.01]
    fig.update_xaxes(type="log", title_text="ε (per attribute)", tickvals=ticks,
                     ticktext=[f"{e:g}" for e in ticks], tickangle=0)


# --------------------------------------------------------------------------- KPI row
def _kpis(eps: float, flips: dict | None, err) -> None:
    p = _p(eps)
    cards = [S.kpi_card("Truth probability p", S.pct(p), "", desc=f"e^ε / (1 + e^ε), budget 2ε = {2 * eps:.2f}")]
    if flips:
        for key, label in (("age_flipped", "Ages flipped"), ("sex_flipped", "Sexes flipped")):
            cards.append(S.kpi_card(label, f'<span style="color:{S.WARN}">{S.pct(flips[key])}</span>', "",
                                    desc=f"Expected 1 − p = {S.pct(1 - p)}"))
    if err is not None:
        cards.append(S.kpi_card(
            "Crosstab error", S.pct(err["rel_error"]), "relative",
            S.delta(err["abs_error"] - err["noisy_abs_error"], ",.0f", "down", " people vs raw counts"),
            f"Mean over 4 cells × {C.LDP_REPETITIONS} draws"))
    S.card_grid(cards)


# --------------------------------------------------------------------------- crosstab
def _true_table(true) -> None:
    t = true.copy()
    t.columns = [int(c) for c in t.columns]
    rows = []
    for a in (0, 1):
        rows.append([AGE[a]] + [S.num(t.loc[a, s]) for s in (0, 1)] + [S.num(t.loc[a].sum())])
    rows.append(["<strong>Total</strong>"] + [f"<strong>{S.num(t[s].sum())}</strong>" for s in (0, 1)]
                + [f"<strong>{S.num(t.values.sum())}</strong>"])
    S.table([("True counts", False), (SEX[0], True), (SEX[1], True), ("Total", True)], rows)
    S.html('<p class="ra-stat-note" style="margin-top:0.6rem">Reference for every error below. '
           f'Age split at {C.AGE_THRESHOLD}, as everywhere in the project.</p>')


def _true_section(true) -> None:
    S.section("1 · True age × sex crosstab",
              "How many people fall in each combination of the two sensitive attributes, "
              "before any privacy mechanism.")
    left, _ = st.columns([0.5, 0.5], gap="large")
    with left:
        _true_table(true)


def _crosstab(eps: float) -> None:
    est = D.crosstab_estimation()
    # repetition 0 is the private data set saved on disk (the one the classifier is trained on).
    sel = est[np.isclose(est["epsilon"], round(eps, 2)) & (est["repetition"] == 0)]
    sel = sel.sort_values(["age_bin", "sex_bin"])
    cells = [f"{AGE[a]} · {SEX[s]}" for a, s in zip(sel["age_bin"], sel["sex_bin"])]

    S.section(f"3 · Crosstab estimated from private data · ε = {D.eps_label(eps)}",
              "Counting directly on the private data is biased (noise moves people between cells); "
              "the de-biased estimate corrects it using the known p.")
    rows = []
    for cell, r in zip(cells, sel.itertuples()):
        rel = r.rel_error
        color = S.GOOD if rel < 0.02 else (S.WARN if rel < 0.10 else S.BAD)
        rows.append([cell, S.num(r.true), S.num(r.noisy), S.num(r.estimated),
                     f'<span style="color:{color}">{S.pct(rel, 2 if rel < 0.01 else 1)}</span>'])
    left, right = st.columns([0.45, 0.55], gap="large")
    with left:
        S.table([("Cell", False), ("True", True), ("Noisy", True), ("Estimated", True),
                 ("Relative error", True)], rows)
        if (sel["estimated"] < 0).any():
            S.html(f'<p class="ra-stat-note" style="margin-top:0.6rem;color:{S.BAD}">At this ε the estimate is '
                   'meaningless (counts can even be negative): too much noise to recover anything.</p>')
    with right:
        fig = go.Figure()
        for col, (name, color) in _series().items():
            fig.add_trace(go.Bar(
                x=cells, y=sel[col], name=name, marker_color=color,
                hovertemplate=f"{name}<br>%{{x}}<br>%{{y:,.0f}} people<extra></extra>"))
        S.style_fig(fig, height=320)
        fig.update_layout(barmode="group")
        fig.update_yaxes(title_text="people", tickformat=",.0f")
        fig.add_hline(y=0, line=dict(color=S.DECOR, width=1))
        S.show_fig(fig, "ldp_crosstab_bars")


# --------------------------------------------------------------------------- error vs ε
def _error_curves(eps: float) -> None:
    summ = D.crosstab_summary().sort_values("epsilon")
    S.section("Estimation error vs ε (all budgets)", f"Mean over 4 cells and {C.LDP_REPETITIONS} noise draws; both axes log.")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        fig = go.Figure(go.Scatter(
            x=summ["epsilon"], y=100 * summ["rel_error"], mode="lines+markers", name="Relative error",
            line=dict(color=S.GOOD, width=2), marker=dict(size=7),
            hovertemplate="ε = %{x:.2f}<br>relative error = %{y:.2f}%<extra></extra>"))
        fig.add_vline(x=eps, line=dict(color=S.DECOR, width=1))
        S.style_fig(fig, height=320, legend=False)
        _log_eps_axis(fig, summ["epsilon"])
        fig.update_yaxes(type="log", title_text="mean relative error (%)", ticksuffix="%", dtick=1)
        S.show_fig(fig, "ldp_rel_error")
    with c2:
        fig = go.Figure()
        for col, name, color, symbol in (("abs_error", "De-biased", S.GOOD, "circle"),
                                         ("noisy_abs_error", "Raw noisy count", S.WARN, "diamond")):
            fig.add_trace(go.Scatter(
                x=summ["epsilon"], y=summ[col], mode="lines+markers", name=name,
                line=dict(color=color, width=2), marker=dict(size=7, symbol=symbol),
                hovertemplate=f"{name}<br>ε = %{{x:.2f}}<br>%{{y:,.0f}} people / cell<extra></extra>"))
        fig.add_vline(x=eps, line=dict(color=S.DECOR, width=1))
        S.style_fig(fig, height=320)
        _log_eps_axis(fig, summ["epsilon"])
        fig.update_yaxes(type="log", title_text="mean absolute error (people / cell)", dtick=1)
        S.show_fig(fig, "ldp_abs_error")

    with st.expander("Error summary table"):
        rows = [[D.eps_label(r.epsilon), S.pct(r.rel_error), S.num(r.abs_error), S.num(r.noisy_abs_error),
                 f"{r.noisy_abs_error / r.abs_error:.1f}×"] for r in summ.itertuples()]
        S.table([("Epsilon", False), ("Relative error", True), ("Abs. error (de-biased)", True),
                 ("Abs. error (raw)", True), ("Raw / de-biased", True)], rows)


# --------------------------------------------------------------------------- classifier
def _classifier(eps: float) -> None:
    pm = D.private_metrics()
    base = pm[pm["model"] == "baseline"].iloc[0]
    priv = pm[(pm["model"] == "private") & (pm["test_data"] == "private")].sort_values("epsilon")
    row = priv[np.isclose(priv["epsilon"], round(eps, 2))]
    S.section("4 · Private classifier vs baseline",
              "Same split, same training as step 1; only age / sex are noisy. Tested on the private "
              "test set. Baseline = step 1 classifier.")
    if len(row):
        r = row.iloc[0]
        S.card_grid([S.kpi_card(f"{label} · ε = {D.eps_label(eps)}", f"{r[m]:.3f}", "",
                                # grey below ±0.004, the sampling noise on 6,513 test people
                                S.delta(r[m] - base[m], ".3f", "up", " vs baseline", tol=0.004),
                                f"Baseline {base[m]:.3f}")
                     for m, label in METRICS.items()])

    # Gaps are below one point, so the chart shows the difference to the baseline directly
    # (0 = baseline) instead of absolute values on a truncated axis.
    fig = go.Figure()
    for (m, label), dash, symbol in zip(list(METRICS.items())[:3], ("solid", "dash", "dot"),
                                        ("circle", "diamond", "square")):
        fig.add_trace(go.Scatter(
            x=priv["epsilon"], y=priv[m] - base[m], mode="lines+markers", name=label,
            line=dict(color=S.WARN, width=2, dash=dash), marker=dict(size=7, symbol=symbol),
            customdata=priv[m],
            hovertemplate=f"{label}<br>ε = %{{x:.2f}}<br>%{{customdata:.4f}} (%{{y:+.4f}} vs baseline)<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=S.BASELINE, width=1.5, dash="dot"),
                  annotation_text="baseline", annotation_position="top left",
                  annotation_font=dict(color=S.MUTED, size=11))
    fig.add_vline(x=eps, line=dict(color=S.DECOR, width=1))
    S.style_fig(fig, height=330)
    _log_eps_axis(fig, priv["epsilon"])
    shown = list(METRICS)[:3]
    gap = (priv[shown] - base[shown].astype(float)).abs().to_numpy().max()
    lim = max(0.012, float(gap) * 1.2)
    fig.update_yaxes(title_text="difference vs baseline", tickformat="+.3f", range=[-lim, lim])
    S.show_fig(fig, "ldp_classifier_delta")

    rows = [["Baseline", "–"] + [f"{base[m]:.3f}" for m in METRICS]]
    for r in priv.itertuples():
        bold = np.isclose(r.epsilon, round(eps, 2))
        cells = ["Private", D.eps_label(r.epsilon)] + [f"{getattr(r, m):.3f}" for m in METRICS]
        rows.append([f"<strong>{c}</strong>" for c in cells] if bold else cells)
    S.table([("Model", False), ("Epsilon", False)] + [(label, True) for label in METRICS.values()], rows)
    S.html('<p class="ra-stat-note" style="margin-top:0.6rem">Private classifier tested on the private '
           'test set; baseline tested on the real test set. Differences below ±0.004 are within '
           'sampling noise (6,513 test people).</p>')


# --------------------------------------------------------------------------- sample
def _sample(eps: float, flips: dict) -> None:
    S.section(f"2 · What the private data look like · ε = {D.eps_label(eps)}",
              "First 10 people: true value vs value declared after randomized response. "
              "Answers that were flipped by the noise are highlighted in orange.")

    def cell(true_v, private_v, labels):
        text = labels[private_v]
        return f'<span class="ra-flip">{text}</span>' if true_v != private_v else text

    rows = [[S.num(r.row_id), AGE[r.age_bin_true], cell(r.age_bin_true, r.age_bin_private, AGE),
             SEX[r.sex_bin_true], cell(r.sex_bin_true, r.sex_bin_private, SEX)]
            for r in flips["preview"].itertuples()]
    S.table([("row_id", True), ("True age", False), ("Declared age", False), ("True sex", False),
             ("Declared sex", False)], rows)


def _eps_selector() -> float:
    """Privacy budget chosen on this page only (it does not affect the other pages)."""
    grid = D.epsilons()
    default = min(grid, key=lambda e: abs(e - 1.1))   # ln 3, the course's example budget
    eps = st.select_slider("Privacy budget ε (per attribute)", options=grid, value=default,
                           format_func=D.eps_label, key="privacy_eps",
                           help="Smaller ε = more noise = stronger protection. Sections 2 and 3 and "
                                "the highlighted points in the charts follow this choice.")
    return eps


def render(ctx: dict) -> None:
    S.header("Step 4", "Privacy",
             "Local differential privacy (randomized response) on age and sex: smaller ε, "
             "more noise, stronger protection.")
    if D.crosstab_estimation() is None or D.private_metrics() is None or D.crosstab_summary() is None:
        S.html(S.empty_state(
            "No private data yet", "Step 4 assets have not been materialised.",
            "dagster asset materialize -m src.definitions --select true_crosstab,private_datasets,"
            "crosstab_estimation,private_classifiers"))
        return

    true = D.true_crosstab()
    if true is not None:
        _true_section(true)

    eps = _eps_selector()
    flips = D.flipped_sample(round(eps, 2))
    _kpis(eps, flips, D.crosstab_error_row(eps))
    if flips:
        _sample(eps, flips)
    _crosstab(eps)
    _error_curves(eps)
    _classifier(eps)

    S.takeaways([
        (S.BAD, "ε = 0.1: strong protection, but the crosstab estimate is unusable."),
        (S.GOOD, "From ε ≈ 1 the four counts are recovered within ~2%, while 25% of individual answers are false."),
        (S.GOOD, "De-biasing matters: from ε = 0.5 it cuts the error 3 to 11× versus raw noisy counts."),
        (S.WARN, "The classifier loses under 1 point even at ε = 0.1: relationship and marital status act as "
                 "proxies, so LDP hides the answer, not the information."),
    ])
