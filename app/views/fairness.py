"""Step 3: classifier vs fair classifier (ThresholdOptimizer, equal opportunity on Age × Sex).

Same layout as the Privacy page: KPI row, (1) bias of the step-1 classifier, (2) how the fair
classifier is built, (3) fair classifier vs baseline, takeaways.
"""
import plotly.graph_objects as go
import streamlit as st

import data_loader as D
import styles as S
from src import config as C

GROUPINGS = {"age_x_sex": "Age × sex", "age": "Age", "sex": "Sex"}
GAP_METRICS = {
    "TPR_gap": "TPR gap<br>equal opportunity",
    "FPR_gap": "FPR gap<br>equalized odds",
    "selection_rate_gap": "Selection gap<br>demographic parity",
}
GROUP_METRICS = {"selection_rate": "Predicted >50K", "TPR": "TPR", "FPR": "FPR"}
GROUP_METRIC_AXIS = {"selection_rate": "predicted >50K rate", "TPR": "true positive rate", "FPR": "false positive rate"}


def _models(only_baseline: bool = False) -> dict:
    """Model key -> (label, colour). A function: colours depend on the theme of this run."""
    models = {"classifier": ("Baseline", S.BASELINE), "fair_classifier": ("Fair", S.GOOD)}
    return {"classifier": models["classifier"]} if only_baseline else models


def _short(group: str) -> str:
    """'younger (<35) women' -> '<35 women': fits under a half-width chart without rotating."""
    return (group.replace("younger (<", "<").replace("older (>=", "≥").replace(")", "")
                 .replace("  ", " ").strip().capitalize())


def _kpis(comp: dict, gaps) -> None:
    base_p, fair_p = comp["classifier"]["performance"], comp["fair_classifier"]["performance"]
    g0 = comp["classifier"]["gaps"]["age_x_sex"]["TPR_gap"]
    g1 = comp["fair_classifier"]["gaps"]["age_x_sex"]["TPR_gap"]
    lo, hi = comp["fair_classifier"]["TPR_gap_age_x_sex_95ci"]
    ratio = gaps[(gaps["grouping"] == "age_x_sex") & (gaps["metric"] == "selection_rate_ratio")].set_index("model")
    S.card_grid([
        S.kpi_card("TPR gap · age × sex", f'{g0:.3f}<span class="ra-arrow">→</span>{g1:.3f}', "",
                   S.delta(g1 - g0, ".3f", "down"), f"Fair 95% CI {lo:.2f}–{hi:.2f}"),
        S.kpi_card("Accuracy", f'{base_p["accuracy"]:.3f}<span class="ra-arrow">→</span>{fair_p["accuracy"]:.3f}', "",
                   S.delta(100 * (fair_p["accuracy"] - base_p["accuracy"]), ".1f", "up", " pt")),
        S.kpi_card("Recall", f'{base_p["recall"]:.3f}<span class="ra-arrow">→</span>{fair_p["recall"]:.3f}', "",
                   S.delta(100 * (fair_p["recall"] - base_p["recall"]), ".1f", "up", " pt"),
                   "Partly levelling down"),
        S.kpi_card("80% rule · selection ratio",
                   f'{ratio.loc["classifier", "value"]:.2f}<span class="ra-arrow">→</span>'
                   f'{ratio.loc["fair_classifier", "value"]:.2f}', "",
                   desc="Parity of selection is not the target"),
    ])


def _gaps_chart(gaps, grouping: str, only_baseline: bool = False) -> None:
    fig = go.Figure()
    for model, (name, color) in _models(only_baseline).items():
        sub = gaps[(gaps["model"] == model) & (gaps["grouping"] == grouping)].set_index("metric")
        vals = [float(sub.loc[m, "value"]) for m in GAP_METRICS]
        fig.add_trace(go.Bar(
            x=list(GAP_METRICS.values()), y=vals, name=name, marker_color=color,
            text=[f"{v:.3f}" for v in vals], textposition="outside",
            textfont=dict(family=S.FONT_MONO, size=11, color=S.TEXT),
            hovertemplate=f"{name}<br>%{{y:.4f}}<extra></extra>"))
    S.style_fig(fig, height=340)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="max − min across groups", tickformat=".2f", rangemode="tozero")
    S.show_fig(fig, f"fair_gaps_{grouping}_{only_baseline}")


def _groups_chart(by_group, grouping: str, metric: str, only_baseline: bool = False) -> None:
    fig = go.Figure()
    for model, (name, color) in _models(only_baseline).items():
        sub = by_group[(by_group["model"] == model) & (by_group["grouping"] == grouping)]
        fig.add_trace(go.Bar(
            x=[_short(g) for g in sub["group"]], y=sub[metric], name=name, marker_color=color,
            customdata=sub["n"], text=[f"{v:.2f}" for v in sub[metric]], textposition="outside",
            textfont=dict(family=S.FONT_MONO, size=11, color=S.TEXT),
            hovertemplate=f"{name}<br>%{{x}}<br>{GROUP_METRICS[metric]} = %{{y:.3f}}"
                          "<br>n = %{customdata:,}<extra></extra>"))
    if metric == "selection_rate":
        ref = by_group[(by_group["model"] == "classifier") & (by_group["grouping"] == grouping)]
        fig.add_trace(go.Scatter(
            x=[_short(g) for g in ref["group"]], y=ref["base_rate"], mode="markers", name="Actual >50K rate",
            marker=dict(symbol="line-ew-open", size=34, color=S.TEXT, line=dict(width=2)),
            hovertemplate="%{x}<br>actual rate = %{y:.3f}<extra></extra>"))
    S.style_fig(fig, height=340)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text=GROUP_METRIC_AXIS[metric], tickformat=".1f", rangemode="tozero")
    S.show_fig(fig, f"fair_groups_{grouping}_{metric}_{only_baseline}")


def _tradeoff(comp: dict) -> None:
    pts = []
    for model, (name, color) in _models().items():
        c = comp[model]
        gap = c["gaps"]["age_x_sex"]["TPR_gap"]
        lo, hi = c["TPR_gap_age_x_sex_95ci"]
        pts.append((name, color, gap, c["performance"]["accuracy"], gap - lo, hi - gap,
                    c["performance"]["recall"]))
    fig = go.Figure()
    for name, color, gap, acc, minus, plus, recall in pts:
        fig.add_trace(go.Scatter(
            x=[gap], y=[acc], mode="markers+text", name=name,
            marker=dict(size=14, color=color, line=dict(color=S.BG, width=2)),
            error_x=dict(type="data", array=[plus], arrayminus=[minus], color=color, thickness=1.5, width=6),
            text=[f"  {name}"], textposition="middle right", textfont=dict(color=S.TEXT, size=12),
            customdata=[[recall]],
            hovertemplate=f"{name}<br>TPR gap = %{{x:.3f}}<br>accuracy = %{{y:.4f}}"
                          "<br>recall = %{customdata[0]:.3f}<extra></extra>"))
    seeds = comp["fair_classifier"].get("TPR_gap_age_x_sex_mean_20_seeds")
    if seeds is not None:
        fig.add_trace(go.Scatter(
            x=[seeds], y=[comp["fair_classifier"]["performance"]["accuracy"]], mode="markers",
            name="Fair, mean of 20 seeds", marker=dict(size=12, color="rgba(0,0,0,0)",
                                                       line=dict(color=S.GOOD, width=2)),
            hovertemplate="mean TPR gap (20 seeds) = %{x:.3f}<extra></extra>"))
    (_, _, g0, a0, *_), (_, _, g1, a1, *_) = pts
    fig.add_annotation(x=g1, y=a1, ax=g0, ay=a0, xref="x", yref="y", axref="x", ayref="y",
                       showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1.2, arrowcolor=S.MUTED, text="")
    S.style_fig(fig, height=360)
    fig.update_xaxes(title_text="TPR gap, age × sex (lower = fairer)", tickformat=".2f",
                     range=[0, max(p[2] + p[5] for p in pts) * 1.1])
    fig.update_yaxes(title_text="accuracy", tickformat=".3f", range=[min(a0, a1) - 0.01, max(a0, a1) + 0.01])
    S.show_fig(fig, "fair_tradeoff")


def _method(th) -> None:
    S.section("2 · How the fair classifier is built",
              "Post-processing: the step-1 model is untouched, only its decision threshold changes per group.")
    S.method([
        ("Target", "Equal opportunity: among people who really earn >50K, every age × sex group should be "
                   "detected at the same rate (equal TPR)."),
        ("Why not parity", "Income gaps by age are partly real (careers). Demographic parity would force equal "
                           ">50K rates; it is reported for information only."),
        ("Method", "fairlearn ThresholdOptimizer on the step-1 scores: one threshold per group, chosen to equalise "
                   "TPR while keeping accuracy as high as possible."),
        ("Fitted on", "The validation set, kept free in step 1 for this. The test set is only used to "
                      "evaluate."),
        ("Randomness", f"Each group mixes two thresholds at random. Predictions use seed {S.mono(C.SEED)}; "
                       f"the gap is also averaged over 20 seeds and bootstrapped ({S.mono(C.N_BOOTSTRAP)} samples)."),
    ])
    if th is None:
        return
    S.html('<div style="height:1.25rem"></div>')
    left, right = st.columns([0.45, 0.55], gap="large")
    mean = th["p0"] * th["threshold0"] + th["p1"] * th["threshold1"]
    with left:
        fig = go.Figure(go.Bar(
            x=[_short(g) for g in th["group"]], y=mean, marker_color=S.GOOD,
            text=[f"{v:.2f}" for v in mean], textposition="outside",
            textfont=dict(family=S.FONT_MONO, size=11, color=S.TEXT),
            hovertemplate="%{x}<br>mean threshold %{y:.3f}<extra></extra>"))
        fig.add_hline(y=0.5, line=dict(color=S.BASELINE, width=1.5, dash="dot"),
                      annotation_text="baseline 0.5", annotation_position="top left",
                      annotation_font=dict(color=S.MUTED, size=11))
        S.style_fig(fig, height=300, legend=False)
        fig.update_yaxes(title_text="mean decision threshold", range=[0, 0.8], tickformat=".1f")
        S.show_fig(fig, "fair_thresholds_chart")
    with right:
        rows = [[_short(r.group), f"{r.threshold0:.3f}", f"{r.p0:.3f}", f"{r.threshold1:.3f}", f"{r.p1:.3f}",
                 f"{m:.3f}"] for r, m in zip(th.itertuples(), mean)]
        S.table([("Group", False), ("Threshold 0", True), ("p₀", True), ("Threshold 1", True), ("p₁", True),
                 ("Mean", True)], rows)
        S.html('<p class="ra-stat-note" style="margin-top:0.6rem">A higher threshold = harder to be predicted '
               '>50K. Older men, the best-served group, get the strictest one.</p>')


def _comparison(comp: dict, by_group, gaps, grouping: str, metric: str) -> None:
    S.section("3 · Fair classifier vs baseline",
              "Same test set. Baseline = step 1 classifier with the 0.5 threshold. Charts follow the "
              "group and metric chosen in section 1.")
    base_p, fair_p = comp["classifier"]["performance"], comp["fair_classifier"]["performance"]
    metrics = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced acc.", "precision": "Precision",
               "recall": "Recall", "f1": "F1"}
    S.card_grid([S.kpi_card(label, f"{fair_p[m]:.3f}", "",
                            S.delta(fair_p[m] - base_p[m], ".3f", "up", " vs baseline", tol=0.004),
                            f"Baseline {base_p[m]:.3f}")
                 for m, label in metrics.items()])
    S.html('<div style="height:0.5rem"></div>')
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        _gaps_chart(gaps, grouping)
    with c2:
        _groups_chart(by_group, grouping, metric)

    S.section("Accuracy / fairness trade-off", "Horizontal bars: bootstrap 95% CI of the TPR gap.")
    _tradeoff(comp)
    rows = []
    for model, (name, _) in _models().items():
        c = comp[model]
        lo, hi = c["TPR_gap_age_x_sex_95ci"]
        rows.append([name, f"{c['gaps']['age_x_sex']['TPR_gap']:.3f}", f"{lo:.2f}–{hi:.2f}",
                     f"{c['gaps']['age']['TPR_gap']:.3f}", f"{c['gaps']['sex']['TPR_gap']:.3f}",
                     f"{c['performance']['accuracy']:.3f}", f"{c['performance']['recall']:.3f}"])
    S.table([("Model", False), ("TPR gap age × sex", True), ("95% CI", True), ("TPR gap age", True),
             ("TPR gap sex", True), ("Accuracy", True), ("Recall", True)], rows)


def render(ctx: dict) -> None:
    S.header("Step 3", "Fairness", "Equal opportunity across age (35) × sex, mitigated with per-group thresholds.")
    comp, by_group, gaps = D.fairness_comparison(), D.fairness_by_group(), D.fairness_gaps()
    if comp is None or by_group is None or gaps is None:
        S.html(S.empty_state(
            "No fairness audit yet", "Step 3 assets have not been materialised.",
            "dagster asset materialize -m src.definitions --select baseline_fairness,fair_classifier,"
            "fairness_comparison"))
        return

    _kpis(comp, gaps)

    S.section("1 · Bias of the step-1 classifier",
              "Per-group rates on the test set; the gap is best-served minus worst-served group (0 = equal).")
    left, right = st.columns([0.5, 0.5], gap="medium")
    with left:
        grouping = st.segmented_control("Groups", list(GROUPINGS), default="age_x_sex",
                                        format_func=GROUPINGS.get, required=True, key="fair_grouping")
    with right:
        metric = st.segmented_control("Per-group metric", list(GROUP_METRICS), default="TPR",
                                      format_func=GROUP_METRICS.get, required=True, key="fair_metric")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        _groups_chart(by_group, grouping, metric, only_baseline=True)
    with c2:
        _gaps_chart(gaps, grouping, only_baseline=True)

    _method(D.fair_thresholds())
    _comparison(comp, by_group, gaps, grouping, metric)

    tpr = by_group[by_group["grouping"] == "age_x_sex"].pivot(index="group", columns="model", values="TPR")
    worst = tpr["classifier"].idxmin()
    om = "older (>=35) men"
    g0 = comp["classifier"]["gaps"]["age_x_sex"]["TPR_gap"]
    g1 = comp["fair_classifier"]["gaps"]["age_x_sex"]["TPR_gap"]
    acc0 = comp["classifier"]["performance"]["accuracy"]
    acc1 = comp["fair_classifier"]["performance"]["accuracy"]
    S.takeaways([
        (S.BAD, f"The step-1 classifier detects {S.pct(tpr.loc[worst, 'classifier'], 0)} of high earners among "
                f"{_short(worst).lower()} vs {S.pct(tpr.loc[om, 'classifier'], 0)} among older men."),
        (S.GOOD, f"Per-group thresholds cut the age × sex TPR gap from {g0:.3f} to {g1:.3f} for "
                 f"{100 * (acc0 - acc1):.1f} point of accuracy."),
        (S.WARN, f"Partly levelling down: older men's TPR drops from {tpr.loc[om, 'classifier']:.3f} to "
                 f"{tpr.loc[om, 'fair_classifier']:.3f}."),
        (S.WARN, "Wide confidence intervals: few young women earn >50K in the test set, so small groups are noisy."),
    ])
