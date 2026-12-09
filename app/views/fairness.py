"""Step 3: classifier vs fair classifier (ThresholdOptimizer, equal opportunity on Age × Sex)."""
import plotly.graph_objects as go
import streamlit as st

import data_loader as D
import styles as S

MODELS = {"classifier": ("Baseline", S.BASELINE), "fair_classifier": ("Fair", S.GOOD)}
GROUPINGS = {"age_x_sex": "Age × sex", "age": "Age", "sex": "Sex"}
GAP_METRICS = {
    "TPR_gap": "TPR gap<br>equal opportunity",
    "FPR_gap": "FPR gap<br>equalized odds",
    "selection_rate_gap": "Selection gap<br>demographic parity",
}
GROUP_METRICS = {"selection_rate": "Predicted >50K", "TPR": "TPR", "FPR": "FPR"}
GROUP_METRIC_AXIS = {"selection_rate": "predicted >50K rate", "TPR": "true positive rate", "FPR": "false positive rate"}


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


def _gaps_chart(gaps, grouping: str) -> None:
    fig = go.Figure()
    for model, (name, color) in MODELS.items():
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
    S.show_fig(fig, f"fair_gaps_{grouping}")


def _groups_chart(by_group, grouping: str, metric: str) -> None:
    fig = go.Figure()
    for model, (name, color) in MODELS.items():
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
    S.show_fig(fig, f"fair_groups_{grouping}_{metric}")


def _tradeoff(comp: dict) -> None:
    S.section("Accuracy / fairness trade-off", "Horizontal bars: bootstrap 95% CI of the TPR gap.")
    pts = []
    for model, (name, color) in MODELS.items():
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


def _thresholds() -> None:
    th = D.fair_thresholds()
    if th is None:
        return
    S.section("Per-group thresholds", "Fitted on validation; each group draws one of two thresholds with p₀ / p₁.")
    rows = [[_short(r.group), f"{r.threshold0:.3f}", f"{r.p0:.3f}", f"{r.threshold1:.3f}", f"{r.p1:.3f}",
             f"{r.p0 * r.threshold0 + r.p1 * r.threshold1:.3f}"] for r in th.itertuples()]
    S.table([("Group", False), ("Threshold 0", True), ("p₀", True), ("Threshold 1", True), ("p₁", True),
             ("Mean threshold", True)], rows)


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

    S.section("Gaps between groups", "Best-served minus worst-served group; 0 = equal.")
    left, right = st.columns([0.5, 0.5], gap="medium")
    with left:
        grouping = st.segmented_control("Groups", list(GROUPINGS), default="age_x_sex",
                                        format_func=GROUPINGS.get, required=True, key="fair_grouping")
    with right:
        metric = st.segmented_control("Per-group metric", list(GROUP_METRICS), default="selection_rate",
                                      format_func=GROUP_METRICS.get, required=True, key="fair_metric")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        _gaps_chart(gaps, grouping)
    with c2:
        _groups_chart(by_group, grouping, metric)

    _tradeoff(comp)
    _thresholds()
