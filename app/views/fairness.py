"""Step 3: classifier vs fair classifier (ThresholdOptimizer, equal opportunity on Age × Sex)."""
import plotly.graph_objects as go
import streamlit as st

import data_loader as D
import styles as S

MODELS = {"classifier": ("Baseline", S.BASELINE), "fair_classifier": ("Fair", S.GOOD)}
GROUPINGS = {"age_x_sex": "Âge × sexe", "age": "Âge", "sex": "Sexe"}
GAP_METRICS = {
    "TPR_gap": "Equal opportunity<br>écart de TPR",
    "FPR_gap": "Écart de FPR<br>(+ TPR = equalized odds)",
    "selection_rate_gap": "Demographic parity<br>écart de sélection",
}
GROUP_METRICS = {"selection_rate": "Taux prédit >50K", "TPR": "TPR (vrais positifs)", "FPR": "FPR (faux positifs)"}


def _gaps_chart(gaps, grouping: str) -> None:
    fig = go.Figure()
    for model, (name, color) in MODELS.items():
        sub = gaps[(gaps["model"] == model) & (gaps["grouping"] == grouping)].set_index("metric")
        vals = [float(sub.loc[m, "value"]) for m in GAP_METRICS]
        fig.add_trace(go.Bar(
            x=list(GAP_METRICS.values()), y=vals, name=f"{name} classifier", marker_color=color,
            text=[f"{v:.3f}" for v in vals], textposition="outside",
            textfont=dict(family=S.FONT_MONO, size=11, color=S.TEXT),
            hovertemplate=f"{name}<br>%{{y:.4f}}<extra></extra>"))
    S.style_fig(fig, height=340)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="écart max − min entre groupes", tickformat=".2f", rangemode="tozero")
    S.show_fig(fig, f"fair_gaps_{grouping}")


def _groups_chart(by_group, grouping: str, metric: str) -> None:
    fig = go.Figure()
    for model, (name, color) in MODELS.items():
        sub = by_group[(by_group["model"] == model) & (by_group["grouping"] == grouping)]
        fig.add_trace(go.Bar(
            x=sub["group"], y=sub[metric], name=f"{name} classifier", marker_color=color,
            customdata=sub["n"], text=[f"{v:.2f}" for v in sub[metric]], textposition="outside",
            textfont=dict(family=S.FONT_MONO, size=11, color=S.TEXT),
            hovertemplate=f"{name}<br>%{{x}}<br>{GROUP_METRICS[metric]} = %{{y:.3f}}"
                          "<br>n = %{customdata}<extra></extra>"))
    if metric == "selection_rate":
        ref = by_group[(by_group["model"] == "classifier") & (by_group["grouping"] == grouping)]
        fig.add_trace(go.Scatter(
            x=ref["group"], y=ref["base_rate"], mode="markers", name="Taux réel >50K",
            marker=dict(symbol="line-ew-open", size=34, color=S.TEXT, line=dict(width=2)),
            hovertemplate="%{x}<br>taux réel = %{y:.3f}<extra></extra>"))
    S.style_fig(fig, height=340)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text=GROUP_METRICS[metric], tickformat=".1f", rangemode="tozero")
    S.show_fig(fig, f"fair_groups_{grouping}_{metric}")


def _tradeoff(comp: dict) -> None:
    S.section(
        "Compromis accuracy / équité",
        "Chaque point est un classifieur évalué sur le test. Les barres horizontales donnent l'intervalle "
        "de confiance bootstrap à 95 % de l'écart de TPR : les petits groupes (60 jeunes femmes à >50K) "
        "rendent cet écart incertain.",
    )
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
            x=[gap], y=[acc], mode="markers+text", name=f"{name} classifier",
            marker=dict(size=14, color=color, line=dict(color=S.BG, width=2)),
            error_x=dict(type="data", array=[plus], arrayminus=[minus], color=color, thickness=1.5, width=6),
            text=[f"  {name}"], textposition="middle right", textfont=dict(color=S.TEXT, size=12),
            customdata=[[recall]],
            hovertemplate=f"{name}<br>écart de TPR = %{{x:.3f}}<br>accuracy = %{{y:.4f}}"
                          "<br>rappel = %{customdata[0]:.3f}<extra></extra>"))
    seeds = comp["fair_classifier"].get("TPR_gap_age_x_sex_mean_20_seeds")
    if seeds is not None:
        fig.add_trace(go.Scatter(
            x=[seeds], y=[comp["fair_classifier"]["performance"]["accuracy"]], mode="markers",
            name="Fair, moyenne sur 20 graines", marker=dict(size=12, color="rgba(0,0,0,0)",
                                                             line=dict(color=S.GOOD, width=2)),
            hovertemplate="écart de TPR moyen (20 graines) = %{x:.3f}<extra></extra>"))
    (_, _, g0, a0, *_), (_, _, g1, a1, *_) = pts
    fig.add_annotation(x=g1, y=a1, ax=g0, ay=a0, xref="x", yref="y", axref="x", ayref="y",
                       showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1.2, arrowcolor=S.MUTED, text="")
    S.style_fig(fig, height=360)
    fig.update_xaxes(title_text="écart de TPR âge × sexe (plus bas = plus équitable)", tickformat=".2f",
                     range=[0, max(p[2] + p[5] for p in pts) * 1.1])
    fig.update_yaxes(title_text="accuracy", tickformat=".3f", range=[min(a0, a1) - 0.01, max(a0, a1) + 0.01])
    S.show_fig(fig, "fair_tradeoff")

    base_p, fair_p = comp["classifier"]["performance"], comp["fair_classifier"]["performance"]
    S.stat_row([
        ("Δ accuracy", S.delta(100 * (fair_p["accuracy"] - base_p["accuracy"]), ".1f", "up", " pt"),
         f"{base_p['accuracy']:.3f} → {fair_p['accuracy']:.3f}"),
        ("Δ rappel", S.delta(100 * (fair_p["recall"] - base_p["recall"]), ".1f", "up", " pt"),
         f"{base_p['recall']:.3f} → {fair_p['recall']:.3f}"),
        ("Δ précision", S.delta(100 * (fair_p["precision"] - base_p["precision"]), ".1f", "up", " pt"),
         f"{base_p['precision']:.3f} → {fair_p['precision']:.3f}"),
        ("Δ écart de TPR", S.delta(g1 - g0, ".3f", "down"), f"{g0:.3f} → {g1:.3f}"),
    ])


def _thresholds() -> None:
    th = D.fair_thresholds()
    if th is None:
        return
    S.section(
        "Seuils appris par groupe",
        "ThresholdOptimizer tire au hasard entre deux seuils par groupe, avec les probabilités p₀ et p₁. "
        "Ils sont appris sur la validation et appliqués au score du classifieur de l'étape 1, inchangé.",
    )
    rows = [[r.group, f"{r.threshold0:.3f}", f"{r.p0:.3f}", f"{r.threshold1:.3f}", f"{r.p1:.3f}",
             f"{r.p0 * r.threshold0 + r.p1 * r.threshold1:.3f}"] for r in th.itertuples()]
    S.table([("Groupe", False), ("Seuil 0", True), ("p₀", True), ("Seuil 1", True), ("p₁", True),
             ("Seuil moyen", True)], rows)


def render(ctx: dict) -> None:
    S.header(
        "Étape 3 · Équité & mitigation",
        "Le classifieur détecte-t-il les hauts revenus aussi bien dans chaque groupe ?",
        "Attributs protégés : âge (seuil 35 ans) et sexe. Métrique retenue : <strong>equal opportunity</strong>, "
        "même taux de vrais positifs dans chaque groupe. La demographic parity forcerait le même taux de "
        "&gt;50K prédit alors que les taux réels diffèrent fortement avec l'âge ; elle est donnée à titre "
        "indicatif. Mitigation : un seuil de décision par groupe (post-processing, fairlearn).",
    )
    comp, by_group, gaps = D.fairness_comparison(), D.fairness_by_group(), D.fairness_gaps()
    if comp is None or by_group is None or gaps is None:
        S.html(S.empty_state(
            "Pas encore d'audit d'équité", "Les assets de l'étape 3 n'ont pas été matérialisés.",
            "dagster asset materialize -m src.definitions --select baseline_fairness,fair_classifier,"
            "fairness_comparison"))
        return

    left, right = st.columns([0.5, 0.5], gap="medium")
    with left:
        grouping = st.segmented_control("Groupes", list(GROUPINGS), default="age_x_sex",
                                        format_func=GROUPINGS.get, required=True, key="fair_grouping")
    with right:
        metric = st.segmented_control("Métrique par groupe", list(GROUP_METRICS), default="selection_rate",
                                      format_func=GROUP_METRICS.get, required=True, key="fair_metric")

    S.section("Écarts entre groupes",
              "Différence entre le groupe le mieux et le moins bien servi. 0 = parfaitement égal.")
    _gaps_chart(gaps, grouping)
    ratio = gaps[(gaps["grouping"] == grouping) & (gaps["metric"] == "selection_rate_ratio")].set_index("model")
    r_base = S.mono(f"{ratio.loc['classifier', 'value']:.2f}")
    r_fair = S.mono(f"{ratio.loc['fair_classifier', 'value']:.2f}")
    S.note(
        f"<strong>Règle des 80 %.</strong> Rapport entre le plus petit et le plus grand taux de sélection : "
        f"{r_base} pour le baseline, {r_fair} pour le fair classifier "
        "(loin de 0,8 dans les deux cas, attendu puisque la parité de sélection n'est pas visée)."
    )

    S.section(f"{GROUP_METRICS[metric]} par groupe",
              "Le trait blanc marque le taux réel de hauts revenus du groupe." if metric == "selection_rate"
              else "Sur les personnes réellement à >50K (TPR) ou à ≤50K (FPR) de chaque groupe.")
    _groups_chart(by_group, grouping, metric)

    _tradeoff(comp)
    _thresholds()
