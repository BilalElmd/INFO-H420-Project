"""Executive audit: one screen that answers "what did each responsible-AI step cost or gain?"."""
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import data_loader as D
import styles as S


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def render(ctx: dict) -> None:
    eps, test_data = ctx["eps"], ctx["test_data"]
    status = D.step_status()
    done = sum(s["done"] for s in status)
    S.header(
        "INFO-H420 · Responsible AI audit",
        "Classifieur de revenu Adult : audit des étapes 1 à 4",
        "Un même classifieur (<span class='ra-mono'>HistGradientBoosting</span>, prédiction "
        "<span class='ra-mono'>&gt;50K</span>) mesuré sous quatre angles : performance, empreinte carbone, "
        "équité entre groupes d'âge et de sexe, et confidentialité différentielle locale. "
        "Tous les chiffres sont lus dans <span class='ra-mono'>artifacts/</span> ; rien n'est réentraîné ici.",
        badge=f"{done} / {len(status)} étapes matérialisées",
        badge_color=S.GOOD if done >= 4 else S.WARN,
    )

    base = D.baseline_metrics()
    comp = D.fairness_comparison()
    private = D.private_row(eps, test_data)
    sci = D.sci()
    carbon = D.carbon_aware()
    err = D.crosstab_error_row(eps)

    cards = []
    # 1 -- accuracy of the three classifiers
    if base and comp and private is not None:
        fair_acc = comp["fair_classifier"]["performance"]["accuracy"]
        priv_acc = float(private["accuracy"])
        cards.append(S.trio_card(
            "Accuracy (test)",
            [("Baseline", _pct(base["accuracy"]), S.BASELINE),
             ("Fair", _pct(fair_acc), S.GOOD),
             ("Private", _pct(priv_acc), S.WARN)],
            S.delta(100 * (fair_acc - base["accuracy"]), ".1f", "up", " pt fair") + "<br>"
            + S.delta(100 * (priv_acc - base["accuracy"]), ".1f", "up", " pt private"),
            f"En %, sur {base['n']:,} personnes du test. Private à ε = {D.eps_label(eps)}, "
            f"évalué sur les données {'privées' if test_data == 'private' else 'réelles'}.".replace(",", " "),
        ))
    # 2 -- training SCI
    if sci and carbon:
        tr = sci["training"]
        cards.append(S.kpi_card(
            "SCI entraînement",
            f"{tr['sci_g']:.3f}", "gCO₂e / run",
            S.delta(-carbon["time_shift"]["reduction_pct"], ".1f", "down", " % carbon-aware"),
            f"{100 * tr['embodied_g'] / tr['sci_g']:.0f} % vient de la fabrication du laptop (M), "
            f"le reste de l'électricité belge (E·I).",
        ))
    # 3 -- fairness gap before / after mitigation
    if comp:
        before = comp["classifier"]["gaps"]["age_x_sex"]["TPR_gap"]
        after = comp["fair_classifier"]["gaps"]["age_x_sex"]["TPR_gap"]
        cards.append(S.kpi_card(
            "Écart de TPR · âge × sexe",
            f'{before:.3f}<span class="ra-arrow">→</span>{after:.3f}', "",
            S.delta(after - before, ".3f", "down", " écart de TPR"),
            "Écart max de taux de vrais positifs entre les 4 groupes âge × sexe, "
            "avant et après les seuils par groupe.",
        ))
    # 4 -- LDP estimation error at the selected epsilon
    if err is not None:
        cards.append(S.kpi_card(
            f"Erreur LDP · ε = {D.eps_label(eps)}",
            f"{err['mae']:,.0f}".replace(",", " "), "pers. / cellule",
            S.delta(err["mae"] - err["noisy_mae"], ",.0f", "down", " vs comptes bruités").replace(",", " "),
            f"MAE du tableau âge × sexe débiaisé ({100 * err['rel_error']:.1f} % relatif), "
            f"moyenne sur {int(err['repetitions'])} tirages.",
        ))
    if cards:
        S.card_grid(cards)

    if not (base and comp):
        return

    S.section(
        "Les trois classifieurs côte à côte",
        "Performance à gauche (plus haut = mieux), équité à droite (plus bas = mieux). "
        "L'équité du private classifier sera mesurée à l'étape 5 (audit private + fair).",
    )
    models = ["Baseline", "Fair", "Private"]
    fair_perf = comp["fair_classifier"]["performance"]
    perf = {
        "Accuracy": [base["accuracy"], fair_perf["accuracy"], private["accuracy"] if private is not None else None],
        "Balanced acc.": [base["balanced_accuracy"], fair_perf["balanced_accuracy"],
                          private["balanced_accuracy"] if private is not None else None],
        "F1": [base["f1"], fair_perf["f1"], private["f1"] if private is not None else None],
    }
    gaps = [comp["classifier"]["gaps"]["age_x_sex"]["TPR_gap"],
            comp["fair_classifier"]["gaps"]["age_x_sex"]["TPR_gap"]]

    fig = make_subplots(rows=1, cols=2, column_widths=[0.68, 0.32], horizontal_spacing=0.08,
                        subplot_titles=("Performance sur le test", "Écart de TPR (âge × sexe)"))
    for i, model in enumerate(models):
        fig.add_trace(go.Bar(
            name=f"{model} classifier" + (f" (ε = {D.eps_label(eps)})" if model == "Private" else ""),
            x=list(perf), y=[v[i] for v in perf.values()], marker_color=S.MODEL_COLORS[model],
            text=[f"{v[i]:.3f}" if v[i] is not None else "" for v in perf.values()],
            textposition="outside", textfont=dict(family=S.FONT_MONO, size=11, color=S.TEXT),
            hovertemplate=f"{model}<br>%{{x}} = %{{y:.4f}}<extra></extra>", legendgroup=model,
        ), row=1, col=1)
    fig.add_trace(go.Bar(
        x=["Baseline", "Fair"], y=gaps, marker_color=[S.BAD, S.GOOD], showlegend=False,
        text=[f"{g:.3f}" for g in gaps], textposition="outside",
        textfont=dict(family=S.FONT_MONO, size=11, color=S.TEXT),
        hovertemplate="%{x}<br>écart de TPR = %{y:.4f}<extra></extra>",
    ), row=1, col=2)
    fig.add_annotation(x="Private", y=0, text="étape 5", showarrow=False, yshift=14,
                       xref="x2", yref="y2", font=dict(color=S.MUTED, size=11))
    # Invisible bar: keeps a "Private" slot on the axis until step 5 provides the value.
    fig.add_trace(go.Bar(x=["Private"], y=[0], marker_color="rgba(0,0,0,0)", showlegend=False,
                         hoverinfo="skip"), row=1, col=2)
    S.style_fig(fig, height=400)
    fig.update_yaxes(range=[0.6, 0.92], row=1, col=1, tickformat=".2f")
    fig.update_yaxes(range=[0, max(gaps) * 1.3], row=1, col=2, tickformat=".2f")
    fig.update_layout(barmode="group")
    S.show_fig(fig, "overview_models")

    S.note(
        "<strong>Lecture.</strong> La mitigation d'équité coûte peu d'accuracy mais beaucoup de rappel "
        f"({_pct(base['recall'])} % → {_pct(fair_perf['recall'])} %) : elle égalise en partie "
        "en abaissant le taux de détection du groupe le mieux servi (hommes de 35 ans et plus). "
        "Le bruit LDP sur l'âge et le sexe ne change presque pas l'accuracy, ce qui suggère que le "
        "modèle s'appuie surtout sur d'autres variables (à vérifier avec SHAP à l'étape 6)."
    )
