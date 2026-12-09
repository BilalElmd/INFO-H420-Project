"""Overview: one screen that answers "what did each responsible-AI step cost or gain?"."""
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import data_loader as D
import styles as S


def render(ctx: dict) -> None:
    eps, test_data = ctx["eps"], ctx["test_data"]
    status = D.step_status()
    done = sum(s["done"] for s in status)
    S.header(
        "INFO-H420 · Responsible AI audit",
        "Adult income classifier",
        "One classifier predicting <span class='ra-mono'>&gt;50K</span>, audited for performance, carbon, "
        "fairness and privacy.",
        badge=f"{done} / {len(status)} steps materialised",
        badge_color=S.GOOD if done >= 4 else S.WARN,
    )

    base = D.baseline_metrics()
    comp = D.fairness_comparison()
    private = D.private_row(eps, test_data)
    sci = D.sci()
    carbon = D.carbon_aware()
    err = D.crosstab_error_row(eps)

    cards = []
    if base and comp and private is not None:
        fair_acc = comp["fair_classifier"]["performance"]["accuracy"]
        priv_acc = float(private["accuracy"])
        cards.append(S.trio_card(
            "Test accuracy",
            [("Baseline", f"{base['accuracy']:.3f}", S.BASELINE),
             ("Fair", f"{fair_acc:.3f}", S.GOOD),
             ("Private", f"{priv_acc:.3f}", S.WARN)],
            S.delta(100 * (fair_acc - base["accuracy"]), ".1f", "up", " pt fair") + "<br>"
            + S.delta(100 * (priv_acc - base["accuracy"]), ".1f", "up", " pt private", tol=0.4),  # ±0.4 pt = test noise
            f"Private at ε = {D.eps_label(eps)}, {test_data} test data",
        ))
    if sci and carbon:
        tr = sci["training"]
        cards.append(S.kpi_card(
            "Training SCI", f"{tr['sci_g']:.3f}", "gCO₂e / run",
            S.delta(-carbon["time_shift"]["reduction_pct"], ".1f", "down", "% carbon-aware"),
            f"{S.pct(tr['embodied_g'] / tr['sci_g'], 0)} embodied (laptop manufacturing)",
        ))
    if comp:
        before = comp["classifier"]["gaps"]["age_x_sex"]["TPR_gap"]
        after = comp["fair_classifier"]["gaps"]["age_x_sex"]["TPR_gap"]
        cards.append(S.kpi_card(
            "TPR gap · age × sex",
            f'{before:.3f}<span class="ra-arrow">→</span>{after:.3f}', "",
            S.delta(after - before, ".3f", "down"),
            "Baseline → fair classifier",
        ))
    if err is not None:
        cards.append(S.kpi_card(
            f"LDP crosstab error · ε = {D.eps_label(eps)}",
            S.pct(err["rel_error"]), "relative",
            S.delta(err["abs_error"] - err["noisy_abs_error"], ",.0f", "down", " people vs raw counts"),
            f"{S.num(err['abs_error'])} people per cell, de-biased",
        ))
    if cards:
        S.card_grid(cards)

    if not (base and comp):
        return

    S.section("Three classifiers side by side",
              "Left: higher is better. Right: lower is fairer (private + fair audit comes with step 5).")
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
                        subplot_titles=("Test performance", "TPR gap (age × sex)"))
    for i, model in enumerate(models):
        fig.add_trace(go.Bar(
            name=model + (f" (ε = {D.eps_label(eps)})" if model == "Private" else ""),
            x=list(perf), y=[v[i] for v in perf.values()], marker_color=S.MODEL_COLORS[model],
            text=[f"{v[i]:.3f}" if v[i] is not None else "" for v in perf.values()],
            textposition="outside", textfont=dict(family=S.FONT_MONO, size=11, color=S.TEXT),
            hovertemplate=f"{model}<br>%{{x}} = %{{y:.4f}}<extra></extra>", legendgroup=model,
        ), row=1, col=1)
    fig.add_trace(go.Bar(
        x=["Baseline", "Fair"], y=gaps, marker_color=[S.BAD, S.GOOD], showlegend=False,
        text=[f"{g:.3f}" for g in gaps], textposition="outside",
        textfont=dict(family=S.FONT_MONO, size=11, color=S.TEXT),
        hovertemplate="%{x}<br>TPR gap = %{y:.4f}<extra></extra>",
    ), row=1, col=2)
    fig.add_annotation(x="Private", y=0, text="step 5", showarrow=False, yshift=14,
                       xref="x2", yref="y2", font=dict(color=S.MUTED, size=11))
    # Invisible bar: keeps a "Private" slot on the axis until step 5 provides the value.
    fig.add_trace(go.Bar(x=["Private"], y=[0], marker_color="rgba(0,0,0,0)", showlegend=False,
                         hoverinfo="skip"), row=1, col=2)
    S.style_fig(fig, height=400)
    fig.update_yaxes(range=[0.6, 0.92], row=1, col=1, tickformat=".2f")
    fig.update_yaxes(range=[0, max(gaps) * 1.3], row=1, col=2, tickformat=".2f")
    fig.update_layout(barmode="group")
    S.show_fig(fig, "overview_models")

    S.takeaways([
        (S.GOOD, f"Fairness mitigation costs little accuracy but recall drops "
                 f"{S.pct(base['recall'])} → {S.pct(fair_perf['recall'])}."),
        (S.WARN, "LDP noise on age and sex barely moves accuracy: the model finds that signal in other columns."),
    ])
