"""Step 4: local differential privacy (randomized response) on Age and Sex.

Each person keeps their true bit with probability p = e^ε / (1 + e^ε), else reports the
opposite. The analyst only sees noisy answers and de-biases the Age × Sex counts.
"""
import math

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import data_loader as D
import styles as S
from src import config as C


def _n(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ")


def _curves(eps_sel: float, test_data: str) -> None:
    err, pm = D.crosstab_errors(), D.private_metrics()
    S.section(
        "Privacy vs utilité",
        "À gauche, l'erreur d'estimation du tableau âge × sexe (personnes par cellule, échelle log) ; "
        "à droite, l'accuracy du private classifier. Plus ε est petit, plus la protection est forte.",
    )
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                        subplot_titles=("Erreur du tableau croisé", "Accuracy du private classifier"))
    fig.add_trace(go.Scatter(x=err["epsilon"], y=err["mae"], mode="lines+markers", name="MAE débiaisée",
                             line=dict(color=S.TEXT, width=2), marker=dict(size=7),
                             hovertemplate="ε = %{x:.2f}<br>MAE = %{y:,.0f}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=err["epsilon"], y=err["rmse"], mode="lines+markers", name="RMSE débiaisée",
                             line=dict(color=S.BASELINE, width=2, dash="dash"), marker=dict(size=7),
                             hovertemplate="ε = %{x:.2f}<br>RMSE = %{y:,.0f}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=err["epsilon"], y=err["noisy_mae"], mode="lines+markers",
                             name="MAE brute (comptes bruités)", line=dict(color=S.WARN, width=2),
                             marker=dict(size=7, symbol="diamond"),
                             hovertemplate="ε = %{x:.2f}<br>MAE brute = %{y:,.0f}<extra></extra>"), row=1, col=1)

    priv = pm[pm["model"] == "private"].sort_values("epsilon")
    for data, dash, label in [("private", "solid", "test privé"), ("real", "dot", "test réel")]:
        sub = priv[priv["test_data"] == data]
        fig.add_trace(go.Scatter(
            x=sub["epsilon"], y=sub["accuracy"], mode="lines+markers", name=f"Private · {label}",
            line=dict(color=S.WARN, width=2 if data == test_data else 1.5, dash=dash),
            marker=dict(size=7 if data == test_data else 5),
            hovertemplate=f"{label}<br>ε = %{{x:.2f}}<br>accuracy = %{{y:.4f}}<extra></extra>"), row=1, col=2)
    base_acc = float(pm.loc[pm["model"] == "baseline", "accuracy"].iloc[0])
    fig.add_hline(y=base_acc, line=dict(color=S.BASELINE, width=1, dash="dot"), row=1, col=2,
                  annotation_text=f"baseline {base_acc:.3f}", annotation_position="top left",
                  annotation_font=dict(color=S.MUTED, size=11))
    for col in (1, 2):
        fig.add_vline(x=eps_sel, line=dict(color=S.DECOR, width=1), row=1, col=col)
    S.style_fig(fig, height=380)
    # ln 3 (≈ 1.1) sits too close to 1 on a log axis for both labels to fit, so it gets no
    # tick; its markers stay on the curves and the selected ε has its own vertical line.
    ticks = [e for e in err["epsilon"] if abs(e - math.log(3)) > 0.01]
    fig.update_xaxes(type="log", title_text="ε (par attribut)", tickvals=ticks,
                     ticktext=[f"{e:g}" for e in ticks], tickangle=0)
    fig.update_yaxes(type="log", title_text="personnes / cellule", row=1, col=1)
    acc = priv["accuracy"].tolist() + [base_acc]
    fig.update_yaxes(tickformat=".3f", range=[min(acc) - 0.004, max(acc) + 0.004], row=1, col=2)
    S.show_fig(fig, "ldp_curves")

    small = err.iloc[0]
    p_small = math.exp(small["epsilon"]) / (1 + math.exp(small["epsilon"]))
    amplification = _n(1 / (2 * p_small - 1) ** 2)
    S.note(
        f"<strong>À ε = {small['epsilon']:g}</strong>, inverser la matrice du randomized response (produit de "
        f"Kronecker âge ⊗ sexe) amplifie le bruit jusqu'à un facteur 1/(2p − 1)² ≈ {amplification} : "
        f"l'estimation devient pire que les comptes bruts (MAE {_n(small['mae'])} contre "
        f"{_n(small['noisy_mae'])}) "
        "et donne des effectifs négatifs. Dès ε ≥ 0,5, l'estimation débiaisée est bien meilleure. "
        "L'accuracy reste à moins d'un point du baseline sur toute la grille."
    )


def _crosstabs(eps_default: float) -> None:
    est = D.crosstab_estimation()
    grid = D.epsilons()
    S.section(
        "Tableaux croisés âge × sexe",
        "Effectifs réels, effectifs observés après randomized response, et effectifs estimés après "
        "débiaisage. Un tirage du bruit à la fois ; l'erreur moyenne sur tous les tirages est dans le tableau.",
    )
    c1, c2 = st.columns([0.6, 0.4], gap="large")
    with c1:
        default = min(grid, key=lambda e: abs(e - eps_default))
        # The key carries the sidebar ε, so moving the global budget resets this local slider to it.
        eps = st.select_slider("ε (par attribut)", options=grid, value=default, format_func=D.eps_label,
                               key=f"ldp_eps_{default:.2f}")
    reps = sorted(est["repetition"].unique())
    with c2:
        rep = st.select_slider("Tirage du bruit", options=reps, value=reps[0], format_func=lambda r: f"#{r + 1}",
                               key="ldp_rep")

    p = math.exp(eps) / (1 + math.exp(eps))
    sel = est[np.isclose(est["epsilon"], eps) & (est["repetition"] == rep)].set_index(["age_bin", "sex_bin"])
    all_reps = est[np.isclose(est["epsilon"], eps)].groupby(["age_bin", "sex_bin"])
    S.stat_row([
        ("p (garder la vérité)", f"{p:.3f}", f"bascule dans {100 * (1 - p):.1f} % des cas"),
        ("Budget total", f"{2 * eps:.2f}", "âge + sexe, composition séquentielle"),
        ("MAE de ce tirage", _n((sel["estimated"] - sel["true"]).abs().mean()), "personnes par cellule"),
        ("MAE moyenne", _n(all_reps["abs_error"].mean().mean()), f"sur {len(reps)} tirages"),
    ])

    rows_lbl = [C.AGE_LABELS[a] for a in (0, 1)]
    cols_lbl = [C.SEX_LABELS[s] for s in (0, 1)]
    panels = {"Réels": "true", "Observés (bruités)": "noisy", "Estimés (débiaisés)": "estimated"}
    mats = {name: [[float(sel.loc[(a, s), col]) for s in (0, 1)] for a in (0, 1)] for name, col in panels.items()}
    # One colour range for the three panels, set by the real and observed counts, so equal
    # colours mean equal counts. Wild estimates at small ε saturate; their text stays exact.
    zmax = max(max(map(max, mats["Réels"])), max(map(max, mats["Observés (bruités)"])))
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.05, subplot_titles=list(panels))
    for i, (name, m) in enumerate(mats.items(), start=1):
        fig.add_trace(go.Heatmap(
            z=m, x=cols_lbl, y=rows_lbl, zmin=0, zmax=zmax, colorscale=S.HEAT_SCALE, showscale=False,
            text=[[_n(v) for v in r] for r in m], texttemplate="%{text}",
            textfont=dict(family=S.FONT_MONO, size=15, color=S.TEXT), xgap=3, ygap=3,
            hovertemplate=f"{name}<br>%{{y}} · %{{x}}<br>%{{text}} personnes<extra></extra>"), row=1, col=i)
    S.style_fig(fig, height=280, legend=False)
    fig.update_layout(margin=dict(l=110, t=40, b=40))
    fig.update_xaxes(showgrid=False, side="bottom", tickfont=dict(family=S.FONT_UI, size=12, color=S.TEXT))
    fig.update_yaxes(showgrid=False, autorange="reversed", tickfont=dict(family=S.FONT_UI, size=12, color=S.TEXT))
    fig.update_yaxes(showticklabels=False, col=2)
    fig.update_yaxes(showticklabels=False, col=3)
    S.show_fig(fig, "ldp_heatmaps")

    mean_err = all_reps["abs_error"].mean()
    mean_rel = all_reps["rel_error"].mean()
    rows = []
    for (a, s), r in sel.iterrows():
        diff = r["estimated"] - r["true"]
        color = S.GOOD if abs(diff) / r["true"] < 0.02 else (S.WARN if abs(diff) / r["true"] < 0.10 else S.BAD)
        rows.append([
            f"{C.AGE_LABELS[a]} {C.SEX_LABELS[s]}", _n(r["true"]), _n(r["noisy"]), _n(r["estimated"]),
            f'<span style="color:{color}">{diff:+,.0f}</span>'.replace(",", " "),
            _n(mean_err.loc[(a, s)]), f"{100 * mean_rel.loc[(a, s)]:.1f} %",
        ])
    S.table([("Cellule", False), ("Réel", True), ("Observé", True), ("Estimé", True),
             ("Écart (ce tirage)", True), ("MAE moyenne", True), ("Erreur relative moy.", True)], rows)
    S.html('<p class="ra-stat-note" style="margin-top:0.6rem">Couleur de l\'écart : vert sous 2 % de l\'effectif '
           'réel, ambre sous 10 %, corail au-delà.</p>')


def render(ctx: dict) -> None:
    S.header(
        "Étape 4 · Confidentialité différentielle locale",
        "Protéger l'âge et le sexe à la source, et mesurer ce que l'on perd",
        "Randomized response, implémenté à la main avec numpy : chaque personne déclare son âge (≥ 35 ans ou non) "
        "et son sexe avec une probabilité p de dire vrai. ε est le budget <em>par attribut</em> ; le private "
        "classifier est entraîné et testé sur le même découpage que l'étape 1.",
    )
    if D.crosstab_estimation() is None or D.private_metrics() is None:
        S.html(S.empty_state(
            "Pas encore de données privées", "Les assets de l'étape 4 n'ont pas été matérialisés.",
            "dagster asset materialize -m src.definitions --select true_crosstab,private_datasets,"
            "crosstab_estimation,private_classifiers"))
        return
    _curves(ctx["eps"], ctx["test_data"])
    _crosstabs(ctx["eps"])
