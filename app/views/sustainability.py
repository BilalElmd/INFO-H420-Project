"""Steps 1 & 2: test performance of the classifier, then its Software Carbon Intensity.

SCI = ((E · I) + M) / R. The simulator recomputes it live with the same formula as the
pipeline (data_loader.training_sci): E and the run duration are the measured values,
only I (where / when) and the hardware lifetime EL change.
"""
import plotly.graph_objects as go
import streamlit as st

import data_loader as D
import styles as S

COUNTRIES = {"BEL": "Belgique", "FRA": "France", "NOR": "Norvège", "DEU": "Allemagne", "POL": "Pologne"}
ALL_NAMES = COUNTRIES | {"SWE": "Suède", "NLD": "Pays-Bas", "IRL": "Irlande", "ESP": "Espagne"}


def _g(x: float) -> str:
    """Grams with enough significant digits for both 0.08 g and 0.00007 g."""
    return f"{x:.4f}" if x >= 0.001 else f"{x:.2e}"


def _performance() -> None:
    base = D.baseline_metrics()
    if not base:
        S.html(S.empty_state("Pas encore de métriques de test",
                             "L'étape 1 n'a pas été matérialisée.",
                             "dagster asset materialize -m src.definitions --select baseline_test_metrics"))
        return
    S.section("Étape 1 · Performance sur le test",
              f"{base['n']:,} personnes jamais vues pendant l'entraînement ni la sélection. "
              "Seuil de décision 0,5.".replace(",", " "))
    cm = base["confusion_matrix"]
    S.stat_row([
        ("Accuracy", f"{base['accuracy']:.3f}", f"classe majoritaire : {base['majority_class_accuracy']:.3f}"),
        ("Balanced acc.", f"{base['balanced_accuracy']:.3f}", "moyenne des rappels par classe"),
        ("Précision", f"{base['precision']:.3f}", f"{cm['fp']} faux positifs"),
        ("Rappel", f"{base['recall']:.3f}", f"{cm['fn']} hauts revenus manqués"),
        ("F1", f"{base['f1']:.3f}", "classe >50K"),
        ("ROC AUC", f"{base['roc_auc']:.3f}", "indépendant du seuil"),
    ])


def _decomposition(sci: dict, energy: dict) -> None:
    S.section(
        "Étape 2 · Décomposition du SCI",
        "Part de l'électricité consommée (E·I) et de la fabrication du matériel (M) dans chaque score. "
        "Les deux frontières n'ont pas la même unité R, donc les barres montrent des parts ; "
        "la valeur absolue est indiquée à droite.",
    )
    tr, inf = energy["training"], energy["inference"]
    a = sci["assumptions"]
    S.stat_row([
        ("Énergie / run", f"{tr['energy_kwh_per_loop'] * 1000:.3f} Wh",
         f"moyenne sur {tr['loops']} runs"),
        ("Durée / run", f"{tr['duration_s_per_loop']:.1f} s", "6 fits + sélection"),
        ("Énergie / 1 000 préd.", f"{inf['energy_kwh_per_loop'] / (inf['predictions_per_loop'] / 1000) * 1e6:.1f} mWh",
         f"{inf['predictions_per_loop']:,} prédictions par passe".replace(",", " ")),
        ("Intensité I", f"{a['I_g_per_kwh']:.1f} g/kWh", f"{a['country']}, moyenne annuelle"),
        ("Fabrication TE", f"{a['embodied_kg']} kgCO₂e", f"durée de vie {a['lifetime_years']} ans"),
    ])

    rows = [("Training · Provider", sci["training"], "par run"),
            ("Inference · Consumer", sci["inference"], "par 1 000 prédictions")]
    labels = [r[0] for r in rows]
    op = [100 * r[1]["operational_g"] / r[1]["sci_g"] for r in rows]
    em = [100 - o for o in op]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=labels, x=op, orientation="h", name="Électricité  E·I", marker_color=S.WARN,
        text=[f"{v:.0f} %" for v in op], textposition="inside", insidetextanchor="start",
        textfont=dict(family=S.FONT_MONO, color=S.BG, size=12),
        customdata=[[_g(r[1]["operational_g"]), r[2]] for r in rows],
        hovertemplate="%{y}<br>E·I = %{customdata[0]} gCO₂e %{customdata[1]}<br>%{x:.1f} %<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        y=labels, x=em, orientation="h", name="Fabrication  M", marker_color=S.BASELINE,
        text=[f"{v:.0f} %" for v in em], textposition="inside", insidetextanchor="start",
        textfont=dict(family=S.FONT_MONO, color=S.BG, size=12),
        customdata=[[_g(r[1]["embodied_g"]), r[2]] for r in rows],
        hovertemplate="%{y}<br>M = %{customdata[0]} gCO₂e %{customdata[1]}<br>%{x:.1f} %<extra></extra>",
    ))
    for label, r in zip(labels, rows):
        fig.add_annotation(x=101, y=label, xanchor="left", showarrow=False,
                           text=f"<b>{_g(r[1]['sci_g'])}</b> gCO₂e {r[2]}",
                           font=dict(family=S.FONT_MONO, size=12, color=S.TEXT))
    S.style_fig(fig, height=230)
    fig.update_layout(barmode="stack", margin=dict(l=160, r=230, b=40))
    fig.update_xaxes(range=[0, 100], ticksuffix=" %", showgrid=False)
    fig.update_yaxes(autorange="reversed", tickfont=dict(family=S.FONT_UI, size=12, color=S.TEXT))
    S.show_fig(fig, "sci_decomposition")


def _simulator(sci: dict, energy: dict) -> None:
    S.section(
        "Simulateur carbon-aware",
        "Déplacez l'entraînement dans l'espace (réseau électrique) ou dans le temps (heure de lancement), "
        "ou gardez le laptop plus longtemps. L'énergie E et la durée restent celles mesurées ; "
        "seuls I et la durée de vie EL changent.",
    )
    tr = energy["training"]
    a = sci["assumptions"]
    loc = D.locations().set_index("country")
    prof = D.time_profile().set_index("hour")
    ref = sci["training"]["sci_g"]

    controls, result = st.columns([0.38, 0.62], gap="large")
    with controls:
        with st.container(border=True):
            country = st.segmented_control(
                "Réseau électrique", list(COUNTRIES), default="BEL", format_func=COUNTRIES.get,
                required=True, key="sim_country")
            hourly = st.toggle("Choisir l'heure de lancement", value=False, key="sim_hourly",
                               disabled=country != "BEL",
                               help="Profil horaire réel 2025 (Energy-Charts), disponible pour la Belgique.")
            hour = st.slider("Heure de lancement (Europe/Brussels)", 0, 23, 13, format="%d h",
                             key="sim_hour", disabled=not (hourly and country == "BEL"))
            lifetime = st.slider("Durée de vie du laptop", 2, 7, int(a["lifetime_years"]), format="%d ans",
                                 key="sim_lifetime")
            if country != "BEL":
                S.html(f'<p class="ra-stat-note">Profil horaire disponible pour la Belgique seulement : '
                       f'{COUNTRIES[country]} utilise sa moyenne annuelle.</p>')

    use_hour = hourly and country == "BEL"
    intensity = float(prof.loc[hour, "mean_intensity"]) if use_hour else float(loc.loc[country, "intensity"])
    sim = D.training_sci(tr["energy_kwh_per_loop"], tr["duration_s_per_loop"], intensity,
                         lifetime, a["embodied_kg"], a["resource_share"])
    change = 100 * (sim["sci_g"] / ref - 1)
    source = f"{hour} h, moyenne 2025 (Energy-Charts)" if use_hour else "moyenne annuelle (codecarbon)"

    with result:
        S.stat_row([
            ("SCI simulé", f"{sim['sci_g']:.4f} g", "gCO₂e par run d'entraînement"),
            ("Vs référence", S.delta(change, ".1f", "down", " %"),
             f"réf. {ref:.4f} g · BEL, {a['lifetime_years']} ans"),
            ("Intensité I", f"{intensity:.0f} g/kWh", source),
            ("Part fabrication", f"{100 * sim['embodied_g'] / sim['sci_g']:.0f} %",
             f"M = {sim['embodied_g']:.4f} g"),
        ])

        # 24-hour Belgian curve at the chosen lifetime; the selected hour is marked.
        curve = [D.training_sci(tr["energy_kwh_per_loop"], tr["duration_s_per_loop"], i, lifetime,
                                a["embodied_kg"], a["resource_share"])["sci_g"] for i in prof["mean_intensity"]]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=prof.index, y=curve, mode="lines", line=dict(color=S.WARN, width=2, shape="spline"),
            name="Belgique, heure par heure", customdata=prof["mean_intensity"],
            hovertemplate="%{x} h<br>SCI = %{y:.4f} g<br>I = %{customdata:.0f} g/kWh<extra></extra>",
        ))
        embodied_floor = sim["embodied_g"]
        fig.add_hline(y=embodied_floor, line=dict(color=S.BASELINE, width=1, dash="dot"),
                      annotation_text="plancher M (fabrication)", annotation_position="bottom right",
                      annotation_font=dict(color=S.MUTED, size=11))
        if use_hour:
            fig.add_trace(go.Scatter(x=[hour], y=[sim["sci_g"]], mode="markers", name="Heure choisie",
                                     marker=dict(size=10, color=S.TEXT, line=dict(color=S.BG, width=2)),
                                     hovertemplate="%{x} h · %{y:.4f} g<extra></extra>"))
        S.style_fig(fig, height=290)
        fig.update_xaxes(dtick=3, ticksuffix=" h", range=[-0.3, 23.3])
        fig.update_yaxes(title_text="gCO₂e / run", rangemode="tozero", tickformat=".3f")
        S.show_fig(fig, "sim_curve")

    # Every grid in the artifact, recomputed at the chosen lifetime, split into E·I and M.
    grid = D.locations().sort_values("intensity")
    parts = [D.training_sci(tr["energy_kwh_per_loop"], tr["duration_s_per_loop"], i, lifetime,
                            a["embodied_kg"], a["resource_share"]) for i in grid["intensity"]]
    names = [ALL_NAMES.get(c, c) for c in grid["country"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=names, y=[p["embodied_g"] for p in parts], name="Fabrication  M",
                         marker_color=S.BASELINE, hovertemplate="%{x}<br>M = %{y:.4f} g<extra></extra>"))
    fig.add_trace(go.Bar(
        x=names, y=[p["operational_g"] for p in parts], name="Électricité  E·I",
        marker_color=[S.TEXT if c == country else S.WARN for c in grid["country"]],
        customdata=grid["intensity"],
        hovertemplate="%{x}<br>E·I = %{y:.4f} g<br>I = %{customdata:.0f} g/kWh<extra></extra>"))
    S.style_fig(fig, height=320)
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title_text="gCO₂e / run", tickformat=".3f")
    S.show_fig(fig, "sim_countries")

    ts = D.carbon_aware()["time_shift"]
    S.note(
        f"<strong>Compromis.</strong> Un ordonnanceur qui peut attendre jusqu'à {ts['window_hours']} h et choisit "
        f"l'heure la plus propre réduit le SCI de {ts['reduction_pct']:.1f} %, au prix de "
        f"{ts['mean_wait_hours']:.1f} h d'attente moyenne (prévision parfaite : borne haute). "
        "Changer de pays gagne plus, mais la fabrication fixe un plancher que ni l'heure ni le réseau "
        "ne font baisser ; seule une durée de vie plus longue le réduit. Un déplacement réel ajouterait "
        "aussi transfert de données, latence et contraintes RGPD."
    )


def render(ctx: dict) -> None:
    S.header(
        "Étapes 1 & 2 · Performance & Green AI",
        "Ce que coûte le classifieur, en accuracy et en carbone",
        "SCI = ((E · I) + M) / R, selon la spécification ISO/IEC 21031 de la Green Software Foundation. "
        "E est mesuré par codecarbon sur le laptop de développement (Intel i3-1115G4), I est l'intensité "
        "du réseau belge, M la part de fabrication du laptop consommée pendant le calcul.",
    )
    _performance()
    sci, energy = D.sci(), D.energy()
    if not (sci and energy and D.locations() is not None and D.time_profile() is not None):
        S.html(S.empty_state(
            "Pas encore de mesures carbone",
            "Les assets de l'étape 2 n'ont pas été matérialisés.",
            "dagster asset materialize -m src.definitions --select sci_energy,sci_scores,"
            "grid_intensity_hourly,carbon_aware_simulation"))
        return
    _decomposition(sci, energy)
    _simulator(sci, energy)
