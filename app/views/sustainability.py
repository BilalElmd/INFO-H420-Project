"""Steps 1 & 2: test performance of the classifier, then its Software Carbon Intensity.

SCI = ((E · I) + M) / R. The simulator recomputes it live with the same formula as the
pipeline (data_loader.training_sci): E and the run duration are the measured values,
only I (where / when) and the hardware lifetime EL change.
"""
import plotly.graph_objects as go
import streamlit as st

import data_loader as D
import styles as S

COUNTRIES = {"BEL": "Belgium", "FRA": "France", "NOR": "Norway", "DEU": "Germany", "POL": "Poland"}
ALL_NAMES = COUNTRIES | {"SWE": "Sweden", "NLD": "Netherlands", "IRL": "Ireland", "ESP": "Spain"}


def _g(x: float) -> str:
    """Grams with enough significant digits for both 0.08 g and 0.00007 g."""
    return f"{x:.4f}" if x >= 0.001 else f"{x:.2e}"


def _kpis(base: dict, sci: dict | None, carbon: dict | None) -> None:
    cards = [
        S.kpi_card("Test accuracy", f"{base['accuracy']:.3f}", "",
                   desc=f"Majority class: {base['majority_class_accuracy']:.3f}"),
        S.kpi_card("F1 · >50K", f"{base['f1']:.3f}", "",
                   desc=f"ROC AUC {base['roc_auc']:.3f}"),
    ]
    if sci and carbon:
        tr, ts = sci["training"], carbon["time_shift"]
        cards += [
            S.kpi_card("Training SCI", f"{tr['sci_g']:.3f}", "gCO₂e / run",
                       desc=f"{S.pct(tr['embodied_g'] / tr['sci_g'], 0)} embodied"),
            S.kpi_card("Carbon-aware shift",
                       f'<span style="color:{S.GOOD}">{-ts["reduction_pct"]:.1f}</span>', "% SCI",
                       desc=f"Avg. wait {ts['mean_wait_hours']:.1f} h within a {ts['window_hours']} h window"),
        ]
    S.card_grid(cards)


def _decomposition(sci: dict) -> None:
    S.section("SCI breakdown", "Share of electricity (E·I) vs manufacturing (M); absolute score on the right.")
    rows = [("Training · provider", sci["training"], "per run"),
            ("Inference · consumer", sci["inference"], "per 1,000 predictions")]
    labels = [r[0] for r in rows]
    op = [100 * r[1]["operational_g"] / r[1]["sci_g"] for r in rows]
    em = [100 - o for o in op]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=labels, x=op, orientation="h", name="Electricity  E·I", marker_color=S.WARN,
        text=[f"{v:.0f}%" for v in op], textposition="inside", insidetextanchor="start",
        textfont=dict(family=S.FONT_MONO, color=S.BG, size=12),
        customdata=[[_g(r[1]["operational_g"]), r[2]] for r in rows],
        hovertemplate="%{y}<br>E·I = %{customdata[0]} gCO₂e %{customdata[1]}<br>%{x:.1f}%<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        y=labels, x=em, orientation="h", name="Manufacturing  M", marker_color=S.BASELINE,
        text=[f"{v:.0f}%" for v in em], textposition="inside", insidetextanchor="start",
        textfont=dict(family=S.FONT_MONO, color=S.BG, size=12),
        customdata=[[_g(r[1]["embodied_g"]), r[2]] for r in rows],
        hovertemplate="%{y}<br>M = %{customdata[0]} gCO₂e %{customdata[1]}<br>%{x:.1f}%<extra></extra>",
    ))
    for label, r in zip(labels, rows):
        fig.add_annotation(x=101, y=label, xanchor="left", showarrow=False,
                           text=f"<b>{_g(r[1]['sci_g'])}</b> gCO₂e {r[2]}",
                           font=dict(family=S.FONT_MONO, size=12, color=S.TEXT))
    S.style_fig(fig, height=230)
    fig.update_layout(barmode="stack", margin=dict(l=160, r=250, b=40))
    fig.update_xaxes(range=[0, 100], ticksuffix="%", showgrid=False)
    fig.update_yaxes(autorange="reversed", tickfont=dict(family=S.FONT_UI, size=12, color=S.TEXT))
    S.show_fig(fig, "sci_decomposition")


def _simulator(sci: dict, energy: dict) -> None:
    S.section("Carbon-aware simulator", "Measured E and duration; only grid intensity I and laptop lifetime change.")
    tr = energy["training"]
    a = sci["assumptions"]
    loc = D.locations().set_index("country")
    prof = D.time_profile().set_index("hour")
    ref = sci["training"]["sci_g"]

    controls, result = st.columns([0.36, 0.64], gap="large")
    with controls:
        with st.container(border=True):
            country = st.segmented_control(
                "Power grid", list(COUNTRIES), default="BEL", format_func=COUNTRIES.get,
                required=True, key="sim_country")
            hourly = st.toggle("Pick the start hour", value=False, key="sim_hourly",
                               disabled=country != "BEL",
                               help="Real 2025 hourly profile (Energy-Charts), Belgium only.")
            hour = st.slider("Start hour (Europe/Brussels)", 0, 23, 13, format="%d h",
                             key="sim_hour", disabled=not (hourly and country == "BEL"))
            lifetime = st.slider("Laptop lifetime", 2, 7, int(a["lifetime_years"]), format="%d years",
                                 key="sim_lifetime")

    use_hour = hourly and country == "BEL"
    intensity = float(prof.loc[hour, "mean_intensity"]) if use_hour else float(loc.loc[country, "intensity"])
    sim = D.training_sci(tr["energy_kwh_per_loop"], tr["duration_s_per_loop"], intensity,
                         lifetime, a["embodied_kg"], a["resource_share"])
    change = 100 * (sim["sci_g"] / ref - 1)
    source = f"{hour}:00, 2025 average" if use_hour else "yearly average"

    with result:
        S.stat_row([
            ("Simulated SCI", f"{sim['sci_g']:.4f} g", "gCO₂e per training run"),
            ("Vs reference", S.delta(change, ".1f", "down", "%"), f"BEL, {a['lifetime_years']} years"),
            ("Intensity I", f"{intensity:.0f} g/kWh", source),
            ("Embodied share", S.pct(sim["embodied_g"] / sim["sci_g"], 0), f"M = {sim['embodied_g']:.4f} g"),
        ], min_width=120)
        # 24-hour Belgian curve at the chosen lifetime; the selected hour is marked.
        curve = [D.training_sci(tr["energy_kwh_per_loop"], tr["duration_s_per_loop"], i, lifetime,
                                a["embodied_kg"], a["resource_share"])["sci_g"] for i in prof["mean_intensity"]]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=prof.index, y=curve, mode="lines", line=dict(color=S.WARN, width=2, shape="spline"),
            name="Belgium, hour by hour", customdata=prof["mean_intensity"],
            hovertemplate="%{x}:00<br>SCI = %{y:.4f} g<br>I = %{customdata:.0f} g/kWh<extra></extra>",
        ))
        fig.add_hline(y=sim["embodied_g"], line=dict(color=S.BASELINE, width=1, dash="dot"),
                      annotation_text="embodied floor M", annotation_position="bottom right",
                      annotation_font=dict(color=S.MUTED, size=11))
        if use_hour:
            fig.add_trace(go.Scatter(x=[hour], y=[sim["sci_g"]], mode="markers", name="Selected hour",
                                     marker=dict(size=10, color=S.TEXT, line=dict(color=S.BG, width=2)),
                                     hovertemplate="%{x}:00 · %{y:.4f} g<extra></extra>"))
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
    fig.add_trace(go.Bar(x=names, y=[p["embodied_g"] for p in parts], name="Manufacturing  M",
                         marker_color=S.BASELINE, hovertemplate="%{x}<br>M = %{y:.4f} g<extra></extra>"))
    fig.add_trace(go.Bar(
        x=names, y=[p["operational_g"] for p in parts], name="Electricity  E·I",
        marker_color=[S.TEXT if c == country else S.WARN for c in grid["country"]],
        customdata=grid["intensity"],
        hovertemplate="%{x}<br>E·I = %{y:.4f} g<br>I = %{customdata:.0f} g/kWh<extra></extra>"))
    S.style_fig(fig, height=320)
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title_text="gCO₂e / run", tickformat=".3f")
    S.show_fig(fig, "sim_countries")


def _details(base: dict, sci: dict | None, energy: dict | None) -> None:
    S.section("Details")
    cm = base["confusion_matrix"]
    rows = [
        ["Balanced accuracy", f"{base['balanced_accuracy']:.3f}", "mean recall over both classes"],
        ["Precision", f"{base['precision']:.3f}", f"{S.num(cm['fp'])} false positives"],
        ["Recall", f"{base['recall']:.3f}", f"{S.num(cm['fn'])} high incomes missed"],
        ["Test set", S.num(base["n"]), "people, threshold 0.5"],
    ]
    if sci and energy:
        tr, inf, a = energy["training"], energy["inference"], sci["assumptions"]
        per_1k = inf["energy_kwh_per_loop"] / (inf["predictions_per_loop"] / 1000) * 1e6
        rows += [
            ["Energy / training run", f"{tr['energy_kwh_per_loop'] * 1000:.3f} Wh",
             f"{tr['duration_s_per_loop']:.1f} s, mean of {tr['loops']} runs"],
            ["Energy / 1,000 predictions", f"{per_1k:.1f} mWh", f"{S.num(inf['predictions_per_loop'])} per pass"],
            ["Grid intensity I", f"{a['I_g_per_kwh']:.1f} g/kWh", f"{a['country']}, yearly average"],
            ["Embodied TE", f"{a['embodied_kg']} kgCO₂e", f"{a['lifetime_years']}-year lifetime"],
        ]
    S.table([("Metric", False), ("Value", True), ("Note", False)], rows)


def render(ctx: dict) -> None:
    S.header("Steps 1 & 2", "Performance & Green AI", "SCI = ((E · I) + M) / R, measured with codecarbon.")
    base = D.baseline_metrics()
    if not base:
        S.html(S.empty_state("No test metrics yet", "Step 1 has not been materialised.",
                             "dagster asset materialize -m src.definitions --select baseline_test_metrics"))
        return
    sci, energy = D.sci(), D.energy()
    has_carbon = sci and energy and D.locations() is not None and D.time_profile() is not None
    _kpis(base, sci, D.carbon_aware())
    if has_carbon:
        _decomposition(sci)
        _simulator(sci, energy)
    else:
        S.html(S.empty_state(
            "No carbon measurements yet", "Step 2 assets have not been materialised.",
            "dagster asset materialize -m src.definitions --select sci_energy,sci_scores,"
            "grid_intensity_hourly,carbon_aware_simulation"))
    _details(base, sci, energy)
