"""Step 2: Software Carbon Intensity (SCI) of the step-1 classifier.

Same layout as the Privacy page: KPI row, then how SCI is measured (method), then results.

SCI = ((E · I) + M) / R. The simulator recomputes it live with the same formula as the
pipeline (data_loader.training_sci): E and the run duration are the measured values,
only I (where / when) and the hardware lifetime EL change.
"""
import plotly.graph_objects as go
import streamlit as st

import data_loader as D
import styles as S
from src import config as C

COUNTRIES = {"BEL": "Belgium", "FRA": "France", "NOR": "Norway", "DEU": "Germany", "POL": "Poland"}
ALL_NAMES = COUNTRIES | {"SWE": "Sweden", "NLD": "Netherlands", "IRL": "Ireland", "ESP": "Spain"}


def _g(x: float) -> str:
    """Grams with enough significant digits for both 0.08 g and 0.00007 g."""
    return f"{x:.4f}" if x >= 0.001 else f"{x:.2e}"


def _kpis(sci: dict, carbon: dict | None) -> None:
    tr, inf = sci["training"], sci["inference"]
    cards = [
        S.kpi_card("Training SCI", f"{tr['sci_g']:.3f}", "gCO₂e / run", desc="Provider side: one full training"),
        S.kpi_card("Inference SCI", _g(inf["sci_g"]), "gCO₂e", desc=f"Consumer side: per {S.num(C.INFERENCE_UNIT)} predictions"),
        S.kpi_card("Embodied share", S.pct(tr["embodied_g"] / tr["sci_g"], 0), "of training SCI",
                   desc="Manufacturing the laptop, not electricity"),
    ]
    if carbon:
        ts = carbon["time_shift"]
        cards.append(S.kpi_card("Carbon-aware shift",
                                f'<span style="color:{S.GOOD}">{-ts["reduction_pct"]:.1f}</span>', "% SCI",
                                desc=f"Avg. wait {ts['mean_wait_hours']:.1f} h within a {ts['window_hours']} h window"))
    S.card_grid(cards)


def _method(sci: dict, energy: dict) -> None:
    S.section("1 · How SCI is measured", "SCI = ((E · I) + M) / R, Green Software Foundation (ISO/IEC 21031).")
    a, tr = sci["assumptions"], energy["training"]
    # Pre-formatted here: Python < 3.12 forbids reusing the outer quote type inside an f-string.
    duration = S.mono(f"{tr['duration_s_per_loop']:.1f} s")
    intensity = S.mono(f"{a['I_g_per_kwh']:.1f}")
    embodied = S.mono(f"{a['embodied_kg']} kg")
    S.method([
        ("E · energy", f"codecarbon (offline, machine mode, 1 s sampling) around {S.mono(tr['loops'])} repeated "
                       f"runs, divided by {tr['loops']}: one run lasts {duration}, "
                       "too short to sample alone."),
        ("I · grid intensity", f"{intensity} gCO₂e/kWh, Belgian yearly average "
                               "(location-based, offsets excluded)."),
        ("M · embodied", f"Laptop footprint {embodied} (assumption), "
                         f"{S.mono(a['lifetime_years'])}-year lifetime, charged per second of use."),
        ("R · functional unit", f"Training: one full run, grid search included (provider). Inference: "
                                f"{S.mono(S.num(C.INFERENCE_UNIT))} predictions (consumer)."),
        ("Shifting", f"Time: start at the cleanest hour of the next {C.SHIFT_WINDOW_HOURS} h (2025 Belgian "
                     "hourly data, perfect forecast). Place: same E and M, another country's I."),
    ])


def _decomposition(sci: dict) -> None:
    S.section("2 · SCI breakdown", "Share of electricity (E·I) vs manufacturing (M); absolute score on the right.")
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
    S.section("3 · Carbon-aware simulator", "Measured E and duration; only grid intensity I and laptop lifetime change.")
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


def _impact_framework() -> None:
    """Section showing that the GSF Impact Framework reproduces our numbers (brief: use a GSF tool)."""
    S.section("4 · Computed with the GSF Impact Framework",
              "The brief asks for a Green Software Foundation tool: every scenario is also run through an IF manifest.")
    summary, check = D.if_summary(), D.if_check()
    if summary is None or check is None:
        S.html(S.empty_state(
            "Impact Framework not run yet", "Install it once with npm install, then materialise:",
            "dagster asset materialize -m src.definitions --select if_manifest,if_sci"))
        return

    S.method([
        ("Manifest", f"Python writes {S.mono('sci_manifest.yml')}: measured E and duration, "
                     "assumed M, the functional unit R and one component per scenario."),
        ("Pipeline", "IF builtin plugins only: Multiply (E·I) → Multiply + Divide (M) → Sum → Sci (÷ R)."),
        ("Scheduler", f"Choosing the cleanest hour of the next {C.SHIFT_WINDOW_HOURS} h stays in Python: "
                      "IF computes the SCI of that choice, it does not schedule."),
    ])
    n_ok = int((check["rel_diff"] <= C.IF_CHECK_RTOL).sum())
    S.stat_row([
        ("Values checked", f"{n_ok} / {len(check)}", "identical to the pandas assets"),
        ("Largest difference", f"{summary['cross_check_max_rel_diff']:.0e}", "relative (float rounding)"),
        ("IF training SCI", f"{summary['sci']['training']['sci_g']:.4f} g", "gCO₂e per run"),
        ("IF time shift", f"{-summary['time_shift']['reduction_pct']:.1f} %", "SCI, carbon-aware vs run now"),
    ], min_width=120)

    # A few headline quantities side by side; the full list is in if_check.parquet.
    shown = {
        "training sci_g": "Training SCI (g / run)",
        "inference sci_g": f"Inference SCI (g / {S.num(C.INFERENCE_UNIT)} pred.)",
        "sci_run_now_g": "Run now, mean SCI (g)",
        "sci_carbon_aware_g": "Carbon-aware, mean SCI (g)",
        "reduction_pct": "Time-shift reduction (%)",
        "location NOR": "Norway SCI (g / run)",
        "location POL": "Poland SCI (g / run)",
    }
    rows = [[label, _g(r["pandas"]), _g(r["impact_framework"]),
             "0" if r["rel_diff"] == 0 else f"{r['rel_diff']:.0e}"]
            for key, label in shown.items()
            for _, r in check[check["quantity"] == key].iterrows()]
    S.table([("Quantity", False), ("pandas", True), ("Impact Framework", True), ("Rel. diff", True)], rows)


def _details(sci: dict, energy: dict) -> None:
    S.section("5 · Measurement details")
    tr, inf, a = energy["training"], energy["inference"], sci["assumptions"]
    per_1k = inf["energy_kwh_per_loop"] / (inf["predictions_per_loop"] / 1000) * 1e6
    rows = [
        ["Energy / training run", f"{tr['energy_kwh_per_loop'] * 1000:.3f} Wh",
         f"{tr['duration_s_per_loop']:.1f} s, mean of {tr['loops']} runs"],
        ["Energy / 1,000 predictions", f"{per_1k:.1f} mWh", f"{S.num(inf['predictions_per_loop'])} per pass"],
        ["Grid intensity I", f"{a['I_g_per_kwh']:.1f} g/kWh", f"{a['country']}, yearly average"],
        ["Embodied TE", f"{a['embodied_kg']} kgCO₂e", f"{a['lifetime_years']}-year lifetime"],
        ["Training SCI", f"{sci['training']['sci_g']:.4f} g", f"E·I {_g(sci['training']['operational_g'])} + "
                                                             f"M {_g(sci['training']['embodied_g'])}"],
        ["Inference SCI", f"{_g(sci['inference']['sci_g'])} g", f"per {S.num(C.INFERENCE_UNIT)} predictions"],
    ]
    S.table([("Quantity", False), ("Value", True), ("Note", False)], rows)


def _takeaways(sci: dict, energy: dict, carbon: dict | None) -> None:
    tr, a = energy["training"], sci["assumptions"]
    ref = sci["training"]["sci_g"]
    loc = D.locations()
    change = {c: 100 * (D.training_sci(tr["energy_kwh_per_loop"], tr["duration_s_per_loop"], i, a["lifetime_years"],
                                       a["embodied_kg"], a["resource_share"])["sci_g"] / ref - 1)
              for c, i in zip(loc["country"], loc["intensity"])}
    worst, best = max(change, key=change.get), min(change, key=change.get)
    items = [(S.WARN, f"{S.pct(sci['training']['embodied_g'] / ref, 0)} of the training footprint is the laptop "
                      "itself: on a clean grid, using the hardware longer matters more than when you run.")]
    if carbon:
        items.append((S.GOOD, f"Waiting for the cleanest hour cuts SCI by {carbon['time_shift']['reduction_pct']:.1f}% "
                              f"at the cost of a {carbon['time_shift']['mean_wait_hours']:.1f} h average delay."))
    items.append((S.BAD, f"Location matters more: from {change[worst]:+.0f}% ({ALL_NAMES.get(worst, worst)}) to "
                         f"{change[best]:+.0f}% ({ALL_NAMES.get(best, best)}), never below the embodied floor."))
    S.takeaways(items)


def render(ctx: dict) -> None:
    S.header("Step 2", "Sustainability", "Carbon footprint of training and using the step-1 classifier.")
    sci, energy = D.sci(), D.energy()
    if not (sci and energy and D.locations() is not None and D.time_profile() is not None):
        S.html(S.empty_state(
            "No carbon measurements yet", "Step 2 assets have not been materialised.",
            "dagster asset materialize -m src.definitions --select sci_energy,sci_scores,"
            "grid_intensity_hourly,carbon_aware_simulation"))
        return
    carbon = D.carbon_aware()
    _kpis(sci, carbon)
    _method(sci, energy)
    _decomposition(sci)
    _simulator(sci, energy)
    _impact_framework()
    _details(sci, energy)
    _takeaways(sci, energy, carbon)
