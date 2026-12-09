"""Step 7 (UI) -- Responsible AI audit cockpit. Reads artifacts only, never retrains.

Run from the repo root:   streamlit run app/streamlit_app.py

Layout:
    styles.py        design tokens, CSS, Plotly theme, HTML components
    data_loader.py   cached readers of artifacts/ (+ the SCI formula for the simulator)
    views/*.py       one module per tab, each with render(ctx)

The sidebar holds the global controls; their values travel to every view in `ctx`.
"""
import streamlit as st

st.set_page_config(page_title="Audit Responsible AI · Adult", page_icon="◆", layout="wide",
                   initial_sidebar_state="expanded")

import data_loader as D  # noqa: E402  (set_page_config must run first)
import styles as S  # noqa: E402
from views import fairness, lab, overview, privacy, sustainability  # noqa: E402


def sidebar() -> dict:
    with st.sidebar:
        S.html('<p class="ra-overline">INFO-H420</p>'
               '<p style="color:var(--text);font-weight:600;font-size:1.05rem;margin:0 0 1.25rem 0;">'
               'Audit Responsible AI</p>')
        grid = D.epsilons()
        default = min(grid, key=lambda e: abs(e - 1.1))   # ln 3, the course's example budget
        eps = st.select_slider("Budget ε du private classifier", options=grid, value=default,
                               format_func=D.eps_label, key="global_eps",
                               help="Budget par attribut (âge, sexe). Petit ε = plus de bruit, plus de protection.")
        test_data = st.segmented_control(
            "Test du private classifier", ["private", "real"], default="private", required=True,
            format_func={"private": "Données privées", "real": "Données réelles"}.get, key="global_test",
            help="Données privées : ce que verrait l'analyste. Réelles : vue d'un auditeur.")

        counts, splits, base = D.age_sex_counts(), D.split_summary(), D.baseline_metrics()
        if counts is not None and splits is not None:
            total = int(counts["n"].sum())
            positive = float((counts["n"] * counts["positive_rate"]).sum() / total)
            rows = [("Personnes", f"{total:,}".replace(",", " ")), ("Revenu >50K", f"{100 * positive:.1f} %")]
            rows += [(f"Split {r.split}", f"{r.rows:,}".replace(",", " ")) for r in splits.itertuples()]
            rows += [(r.group, f"{r.n:,}".replace(",", " ")) for r in counts.itertuples()]
            S.html('<div class="ra-side-block"><p class="ra-overline">Jeu de données Adult (UCI)</p>'
                   + "".join(f'<div class="ra-side-row"><span>{k}</span><span>{v}</span></div>' for k, v in rows)
                   + "</div>")

        status = D.step_status()
        S.html('<div class="ra-side-block"><p class="ra-overline">Pipeline</p>' + "".join(
            f'<div class="ra-side-row"><span>{s["step"]} · {s["name"]}</span>'
            f'<span style="color:{S.GOOD if s["done"] else S.MUTED}">{"fait" if s["done"] else "à venir"}</span></div>'
            for s in status) + "</div>")
        if base is None:
            S.html('<p class="ra-stat-note">Lancez le pipeline Dagster pour produire les artefacts.</p>')
    return {"eps": eps, "test_data": test_data}


S.inject_css()
ctx = sidebar()
tabs = st.tabs(["Vue d'ensemble", "Performance & Green AI", "Équité", "Privacy & LDP", "Audit & XAI"])
for tab, view in zip(tabs, [overview, sustainability, fairness, privacy, lab]):
    with tab:
        view.render(ctx)
