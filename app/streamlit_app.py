"""Step 7 (UI) -- Responsible AI audit dashboard. Reads artifacts only, never retrains.

Run from the repo root:   streamlit run app/streamlit_app.py

Layout:
    styles.py        design tokens, CSS, Plotly theme, HTML components
    data_loader.py   cached readers of artifacts/ (+ the SCI formula for the simulator)
    views/*.py       one module per page, each with render(ctx)

Navigation: st.navigation registers the pages but is hidden (position="hidden"), and the
sidebar draws its own st.page_link list. That lets us put the brand above the links and the
global controls (ε, private/real test data) right under them, on every page. The controls
are read *before* the page runs, so their values reach every view through `ctx`.
"""
import streamlit as st

st.set_page_config(page_title="Responsible AI audit · Adult", page_icon="◆", layout="wide",
                   initial_sidebar_state="auto")  # open on desktop, collapsed on phones

import data_loader as D  # noqa: E402  (set_page_config must run first)
import styles as S  # noqa: E402
from views import fairness, lab, overview, privacy, sustainability  # noqa: E402

# Filled by sidebar() before the selected page runs; each page function reads it.
CTX: dict = {}


def _page(view, title: str, slug: str, default: bool = False) -> st.Page:
    # A named inner function (not a lambda): st.Page needs a callable, and url_path gives
    # each page its own URL (/privacy, /fairness, ...).
    def run() -> None:
        view.render(CTX)
    run.__name__ = f"page_{slug}"
    return st.Page(run, title=title, url_path=slug, default=default)


PAGES = [
    _page(overview, "Overview", "overview", default=True),
    _page(sustainability, "Performance & Green AI", "performance"),
    _page(fairness, "Fairness", "fairness"),
    _page(privacy, "Privacy & LDP", "privacy"),
    _page(lab, "Audit & XAI", "lab"),
]


def sidebar() -> dict:
    with st.sidebar:
        S.html('<p class="ra-overline">INFO-H420</p>'
               '<p style="color:var(--text);font-weight:600;font-size:1.05rem;margin:0 0 1rem 0;">'
               'Responsible AI audit</p>')
        for page in PAGES:
            st.page_link(page)

        S.html('<div class="ra-side-block" style="margin-bottom:0.25rem"><p class="ra-overline">Controls</p></div>')
        grid = D.epsilons()
        default = min(grid, key=lambda e: abs(e - 1.1))   # ln 3, the course's example budget
        eps = st.select_slider("Privacy budget ε", options=grid, value=default,
                               format_func=D.eps_label, key="global_eps",
                               help="Per attribute (age, sex). Smaller ε = more noise = stronger protection.")
        test_data = st.segmented_control(
            "Private classifier tested on", ["private", "real"], default="private", required=True,
            format_func={"private": "Private data", "real": "Real data"}.get, key="global_test",
            help="Private: what an analyst would see. Real: true age and sex (auditor view).")

        counts, splits = D.age_sex_counts(), D.split_summary()
        if counts is not None and splits is not None:
            total = int(counts["n"].sum())
            positive = float((counts["n"] * counts["positive_rate"]).sum() / total)
            rows = [("People", S.num(total)), ("Income >50K", S.pct(positive))]
            rows += [(f"{r.split.capitalize()} split", S.num(r.rows)) for r in splits.itertuples()]
            rows += [(r.group.capitalize(), S.num(r.n)) for r in counts.itertuples()]
            with st.expander("Adult dataset (UCI)"):
                S.html("".join(f'<div class="ra-side-row"><span>{k}</span><span>{v}</span></div>'
                               for k, v in rows))

        status = D.step_status()
        done = sum(s["done"] for s in status)
        with st.expander(f"Pipeline · {done}/{len(status)} steps"):
            S.html("".join(
                f'<div class="ra-side-row"><span>{s["step"]} · {s["name"]}</span>'
                f'<span style="color:{S.GOOD if s["done"] else S.MUTED}">{"done" if s["done"] else "pending"}</span></div>'
                for s in status))
        if D.baseline_metrics() is None:
            S.html('<p class="ra-stat-note">Run the Dagster pipeline to produce the artifacts.</p>')
    return {"eps": eps, "test_data": test_data}


S.inject_css()
nav = st.navigation(PAGES, position="hidden")
CTX.update(sidebar())
nav.run()
