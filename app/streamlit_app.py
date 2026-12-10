"""Step 7 (UI) -- Responsible AI audit dashboard. Reads artifacts only, never retrains.

Run from the repo root:   streamlit run app/streamlit_app.py

Layout:
    styles.py        design tokens (dark + light theme), CSS, Plotly theme, HTML components
    data_loader.py   cached readers of artifacts/ (+ the SCI formula for the simulator)
    views/*.py       one module per page, each with render(ctx)

Navigation: one page per project step (1 to 8), in the order of the brief. st.navigation
registers the pages but is hidden (position="hidden"), and the sidebar draws its own
st.page_link list, so the brand sits above the links and the theme switch below them.

Theme: kept in st.session_state["theme"]. Every run calls S.use_theme() before anything is
drawn, so CSS, Plotly figures and inline colours all read the same tokens.
"""
import sys
from pathlib import Path

# Repo root on sys.path, so `from src import ...` works without `pip install -e .`
# (Streamlit Community Cloud only installs requirements.txt).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Responsible AI audit · Adult", page_icon="◆", layout="wide",
                   initial_sidebar_state="auto")  # open on desktop, collapsed on phones

import data_loader as D  # noqa: E402  (set_page_config must run first)
import styles as S  # noqa: E402

from views import classification, explainability, fairness, llm, privacy, privacy_fairness, sustainability, exploration

# Filled by sidebar() before the selected page runs; each page function reads it.
CTX: dict = {}


def _page(render, title: str, slug: str, default: bool = False) -> st.Page:
    # A named inner function (not a lambda): st.Page needs a callable, and url_path gives
    # each page its own URL (/privacy, /fairness, ...).
    def run() -> None:
        render(CTX)
    run.__name__ = f"page_{slug}"
    return st.Page(run, title=title, url_path=slug, default=default)


PAGES = [
    _page(classification.render, "1. Classification", "classification", default=True),
    _page(sustainability.render, "2. Sustainability", "sustainability"),
    _page(fairness.render, "3. Fairness", "fairness"),
    _page(privacy.render, "4. Privacy", "privacy"),
    _page(privacy_fairness.render, "5. Privacy and Fairness", "privacy-fairness"),
    _page(explainability.render, "6. Explainability", "explainability"),
    _page(llm.render, "7. Explainability and LLMs", "explainability-llm"),
    _page(exploration.render, "8. Free exploration", "free-exploration"),
]


def _toggle_theme() -> None:
    # on_click callback: runs before the rerun, so the new theme applies to the whole next run.
    st.session_state["theme"] = "light" if st.session_state["theme"] == "dark" else "dark"


def sidebar() -> dict:
    with st.sidebar:
        S.html('<p class="ra-overline">INFO-H420</p>'
               '<p class="ra-brand">Responsible AI audit</p>')
        for page in PAGES:
            st.page_link(page)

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
        if D.baseline_metrics() is None:
            S.html('<p class="ra-stat-note">Run the Dagster pipeline to produce the artifacts.</p>')

        light = st.session_state["theme"] == "light"
        st.button("Dark theme" if light else "Light theme", key="theme_switch", width="stretch",
                  icon=":material/dark_mode:" if light else ":material/light_mode:",
                  on_click=_toggle_theme)
    return {}


st.session_state.setdefault("theme", "dark")
S.use_theme(st.session_state["theme"])
S.inject_css()
nav = st.navigation(PAGES, position="hidden")
S.mark_current_page("" if nav is PAGES[0] else nav.url_path)
CTX.update(sidebar())
nav.run()
