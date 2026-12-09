"""Design tokens, global CSS, Plotly theme and small HTML components of the audit app.

Every colour, font and spacing value used by the views lives here, so a view never
contains a hex literal. Colour carries meaning, so each semantic colour has one job:

    GOOD  (emerald)  improvement, fairness gained
    WARN  (amber)    trade-off, privacy noise
    BAD   (coral)    high bias, degradation

Model series get fixed colours too (baseline neutral, fair = emerald, private = amber),
so a model looks the same in every chart of every tab.

Contrast was measured against the card surface #11141D: text 16.7:1, muted 6.0:1,
emerald 7.3:1, amber 8.6:1, coral 5.0:1 (all above WCAG 1.4.3's 4.5:1).
"""
from html import escape

import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------------------------------- tokens
BG = "#090B10"
SURFACE = "#11141D"
SURFACE_RAISED = "#161A25"
BORDER = "rgba(255, 255, 255, 0.08)"
BORDER_STRONG = "rgba(255, 255, 255, 0.14)"
GRID = "rgba(255, 255, 255, 0.06)"

TEXT = "#F3F4F6"
MUTED = "#8B949E"      # labels, secondary text (6.0:1 on SURFACE)
DECOR = "#4B5262"      # rules, inactive marks; never used for text

GOOD = "#10B981"
WARN = "#F59E0B"
BAD = "#F43F5E"

BASELINE = "#94A3B8"
MODEL_COLORS = {"Baseline": BASELINE, "Fair": GOOD, "Private": WARN}

FONT_UI = "'Plus Jakarta Sans', system-ui, sans-serif"
FONT_MONO = "'JetBrains Mono', ui-monospace, monospace"

# Sequential scale for count heatmaps: dark slate -> light slate. White text stays legible
# on every step, and no semantic colour is spent on plain magnitudes.
HEAT_SCALE = [[0.0, "#161A25"], [0.5, "#2E3546"], [1.0, "#56607A"]]

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


# --------------------------------------------------------------------------- global CSS
def inject_css() -> None:
    """Load the fonts and restyle Streamlit's chrome. Called once per run, first thing."""
    st.html(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {{
  --bg: {BG}; --surface: {SURFACE}; --surface-raised: {SURFACE_RAISED};
  --border: {BORDER}; --border-strong: {BORDER_STRONG};
  --text: {TEXT}; --muted: {MUTED}; --decor: {DECOR};
  --good: {GOOD}; --warn: {WARN}; --bad: {BAD};
  --font-ui: {FONT_UI}; --font-mono: {FONT_MONO};
  --radius: 12px; --radius-inner: 8px;
}}

html, body, [data-testid="stAppViewContainer"] {{
  background: var(--bg);
  -webkit-font-smoothing: antialiased; -moz-osx-font-smoothing: grayscale;
}}
html, body, button, input, textarea, select,
[data-testid="stAppViewContainer"], [data-testid="stSidebar"] {{
  font-family: var(--font-ui);
}}
code, pre, kbd {{ font-family: var(--font-mono); }}

/* Streamlit chrome: no hamburger, toolbar actions, decoration bar or footer. The header and
   the toolbar itself stay (transparent): since Streamlit 1.68 the toolbar holds the
   "Expand sidebar" button, and hiding it leaves no way to reopen a collapsed sidebar. */
#MainMenu, footer, [data-testid="stToolbarActions"], [data-testid="stMainMenu"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], [data-testid="stAppDeployButton"] {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: transparent; height: 2.5rem; }}

.block-container {{ padding-top: 2.5rem; padding-bottom: 4rem; max-width: 1320px; }}
[data-testid="stSidebar"] {{ border-inline-end: 1px solid var(--border); }}
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarContent"] {{ padding-top: 1.5rem; }}

/* Sidebar navigation (st.page_link): quiet rows, the current page gets a raised surface
   and a thin left rule instead of Streamlit's default highlight. */
[data-testid="stSidebar"] [data-testid="stPageLink"] a {{
  border-radius: var(--radius-inner); padding: 0.4rem 0.7rem; margin: 0 0 2px 0;
  border-inline-start: 2px solid transparent; transition: background 150ms ease-out;
}}
[data-testid="stSidebar"] [data-testid="stPageLink"] a p {{ color: var(--muted); font-size: 0.88rem; font-weight: 500; }}
[data-testid="stSidebar"] [data-testid="stPageLink"] a:hover {{ background: var(--surface); }}
[data-testid="stSidebar"] [data-testid="stPageLink"] a:hover p {{ color: var(--text); }}
[data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-current="page"],
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"] {{
  background: var(--surface-raised); border-inline-start-color: var(--text);
}}
[data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-current="page"] p {{ color: var(--text); font-weight: 600; }}
[data-testid="stSidebar"] [data-testid="stExpander"] details {{ border-color: var(--border); background: transparent; }}
[data-testid="stSidebar"] [data-testid="stExpander"] summary p {{ color: var(--muted); font-size: 0.8rem; font-weight: 500; }}
a:focus-visible, button:focus-visible, [role="radio"]:focus-visible {{
  outline: 2px solid var(--text); outline-offset: 3px; border-radius: 4px;
}}

/* Widget labels read as labels, not as body text. Sentence case on purpose: labels carry
   symbols such as ε, which uppercase would turn into a Latin-looking "Ε". */
[data-testid="stWidgetLabel"] p {{
  color: var(--muted); font-size: 0.8rem; font-weight: 500;
}}

/* Native dataframe sits on a card surface. */
[data-testid="stDataFrame"] {{ border: 1px solid var(--border); border-radius: var(--radius-inner); }}

/* ---------------------------------------------------------------- custom components */
.ra-overline {{
  color: var(--muted); font-size: 0.75rem; font-weight: 600; letter-spacing: 0.08em;
  text-transform: uppercase; margin: 0 0 0.5rem 0;
}}
.ra-title {{
  color: var(--text); font-size: 2rem; font-weight: 600; line-height: 1.15;
  letter-spacing: -0.02em; margin: 0; text-wrap: balance;
}}
.ra-lede {{
  color: var(--muted); font-size: 0.98rem; line-height: 1.6; max-width: 68ch;
  margin: 0.75rem 0 0 0; text-wrap: pretty;
}}
.ra-header {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 1.5rem;
  flex-wrap: wrap; margin-bottom: 2rem; }}
.ra-header > div {{ flex: 1 1 32rem; min-width: 0; }}

.ra-badge {{
  display: inline-flex; align-items: center; gap: 0.5rem; white-space: nowrap;
  padding: 0.35rem 0.75rem; border: 1px solid var(--border-strong); border-radius: 999px;
  color: var(--text); font-size: 0.8rem; font-weight: 500; background: var(--surface);
}}
.ra-dot {{ width: 7px; height: 7px; border-radius: 50%; flex: none; }}
.ra-mono {{ font-family: var(--font-mono); font-variant-numeric: tabular-nums; }}

.ra-section {{ margin: 2.75rem 0 1.25rem 0; }}
.ra-section h3 {{
  color: var(--text); font-size: 1.15rem; font-weight: 600; letter-spacing: -0.01em;
  line-height: 1.3; margin: 0;
}}
.ra-section p {{ color: var(--muted); font-size: 0.9rem; line-height: 1.55; margin: 0.4rem 0 0 0;
  max-width: 75ch; text-wrap: pretty; }}

.ra-card {{
  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 1.15rem 1.25rem 1.05rem; height: 100%; min-height: 138px;
  display: flex; flex-direction: column; gap: 0.6rem;
}}
.ra-card-label {{ color: var(--muted); font-size: 0.8rem; font-weight: 500; }}
.ra-card-value {{ color: var(--text); font-family: var(--font-mono); font-variant-numeric: tabular-nums;
  font-size: clamp(1.25rem, 1.6vw, 1.6rem); font-weight: 500; line-height: 1.15; letter-spacing: -0.02em; }}
.ra-arrow {{ color: var(--muted); font-weight: 400; margin: 0 0.15em; }}
/* inline-block: in a narrow card the unit drops under the number instead of overflowing. */
.ra-card-unit {{ display: inline-block; color: var(--muted); font-size: 0.85rem; font-weight: 400;
  margin-inline-start: 0.35rem; letter-spacing: 0; }}
.ra-card-desc {{ color: var(--muted); font-size: 0.82rem; line-height: 1.5; margin-top: auto; }}
/* Deltas may wrap between words; numbers use narrow no-break spaces so they never split. */
.ra-delta {{ display: inline-block; font-family: var(--font-mono); font-variant-numeric: tabular-nums;
  font-size: 0.82rem; font-weight: 500; }}

.ra-trio {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.5rem; }}
.ra-trio-item {{ display: flex; flex-direction: column; gap: 0.2rem; min-width: 0; }}
.ra-trio-key {{ display: flex; align-items: center; gap: 0.4rem; color: var(--muted); font-size: 0.72rem;
  font-weight: 500; white-space: nowrap; }}
.ra-trio-val {{ color: var(--text); font-family: var(--font-mono); font-variant-numeric: tabular-nums;
  font-size: clamp(1rem, 1.25vw, 1.25rem); font-weight: 500; line-height: 1.15; }}

.ra-stat-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 1px;
  background: var(--border); border: 1px solid var(--border); border-radius: var(--radius); overflow: hidden; }}
.ra-stat {{ background: var(--surface); padding: 1rem 1.1rem; display: flex; flex-direction: column; gap: 0.35rem; }}
.ra-stat-label {{ color: var(--muted); font-size: 0.78rem; font-weight: 500; white-space: nowrap; }}
.ra-stat-value {{ color: var(--text); font-family: var(--font-mono); font-variant-numeric: tabular-nums;
  font-size: 1.15rem; font-weight: 500; }}
.ra-stat-note {{ color: var(--muted); font-size: 0.76rem; line-height: 1.4; }}

.ra-note {{ border-inline-start: 2px solid var(--decor); padding: 0.2rem 0 0.2rem 0.9rem;
  color: var(--muted); font-size: 0.86rem; line-height: 1.6; max-width: 80ch; margin: 0.75rem 0; }}
.ra-note strong {{ color: var(--text); font-weight: 600; }}

.ra-table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
.ra-table th {{ color: var(--muted); font-weight: 500; font-size: 0.74rem; letter-spacing: 0.04em;
  text-transform: uppercase; text-align: start; padding: 0.6rem 0.75rem; border-bottom: 1px solid var(--border); }}
.ra-table td {{ color: var(--text); padding: 0.6rem 0.75rem; border-bottom: 1px solid var(--border); }}
.ra-table td.num, .ra-table th.num {{ text-align: end; font-family: var(--font-mono); font-variant-numeric: tabular-nums; }}
.ra-table tr:last-child td {{ border-bottom: none; }}
.ra-table-wrap {{ background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 0.25rem 0.5rem; overflow-x: auto; }}

.ra-empty {{ background: var(--surface); border: 1px dashed var(--border-strong); border-radius: var(--radius);
  padding: 1.5rem; height: 100%; display: flex; flex-direction: column; gap: 0.6rem; }}
.ra-empty h4 {{ color: var(--text); font-size: 1rem; font-weight: 600; margin: 0; line-height: 1.3; }}
.ra-empty p {{ color: var(--muted); font-size: 0.86rem; line-height: 1.55; margin: 0; text-wrap: pretty; }}
.ra-empty code {{ color: var(--text); background: var(--surface-raised); border: 1px solid var(--border);
  border-radius: 6px; padding: 0.15rem 0.4rem; font-size: 0.78rem; overflow-wrap: anywhere; }}

.ra-side-block {{ border-top: 1px solid var(--border); padding-top: 1.1rem; margin-top: 1.1rem; }}
.ra-side-row {{ display: flex; justify-content: space-between; gap: 0.75rem; font-size: 0.82rem;
  padding: 0.28rem 0; color: var(--muted); }}
.ra-side-row span:last-child {{ color: var(--text); font-family: var(--font-mono);
  font-variant-numeric: tabular-nums; text-align: end; }}

.ra-takeaways {{ background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 1.1rem 1.25rem; margin-top: 2.5rem; }}
.ra-takeaways ul {{ list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 0.55rem; }}
.ra-takeaways li {{ display: flex; align-items: baseline; gap: 0.65rem; color: var(--text); font-size: 0.9rem;
  line-height: 1.5; }}
.ra-takeaways li .ra-dot {{ transform: translateY(-1px); }}
.ra-flip {{ color: var(--warn); font-weight: 600; }}

@media (prefers-reduced-motion: reduce) {{
  * {{ transition: none !important; animation: none !important; }}
}}
</style>
""")


# --------------------------------------------------------------------------- Plotly theme
def style_fig(fig: go.Figure, height: int = 360, legend: bool = True) -> go.Figure:
    """Transparent background, faint grid, dark hover labels, horizontal legend on top.

    Figures with subplot titles get extra top room so the legend sits above the titles.
    """
    has_titles = bool(fig.layout.annotations)
    top = (88 if has_titles else 48) if legend else (40 if has_titles else 16)
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_UI, size=12, color=MUTED),
        # Explicit room for tick labels: Plotly's automargin is unreliable for charts first drawn
        # inside a hidden tab (width 0) or before the web fonts load, and labels end up clipped.
        margin=dict(l=64, r=16, t=top, b=64),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.1 if has_titles else 1.02, xanchor="left", x=0,
                    bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT, size=12), title_text=""),
        hoverlabel=dict(bgcolor=SURFACE_RAISED, bordercolor=BORDER_STRONG,
                        font=dict(family=FONT_MONO, size=12, color=TEXT)),
        bargap=0.28,
        bargroupgap=0.08,
    )
    axis = dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=BORDER, tickcolor=BORDER,
                tickfont=dict(family=FONT_MONO, size=11, color=MUTED),
                title_font=dict(family=FONT_UI, size=12, color=MUTED))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    fig.update_annotations(font=dict(family=FONT_UI, size=12, color=MUTED))
    return fig


def show_fig(fig: go.Figure, key: str) -> None:
    """Render a Plotly figure with the app's config (no mode bar)."""
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, theme=None, key=key)


# --------------------------------------------------------------------------- HTML components
def html(markup: str) -> None:
    st.html(markup)


def header(overline: str, title: str, lede: str = "", badge: str = "", badge_color: str = GOOD) -> None:
    """Page title. Keep `lede` to one line, or leave it out: this is a dashboard, not a report."""
    badge_html = (f'<span class="ra-badge"><span class="ra-dot" style="background:{badge_color}"></span>'
                  f'{badge}</span>') if badge else ""
    lede_html = f'<p class="ra-lede">{lede}</p>' if lede else ""
    html(f"""
<div class="ra-header">
  <div>
    <p class="ra-overline">{escape(overline)}</p>
    <h1 class="ra-title">{escape(title)}</h1>
    {lede_html}
  </div>
  {badge_html}
</div>""")


def section(title: str, text: str = "") -> None:
    para = f"<p>{text}</p>" if text else ""
    html(f'<div class="ra-section"><h3>{escape(title)}</h3>{para}</div>')


def delta(value: float, fmt: str, good_when: str = "down", suffix: str = "", tol: float = 0.0) -> str:
    """Coloured, signed delta. good_when says which direction is an improvement.

    A value that rounds to zero at the displayed precision is neutral (no green "+0.0").
    `tol`: below this absolute size the delta is shown signed but grey (within noise).
    """
    digits = int(fmt.split(".")[-1].rstrip("f")) if "." in fmt else 0
    if round(value, digits) == 0:
        return f'<span class="ra-delta" style="color:{MUTED}">±{0:{fmt.lstrip("+")}}{suffix}</span>'
    if abs(value) < tol:
        return f'<span class="ra-delta" style="color:{MUTED}">{value:+{fmt}}{suffix}</span>'
    if (value < 0) == (good_when == "down"):
        color = GOOD
    else:
        color = BAD
    return f'<span class="ra-delta" style="color:{color}">{value:+{fmt}}{suffix}</span>'


def kpi_card(label: str, value: str, unit: str = "", delta_html: str = "", desc: str = "") -> str:
    unit_html = f'<span class="ra-card-unit">{escape(unit)}</span>' if unit else ""
    return f"""
<div class="ra-card">
  <span class="ra-card-label">{escape(label)}</span>
  <div class="ra-card-value">{value}{unit_html}</div>
  <div>{delta_html}</div>
  <div class="ra-card-desc">{desc}</div>
</div>"""


def trio_card(label: str, items: list[tuple[str, str, str]], delta_html: str = "", desc: str = "") -> str:
    """Card with three side-by-side values: items = [(name, value, colour), ...]."""
    cells = "".join(
        f'<div class="ra-trio-item"><span class="ra-trio-key"><span class="ra-dot" '
        f'style="background:{color}"></span>{escape(name)}</span>'
        f'<span class="ra-trio-val">{value}</span></div>'
        for name, value, color in items
    )
    return f"""
<div class="ra-card">
  <span class="ra-card-label">{escape(label)}</span>
  <div class="ra-trio">{cells}</div>
  <div>{delta_html}</div>
  <div class="ra-card-desc">{desc}</div>
</div>"""


def card_grid(cards: list[str]) -> None:
    """Lay cards out in equal Streamlit columns (they wrap on narrow screens)."""
    for col, card in zip(st.columns(len(cards), gap="small"), cards):
        with col:
            html(card)


def stat_row(stats: list[tuple[str, str, str]], min_width: int = 150) -> None:
    """A strip of small stats: [(label, value, note), ...]. Cells wrap below `min_width` px."""
    cells = "".join(
        f'<div class="ra-stat"><span class="ra-stat-label">{escape(label)}</span>'
        f'<span class="ra-stat-value">{value}</span>'
        f'<span class="ra-stat-note">{note}</span></div>'
        for label, value, note in stats
    )
    html(f'<div class="ra-stat-row" style="grid-template-columns:repeat(auto-fit, minmax({min_width}px, 1fr))">'
         f'{cells}</div>')


def note(text: str) -> None:
    html(f'<div class="ra-note">{text}</div>')


def table(columns: list[tuple[str, bool]], rows: list[list[str]]) -> None:
    """Static HTML table. columns = [(header, is_numeric), ...]; cells are pre-formatted."""
    head = "".join(f'<th class="{"num" if num else ""}">{escape(h)}</th>' for h, num in columns)
    body = "".join(
        "<tr>" + "".join(
            f'<td class="{"num" if columns[i][1] else ""}">{cell}</td>' for i, cell in enumerate(row)
        ) + "</tr>"
        for row in rows
    )
    html(f'<div class="ra-table-wrap"><table class="ra-table"><thead><tr>{head}</tr></thead>'
         f'<tbody>{body}</tbody></table></div>')


def empty_state(title: str, text: str, command: str = "") -> str:
    cmd = f"<p>To produce it: <code>{escape(command)}</code></p>" if command else ""
    return f'<div class="ra-empty"><h4>{escape(title)}</h4><p>{text}</p>{cmd}</div>'


def mono(text: str) -> str:
    return f'<span class="ra-mono">{text}</span>'


def takeaways(items: list[tuple[str, str]]) -> None:
    """Closing summary card: [(colour, one short sentence), ...]. Replaces st.info/st.success."""
    rows = "".join(f'<li><span class="ra-dot" style="background:{color}"></span><span>{text}</span></li>'
                   for color, text in items)
    html(f'<div class="ra-takeaways"><p class="ra-overline">Takeaways</p><ul>{rows}</ul></div>')


# --------------------------------------------------------------------------- number formats
# English conventions everywhere: comma thousands separator, no space before "%".
def num(x: float, digits: int = 0) -> str:
    return f"{x:,.{digits}f}"


def pct(fraction: float, digits: int = 1) -> str:
    return f"{100 * fraction:.{digits}f}%"
