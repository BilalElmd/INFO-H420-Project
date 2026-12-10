"""Step 7: explainability and LLMs -- a SHAP explanation rewritten in plain English by a local LLM.

The user picks a test person; the page shows the same explanation three ways:
    for a data scientist  SHAP bars (step 6 method, artifacts/llm/shap_test.parquet)
    for the LLM           the facts computed in Python (src/llm.py)
    for a person          a paragraph written live by the local LLM, checked against the facts,
                          next to a fixed template text (no LLM) as the safe reference

Assumption: Ollama runs locally with the model of src/config.py (see README). Nothing is
pre-generated; a text is generated on demand and kept in memory (st.cache_data) for this server.
"""
from html import escape

import plotly.graph_objects as go
import streamlit as st

import data_loader as D
import styles as S
from src import config as C
from src import llm as L

PROBLEMS = [("probability_misread", "probability given to the wrong side of $50K"),
            ("invented_numbers", "invented number"), ("invented_features", "invented factor"),
            ("wrong_direction", "factor with the wrong direction")]


@st.cache_data(show_spinner=False)
def _generate(system_prompt: str, user_prompt: str) -> tuple[str, float]:
    """Ask the local LLM once per prompt: choosing the same person again is instant.
    (The arguments are the cache key, so a change of prompt gives a new text.)"""
    return L.ask_llm([{"role": "system", "content": system_prompt},
                      {"role": "user", "content": user_prompt}])


def _shap_bars(facts: dict, person) -> None:
    """The contributions the text talks about + the rest grouped, as in a SHAP waterfall."""
    shown = [fa["feature"] for fa in facts["factors"]]
    rest = sum(float(person[f"shap_{f}"]) for f in C.FEATURES if f not in shown)
    # Two-line labels (value, then feature name) keep the left margin narrow enough for half a page.
    labels = [f"{fa['value']}<br><span style='font-size:10px'>{fa['name']}</span>" for fa in facts["factors"]]
    labels += [f"{len(C.FEATURES) - len(shown)} other<br><span style='font-size:10px'>features</span>"]
    values = [fa["shap"] for fa in facts["factors"]] + [rest]
    labels, values = labels[::-1], values[::-1]    # most important on top
    fig = go.Figure(go.Bar(
        y=labels, x=values, orientation="h",
        marker_color=[S.WARN if v > 0 else S.BASELINE for v in values],
        text=[f"{v:+.2f}" for v in values], textposition="outside",
        textfont=dict(family=S.FONT_MONO, size=11, color=S.TEXT),
        hovertemplate="%{y}<br>SHAP %{x:+.3f}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=S.DECOR, width=1))
    S.style_fig(fig, height=360, legend=False)
    # Explicit left room for the labels (Plotly's automargin is unreliable here, see styles.py).
    fig.update_layout(margin=dict(l=170, r=16, t=16, b=56))
    lim = max(abs(v) for v in values) * 1.6   # room for the value printed outside the bar
    fig.update_xaxes(title_text="SHAP (log-odds): > 0 towards >50K, < 0 towards ≤50K", range=[-lim, lim])
    S.show_fig(fig, f"llm_shap_{facts['row_id']}")


def _text_card(title: str, text: str, check: dict) -> None:
    """The text, then one chip per problem found by the checker (or a green 'faithful' chip)."""
    problems = [label for key, label in PROBLEMS if check[key]]
    if problems:
        chips = "".join(f'<span class="ra-chip" style="color:{S.BAD}">{escape(p)}</span>' for p in problems)
    else:
        chips = f'<span class="ra-chip" style="color:{S.GOOD}">faithful to the facts</span>'
    if check["missing_top3"]:
        chips += f'<span class="ra-chip" style="color:{S.WARN}">forgets {escape(check["missing_top3"])}</span>'
    S.html(f'<div class="ra-explain"><p class="ra-overline">{escape(title)}</p>{escape(text)}<br>{chips}</div>')


def _choose_person(shap_df):
    S.section("1 · Choose a person",
              "Start with the confident-but-wrong predictions of step 6, or pick anyone in the test set.")
    who = st.radio("People", ["Confident and wrong (step 6)", "All test people"], horizontal=True,
                   key="llm_who", label_visibility="collapsed")
    df = shap_df[shap_df["confident_wrong"]] if who.startswith("Confident") else shap_df
    df = df.sort_values("confidence", ascending=False)
    labels = {r.row_id: f"{r.row_id} · P(>50K) = {S.pct(r.proba)} · earns {'>50K' if r.y == 1 else '≤50K'}"
              for r in df.itertuples()}
    rid = st.selectbox(f"Person (row_id), {S.num(len(df))} people, most confident first",
                       list(labels), format_func=labels.get, key="llm_person")
    return shap_df[shap_df["row_id"] == rid].iloc[0]


def _explain(person) -> None:
    facts = L.explanation_facts(person)
    messages = L.build_messages(facts)
    S.section("2 · One explanation, three readers",
              "The same SHAP explanation for a data scientist, for the LLM and for a person.")
    left, right = st.columns([0.45, 0.55], gap="large")
    with left:
        S.html('<p class="ra-stat-note">For a data scientist: SHAP contributions (step 6).</p>')
        _shap_bars(facts, person)
        S.html(f'<div class="ra-explain"><p class="ra-overline">Facts given to the LLM (computed in Python)</p>'
               f'<pre class="ra-facts">{escape(L.facts_text(facts))}</pre></div>')
    with right:
        S.html('<p class="ra-stat-note">For a person: the same facts in words.</p>')
        # Reserve the LLM's place on top, show the instant template below, then fill the place:
        # the reader is not left with an empty column during the ~30 s of generation.
        llm_slot = st.container()
        template = L.template_text(facts)
        _text_card("Template text (no LLM, same facts)", template, L.check_faithfulness(template, facts))
        with llm_slot:
            try:
                with st.spinner(f"{C.LLM_MODEL} is writing (about 30 s on a laptop CPU)…"):
                    text, seconds = _generate(messages[0]["content"], messages[1]["content"])
                _text_card(f"LLM text · {C.LLM_MODEL}, local · {seconds:.0f} s", text,
                           L.check_faithfulness(text, facts))
            except Exception as err:   # Ollama not started, model not pulled, or online version
                S.html(S.empty_state(
                    "The LLM text needs Ollama on your own computer",
                    f"No answer from {S.mono(C.LLM_BASE_URL)} ({escape(type(err).__name__)}). "
                    "The online version of this app cannot reach a local LLM. To see this part, clone the "
                    '<a href="https://github.com/BilalElmd/INFO-H420-Project" target="_blank">GitHub repo</a> '
                    f"and run the app locally with Ollama and {S.mono(C.LLM_MODEL)} (see the README). "
                    "Everything else on this page works online."))


def render(ctx: dict) -> None:
    S.header("Step 7", "Explainability and LLMs",
             "SHAP explanations of the private classifier, rewritten in plain English by a small local LLM.")
    shap_df = D.llm_shap_test()
    if shap_df is None:
        S.html(S.empty_state("No results yet", "The step 7 asset has not been materialised.",
                             "dagster asset materialize -m src.definitions --select shap_test"))
        return

    S.method([
        ("Explain", "SHAP on the private classifier (ε = ln 3), as in step 6, for every test person."),
        ("Facts", f"Python keeps the {C.LLM_TOP_FEATURES} largest contributions and writes them in words: value, "
                  f"direction, strength (|SHAP| ≥ {C.SHAP_STRONG:g} strong, ≥ {C.SHAP_MODERATE:g} moderate). "
                  "The LLM never reads raw SHAP values."),
        ("Write", f"{C.LLM_MODEL} (3B, local through Ollama, temperature 0) turns the facts into a paragraph. "
                  "No personal data leaves the machine."),
        ("Check", "Python compares the text with the facts: misread probability, invented factors or numbers, "
                  "factor pushing the wrong way. A fixed template is the safe reference."),
    ])
    person = _choose_person(shap_df)
    _explain(person)

    S.note("<strong>What the checks catch.</strong> Simple word rules, not a proof: a probability given to the "
           "wrong side of $50K, a number or a factor that is not in the facts, a factor said to raise the chance "
           "when it lowers it (or the opposite). They do not check the strength (“moderately” instead of "
           "“strongly”) nor the style.")
    S.takeaways([
        (S.GOOD, "The text is far easier to read than SHAP values, and the template shows the same facts "
                 "can be said without any risk."),
        (S.WARN, "A 3B model still slips: in our tests about one text in five had a factor pushing the wrong "
                 "way, often when it grouped two factors of opposite effect in one sentence."),
        (S.WARN, "Without finished facts, llama3.2 invented causes and stereotypes about the person's country: "
                 "the LLM must rephrase, never interpret."),
        (S.GOOD, "Local and small: ~30 s per text on a laptop CPU, and the person's data never leaves the machine."),
    ])
