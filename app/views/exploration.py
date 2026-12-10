"""Step 8: free exploration. Three responsible-AI findings, one section each.

    (1) Data audit   is the data what we think it is?
    (2) Sex gap      where does the women / men gap in >50K come from?
    (3) Proxies      can sex and age be read from the other columns?

Everything is read from artifacts/exploration/ (Dagster group `exploration`). Each section shows the
evidence (cards, charts, tables), then the story: what we found and why it matters.
"""
import plotly.graph_objects as go
import streamlit as st

import data_loader as D
import styles as S

# Left margin (px) of horizontal charts, wide enough for "Married-spouse-absent".
LEFT = 160

TABLES = ["data_quality", "representation", "sex_gap_by_marital", "proxy_features", "proxy_models"]


def _story(title: str, items: list[str]) -> None:
    """A titled block of short paragraphs (the text that explains a section)."""
    body = "".join(f"<li>{item}</li>" for item in items)
    S.html(f'<div class="ra-note" style="margin-top:0.8rem"><strong>{title}</strong>'
           f'<ul style="margin:0.4rem 0 0 0; padding-left:1.1rem; line-height:1.55">{body}</ul></div>')


# --------------------------------------------------------------------------- intro
def _intro() -> None:
    S.method([
        ("Data audit", "Duplicates, contradictions, top-coded values, survey weights, who is (not) in "
                       "the data, and what the label really is."),
        ("Women / men gap", "The gap in >50K almost disappears inside each marital status: it comes from "
                            "who is married."),
        ("Proxies", "Sex and age can be guessed from the other columns: hiding them does not hide them."),
    ])
    S.html('<p class="ra-stat-note">The brief asks to "play around with the dataset and report any interesting '
           '(in terms of responsible data science) insights". Every model below is built by <code>src/ml.py</code> '
           'exactly like the classifier (same pipeline, same grid, validation set for selection, test set for '
           'the numbers); only the input columns or the target change.</p>')


# --------------------------------------------------------------------------- 1 · data audit
def _audit(t) -> None:
    S.section("1 · Is the data what we think it is?",
              "A responsible pipeline starts by checking what the rows and the label really are.")
    q, rep = t["data_quality"], t["representation"]
    cap = q[q["column"] == "capital-gain"].iloc[0]
    dup = int(q.loc[q["issue"] == "duplicate row", "n"].iloc[0])
    contra = int(q.loc[q["column"] == "relationship / sex", "n"].sum())
    every = rep[rep["attribute"] == "everyone"].iloc[0]
    women = rep[(rep["attribute"] == "sex") & (rep["group"] == "Female")].iloc[0]
    black = rep[(rep["attribute"] == "race") & (rep["group"] == "Black")].iloc[0]
    white = rep[(rep["attribute"] == "race") & (rep["group"] == "White")].iloc[0]
    us = rep[(rep["attribute"] == "country") & (rep["group"] == "United-States")].iloc[0]
    S.stat_row([
        ("Duplicate rows", S.num(dup), f"+ {contra} husband / wife vs sex contradictions"),
        ("Top-coded capital gain", S.num(cap["n"]), f"at {S.num(cap['value'])} (next value "
                                                     f"{S.num(cap['next_value'])}), all >50K"),
        (">50K, unweighted vs fnlwgt", f"{S.pct(every['positive_rate'])} · {S.pct(every['weighted_positive_rate'])}",
         "dropping fnlwgt did not bias the rates"),
        ("Black people", f"{S.pct(black['share'])} · {S.pct(black['weighted_share'])}",
         "of the rows · of the population they stand for"),
    ])

    rows = [[r["issue"], r["column"], "" if r["value"] != r["value"] else S.num(r["value"]),
             "" if r["next_value"] != r["next_value"] else S.num(r["next_value"]),
             S.num(r["n"]), S.pct(r["share"], 2), S.pct(r["positive_rate"])]
            for r in q.to_dict("records")]
    S.html('<p class="ra-stat-note">Quality problems</p>')
    S.table([("Issue", False), ("Column", False), ("Value", True), ("Next value", True), ("Rows", True),
             ("Share", True), (">50K", True)], rows)
    S.html('<p class="ra-stat-note" style="margin-top:1rem">Representation: unweighted vs weighted by fnlwgt '
           '(the census weight: how many US residents a row stands for)</p>')
    rows = [[r["attribute"], r["group"], S.num(r["n"]), S.pct(r["share"]), S.pct(r["weighted_share"]),
             S.pct(r["positive_rate"]), S.pct(r["weighted_positive_rate"])]
            for r in rep.to_dict("records")]
    S.table([("Attribute", False), ("Group", False), ("People", True), ("Share", True),
             ("Weighted share", True), (">50K", True), ("Weighted >50K", True)], rows)

    _story("What we found", [
        f"<b>Duplicates and contradictions.</b> {dup} rows are exact copies of an earlier row, and {contra} rows "
        "contradict themselves (a female \"Husband\", male \"Wives\"). Too few to change any result, so we kept "
        "them, but the data was clearly not curated to take decisions about individuals.",
        f"<b>Top-coding.</b> Capital gains are capped at {S.num(cap['value'])} (the next value is "
        f"{S.num(cap['next_value'])}), age at 90 and hours at 99. The Census Bureau caps extreme values <i>to "
        "protect privacy</i>: someone with a $2M capital gain would be easy to find. This is statistical "
        f"disclosure control, older than differential privacy. Side effect: all {S.num(cap['n'])} people at "
        f"{S.num(cap['value'])} earn >50K, a rule the model learns for free.",
        "<b>Survey weights (fnlwgt).</b> Each row stands for a number of US residents. Weighted and unweighted "
        f">50K rates agree within one point for every sex and race group ({S.pct(every['positive_rate'])} vs "
        f"{S.pct(every['weighted_positive_rate'])} overall, {S.pct(women['positive_rate'])} vs "
        f"{S.pct(women['weighted_positive_rate'])} for women), so dropping fnlwgt in step 1 did not distort the "
        f"population numbers. The sample is not perfectly balanced: Black people are {S.pct(black['share'])} of "
        f"the rows but {S.pct(black['weighted_share'])} of the population they stand for.",
        "<b>Who is <i>not</i> in the data.</b> <code>adult.names</code> (in the UCI zip) says the rows were "
        "extracted with <code>AAGE&gt;16 &amp;&amp; AGI&gt;100 &amp;&amp; HRSWK&gt;0</code>: only people older "
        "than 16, with some income, <b>who work</b>. People without a paid job, including many married women in "
        "1994, are absent. The model says nothing valid about them.",
        f"<b>Small groups.</b> {S.pct(white['share'], 0)} of the people are White and {S.pct(us['share'], 0)} were "
        "born in the US. In the test set only 12 American-Indian and 9 \"Other\" people earn >50K: any per-group "
        "number for them is mostly noise.",
        "<b>An outdated label.</b> The threshold is $50,000 <b>in 1994</b>, about $106,000 in 2024 dollars (US "
        "CPI-U annual averages 148.2 → 313.7). \">50K\" meant \"high income\" in 1994; the same model applied "
        "today would answer a different question.",
    ])


# --------------------------------------------------------------------------- 2 · sex gap
def _sex_gap(t, summary) -> None:
    S.section("2 · Where does the women / men gap come from?",
              "Before choosing a fairness metric (step 3), we looked at why the base rates differ: how women and "
              "men are spread over the marital statuses, and the share earning >50K inside each status.")
    S.card_grid([
        S.kpi_card("Gap in >50K, women vs men", f"{100 * summary['gap']:.1f}", "pts",
                   desc=f"{S.pct(summary['positive_rate_women'])} of women, "
                        f"{S.pct(summary['positive_rate_men'])} of men"),
        S.kpi_card("Same gap, same marital mix", f"{100 * summary['gap_with_same_marital_mix']:.1f}", "pts",
                   desc="women given the men's marital-status shares (direct standardisation)"),
        S.kpi_card("Married", f"{S.pct(summary['share_married_women'], 0)} · "
                              f"{S.pct(summary['share_married_men'], 0)}", "",
                   desc=f"of women · of men; >50K among them: {S.pct(summary['positive_rate_married_women'])} "
                        f"vs {S.pct(summary['positive_rate_married_men'])}"),
    ])
    g = t["sex_gap_by_marital"]
    order = g.groupby("marital_status")["n"].sum().sort_values().index.tolist()
    c1, c2 = st.columns(2, gap="large")
    for col, metric, title, key in ((c1, "share_of_sex", "Share of each sex in the status", "x_mix"),
                                    (c2, "positive_rate", "Share earning >50K", "x_rate")):
        fig = go.Figure()
        for sex, color in (("women", S.WARN), ("men", S.BASELINE)):
            d = g[g["sex"] == sex].set_index("marital_status").reindex(order)
            fig.add_trace(go.Bar(y=order, x=d[metric], name=sex, orientation="h", marker_color=color,
                                 customdata=d["n"],
                                 hovertemplate=f"{sex}<br>%{{y}}: %{{x:.1%}}<br>%{{customdata:,}} people<extra></extra>"))
        S.style_fig(fig, height=340)
        fig.update_layout(barmode="group", margin=dict(l=LEFT))
        fig.update_xaxes(title_text=title, tickformat=".0%")
        with col:
            S.show_fig(fig, key)
    S.html('<p class="ra-stat-note">All 32,561 people of adult.data. Married-AF-spouse (spouse in the armed '
           'forces) has only 23 people.</p>')

    w, m = summary["positive_rate_women"], summary["positive_rate_men"]
    _story("What we found", [
        f"Overall, {S.pct(w)} of women and {S.pct(m)} of men earn >50K, a {100 * summary['gap']:.1f}-point gap. "
        "Inside each marital status the gap is much smaller, and <b>among married people it disappears</b> "
        f"({S.pct(summary['positive_rate_married_women'])} of married women, "
        f"{S.pct(summary['positive_rate_married_men'])} of married men).",
        f"The overall gap comes from the <i>mix</i>: {S.pct(summary['share_married_men'], 0)} of the men are "
        f"married, against {S.pct(summary['share_married_women'], 0)} of the women. If women had the men's "
        "marital-status mix (same rate inside each status, men's shares as weights: direct standardisation), "
        f"their rate would be {S.pct(summary['positive_rate_women_with_men_marital_mix'])}, and <b>the gap would "
        f"shrink from {100 * summary['gap']:.1f} to {100 * summary['gap_with_same_marital_mix']:.1f} points</b>.",
    ])
    _story("Why it matters", [
        "<b>Composition effect</b> (the mechanism behind Simpson's paradox). An aggregate gap can vanish inside "
        "subgroups. Which number is \"the\" unfairness depends on whether marital status is a legitimate factor "
        "or itself a channel of inequality: a normative choice for the stakeholders, not a statistical one. Our "
        "step-3 metric (TPR gap) compares people <i>with the same label</i>, so it is less exposed to this "
        "choice than demographic parity, which would force equal >50K predictions whatever the marital mix.",
        "<b>What does the label measure?</b> For a <i>personal</i> income in 1994, married women earning >50K as "
        "often as married men is surprising. <code>adult.names</code> says the label is a discretised <i>gross "
        "income</i> and the extraction filters on <i>AGI</i> (adjusted gross income), a tax-return quantity "
        "that, for couples filing jointly, is <b>the couple's income</b>. If so, the label is household income "
        "for married people and personal income for the others (a measurement bias). We cannot verify it from "
        "the data (UCI's page speaks of personal income), and that is the problem: the label is "
        "under-documented. A <i>datasheet</i> for the dataset (Gebru et al., 2021) would settle it.",
        "<b>Consequence for the model.</b> <code>relationship</code> = Husband / Wife encodes both sex and "
        "marital status: the model can \"see\" sex even without <code>sex_bin</code>. That is section 3.",
    ])


# --------------------------------------------------------------------------- 3 · proxies
def _proxies(t) -> None:
    S.section("3 · Sex and age can be read from the other columns",
              "If we hide age and sex, can they be guessed from the other model inputs? Columns that give them "
              "away are proxies.")
    pf, pm = t["proxy_features"], t["proxy_models"]
    sex, age = (pm[pm["sensitive"] == s].iloc[0] for s in ("sex_bin", "age_bin"))
    S.card_grid([
        S.kpi_card("Sex from the other columns", f"{sex['roc_auc']:.2f}", "ROC AUC",
                   desc=f"accuracy {S.pct(sex['accuracy'])} on the test set"),
        S.kpi_card("Age (≥35) from the other columns", f"{age['roc_auc']:.2f}", "ROC AUC",
                   desc=f"accuracy {S.pct(age['accuracy'])} on the test set"),
    ])
    c1, c2 = st.columns(2, gap="large")
    for col, sensitive in zip((c1, c2), ("sex_bin", "age_bin")):
        d = pf[pf["sensitive"] == sensitive].sort_values("roc_auc")
        m = pm[pm["sensitive"] == sensitive].iloc[0]
        fig = go.Figure(go.Bar(y=d["feature"], x=d["roc_auc"] - 0.5, base=0.5, orientation="h",
                               marker_color=S.BASELINE, customdata=d["roc_auc"],
                               hovertemplate="%{y}: AUC %{customdata:.3f}<extra></extra>"))
        fig.add_vline(x=m["roc_auc"], line=dict(color=S.WARN, width=2, dash="dash"),
                      annotation_text=f"all columns {m['roc_auc']:.2f}", annotation_position="bottom left",
                      annotation_font=dict(color=S.TEXT, size=11))
        S.style_fig(fig, height=340, legend=False)
        fig.update_layout(margin=dict(l=LEFT))
        fig.update_xaxes(title_text=f"AUC for {m['attribute']}, one column at a time", range=[0.5, 1])
        with col:
            S.show_fig(fig, f"x_proxy_{sensitive}")

    top = {s: pf[pf["sensitive"] == s].sort_values("roc_auc", ascending=False).iloc[0] for s in ("sex_bin", "age_bin")}
    _story("How we measured it", [
        "<b>One column alone.</b> For each value of the column, the share of men (or of older people) among the "
        "training people with that value is the guess for the test people with the same value. For example "
        "<code>relationship</code> = Husband means almost 100% men, Wife almost 0%.",
        "<b>All columns together.</b> The same model as the classifier (same pipeline, same grid, chosen on the "
        "validation set), trained with <code>sex_bin</code> (or <code>age_bin</code>) as the target instead of "
        "income.",
        "<b>Score: ROC AUC on the test set</b> (scikit-learn's <code>roc_auc_score</code>, the metric already used "
        "in step 1 to choose the classifier). Take one man and one woman at random: the AUC is the probability "
        "that the man gets the higher \"man\" score. 0.5 = the column says nothing, 1 = it gives sex away. We "
        "prefer it to accuracy because two people in three are men: accuracy rewards always answering \"man\", "
        "and it depends on a threshold; the AUC does neither.",
    ])
    _story("What we found", [
        f"With all the other columns, sex is guessed with AUC <b>{sex['roc_auc']:.2f}</b> and age (≥35) with "
        f"<b>{age['roc_auc']:.2f}</b>.",
        f"The strongest single proxies are <code>{top['sex_bin']['feature']}</code> for sex (AUC "
        f"{top['sex_bin']['roc_auc']:.2f}: Husband / Wife) and <code>{top['age_bin']['feature']}</code> for age "
        f"(AUC {top['age_bin']['roc_auc']:.2f}: Never-married people are mostly young). Occupation and hours per "
        "week also carry sex.",
    ])
    _story("Why it matters", [
        "<b>Fairness.</b> Removing age and sex from the inputs does not remove the information: the model can "
        "rebuild it from the proxies (\"fairness by unawareness\", fairness slides 17 and 20). Keeping the "
        "attributes is what lets us <i>measure</i> fairness at all.",
        "<b>Privacy.</b> In step 4 only age and sex are randomised; the proxies are published in clear. Whoever "
        "gets the data can still guess a person's sex from their relationship, marital status and job.",
    ])


def render(ctx: dict) -> None:
    S.header("Step 8", "Free exploration",
             "What else the data says about fairness, privacy and validity.")
    t = {name: D.exploration(name) for name in TABLES}
    summary = D.sex_gap()
    if summary is None or any(v is None for v in t.values()):
        S.html(S.empty_state(
            "No results yet", "Step 8 assets have not been materialised (a few minutes).",
            "dagster asset materialize -m src.definitions --select data_audit,sex_gap_by_marital_status,"
            "proxy_strength"))
        return

    _intro()
    _audit(t)
    _sex_gap(t, summary)
    _proxies(t)

    S.takeaways([
        (S.WARN, "Data limits: duplicates, top-coded values, only people with a job, an under-documented label "
                 "and a 1994 threshold (≈ $106k today). Document them; do not use the model outside them."),
        (S.WARN, f"The women / men gap in >50K ({100 * summary['gap']:.1f} pts) is almost all marital mix "
                 f"({100 * summary['gap_with_same_marital_mix']:.1f} pts with the same mix); the label may be a "
                 "couple's income for married people."),
        (S.BAD, f"Sex is guessed from the other columns with AUC {t['proxy_models'].set_index('sensitive').loc['sex_bin', 'roc_auc']:.2f}: "
                "hiding it does not hide it, for fairness or for privacy."),
    ])
