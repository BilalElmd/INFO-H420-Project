"""Step 8: free exploration. Three responsible-AI findings, one section each.

    (1) Data audit   is the data what we think it is?
    (2) Sex gap      where does the women / men gap in >50K come from?
    (3) Proxies      can sex and age be read from the other columns?

Everything is read from artifacts/exploration/ (Dagster group `exploration`). Like the other pages, each
section shows the values only; the interpretation is in the report.
"""
import plotly.graph_objects as go
import streamlit as st

import data_loader as D
import styles as S

# Left margin (px) of horizontal charts, wide enough for "Married-spouse-absent".
LEFT = 160

TABLES = ["data_quality", "representation", "sex_gap_by_marital", "proxy_features", "proxy_models"]


# --------------------------------------------------------------------------- 1 · data audit
def _audit(t) -> None:
    S.section("1 · Data audit",
              "Quality problems in adult.data, and who is represented (unweighted vs weighted by fnlwgt).")
    q, rep = t["data_quality"], t["representation"]
    cap = q[q["column"] == "capital-gain"].iloc[0]
    dup = int(q.loc[q["issue"] == "duplicate row", "n"].iloc[0])
    contra = int(q.loc[q["column"] == "relationship / sex", "n"].sum())
    every = rep[rep["attribute"] == "everyone"].iloc[0]
    black = rep[(rep["attribute"] == "race") & (rep["group"] == "Black")].iloc[0]
    S.stat_row([
        ("Duplicate rows", S.num(dup), f"+ {contra} husband / wife vs sex contradictions"),
        ("Top-coded capital gain", S.num(cap["n"]), f"at {S.num(cap['value'])} (next value "
                                                     f"{S.num(cap['next_value'])}), all >50K"),
        (">50K, data vs population", f"{S.pct(every['positive_rate'])} · {S.pct(every['weighted_positive_rate'])}",
         "in the data · in the US population"),
        ("Black people", f"{S.pct(black['share'])} · {S.pct(black['weighted_share'])}",
         "in the data · in the US population"),
    ])

    rows = [[r["issue"], r["column"], "" if r["value"] != r["value"] else S.num(r["value"]),
             "" if r["next_value"] != r["next_value"] else S.num(r["next_value"]),
             S.num(r["n"]), S.pct(r["share"], 2), S.pct(r["positive_rate"])]
            for r in q.to_dict("records")]
    S.table([("Issue", False), ("Column", False), ("Value", True), ("Next value", True), ("Rows", True),
             ("Share", True), (">50K", True)], rows)
    S.html('<p class="ra-stat-note" style="margin-top:0.6rem">Who is in the data: only people older than 16, '
           'with some income, who worked during the year (filter given in the dataset documentation). '
           'People without a job are absent. The &gt;50K threshold is in 1994 dollars.</p>')
    with st.expander("Who is represented: share of each group in the data vs in the US population"):
        S.html('<p class="ra-stat-note">Each row has a census weight (<code>fnlwgt</code>): the number of US '
               'residents it stands for. "Weighted" columns use it to give the population figures.</p>')
        rows = [[r["attribute"], r["group"], S.num(r["n"]), S.pct(r["share"]), S.pct(r["weighted_share"]),
                 S.pct(r["positive_rate"]), S.pct(r["weighted_positive_rate"])]
                for r in rep.to_dict("records")]
        S.table([("Attribute", False), ("Group", False), ("People", True), ("Share", True),
                 ("Weighted share", True), (">50K", True), ("Weighted >50K", True)], rows)


# --------------------------------------------------------------------------- 2 · sex gap
def _sex_gap(t, summary) -> None:
    S.section("2 · Women / men gap by marital status",
              "How women and men are spread over the marital statuses, and the share earning >50K in each.")
    S.card_grid([
        S.kpi_card("Gap in >50K, women vs men", f"{100 * summary['gap']:.1f}", "pts",
                   desc=f"{S.pct(summary['positive_rate_women'])} of women, "
                        f"{S.pct(summary['positive_rate_men'])} of men"),
        S.kpi_card("Gap with the same marital mix", f"{100 * summary['gap_with_same_marital_mix']:.1f}", "pts",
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


# --------------------------------------------------------------------------- 3 · proxies
def _proxies(t) -> None:
    S.section("3 · Proxies of age and sex",
              "ROC AUC of guessing sex / age from the other model inputs, one column at a time and all together "
              "(same model as the classifier), test set. 0.5 = no information, 1 = attribute revealed.")
    pf, pm = t["proxy_features"], t["proxy_models"]
    sex, age = (pm[pm["sensitive"] == s].iloc[0] for s in ("sex_bin", "age_bin"))
    S.card_grid([
        S.kpi_card("Sex from the other columns", f"{sex['roc_auc']:.2f}", "ROC AUC",
                   desc=f"accuracy {S.pct(sex['accuracy'])}"),
        S.kpi_card("Age (≥35) from the other columns", f"{age['roc_auc']:.2f}", "ROC AUC",
                   desc=f"accuracy {S.pct(age['accuracy'])}"),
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


def render(ctx: dict) -> None:
    S.header("Step 8", "Free exploration",
             "Three findings on the data itself: its quality, the origin of the women / men gap, "
             "and the proxies of age and sex.")
    t = {name: D.exploration(name) for name in TABLES}
    summary = D.sex_gap()
    if summary is None or any(v is None for v in t.values()):
        S.html(S.empty_state(
            "No results yet", "Step 8 assets have not been materialised (a few minutes).",
            "dagster asset materialize -m src.definitions --select data_audit,sex_gap_by_marital_status,"
            "proxy_strength"))
        return

    _audit(t)
    _sex_gap(t, summary)
    _proxies(t)

    S.takeaways([
        (S.WARN, "Only people with a job, top-coded values and a 1994 threshold: the model is valid for that "
                 "population only."),
        (S.WARN, f"Women / men gap in >50K: {100 * summary['gap']:.1f} pts, "
                 f"{100 * summary['gap_with_same_marital_mix']:.1f} pts with the same marital mix."),
        (S.BAD, f"Sex is guessed from the other columns with AUC "
                f"{t['proxy_models'].set_index('sensitive').loc['sex_bin', 'roc_auc']:.2f} "
                "(relationship, marital status): hiding or randomizing it leaves the information."),
    ])
