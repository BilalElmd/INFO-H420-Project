"""Step 1: the classifier every later step starts from.

Same layout as the Privacy page: KPI row, then how the classifier was built (method), then
its results. Everything is read from artifacts/data_prep/ and artifacts/baseline/.
"""
import plotly.graph_objects as go
import streamlit as st

import data_loader as D
import styles as S
from src import config as C
from src.ml import PARAM_GRID


def _kpis(base: dict) -> None:
    gain = 100 * (base["accuracy"] - base["majority_class_accuracy"])
    S.card_grid([
        S.kpi_card("Test accuracy", f"{base['accuracy']:.3f}", "",
                   S.delta(gain, ".1f", "up", " pt vs majority"),
                   f"Always predicting ≤50K: {base['majority_class_accuracy']:.3f}"),
        S.kpi_card("Balanced accuracy", f"{base['balanced_accuracy']:.3f}", "",
                   desc="Mean recall of both classes"),
        S.kpi_card("F1 · >50K", f"{base['f1']:.3f}", "",
                   desc=f"Precision {base['precision']:.3f} · recall {base['recall']:.3f}"),
        S.kpi_card("ROC AUC", f"{base['roc_auc']:.3f}", "", desc="Ranking quality, threshold-free"),
    ])


def _method(counts, splits, missing) -> None:
    S.section("1 · How the classifier is built",
              "Choices fixed once in src/config.py and reused by every later classifier.")
    total = int(counts["n"].sum()) if counts is not None else None
    pos = float((counts["n"] * counts["positive_rate"]).sum() / total) if counts is not None else None
    split_txt = (" / ".join(S.mono(S.num(r.rows)) for r in splits.itertuples())
                 if splits is not None else "60 / 20 / 20")
    miss_txt = ""
    if missing is not None:
        w = missing.set_index("column").loc["workclass"]
        miss_txt = (f" ({S.mono(S.pct(w.positive_rate_missing, 0))} of them earn >50K vs "
                    f"{S.mono(S.pct(w.positive_rate_present, 0))}: dropping them would bias the data)")
    S.method([
        ("Data", (f"UCI Adult, {S.mono(S.num(total))} people, {S.mono(S.pct(pos))} earn >50K."
                  if total else "UCI Adult (adult.data).") + " adult.test is not used."),
        ("Features", f"Age → {S.mono(f'age ≥ {C.AGE_THRESHOLD}')}, sex → male / female, both kept as inputs. "
                     f"fnlwgt and education dropped. “?” kept as a “Missing” category{miss_txt}."),
        ("Split", f"Train / val / test {split_txt}, stratified on income × age × sex, seed {S.mono(C.SEED)}. "
                  "The test set is only used at the very end."),
        ("Model", "One-hot encoding + HistGradientBoosting, 200 iterations. Fast, strong on tabular data, "
                  "accepts sample weights and SHAP."),
        ("Selection", f"Grid of {S.mono(len(PARAM_GRID['learning_rate']) * len(PARAM_GRID['max_leaf_nodes']))} "
                      "settings (learning rate × leaves), best validation ROC AUC wins. Decision threshold 0.5."),
    ])


def _selection(grid) -> None:
    S.section("2 · Model selection on the validation set",
              "Each point is one setting trained on train and scored on validation.")
    best = grid.loc[grid["val_roc_auc"].idxmax()]
    left, right = st.columns([0.55, 0.45], gap="large")
    with left:
        fig = go.Figure()
        for lr, color, dash in zip(sorted(grid["learning_rate"].unique()), (S.BASELINE, S.ACCENT), ("dot", "solid")):
            sub = grid[grid["learning_rate"] == lr].sort_values("max_leaf_nodes")
            fig.add_trace(go.Scatter(
                x=sub["max_leaf_nodes"].astype(str), y=sub["val_roc_auc"], mode="lines+markers",
                name=f"learning rate {lr:g}", line=dict(color=color, width=2, dash=dash), marker=dict(size=8),
                customdata=sub["val_accuracy"],
                hovertemplate=f"lr {lr:g}<br>%{{x}} leaves<br>val ROC AUC %{{y:.4f}}"
                              "<br>val accuracy %{customdata:.4f}<extra></extra>"))
        fig.add_trace(go.Scatter(
            x=[str(int(best["max_leaf_nodes"]))], y=[best["val_roc_auc"]], mode="markers", name="Chosen",
            marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(color=S.GOOD, width=2.5)),
            hoverinfo="skip"))
        S.style_fig(fig, height=320)
        fig.update_xaxes(title_text="max leaf nodes", type="category")
        fig.update_yaxes(title_text="validation ROC AUC", tickformat=".3f")
        S.show_fig(fig, "clf_selection")
    with right:
        rows = []
        for r in grid.sort_values("val_roc_auc", ascending=False).itertuples():
            chosen = r.Index == best.name
            cells = [f"{r.learning_rate:g}", str(r.max_leaf_nodes), f"{r.val_roc_auc:.4f}", f"{r.val_accuracy:.4f}"]
            rows.append([f"<strong>{c}</strong>" for c in cells] if chosen else cells)
        S.table([("Learning rate", True), ("Leaves", True), ("Val ROC AUC", True), ("Val accuracy", True)], rows)
        S.html('<p class="ra-stat-note" style="margin-top:0.6rem">The six settings are within 0.005 AUC: '
               'the choice matters little. The model is not refit on train + validation.</p>')


def _results(base: dict) -> None:
    S.section("3 · Results on the test set",
              f"{S.num(base['n'])} people never seen during training or selection.")
    cm = base["confusion_matrix"]
    left, right = st.columns([0.45, 0.55], gap="large")
    with left:
        z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
        fig = go.Figure(go.Heatmap(
            z=z, x=["Predicted ≤50K", "Predicted >50K"], y=["Actual ≤50K", "Actual >50K"],
            colorscale=S.HEAT_SCALE, showscale=False, xgap=3, ygap=3,
            text=[[S.num(v) for v in row] for row in z], texttemplate="%{text}",
            textfont=dict(family=S.FONT_MONO, size=16, color=S.TEXT),
            hovertemplate="%{y} · %{x}<br>%{z:,} people<extra></extra>"))
        S.style_fig(fig, height=300, legend=False)
        fig.update_layout(margin=dict(l=96, r=16, t=16, b=48))
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(showgrid=False, side="bottom")
        S.show_fig(fig, "clf_confusion")
    with right:
        rows = [
            ["Accuracy", f"{base['accuracy']:.3f}", "share of correct predictions"],
            ["Balanced accuracy", f"{base['balanced_accuracy']:.3f}", "mean recall over both classes"],
            ["Precision", f"{base['precision']:.3f}", f"{S.num(cm['fp'])} false positives"],
            ["Recall", f"{base['recall']:.3f}", f"{S.num(cm['fn'])} high incomes missed"],
            ["F1", f"{base['f1']:.3f}", "harmonic mean of precision and recall"],
            ["ROC AUC", f"{base['roc_auc']:.3f}", "probability a >50K person is ranked above a ≤50K one"],
        ]
        S.table([("Metric", False), ("Value", True), ("Note", False)], rows)


def render(ctx: dict) -> None:
    S.header("Step 1", "Classification",
             "Predict whether a person earns more than 50K a year. Every later step reuses this classifier.")
    base = D.baseline_metrics()
    if not base:
        S.html(S.empty_state("No test metrics yet", "Step 1 has not been materialised.",
                             "dagster asset materialize -m src.definitions --select raw_adult,clean_adult,"
                             "adult_splits,baseline_classifier,baseline_test_metrics"))
        return
    _kpis(base)
    _method(D.age_sex_counts(), D.split_summary(), D.missing_values())
    grid = D.model_selection()
    if grid is not None:
        _selection(grid)
    _results(base)

    cm = base["confusion_matrix"]
    S.takeaways([
        (S.GOOD, f"Accuracy {base['accuracy']:.3f}, {100 * (base['accuracy'] - base['majority_class_accuracy']):.1f} "
                 f"points above always predicting ≤50K."),
        (S.WARN, f"Recall {base['recall']:.3f}: {S.num(cm['fn'])} of {S.num(cm['fn'] + cm['tp'])} high earners are missed, "
                 "the classes are imbalanced."),
        (S.WARN, "Age and sex are model inputs on purpose: step 3 measures their effect, step 4 adds noise to them."),
    ])
