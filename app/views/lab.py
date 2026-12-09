"""Steps 5-7: placeholders that switch on as soon as their artifacts exist.

Each block checks its own artifact folder (see data_loader.STEPS). While a folder is
empty, the block explains what will appear and how to produce it; once files land,
it lists them, ready for the real view to be written in this module.
"""
import streamlit as st

import data_loader as D
import styles as S

BLOCKS = [
    (5, "Audit private + fair",
     "Le fair classifier ré-entraîné sur les données privées, audité avec les vrais âges et sexes : "
     "son écart de TPR sera comparé à celui du fair classifier de l'étape 3.",
     "privacy_fairness"),
    (6, "Erreurs confiantes et SHAP",
     "Les prédictions du private classifier fausses mais très sûres, expliquées avec SHAP, et un test "
     "contrefactuel : remettre le vrai âge et le vrai sexe corrige-t-il la prédiction ?",
     "explainability"),
    (7, "Copilote d'explication local",
     "Une explication SHAP reformulée en langage courant par un petit LLM local (Ollama ou LM Studio, "
     "API compatible OpenAI). Aucune donnée ne quitte la machine.",
     "llm"),
]


def render(ctx: dict) -> None:
    S.header(
        "Étapes 5 à 7 · Laboratoire",
        "Audit croisé, explicabilité et langage naturel",
        "Ces vues s'activent dès que les assets correspondants sont matérialisés dans "
        "<span class='ra-mono'>artifacts/</span>. Elles réutiliseront le ε choisi dans le panneau latéral.",
    )
    status = {s["step"]: s["done"] for s in D.step_status()}
    cols = st.columns(3, gap="small")
    for col, (step, title, text, folder) in zip(cols, BLOCKS):
        with col:
            path = D.A / folder
            if status.get(step):
                files = ", ".join(sorted(p.name for p in path.iterdir())[:6])
                S.html(S.kpi_card(f"Étape {step}", title, "", "",
                                  f"Artefacts détectés : {S.mono(files)}. La vue détaillée reste à écrire."))
            else:
                S.html(S.empty_state(
                    f"Étape {step} · {title}",
                    f"{text}<br><br>En attente de fichiers dans {S.mono(f'artifacts/{folder}/')}."))
