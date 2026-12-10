"""Dagster entry point: `dagster dev` (see [tool.dagster] in pyproject.toml).

Only the steps implemented so far are registered. Add a module here when its
step is done (fairness, privacy, explainability).
"""
from dagster import Definitions, load_assets_from_modules

from src.assets import (
    baseline, data_prep, explainability, exploration, fairness, privacy, privacy_fairness,  llm,
    sustainability,
)

defs = Definitions(assets=load_assets_from_modules([
    data_prep, baseline, sustainability, fairness, privacy, privacy_fairness, explainability,
    llm, exploration,
]))
