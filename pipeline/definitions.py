"""Dagster entry point: `dagster dev` (see [tool.dagster] in pyproject.toml).

Only the steps implemented so far are registered. Add a module here when its
step is done (fairness, privacy, explainability).
"""
from dagster import Definitions, load_assets_from_modules

from pipeline.assets import baseline, data_prep

defs = Definitions(assets=load_assets_from_modules([data_prep, baseline]))
