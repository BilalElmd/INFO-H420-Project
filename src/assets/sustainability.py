"""Step 2 -- sustainability: Software Carbon Intensity (SCI) of the classifier.

    adult_splits, baseline_classifier  ->  sci_energy  ->  sci_scores  ->  carbon_aware_simulation
                                         grid_intensity_hourly  ----------^            |
                                 sci_energy, grid_intensity_hourly  ->  if_manifest  ->  if_sci

SCI = ((E * I) + M) / R   (Green Software Foundation, ISO/IEC 21031)

    E  energy used by the job (kWh), measured with codecarbon
    I  grid carbon intensity (gCO2eq/kWh), location-based
    M  share of the laptop's embodied (manufacturing) emissions used by the job (gCO2eq)
    R  functional unit: 1 training run (provider) / 1,000 predictions (consumer)

Why measuring and scoring are two separate assets: measuring E takes ~20 minutes
(100 training runs), whereas I, M and R are assumptions we may want to change.
sci_scores re-reads the saved measurements, so changing an assumption in config.py
does not require measuring again.

Files produced in artifacts/sustainability/:
    energy.json                  raw codecarbon measurements (E, duration) per stage
    sci.json                     SCI for training and inference + all assumptions used
    time_profile.parquet         mean Belgian intensity and training SCI per hour of the day
    location.parquet             training SCI if run in other European grids
    carbon_aware.json            summary of the carbon-aware simulation
    impact_framework/sci_manifest.yml          Impact Framework manifest (GSF tool asked by the brief)
    impact_framework/sci_manifest_output.yaml  same manifest with IF's computed outputs
    if_scenarios.parquet         one row per IF observation (scenario, component, I, SCI parts)
    if_check.parquet             IF vs pandas, quantity by quantity (relative difference)
    if_summary.json              SCI scores + carbon-aware results as computed by IF
Cached input in data/processed/: grid_intensity_be_<year>.parquet (hourly, Energy-Charts).
"""
import json
import subprocess
import time

import joblib
import pandas as pd
import requests
import yaml
from codecarbon import OfflineEmissionsTracker
from codecarbon.input import DataSource
from dagster import MaterializeResult, MetadataValue, asset

from src import config as C
from src.assets.baseline import MODEL_PATH, baseline_classifier
from src.assets.data_prep import adult_splits, load_splits
from src.ml import train_classifier

OUT_DIR = C.ARTIFACTS_DIR / "sustainability"
GRID_PATH = C.PROCESSED_DIR / f"grid_intensity_be_{C.CARBON_YEAR}.parquet"
HOURS_PER_YEAR = 365 * 24


def write_json(obj, path):
    path.write_text(json.dumps(obj, indent=2))


def read_json(path):
    return json.loads(path.read_text())


# --------------------------------------------------------------------------- measuring E
def measure(job, n_loops: int) -> dict:
    """Run `job` n_loops times under one codecarbon tracker and return E per loop.

    One tracker around all loops (instead of one per loop) because a single run lasts
    about a second, shorter than codecarbon's sampling interval: measured alone it
    would be mostly rounding noise.
    """
    tracker = OfflineEmissionsTracker(
        country_iso_code=C.SCI_COUNTRY,
        measure_power_secs=1,   # sample power every second (default 15 s is too coarse)
        save_to_file=False,     # we save our own JSON
        log_level="error",
    )
    tracker.start()
    t0 = time.perf_counter()
    for _ in range(n_loops):
        job()
    duration = time.perf_counter() - t0
    tracker.stop()

    d = tracker.final_emissions_data  # codecarbon's summary of the tracked period
    return {
        "loops": n_loops,
        "duration_s_total": duration,
        "duration_s_per_loop": duration / n_loops,
        "energy_kwh_total": d.energy_consumed,
        "energy_kwh_per_loop": d.energy_consumed / n_loops,
        "cpu_energy_kwh_total": d.cpu_energy,
        "ram_energy_kwh_total": d.ram_energy,
        "cpu_power_w": d.cpu_power,      # average power codecarbon attributes to the CPU
        "ram_power_w": d.ram_power,
        "cpu_model": d.cpu_model,
        "tracking_mode": d.tracking_mode,
        "os": d.os,
    }


@asset(group_name="sustainability", deps=[adult_splits, baseline_classifier])
def sci_energy() -> MaterializeResult:
    """Measure energy (E) of training and inference, averaged over SCI_LOOPS repetitions."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = load_splits()
    model = joblib.load(MODEL_PATH)
    X_test = splits["test"][C.FEATURES]

    # Provider boundary: one training run = sweep + selection, exactly as in step 1.
    training = measure(lambda: train_classifier(splits["train"], splits["val"]), C.SCI_LOOPS)
    # Consumer boundary: score the whole test set once per loop.
    inference = measure(lambda: model.predict_proba(X_test), C.SCI_LOOPS)
    inference["predictions_per_loop"] = len(X_test)

    energy = {"training": training, "inference": inference}
    write_json(energy, OUT_DIR / "energy.json")

    return MaterializeResult(metadata={
        "training_kwh_per_run": training["energy_kwh_per_loop"],
        "training_s_per_run": training["duration_s_per_loop"],
        "inference_kwh_per_test_pass": inference["energy_kwh_per_loop"],
        "inference_s_per_test_pass": inference["duration_s_per_loop"],
        "cpu_model": str(training["cpu_model"]),
        "tracking_mode": str(training["tracking_mode"]),
    })


# --------------------------------------------------------------------------- SCI
def grid_intensity(country_iso: str) -> float:
    """Yearly average carbon intensity (gCO2eq/kWh), from codecarbon's offline data."""
    return float(DataSource().get_global_energy_mix_data()[country_iso]["carbon_intensity"])


def embodied_g(duration_s: float) -> float:
    """M = TE * (TiR / EL) * (RR / ToR), in grams, for a job lasting duration_s seconds."""
    te_g = C.EMBODIED_KG * 1000
    time_share = (duration_s / 3600) / (C.LIFETIME_YEARS * HOURS_PER_YEAR)
    return te_g * time_share * C.RESOURCE_SHARE


def sci(energy_kwh: float, intensity: float, duration_s: float, r: float) -> dict:
    """SCI = (E*I + M) / R, with the operational and embodied parts kept apart."""
    operational = energy_kwh * intensity
    embodied = embodied_g(duration_s)
    return {
        "operational_g": operational / r,
        "embodied_g": embodied / r,
        "sci_g": (operational + embodied) / r,
    }


@asset(group_name="sustainability", deps=[sci_energy])
def sci_scores() -> MaterializeResult:
    """Combine measured E with assumed I, M and the chosen functional units R."""
    energy = read_json(OUT_DIR / "energy.json")
    tr, inf = energy["training"], energy["inference"]
    intensity = grid_intensity(C.SCI_COUNTRY)

    # Training: values per loop are already "per training run" (R = 1).
    training = sci(tr["energy_kwh_per_loop"], intensity, tr["duration_s_per_loop"], r=1)
    # Inference: one loop = len(test) predictions, R = INFERENCE_UNIT predictions.
    units_per_loop = inf["predictions_per_loop"] / C.INFERENCE_UNIT
    inference = sci(inf["energy_kwh_per_loop"], intensity, inf["duration_s_per_loop"],
                    r=units_per_loop)

    result = {
        "training": {"R": "1 training run (6-fit sweep + selection)", **training},
        "inference": {"R": f"{C.INFERENCE_UNIT} predictions", **inference},
        "assumptions": {
            "country": C.SCI_COUNTRY,
            "I_g_per_kwh": intensity,
            "embodied_kg": C.EMBODIED_KG,
            "lifetime_years": C.LIFETIME_YEARS,
            "resource_share": C.RESOURCE_SHARE,
            "loops": C.SCI_LOOPS,
        },
    }
    write_json(result, OUT_DIR / "sci.json")

    table = pd.DataFrame({k: result[k] for k in ("training", "inference")}).T
    return MaterializeResult(metadata={
        "I_g_per_kwh": intensity,
        "sci_training_g_per_run": training["sci_g"],
        "sci_inference_g_per_1000_pred": inference["sci_g"],
        "table": MetadataValue.md(table.to_markdown()),
    })


# --------------------------------------------------------------------------- carbon-aware
@asset(group_name="sustainability")
def grid_intensity_hourly() -> MaterializeResult:
    """Hourly carbon intensity of the Belgian grid for CARBON_YEAR (downloaded once)."""
    if not GRID_PATH.exists():
        C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        resp = requests.get(C.CARBON_API_URL, timeout=60, params={
            "country": "be",
            "start": f"{C.CARBON_YEAR}-01-01T00:00Z",
            "end": f"{C.CARBON_YEAR}-12-31T23:59Z",
        })
        resp.raise_for_status()
        data = resp.json()
        df = pd.DataFrame({
            "time_utc": pd.to_datetime(data["unix_seconds"], unit="s", utc=True),
            "intensity": data["co2eq"],  # gCO2eq/kWh
        }).dropna()
        df.to_parquet(GRID_PATH, index=False)

    df = pd.read_parquet(GRID_PATH)
    return MaterializeResult(metadata={
        "hours": len(df),
        "mean_g_per_kwh": float(df["intensity"].mean()),
        "min_g_per_kwh": float(df["intensity"].min()),
        "max_g_per_kwh": float(df["intensity"].max()),
    })


def carbon_aware_schedule(i: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Carbon-aware scheduler: for each submission hour, the cleanest hour within the window.

    A job submitted at hour t may start at any hour in [t, t + SHIFT_WINDOW_HOURS]; it
    picks the one with the lowest intensity. A training run lasts seconds, so it always
    fits inside a single hour. We use the actual values as a perfect forecast: the saving
    is an upper bound (a real scheduler only has a forecast).

    Returns (intensity at the chosen hour, hours waited), both indexed like `i`.
    Used by the pandas simulation and by the Impact Framework manifest, so both simulate
    exactly the same scheduling decisions.
    """
    window = C.SHIFT_WINDOW_HOURS + 1
    best_in_window = i[::-1].rolling(window, min_periods=1).min()[::-1]
    wait_h = pd.Series([int(i.iloc[t:t + window].to_numpy().argmin()) for t in range(len(i))],
                       index=i.index)
    return best_in_window, wait_h


@asset(group_name="sustainability", deps=[sci_scores, grid_intensity_hourly])
def carbon_aware_simulation() -> MaterializeResult:
    """What if the training run were moved in time (Belgium, hourly) or in space (other grids)?

    Only I changes: E and M are those measured locally (same code, same kind of laptop).
    That is a simplification for other locations: a cloud server would have its own E, M.

    This is our own pandas computation. The brief asks for a GSF tool, so the same scenarios
    are computed again by the Impact Framework (if_manifest -> if_sci below); this asset is
    kept as the independent cross-check of those results.
    """
    energy = read_json(OUT_DIR / "energy.json")["training"]
    e_kwh, dur = energy["energy_kwh_per_loop"], energy["duration_s_per_loop"]
    m_g = embodied_g(dur)

    def sci_train(intensity):  # gCO2eq per training run, works on numbers and Series
        return e_kwh * intensity + m_g

    # ---- time shifting (Belgium) -------------------------------------------------------
    grid = pd.read_parquet(GRID_PATH)
    grid["hour"] = grid["time_utc"].dt.tz_convert("Europe/Brussels").dt.hour
    profile = grid.groupby("hour")["intensity"].mean().rename("mean_intensity").to_frame()
    profile["sci_training_g"] = sci_train(profile["mean_intensity"])
    profile.reset_index().to_parquet(OUT_DIR / "time_profile.parquet", index=False)

    i = grid["intensity"]
    best_in_window, wait_h = carbon_aware_schedule(i)

    peak_h, offpeak_h = profile["mean_intensity"].idxmax(), profile["mean_intensity"].idxmin()
    time_shift = {
        "year": C.CARBON_YEAR,
        "mean_intensity": float(i.mean()),
        "peak_hour": int(peak_h),
        "peak_intensity": float(profile.loc[peak_h, "mean_intensity"]),
        "offpeak_hour": int(offpeak_h),
        "offpeak_intensity": float(profile.loc[offpeak_h, "mean_intensity"]),
        "sci_run_now_g": float(sci_train(i).mean()),
        "sci_carbon_aware_g": float(sci_train(best_in_window).mean()),
        "window_hours": C.SHIFT_WINDOW_HOURS,
        "mean_wait_hours": float(wait_h.mean()),
    }
    time_shift["reduction_pct"] = 100 * (1 - time_shift["sci_carbon_aware_g"]
                                         / time_shift["sci_run_now_g"])

    # ---- location shifting -------------------------------------------------------------
    location = pd.DataFrame({"country": C.LOCATIONS})
    location["intensity"] = location["country"].map(grid_intensity)
    location["sci_training_g"] = sci_train(location["intensity"])
    location["embodied_share_pct"] = 100 * m_g / location["sci_training_g"]
    location = location.sort_values("intensity").reset_index(drop=True)
    location.to_parquet(OUT_DIR / "location.parquet", index=False)

    write_json({"time_shift": time_shift, "embodied_g_per_run": m_g},
               OUT_DIR / "carbon_aware.json")

    return MaterializeResult(metadata={
        "time_shift": MetadataValue.json(time_shift),
        "location": MetadataValue.md(location.round(4).to_markdown(index=False)),
    })


# --------------------------------------------------------------------------- Impact Framework
# The brief: "Use GSF's Carbon Aware SDK (or Impact Framework manifests) to simulate ...".
# An IF manifest is a YAML file with two parts:
#   initialize.plugins  the calculation steps (here only IF's own "builtin" plugins)
#   tree                the components; each has `inputs` (one observation = one run of the
#                       workload) and goes through the pipeline of plugins.
# if-run reads it and writes the same tree with an `outputs` list added to every component.
#
# Our pipeline is the SCI formula, one plugin per step (names follow IF's conventions):
#   operational     Multiply  energy [kWh] * grid/carbon-intensity [g/kWh]     -> carbon-operational [g]
#   embodied-time   Multiply  device/emissions-embodied [g] * duration [s]
#                             * resources-reserved-share                        -> embodied-time [g*s]
#   embodied        Divide    embodied-time / device/expected-lifespan [s]      -> carbon-embodied [g]
#                             (= M = TE * (TiR / EL) * (RR / ToR), the course formula)
#   carbon          Sum       carbon-operational + carbon-embodied              -> carbon [g]
#   sci             Sci       carbon / functional-units (R)                     -> sci [g per R]
# We do not use IF's SciEmbodied plugin: it estimates TE from vCPUs/memory of a cloud server,
# whereas we assume TE for our laptop (config.EMBODIED_KG), as in the course formula.
#
# What stays in Python: *choosing* the start hour (carbon_aware_schedule). IF is a calculator,
# not a scheduler; the scheduling decision is passed to it as the intensity of the chosen hour.

IF_DIR = OUT_DIR / "impact_framework"
MANIFEST_PATH = IF_DIR / "sci_manifest.yml"
MANIFEST_OUT_PATH = IF_DIR / "sci_manifest_output.yaml"

IF_PLUGINS = {
    "operational": {"method": "Multiply", "path": "builtin", "config": {
        "input-parameters": ["energy", "grid/carbon-intensity"],
        "output-parameter": "carbon-operational"}},
    "embodied-time": {"method": "Multiply", "path": "builtin", "config": {
        "input-parameters": ["device/emissions-embodied", "duration", "resources-reserved-share"],
        "output-parameter": "embodied-time"}},
    "embodied": {"method": "Divide", "path": "builtin", "config": {
        "numerator": "embodied-time", "denominator": "device/expected-lifespan",
        "output": "carbon-embodied"}},
    "carbon": {"method": "Sum", "path": "builtin", "config": {
        "input-parameters": ["carbon-operational", "carbon-embodied"],
        "output-parameter": "carbon"}},
    "sci": {"method": "Sci", "path": "builtin", "config": {"functional-unit": "functional-units"}},
}


def build_manifest(energy: dict, grid: pd.DataFrame) -> dict:
    """The IF manifest: E, M and R from our measurements/assumptions, one component per scenario."""
    tr, inf = energy["training"], energy["inference"]
    first_hour = f"{C.CARBON_YEAR}-01-01T00:00:00Z"  # scenarios without a time dimension

    # Embodied-emissions assumptions (grams and seconds), the same for every component.
    # Repeated in each `defaults` block: IF does not merge a child's defaults with its
    # parent's (the child's block replaces the parent's), so they cannot live at the root.
    embodied = {
        "device/emissions-embodied": C.EMBODIED_KG * 1000,
        "device/expected-lifespan": C.LIFETIME_YEARS * HOURS_PER_YEAR * 3600,
        "resources-reserved-share": C.RESOURCE_SHARE,
    }
    # One observation = one training run, R = 1 run (same values as sci_scores).
    training_run = {
        **embodied,
        "energy": tr["energy_kwh_per_loop"],
        "duration": tr["duration_s_per_loop"],
        "functional-units": 1,
    }
    # Inference: one pass over the test set lasts ~0.1 s, but IF's Sci plugin rejects
    # observations shorter than 1 s. So the observation is the whole block of SCI_LOOPS
    # passes and R = the number of 1,000-prediction units in it. Same ratio, same SCI.
    inference_block = {
        **embodied,
        "energy": inf["energy_kwh_total"],
        "duration": inf["duration_s_total"],
        "functional-units": inf["loops"] * inf["predictions_per_loop"] / C.INFERENCE_UNIT,
    }

    # Time shift: one observation per hour of the year (the hour the job is submitted).
    stamps = grid["time_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    best, wait = carbon_aware_schedule(grid["intensity"])
    run_now = [{"timestamp": t, "grid/carbon-intensity": float(x)}
               for t, x in zip(stamps, grid["intensity"])]
    carbon_aware = [{"timestamp": t, "grid/carbon-intensity": float(b), "start-delay-hours": int(w)}
                    for t, b, w in zip(stamps, best, wait)]

    def one_input(intensity):
        return [{"timestamp": first_hour, "grid/carbon-intensity": intensity}]

    return {
        "name": "adult-classifier-sci",
        "description": (
            "SCI = (E*I + M) / R of the INFO-H420 Adult income classifier (step 2). "
            "E measured with codecarbon on the dev laptop, averaged over "
            f"{C.SCI_LOOPS} loops; I location-based (codecarbon yearly averages, Energy-Charts "
            f"hourly {C.CARBON_YEAR} for Belgium); M = TE*(TiR/EL)*(RR/ToR) with TE = "
            f"{C.EMBODIED_KG} kgCO2e, EL = {C.LIFETIME_YEARS} years. Generated by "
            "src/assets/sustainability.py (if_manifest): do not edit by hand."
        ),
        "tags": {"kind": "ml-training-and-inference", "boundary": "provider+consumer"},
        "initialize": {"plugins": IF_PLUGINS},
        "tree": {
            "pipeline": {"compute": list(IF_PLUGINS)},
            "children": {
                # Part A: the SCI scores, run where the code runs (codecarbon's BEL average).
                "sci": {"children": {
                    "provider-training": {"defaults": training_run,
                                          "inputs": one_input(grid_intensity(C.SCI_COUNTRY))},
                    "consumer-inference": {"defaults": inference_block,
                                           "inputs": one_input(grid_intensity(C.SCI_COUNTRY))},
                }},
                # Part B: carbon-aware simulation of the training workload.
                "time-shift": {"defaults": training_run, "children": {
                    "run-now": {"inputs": run_now},
                    f"carbon-aware-{C.SHIFT_WINDOW_HOURS}h": {"inputs": carbon_aware},
                }},
                "location-shift": {"defaults": training_run, "children": {
                    country: {"inputs": one_input(grid_intensity(country))}
                    for country in C.LOCATIONS
                }},
            },
        },
    }


@asset(group_name="sustainability", deps=[sci_energy, grid_intensity_hourly])
def if_manifest() -> MaterializeResult:
    """Write the Impact Framework manifest (inputs of every SCI scenario) as YAML."""
    IF_DIR.mkdir(parents=True, exist_ok=True)
    energy = read_json(OUT_DIR / "energy.json")
    grid = pd.read_parquet(GRID_PATH)
    manifest = build_manifest(energy, grid)
    # The C dumper is much faster on the ~17,500 hourly observations (falls back if missing).
    dumper = getattr(yaml, "CSafeDumper", yaml.SafeDumper)
    MANIFEST_PATH.write_text(yaml.dump(manifest, Dumper=dumper, sort_keys=False), encoding="utf-8")

    children = manifest["tree"]["children"]
    return MaterializeResult(metadata={
        "path": str(MANIFEST_PATH),
        "plugins": MetadataValue.md(" → ".join(f"`{k}` ({v['method']})" for k, v in IF_PLUGINS.items())),
        "components": MetadataValue.json({k: list(v["children"]) for k, v in children.items()}),
    })


def run_impact_framework() -> dict:
    """Run IF's `if-run` on the manifest (Node.js) and return the output manifest."""
    if not C.IF_RUN_JS.exists():
        raise RuntimeError("Impact Framework not installed: run `npm install` from the repo root.")
    MANIFEST_OUT_PATH.unlink(missing_ok=True)  # never read a stale output by mistake
    # Call node on the script directly: `npx`/`if-run` are .cmd wrappers on Windows.
    # --output must include ".yaml": if-run strips everything after the *last* dot, so a
    # path without extension would be cut at the dot of a folder like ".vscode".
    result = subprocess.run(
        ["node", str(C.IF_RUN_JS), "--manifest", str(MANIFEST_PATH),
         "--output", str(MANIFEST_OUT_PATH)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if result.returncode != 0 or not MANIFEST_OUT_PATH.exists():
        raise RuntimeError(f"if-run failed:\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}")
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    return yaml.load(MANIFEST_OUT_PATH.read_text(encoding="utf-8"), Loader=loader)


def if_outputs_table(output_manifest: dict) -> pd.DataFrame:
    """Flatten IF's output tree: one row per observation, with its scenario and component."""
    rows = []

    def walk(node, path):
        if "children" in node:
            for name, child in node["children"].items():
                walk(child, path + [name])
            return
        for out in node.get("outputs", []):
            rows.append({
                "scenario": path[0],
                "component": path[-1],
                "timestamp": out["timestamp"],
                "intensity": out["grid/carbon-intensity"],
                "energy_kwh": out["energy"],
                "duration_s": out["duration"],
                "functional_units": out["functional-units"],
                "carbon_operational_g": out["carbon-operational"],
                "carbon_embodied_g": out["carbon-embodied"],
                "carbon_g": out["carbon"],
                "sci_g": out["sci"],
                "start_delay_hours": out.get("start-delay-hours", 0),
            })

    walk(output_manifest["tree"], [])
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


@asset(group_name="sustainability", deps=[if_manifest, sci_scores, carbon_aware_simulation])
def if_sci() -> MaterializeResult:
    """Compute every SCI scenario with the Impact Framework and cross-check it against pandas.

    Fails (instead of silently reporting) if IF and our own computation disagree.
    """
    df = if_outputs_table(run_impact_framework())
    df.to_parquet(OUT_DIR / "if_scenarios.parquet", index=False)

    def component(name):
        return df[df["component"] == name]

    def per_r(row, col):  # operational / embodied part expressed per functional unit
        return float(row[col] / row["functional_units"])

    # ---- part A: SCI scores
    scores = {}
    for key, name in (("training", "provider-training"), ("inference", "consumer-inference")):
        row = component(name).iloc[0]
        scores[key] = {"operational_g": per_r(row, "carbon_operational_g"),
                       "embodied_g": per_r(row, "carbon_embodied_g"),
                       "sci_g": float(row["sci_g"])}

    # ---- part B: carbon-aware
    now = component("run-now")
    aware = component(f"carbon-aware-{C.SHIFT_WINDOW_HOURS}h")
    hour = now["timestamp"].dt.tz_convert("Europe/Brussels").dt.hour
    profile = now.groupby(hour)["sci_g"].mean()
    time_shift = {
        "sci_run_now_g": float(now["sci_g"].mean()),
        "sci_carbon_aware_g": float(aware["sci_g"].mean()),
        "mean_wait_hours": float(aware["start_delay_hours"].mean()),
        "peak_hour": int(profile.idxmax()), "sci_peak_hour_g": float(profile.max()),
        "offpeak_hour": int(profile.idxmin()), "sci_offpeak_hour_g": float(profile.min()),
    }
    time_shift["reduction_pct"] = 100 * (1 - time_shift["sci_carbon_aware_g"]
                                         / time_shift["sci_run_now_g"])
    location = df[df["scenario"] == "location-shift"].set_index("component")["sci_g"]

    # ---- cross-check against our pandas results (sci_scores, carbon_aware_simulation)
    sci_py = read_json(OUT_DIR / "sci.json")
    ca_py = read_json(OUT_DIR / "carbon_aware.json")["time_shift"]
    loc_py = pd.read_parquet(OUT_DIR / "location.parquet").set_index("country")["sci_training_g"]
    prof_py = pd.read_parquet(OUT_DIR / "time_profile.parquet").set_index("hour")["sci_training_g"]
    pairs = [(f"{k} {part}", sci_py[k][part], scores[k][part])
             for k in ("training", "inference") for part in ("operational_g", "embodied_g", "sci_g")]
    pairs += [(k, ca_py[k], time_shift[k])
              for k in ("sci_run_now_g", "sci_carbon_aware_g", "mean_wait_hours", "reduction_pct")]
    pairs += [(f"location {c}", loc_py[c], location[c]) for c in C.LOCATIONS]
    pairs += [(f"hour {h}", prof_py[h], profile[h]) for h in profile.index]
    check = pd.DataFrame(pairs, columns=["quantity", "pandas", "impact_framework"])
    check["rel_diff"] = ((check["impact_framework"] - check["pandas"]).abs()
                         / check["pandas"].abs())
    check.to_parquet(OUT_DIR / "if_check.parquet", index=False)
    max_diff = float(check["rel_diff"].max())
    if max_diff > C.IF_CHECK_RTOL:
        worst = check.sort_values("rel_diff", ascending=False).head(5)
        raise ValueError(f"Impact Framework and pandas disagree:\n{worst.to_string()}")

    summary = {
        "tool": "GSF Impact Framework (if-run), builtin plugins",
        "manifest": str(MANIFEST_PATH.relative_to(C.ROOT)),
        "sci": scores,
        "time_shift": time_shift,
        "location_sci_g": {c: float(location[c]) for c in C.LOCATIONS},
        "cross_check_max_rel_diff": max_diff,
    }
    write_json(summary, OUT_DIR / "if_summary.json")

    return MaterializeResult(metadata={
        "observations": len(df),
        "sci_training_g_per_run": scores["training"]["sci_g"],
        "sci_inference_g_per_1000_pred": scores["inference"]["sci_g"],
        "time_shift_reduction_pct": time_shift["reduction_pct"],
        "cross_check_max_rel_diff": max_diff,
        "location": MetadataValue.md(location.sort_values().round(5).to_markdown()),
    })
