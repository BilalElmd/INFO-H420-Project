"""Step 2 -- sustainability: Software Carbon Intensity (SCI) of the classifier.

    adult_splits, baseline_classifier  ->  sci_energy  ->  sci_scores  ->  carbon_aware_simulation
                                         grid_intensity_hourly  ----------^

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
Cached input in data/processed/: grid_intensity_be_<year>.parquet (hourly, Energy-Charts).
"""
import json
import time

import joblib
import pandas as pd
import requests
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


@asset(group_name="sustainability", deps=[sci_scores, grid_intensity_hourly])
def carbon_aware_simulation() -> MaterializeResult:
    """What if the training run were moved in time (Belgium, hourly) or in space (other grids)?

    Only I changes: E and M are those measured locally (same code, same kind of laptop).
    That is a simplification for other locations: a cloud server would have its own E, M.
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

    # Carbon-aware scheduler (what the Carbon Aware SDK does with a forecast): a job
    # submitted at hour t may start at any hour in [t, t + window]; it picks the cleanest.
    # A training run lasts seconds, so it always fits inside a single hour.
    # (We use the actual values as a perfect forecast: this is an upper bound on savings.)
    i = grid["intensity"]
    best_in_window = i[::-1].rolling(C.SHIFT_WINDOW_HOURS + 1, min_periods=1).min()[::-1]
    wait_h = pd.Series([
        int(i.iloc[t:t + C.SHIFT_WINDOW_HOURS + 1].to_numpy().argmin()) for t in range(len(i))
    ])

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
