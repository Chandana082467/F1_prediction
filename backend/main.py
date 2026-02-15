"""
F1 Race Predictor — FastAPI Backend
Pulls real data via FastF1, serves predictions via ML model.
"""

from fastapi import FastAPI, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional
import pandas as pd
import numpy as np
import fastf1
import logging
import os

from ml.predictor import PodiumPredictor
from ml.feature_engineering import FeatureEngineer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Cache setup ──────────────────────────────────────────────────────────────
CACHE_DIR = os.path.join(os.path.dirname(__file__), "../cache")
os.makedirs(CACHE_DIR, exist_ok=True)
fastf1.Cache.enable_cache(CACHE_DIR)

app = FastAPI(
    title="F1 Race Predictor API",
    description="FastAPI backend powered by FastF1 + XGBoost ML model",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = PodiumPredictor()
engineer = FeatureEngineer()


# ── Pydantic models ───────────────────────────────────────────────────────────
class PredictionRequest(BaseModel):
    year: int
    round_number: int
    model: str = "xgboost"   # "xgboost" | "random_forest" | "logistic"


class TrainRequest(BaseModel):
    start_year: int = 2021
    end_year: int = 2023


# ── Health ────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "model_trained": predictor.is_trained}


# ── Schedule ──────────────────────────────────────────────────────────────────
@app.get("/schedule/{year}")
def get_schedule(year: int):
    """Return the full race calendar for a given year."""
    try:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        races = []
        for _, row in schedule.iterrows():
            races.append({
                "round": int(row["RoundNumber"]),
                "name": row["EventName"],
                "country": row["Country"],
                "location": row["Location"],
                "date": str(row["EventDate"].date()),
                "format": row["EventFormat"],
            })
        return {"year": year, "total_rounds": len(races), "races": races}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Race Results ─────────────────────────────────────────────────────────────
@app.get("/results/{year}/{round_number}")
def get_race_results(year: int, round_number: int):
    """Final race classification for a given round."""
    try:
        session = fastf1.get_session(year, round_number, "R")
        session.load(telemetry=False, weather=False, messages=False)
        results = session.results

        drivers = []
        for _, row in results.iterrows():
            drivers.append({
                "position": int(row["Position"]) if pd.notna(row["Position"]) else None,
                "driver_code": row["Abbreviation"],
                "full_name": f"{row['FirstName']} {row['LastName']}",
                "team": row["TeamName"],
                "grid_position": int(row["GridPosition"]) if pd.notna(row["GridPosition"]) else None,
                "points": float(row["Points"]),
                "status": row["Status"],
                "fastest_lap": bool(row.get("FastestLap", False)),
            })

        return {
            "year": year,
            "round": round_number,
            "event": session.event["EventName"],
            "circuit": session.event["Location"],
            "results": drivers,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Qualifying Results ────────────────────────────────────────────────────────
@app.get("/qualifying/{year}/{round_number}")
def get_qualifying(year: int, round_number: int):
    """Qualifying classification with Q1/Q2/Q3 times."""
    try:
        session = fastf1.get_session(year, round_number, "Q")
        session.load(telemetry=False, weather=False, messages=False)
        results = session.results

        drivers = []
        for _, row in results.iterrows():
            def fmt_time(t):
                if pd.isna(t):
                    return None
                total = t.total_seconds()
                mins = int(total // 60)
                secs = total % 60
                return f"{mins}:{secs:06.3f}"

            drivers.append({
                "position": int(row["Position"]) if pd.notna(row["Position"]) else None,
                "driver_code": row["Abbreviation"],
                "full_name": f"{row['FirstName']} {row['LastName']}",
                "team": row["TeamName"],
                "q1": fmt_time(row.get("Q1")),
                "q2": fmt_time(row.get("Q2")),
                "q3": fmt_time(row.get("Q3")),
            })

        return {
            "year": year,
            "round": round_number,
            "event": session.event["EventName"],
            "qualifying": drivers,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Lap Times ─────────────────────────────────────────────────────────────────
@app.get("/laps/{year}/{round_number}")
def get_laps(
    year: int,
    round_number: int,
    driver: Optional[str] = Query(None, description="Driver 3-letter code e.g. VER"),
    session_type: str = Query("R", description="R=Race, Q=Qualifying, FP1/FP2/FP3"),
):
    """Lap-by-lap data. Optionally filter by driver."""
    try:
        session = fastf1.get_session(year, round_number, session_type)
        session.load(telemetry=False, weather=False, messages=False)
        laps = session.laps

        if driver:
            laps = laps[laps["Driver"] == driver.upper()]
            if laps.empty:
                raise HTTPException(status_code=404, detail=f"Driver {driver} not found")

        records = []
        for _, lap in laps.iterrows():
            records.append({
                "lap_number": int(lap["LapNumber"]) if pd.notna(lap["LapNumber"]) else None,
                "driver": lap["Driver"],
                "team": lap["Team"],
                "lap_time_s": lap["LapTime"].total_seconds() if pd.notna(lap["LapTime"]) else None,
                "sector1_s": lap["Sector1Time"].total_seconds() if pd.notna(lap["Sector1Time"]) else None,
                "sector2_s": lap["Sector2Time"].total_seconds() if pd.notna(lap["Sector2Time"]) else None,
                "sector3_s": lap["Sector3Time"].total_seconds() if pd.notna(lap["Sector3Time"]) else None,
                "compound": lap.get("Compound", None),
                "tyre_life": int(lap["TyreLife"]) if pd.notna(lap.get("TyreLife")) else None,
                "is_personal_best": bool(lap.get("IsPersonalBest", False)),
                "pit_in": bool(lap.get("PitInTime") is not pd.NaT and pd.notna(lap.get("PitInTime"))),
                "pit_out": bool(lap.get("PitOutTime") is not pd.NaT and pd.notna(lap.get("PitOutTime"))),
            })

        return {
            "year": year,
            "round": round_number,
            "session": session_type,
            "driver_filter": driver,
            "total_laps": len(records),
            "laps": records,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Telemetry ─────────────────────────────────────────────────────────────────
@app.get("/telemetry/{year}/{round_number}/{driver}")
def get_telemetry(
    year: int,
    round_number: int,
    driver: str,
    lap_number: int = Query(..., description="Lap number to retrieve telemetry for"),
    session_type: str = Query("R", description="R=Race, Q=Qualifying"),
):
    """Speed/throttle/brake/DRS telemetry for a specific lap."""
    try:
        session = fastf1.get_session(year, round_number, session_type)
        session.load(telemetry=True, weather=False, messages=False)

        driver_laps = session.laps.pick_driver(driver.upper())
        lap = driver_laps[driver_laps["LapNumber"] == lap_number]

        if lap.empty:
            raise HTTPException(status_code=404, detail=f"Lap {lap_number} not found for {driver}")

        tel = lap.iloc[0].get_telemetry()

        # Downsample to ~200 points for API response size
        step = max(1, len(tel) // 200)
        tel = tel.iloc[::step]

        records = []
        for _, row in tel.iterrows():
            records.append({
                "distance": round(float(row["Distance"]), 1),
                "speed": round(float(row["Speed"]), 1),
                "throttle": round(float(row["Throttle"]), 1),
                "brake": bool(row["Brake"]),
                "drs": int(row["DRS"]) if pd.notna(row.get("DRS")) else 0,
                "gear": int(row["nGear"]) if pd.notna(row.get("nGear")) else None,
                "rpm": int(row["RPM"]) if pd.notna(row.get("RPM")) else None,
            })

        return {
            "year": year,
            "round": round_number,
            "driver": driver.upper(),
            "lap": lap_number,
            "session": session_type,
            "total_points": len(records),
            "telemetry": records,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Tyre & Pit Strategy ───────────────────────────────────────────────────────
@app.get("/strategy/{year}/{round_number}")
def get_strategy(year: int, round_number: int):
    """Tyre stints and pit stop strategy per driver."""
    try:
        session = fastf1.get_session(year, round_number, "R")
        session.load(telemetry=False, weather=True, messages=False)
        laps = session.laps

        strategy = {}
        for driver in laps["Driver"].unique():
            driver_laps = laps[laps["Driver"] == driver].copy()
            driver_laps = driver_laps.dropna(subset=["Compound"])

            stints = []
            current_compound = None
            stint_start = None

            for _, lap in driver_laps.iterrows():
                compound = lap["Compound"]
                lap_num = int(lap["LapNumber"])

                if compound != current_compound:
                    if current_compound is not None:
                        stints.append({
                            "compound": current_compound,
                            "start_lap": stint_start,
                            "end_lap": lap_num - 1,
                            "laps": lap_num - 1 - stint_start + 1,
                        })
                    current_compound = compound
                    stint_start = lap_num

            if current_compound and stint_start:
                stints.append({
                    "compound": current_compound,
                    "start_lap": stint_start,
                    "end_lap": int(driver_laps["LapNumber"].max()),
                    "laps": int(driver_laps["LapNumber"].max()) - stint_start + 1,
                })

            strategy[driver] = {
                "stints": stints,
                "pit_count": max(0, len(stints) - 1),
                "compounds_used": list(set(s["compound"] for s in stints)),
            }

        return {
            "year": year,
            "round": round_number,
            "event": session.event["EventName"],
            "strategy": strategy,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── ML: Train ─────────────────────────────────────────────────────────────────
@app.post("/ml/train")
def train_model(req: TrainRequest, background_tasks: BackgroundTasks):
    """
    Kick off model training on historical race data.
    Runs in background — poll /health to check when done.
    """
    def _train():
        logger.info(f"Training on {req.start_year}–{req.end_year}...")
        df = engineer.build_training_dataset(req.start_year, req.end_year)
        predictor.train(df)
        logger.info("Training complete.")

    background_tasks.add_task(_train)
    return {"message": f"Training started for {req.start_year}–{req.end_year}", "check": "/health"}


# ── ML: Predict ───────────────────────────────────────────────────────────────
@app.post("/ml/predict")
def predict(req: PredictionRequest):
    """
    Predict podium probabilities for an upcoming/recent race.
    Requires model to be trained first.
    """
    if not predictor.is_trained:
        raise HTTPException(
            status_code=400,
            detail="Model not trained yet. POST to /ml/train first."
        )
    try:
        features = engineer.build_race_features(req.year, req.round_number)
        predictions = predictor.predict(features, model_name=req.model)
        return {
            "year": req.year,
            "round": req.round_number,
            "model_used": req.model,
            "predictions": predictions,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── ML: Feature Importance ────────────────────────────────────────────────────
@app.get("/ml/feature-importance")
def feature_importance(model: str = "xgboost"):
    """Return feature importance from the trained model."""
    if not predictor.is_trained:
        raise HTTPException(status_code=400, detail="Model not trained yet.")
    return predictor.get_feature_importance(model_name=model)


# ── ML: Model Metrics ─────────────────────────────────────────────────────────
@app.get("/ml/metrics")
def model_metrics():
    """Accuracy / F1 score for all trained models."""
    if not predictor.is_trained:
        raise HTTPException(status_code=400, detail="Model not trained yet.")
    return predictor.get_metrics()
