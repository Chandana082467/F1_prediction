"""
Feature Engineering for F1 Podium Prediction
Builds rolling + track-specific features from FastF1 session data.
"""

import pandas as pd
import numpy as np
import fastf1
import logging
from functools import lru_cache

logger = logging.getLogger(__name__)

COMPOUND_MAP = {"SOFT": 0, "MEDIUM": 1, "HARD": 2, "INTERMEDIATE": 3, "WET": 4}
POINTS_MAP = {1: 25, 2: 18, 3: 15, 4: 12, 5: 10, 6: 8, 7: 6, 8: 4, 9: 2, 10: 1}


class FeatureEngineer:

    def build_training_dataset(self, start_year: int, end_year: int) -> pd.DataFrame:
        """
        Loop through all rounds in [start_year, end_year] and build
        a row-per-driver-per-race feature DataFrame with 'podium' label.
        """
        all_rows = []

        for year in range(start_year, end_year + 1):
            try:
                schedule = fastf1.get_event_schedule(year, include_testing=False)
            except Exception as e:
                logger.warning(f"Could not load schedule {year}: {e}")
                continue

            # Accumulate rolling stats per driver as we go through rounds
            rolling_stats: dict[str, list] = {}   # driver_code -> list of {points, grid, finish}

            for _, event in schedule.iterrows():
                rnd = int(event["RoundNumber"])
                logger.info(f"Loading {year} R{rnd} — {event['EventName']}")

                try:
                    race = fastf1.get_session(year, rnd, "R")
                    race.load(telemetry=False, weather=True, messages=False)
                    qual = fastf1.get_session(year, rnd, "Q")
                    qual.load(telemetry=False, weather=False, messages=False)
                except Exception as e:
                    logger.warning(f"  Skipping {year} R{rnd}: {e}")
                    continue

                race_results = race.results
                qual_results = qual.results

                qual_map = {}
                for _, qrow in qual_results.iterrows():
                    qual_map[qrow["Abbreviation"]] = int(qrow["Position"]) if pd.notna(qrow["Position"]) else 20

                # Weather: wet flag
                try:
                    weather = race.weather_data
                    is_wet = int(weather["Rainfall"].any()) if not weather.empty else 0
                except Exception:
                    is_wet = 0

                for _, row in race_results.iterrows():
                    drv = row["Abbreviation"]
                    finish = int(row["Position"]) if pd.notna(row["Position"]) else 20
                    grid = int(row["GridPosition"]) if pd.notna(row["GridPosition"]) else 20
                    pts = POINTS_MAP.get(finish, 0)
                    qual_pos = qual_map.get(drv, 20)

                    # Rolling stats for this driver (last 5 races before this one)
                    hist = rolling_stats.get(drv, [])
                    last5 = hist[-5:] if len(hist) >= 5 else hist

                    rolling_avg_pts = np.mean([h["pts"] for h in last5]) if last5 else 0.0
                    rolling_avg_finish = np.mean([h["finish"] for h in last5]) if last5 else 10.0
                    rolling_podiums = sum(1 for h in last5 if h["finish"] <= 3)
                    qual_race_delta = np.mean([h["grid"] - h["finish"] for h in last5]) if last5 else 0.0

                    # Circuit-specific history
                    circuit_hist = [h for h in rolling_stats.get(drv, []) if h.get("circuit") == event["Location"]]
                    track_avg_finish = np.mean([h["finish"] for h in circuit_hist]) if circuit_hist else 10.0
                    track_podium_rate = sum(1 for h in circuit_hist if h["finish"] <= 3) / max(1, len(circuit_hist))

                    # Tyre strategy features from laps
                    try:
                        drv_laps = race.laps.pick_driver(drv)
                        pit_count = int((drv_laps["PitInTime"].notna()).sum())
                        compounds = drv_laps["Compound"].dropna().unique()
                        primary_compound = COMPOUND_MAP.get(
                            drv_laps["Compound"].mode().iloc[0] if not drv_laps["Compound"].mode().empty else "MEDIUM",
                            1
                        )
                        avg_tyre_life = drv_laps["TyreLife"].dropna().mean() if "TyreLife" in drv_laps.columns else 15.0
                        fastest_lap_rank = int(drv_laps["IsPersonalBest"].sum()) if "IsPersonalBest" in drv_laps.columns else 0
                    except Exception:
                        pit_count = 1
                        primary_compound = 1
                        avg_tyre_life = 15.0
                        fastest_lap_rank = 0

                    row_data = {
                        # Identifiers (dropped before training)
                        "year": year,
                        "round": rnd,
                        "driver": drv,
                        "team": row["TeamName"],
                        "circuit": event["Location"],
                        # ── Features ──────────────────────────────────────────
                        "grid_position": grid,
                        "qual_position": qual_pos,
                        "rolling_avg_pts": rolling_avg_pts,
                        "rolling_avg_finish": rolling_avg_finish,
                        "rolling_podiums_last5": rolling_podiums,
                        "qual_race_delta": qual_race_delta,        # +ve = gainer
                        "track_avg_finish": track_avg_finish,
                        "track_podium_rate": track_podium_rate,
                        "pit_count": pit_count,
                        "primary_compound": primary_compound,
                        "avg_tyre_life": avg_tyre_life,
                        "fastest_lap_rank": fastest_lap_rank,
                        "is_wet": is_wet,
                        # ── Label ─────────────────────────────────────────────
                        "podium": int(finish <= 3),
                        "finish_position": finish,
                    }
                    all_rows.append(row_data)

                    # Update rolling stats
                    if drv not in rolling_stats:
                        rolling_stats[drv] = []
                    rolling_stats[drv].append({
                        "pts": pts,
                        "finish": finish,
                        "grid": grid,
                        "circuit": event["Location"],
                    })

        df = pd.DataFrame(all_rows)
        logger.info(f"Built dataset: {len(df)} rows, {df['podium'].mean():.1%} podium rate")
        return df

    def build_race_features(self, year: int, round_number: int) -> pd.DataFrame:
        """
        Build features for a specific race (for inference).
        Uses prior rounds of the same year + last year for rolling stats.
        """
        logger.info(f"Building inference features for {year} R{round_number}")

        # Load historical data for rolling features
        hist_df = self.build_training_dataset(
            start_year=year - 1,
            end_year=year,
        )
        # Only keep rounds before this one
        prior = hist_df[
            ~((hist_df["year"] == year) & (hist_df["round"] >= round_number))
        ]

        # Load qualifying for this race
        try:
            qual = fastf1.get_session(year, round_number, "Q")
            qual.load(telemetry=False, weather=False, messages=False)
            qual_results = qual.results
        except Exception as e:
            raise RuntimeError(f"Could not load qualifying: {e}")

        schedule = fastf1.get_event_schedule(year, include_testing=False)
        event = schedule[schedule["RoundNumber"] == round_number].iloc[0]
        circuit = event["Location"]

        rows = []
        for _, qrow in qual_results.iterrows():
            drv = qrow["Abbreviation"]
            qual_pos = int(qrow["Position"]) if pd.notna(qrow["Position"]) else 20

            drv_hist = prior[prior["driver"] == drv]
            last5 = drv_hist.tail(5)
            circuit_hist = drv_hist[drv_hist["circuit"] == circuit]

            rows.append({
                "driver": drv,
                "team": qrow["TeamName"],
                "grid_position": qual_pos,
                "qual_position": qual_pos,
                "rolling_avg_pts": last5["rolling_avg_pts"].mean() if not last5.empty else 0,
                "rolling_avg_finish": last5["finish_position"].mean() if not last5.empty else 10,
                "rolling_podiums_last5": int((last5["finish_position"] <= 3).sum()),
                "qual_race_delta": last5["qual_race_delta"].mean() if not last5.empty else 0,
                "track_avg_finish": circuit_hist["finish_position"].mean() if not circuit_hist.empty else 10,
                "track_podium_rate": (circuit_hist["finish_position"] <= 3).mean() if not circuit_hist.empty else 0,
                "pit_count": 1,
                "primary_compound": 1,
                "avg_tyre_life": 15.0,
                "fastest_lap_rank": 0,
                "is_wet": 0,
            })

        return pd.DataFrame(rows)

    @property
    def feature_columns(self) -> list[str]:
        return [
            "grid_position", "qual_position",
            "rolling_avg_pts", "rolling_avg_finish", "rolling_podiums_last5",
            "qual_race_delta",
            "track_avg_finish", "track_podium_rate",
            "pit_count", "primary_compound", "avg_tyre_life", "fastest_lap_rank",
            "is_wet",
        ]
