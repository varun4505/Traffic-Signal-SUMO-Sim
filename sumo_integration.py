from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

from config import CONFIG
from simulation.adaptive_control import TrafficMetrics, level_to_duration, rule_based_duration


def _configure_sumo_python_path() -> None:
    sumo_home = os.environ.get("SUMO_HOME")
    if sumo_home:
        tools = Path(sumo_home) / "tools"
        if str(tools) not in sys.path:
            sys.path.append(str(tools))


_configure_sumo_python_path()

try:
    import traci  # type: ignore
    from sumolib import checkBinary  # type: ignore
except Exception as exc:  # pragma: no cover
    traci = None
    checkBinary = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


@dataclass
class SimulationRunResult:
    metrics: list[TrafficMetrics]


def _ensure_traci_available() -> None:
    if traci is None or checkBinary is None:
        raise RuntimeError(
            "SUMO dependencies are unavailable. Install sumolib and traci, set SUMO_HOME, "
            "and ensure SUMO is installed."
        ) from _IMPORT_ERROR


class SumoTrafficController:
    def __init__(
        self,
        sumo_cfg_path: Path | None = None,
        gui: bool = False,
        tls_id: str = "tl_0",
        incoming_edges: list[str] | None = None,
    ) -> None:
        self.sumo_cfg_path = sumo_cfg_path or CONFIG.sumo_config_path
        self.gui = gui
        self.tls_id = tls_id
        self.incoming_edges = incoming_edges or []

    def _start(self) -> None:
        _ensure_traci_available()
        binary = checkBinary("sumo-gui" if self.gui else "sumo")
        cmd = [
            binary,
            "-c",
            str(self.sumo_cfg_path),
            "--no-step-log",
            "true",
            "--duration-log.disable",
            "true",
            "--scale",
            str(CONFIG.sumo_scale_traffic),
        ]
        if self.gui:
            cmd.extend(["--start", "true"])

        traci.start(cmd)
        self._resolve_tls_id()
        self._refresh_controlled_edges()

    def _resolve_tls_id(self) -> None:
        all_tls_ids = list(traci.trafficlight.getIDList())
        if not all_tls_ids:
            raise RuntimeError("No traffic lights found in SUMO network.")

        if self.tls_id in all_tls_ids:
            return

        selected = all_tls_ids[0]
        print(
            f"[SUMO] traffic light '{self.tls_id}' not found; using '{selected}' instead.",
            flush=True,
        )
        self.tls_id = selected

    def _refresh_controlled_edges(self) -> None:
        if self.incoming_edges:
            return

        controlled_lanes = traci.trafficlight.getControlledLanes(self.tls_id)
        parsed_edges: list[str] = []
        for lane_id in controlled_lanes:
            if "_" not in lane_id:
                continue
            edge_id = lane_id.rsplit("_", 1)[0]
            if edge_id not in parsed_edges:
                parsed_edges.append(edge_id)

        if parsed_edges:
            self.incoming_edges = parsed_edges
        else:
            # Fallback to the default static intersection naming.
            self.incoming_edges = ["north_in", "south_in", "east_in", "west_in"]

    def _stop(self) -> None:
        if traci is not None:
            traci.close()

    def _collect_metrics(self) -> TrafficMetrics:
        vehicle_count = 0.0
        waiting_time = 0.0
        queue_length = 0.0

        for edge_id in self.incoming_edges:
            vehicle_count += float(traci.edge.getLastStepVehicleNumber(edge_id))
            waiting_time += float(traci.edge.getWaitingTime(edge_id))
            queue_length += float(traci.edge.getLastStepHaltingNumber(edge_id))

        return TrafficMetrics(
            vehicle_count=vehicle_count,
            waiting_time=waiting_time,
            queue_length=queue_length,
        )

    def _build_feature_row(self, metrics: TrafficMetrics, step: int) -> pd.DataFrame:
        # Populate model features expected by training pipeline.
        row = {
            "holiday": "NoHoliday",
            "temp": 295.0,
            "rain_1h": 0.0,
            "snow_1h": 0.0,
            "clouds_all": min(100, int(metrics.queue_length * 8)),
            "weather_main": "Clear",
            "weather_description": "clear sky",
            "hour": int((step // 3600) % 24),
            "day": 1,
            "month": 1,
            "weekday": 2,
            "is_weekend": 0,
        }
        return pd.DataFrame([row])

    def run(
        self,
        mode: Literal["baseline", "rule", "ml"] = "baseline",
        model: object | None = None,
        max_steps: int = 1800,
        control_interval: int = 30,
        log_interval: int | None = None,
    ) -> SimulationRunResult:
        self._start()
        metrics_history: list[TrafficMetrics] = []
        effective_log_interval = log_interval if log_interval is not None else CONFIG.sumo_log_interval

        print(
            f"[SUMO] run started mode={mode} cfg={self.sumo_cfg_path.name} "
            f"max_steps={max_steps} control_interval={control_interval} "
            f"log_interval={effective_log_interval} scale={CONFIG.sumo_scale_traffic} "
            f"sleep_ms={CONFIG.sumo_step_sleep_ms}",
            flush=True,
        )
        print(f"[SUMO] controlled edges={self.incoming_edges}", flush=True)

        try:
            for step in range(max_steps):
                traci.simulationStep()
                if CONFIG.sumo_step_sleep_ms > 0:
                    time.sleep(CONFIG.sumo_step_sleep_ms / 1000.0)
                metrics = self._collect_metrics()
                metrics_history.append(metrics)

                if effective_log_interval > 0 and step % effective_log_interval == 0:
                    print(
                        "[SUMO] "
                        f"step={step} vehicles={metrics.vehicle_count:.0f} "
                        f"waiting_time={metrics.waiting_time:.2f} queue={metrics.queue_length:.0f}",
                        flush=True,
                    )

                if step % control_interval != 0:
                    continue

                if mode == "rule":
                    duration = rule_based_duration(metrics.vehicle_count)
                    print(
                        f"[SUMO][rule] step={step} vehicle_count={metrics.vehicle_count:.0f} "
                        f"phase_duration={duration}",
                        flush=True,
                    )
                    traci.trafficlight.setPhaseDuration(self.tls_id, float(duration))
                elif mode == "ml" and model is not None:
                    row = self._build_feature_row(metrics, step)
                    prediction = model.predict(row)
                    predicted_level = str(prediction[0])
                    duration = level_to_duration(predicted_level)
                    print(
                        f"[SUMO] step={step} predicted_traffic_level={predicted_level} "
                        f"phase_duration={duration}",
                        flush=True,
                    )
                    traci.trafficlight.setPhaseDuration(self.tls_id, float(duration))

                if traci.simulation.getMinExpectedNumber() <= 0:
                    print("[SUMO] all expected vehicles processed. Ending simulation early.", flush=True)
                    break

            print(f"[SUMO] run completed steps={len(metrics_history)} mode={mode}", flush=True)
            return SimulationRunResult(metrics=metrics_history)
        finally:
            print("[SUMO] closing TraCI session", flush=True)
            self._stop()
