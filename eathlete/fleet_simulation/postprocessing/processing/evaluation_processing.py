"""Aggregate scenario results and derive fleet, energy, and cost metrics."""

from eathlete.utils.access import get_scenario_data, query_df_from_db, get_osmnx_graph
from eathlete.utils.formatting import round_dynamically, absorb_nan
from eathlete.utils.schemas import ScenarioData, ScenarioEvaluationContext
from eathlete.utils.parameterization import get_cost_params
from eathlete.fleet_simulation.params import (
    AVERAGE_MILEAGE,
    EFFECTIVE_CHARGING_POWER_PER_GRID_CONNECTION_POINT_KW,
    LONG_HAUL_ROUTE_LENGTH_THRESHOLD_KM,
    REGIONAL_MILEAGE,
)
from eathlete.filepaths_config import FLEET_SIMULATION_OUTPUT_DATA_DIR, FLEET_SIMULATION_INPUT_DATA_DIR
from .stats_processing import process_empty_legs

import json
import math
import networkx as nx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import gaussian_kde
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime, timedelta
from functools import lru_cache, partial
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context


NETWORK_SUMMARY_FILES = ("hubs.parquet", "regions.parquet", "network_edges.parquet")
PLOT_SUMMARY_FILES = {
    "grid.parquet": "grid_utilization",
    "grid_load.parquet": "network_power",
    "parking_distribution.parquet": "parking",
}
ROUTE_LENGTH_FILE = "route_length_summary.parquet"
ROUTE_LENGTH_KEYS = ["scenario_id", "bin_left", "bin_right"]
ROUTE_LENGTH_METRICS = {
    "route_distribution": ["annual_orders_mn", "annual_distance_bn_km"],
    "distance_buckets": [
        "automation_mode", "h2h_distance_km", "d2h_distance_km", "d2d_distance_km", "hub_orders", "non_hub_orders",
    ],
    "cost_advantage": ["average_cost_advantage_eur", "l4_orders_mn", "l0_orders_mn", "yearly_cost_advantage_mn_eur"],
}
EVALUATION_SUMMARY_TABLES = (*NETWORK_SUMMARY_FILES, *PLOT_SUMMARY_FILES, ROUTE_LENGTH_FILE)
DETAIL_SCHEMAS = {
    "vehicles": pa.schema([
        ("scenario_id", pa.string()), ("vehicle_id", pa.string()),
        ("driven_distance_total_km", pa.float64()), ("driven_distance_loaded_km", pa.float64()),
        ("driven_distance_unloaded_km", pa.float64()), ("consumed_energy_kwh", pa.float64()),
    ]),
}
DETAIL_FILES = tuple(f"{name}.parquet" for name in DETAIL_SCHEMAS)
LEGACY_EVALUATION_SUMMARY_FILES = (
    "transport.parquet", "orders.parquet", *(f"{name}.parquet" for name in ROUTE_LENGTH_METRICS),
)

HUB_KEYS = ["scenario_id", "hub_id"]
REGION_KEYS = ["scenario_id", "nuts_code"]
EDGE_KEYS = ["scenario_id", "from_osm_id", "to_osm_id"]
GRID_KEYS = ["scenario_id"]
HUB_FLOW_COLUMNS = ["legs_per_year", "mean_leg_km"]
REGION_FLOW_COLUMNS = ["orders_per_year"]
HUB_ARRIVAL_EXPORT_NAMES = {
    "regional": "regional_trailer_arrivals",
    "l4_carried": "l4_trailer_arrivals",
    "trailers": "total_trailer_arrivals",
    "trucks": "total_l4_truck_arrivals",
    "relocation_trucks": "l4_relocation_arrivals",
    "other_trucks": "other_l4_truck_arrivals",
    "total_arrivals": "truck_and_trailer_arrivals",
}
ARRIVAL_COLUMNS = [
    "regional", "l4_carried", "trucks", "relocation_trucks", "other_trucks", "trailers",
    *(f"{kind}_{suffix}" for kind in ("regional", "l4_carried", "trucks", "relocation_trucks", "other_trucks")
      for suffix in ("regular", "excess")),
    "total_arrivals", "cross_side_transfers",
]
MATCHING_COLUMNS = ["arriving_orders", "matched_local_orders", "matched_related_orders", "empty_approach_orders"]
GRID_UTILIZATION_COLUMNS = [
    "automation_mode", "charging_power", "truck_battery_capacity_kwh",
    "total_connection_gw", "mean_grid_utilization_pct",
]
GRID_EVALUATION_COLUMNS = [
    "max_total_peak_load_kw", "max_peak_load_at_hub_kw", "max_average_peak_load_kw",
    "additional_grid_connection_kw", "average_load_kw", "publicly_charged_energy_kwh",
    "privately_charged_energy_kwh",
]
PARKING_KEYS = ["parameter", "parameter_value"]
PARKING_STATS = ["mean", "median", "min", "max", "p99"]
AUTOMATION_MODES = {"hub": "L4", "manual": "L0", "autonomous": "L5"}
SUMMARY_VERSION = b"3"


# Scenario inputs and order preparation

def _add_order_delays(order_data: pd.DataFrame) -> None:
    system_delay = order_data["eta"] - order_data["min_route_eta"]
    order_data["system_delay"] = system_delay.clip(lower=pd.Timedelta(0))
    order_data["total_delay"] = order_data["system_delay"] + order_data["operational_delay"]


def _process_order_data(
        order_data: pd.DataFrame,
        eta_orders: pd.DataFrame,
        last_order_events: pd.DataFrame,
        *,
        completion_event: str,
        drop_columns: list[str],
) -> pd.DataFrame:
    order_tracking = last_order_events.copy()
    order_tracking["completed"] = order_tracking["event"].eq(completion_event)
    order_tracking["completion_time"] = pd.to_datetime(
        order_tracking["timestamp"].where(order_tracking["completed"]),
        errors="coerce",
    )
    order_tracking = order_tracking[["order_id", "location", "completed", "completion_time"]]
    order_tracking = order_tracking.merge(eta_orders, on="order_id")

    operational_delay = order_tracking["completion_time"] - order_tracking["eta"]
    # DB approach: delay below 5 minutes does not exist due to impossible eta calc with MATSim
    order_tracking["operational_delay"] = operational_delay.where(
        operational_delay > pd.Timedelta(minutes=5),
        pd.Timedelta(0),
    )
    _add_order_delays(order_tracking)

    order_data = order_data.merge(order_tracking, on="order_id")
    order_data = order_data.drop(columns=drop_columns)
    order_data = order_data.rename(columns={"timestamp": "start_time"})
    order_data["start_time"] = pd.to_datetime(order_data["start_time"], errors="coerce")
    order_data["min_route_eta"] = pd.to_datetime(order_data["min_route_eta"], errors="coerce")

    # MATSim input plans shift simulated orders by one minute to avoid same-timestep boundary issues.
    # Lead time should report the real order duration, not that technical scheduling offset.
    order_data['lead_time'] = (
        order_data['completion_time'] - order_data['start_time'] - pd.Timedelta(minutes=1)
    )
    order_data['lead_time'] = order_data['lead_time'].clip(lower=pd.Timedelta(0))

    return order_data


def _process_postprocessing_order_data(
        postprocessing_order_data: pd.DataFrame,
        eta_orders: pd.DataFrame,
) -> pd.DataFrame:
    order_data = postprocessing_order_data.merge(eta_orders, on="order_id")
    order_data["start_time"] = pd.to_datetime(order_data["timestamp"], errors="coerce")
    order_data["completion_time"] = order_data["start_time"] + pd.to_timedelta(
        order_data["travel_time"],
        unit="s",
    )
    order_data["eta"] = pd.to_datetime(order_data["eta"], errors="coerce")
    order_data["min_route_eta"] = pd.to_datetime(order_data["min_route_eta"], errors="coerce")
    order_data["operational_delay"] = pd.Timedelta(0)
    _add_order_delays(order_data)
    order_data["lead_time"] = order_data["completion_time"] - order_data["start_time"]
    order_data["completed"] = True
    return order_data


def _load_scenario_evaluation_context(scn: str) -> ScenarioEvaluationContext:
    opt_scenario = scn.endswith("_opt")
    scenario_data = get_scenario_data(scn.removesuffix("_opt"))
    scenario_data.scenario_id = scn
    scn_input_dir = scenario_data.paths["input"] = Path(FLEET_SIMULATION_INPUT_DATA_DIR, scn)
    scn_output_dir = scenario_data.paths["output"] = Path(FLEET_SIMULATION_OUTPUT_DATA_DIR, scn)

    eta_orders = pd.read_parquet(scn_input_dir / "eta_tracker.parquet")
    order_tracking = pd.read_parquet(scn_output_dir / "order_tracking.parquet")
    postprocessing_orders = pd.read_parquet(scn_input_dir / "postprocessing_orders.parquet")
    non_hub_orders = pd.read_parquet(scn_input_dir / "non_hub_orders.parquet")
    hub_orders = pd.read_parquet(scn_input_dir / "hub_orders.parquet")
    hub_stats = pd.read_parquet(scn_output_dir / "hub_stats.parquet")
    simulation_days = (pd.Timestamp(scenario_data.end_date) - pd.Timestamp(scenario_data.start_date)).total_seconds() / 86400
    network_summary = _calc_network_comparison(
        scn, [hub_orders, non_hub_orders, postprocessing_orders], hub_stats,
        pd.read_parquet(scn_output_dir / "edge_usage.parquet",
                        columns=["from_osm_id", "to_osm_id", "usage_count"]), simulation_days,
    )

    last_order_events = order_tracking.drop_duplicates(subset="order_id", keep="last")
    postprocessing_order_data = _process_postprocessing_order_data(postprocessing_orders, eta_orders)
    non_hub_order_data = _process_order_data(
        non_hub_orders, eta_orders, last_order_events,
        completion_event="non_hub_order_arrival", drop_columns=["transport_type"],
    )
    hub_order_data = _process_order_data(
        hub_orders, eta_orders, last_order_events,
        completion_event="regional_leg_arrival",
        drop_columns=["transport_type", "origin_coords", "destination_coords"],
    )

    return ScenarioEvaluationContext(
        scenario_id=scn,
        opt_scenario=opt_scenario,
        scenario_data=scenario_data,
        scaling_factor=_calc_scaling_factor(scenario_data),
        hub_stats=hub_stats,
        charging_points=pd.read_parquet(scn_output_dir / "charging_points.parquet"),
        active_vehicles=pd.read_parquet(scn_output_dir / "active_vehicles.parquet"),
        vehicles=pd.read_parquet(scn_input_dir / "vehicles.parquet"),
        vehicle_stats=pd.read_parquet(scn_output_dir / "vehicle_stats.parquet"),
        vehicle_tracking=pd.read_parquet(scn_output_dir / "vehicle_tracking.parquet"),
        energy_provision=pd.read_parquet(scn_output_dir / "energy_provision.parquet"),
        energy_storage=pd.read_parquet(scn_output_dir / "energy_storage.parquet"),
        empty_legs=_process_empty_legs(hub_orders, scenario_data, order_tracking),
        hub_order_data=hub_order_data,
        non_hub_order_data=non_hub_order_data,
        postprocessing_order_data=postprocessing_order_data,
        order_tracking=order_tracking,
        network_comparison_summary=network_summary,
        plot_input_orders=(hub_orders, non_hub_orders, postprocessing_orders),
    )


def _regional_events_from_tracking(tracking, start):
    """Recover individual regional events, including opposite deltas at the same time."""
    deltas = {"trailer_dropped_off_mv": 1, "trailer_picked_up_mv": -1}
    selected = tracking[tracking["event"].isin(deltas)].copy()
    seconds = (pd.to_datetime(selected["timestamp"]) - pd.Timestamp(start)).dt.total_seconds()
    events = {}
    for hub, timestamp, delta in zip(selected["location"], seconds, selected["event"].map(deltas)):
        events.setdefault(str(hub), []).append((timestamp, 0, 0, delta))
    return events


def _process_empty_legs(
    hub_orders: pd.DataFrame,
    scenario_data: ScenarioData,
    order_tracking: pd.DataFrame,
) -> pd.DataFrame:
    """Estimate regional empty-leg totals from the P06 legs used by the scenario."""
    events = _regional_events_from_tracking(order_tracking, scenario_data.start_date)
    empty_legs = process_empty_legs(
        events, (scenario_data.end_date - scenario_data.start_date).total_seconds(),
        get_osmnx_graph(scenario_data.network_data.paths["hub_network"]),
    )
    metrics = ["distance", "travel_time", "energy_consumption_unloaded"]

    origin_legs = (
        hub_orders.groupby("origin_hub_id")[[f"origin_leg_{metric}" for metric in metrics]]
        .mean()
        .rename(columns={f"origin_leg_{metric}": f"origin_{metric}" for metric in metrics})
    )
    destination_legs = (
        hub_orders.groupby("destination_hub_id")[[f"destination_leg_{metric}" for metric in metrics]]
        .mean()
        .rename(columns={f"destination_leg_{metric}": f"destination_{metric}" for metric in metrics})
    )
    empty_legs = empty_legs.join(origin_legs, on="hub_id").join(destination_legs, on="hub_id")

    output_names = {
        "distance": "total_empty_leg_distance_m",
        "travel_time": "total_empty_travel_time",
        "energy_consumption_unloaded": "total_energy_consumption",
    }
    transfer_columns = {
        "distance": "cross_side_distance_m",
        "travel_time": "cross_side_travel_time_s",
        "energy_consumption_unloaded": "cross_side_energy_kwh",
    }
    for metric, output_name in output_names.items():
        empty_legs[output_name] = (
            pd.to_numeric(empty_legs[f"origin_{metric}"]).fillna(0) * empty_legs["empty_legs_waiting_truck"]
            + pd.to_numeric(empty_legs[f"destination_{metric}"]).fillna(0) * empty_legs["empty_legs_waiting_order"]
            + empty_legs[transfer_columns[metric]]
        )

    return empty_legs.drop(columns=[
        f"{leg_type}_{metric}"
        for leg_type in ["origin", "destination"]
        for metric in metrics
    ])


# Metric calculations

def _starts_with(series: pd.Series, prefixes: str | tuple[str, ...]) -> pd.Series:
    return series.fillna("").astype(str).str.startswith(prefixes)


def _sum_timedelta_hours(series: pd.Series) -> float:
    if series.empty:
        return 0.0
    return absorb_nan(pd.to_timedelta(series).dt.total_seconds().sum() / 3600)


def _mean_timedelta_hours(series: pd.Series) -> float:
    if series.empty:
        return 0.0
    return absorb_nan(pd.to_timedelta(series).dt.total_seconds().mean() / 3600)


def _calc_vehicle_time_blocks(vehicle_tracking: pd.DataFrame,
                              sim_start: datetime,
                              sim_end: datetime) -> tuple[dict, pd.DataFrame]:
    """
    Split each vehicle timeline into disjoint time blocks:
    idle, charging, relocation, operational (non-relocation), coupling (remaining).
    """
    sec_to_h = 1 / 3600

    if vehicle_tracking.empty:
        return {
            "idle_h": 0.0,
            "charging_h": 0.0,
            "relocation_h": 0.0,
            "operational_h": 0.0,
            "coupling_h": 0.0,
            "total_h": 0.0,
            "n_vehicles": 0
        }, pd.DataFrame()

    vt = vehicle_tracking.loc[
        _starts_with(vehicle_tracking["vehicle_id"], "h2h_truck"),
        ["vehicle_id", "timestamp", "event"],
    ].copy()
    if vt.empty:
        return {
            "idle_h": 0.0,
            "charging_h": 0.0,
            "relocation_h": 0.0,
            "operational_h": 0.0,
            "coupling_h": 0.0,
            "total_h": 0.0,
            "n_vehicles": 0
        }, pd.DataFrame()

    vt["timestamp"] = pd.to_datetime(vt["timestamp"])
    # Convert once, rather than constructing a Timedelta for every event.
    vt["_time_ns"] = (vt["timestamp"] - sim_start).dt.as_unit("ns").astype("int64")
    end_ns = (pd.Timestamp(sim_end) - pd.Timestamp(sim_start)).value
    sim_duration_s = (sim_end - sim_start).total_seconds()
    nat_ns = pd.NaT.value
    vt = vt.sort_values(["vehicle_id", "timestamp"])

    records = []

    for vehicle_id, grp in vt.groupby("vehicle_id", sort=False):
        # Preserve the original tie ordering, including the per-vehicle sort.
        grp = grp.sort_values("timestamp")

        idle_active = False
        charging_active = False
        relocation_active = False
        operational_active = False

        idle_s = 0.0
        charging_s = 0.0
        relocation_s = 0.0
        operational_s = 0.0
        coupling_s = 0.0

        current_t = 0

        for event_t, event_name in zip(grp["_time_ns"].tolist(), grp["event"].to_numpy()):
            if event_t == nat_ns:
                current_t = None
                continue
            if event_t < 0:
                continue
            if event_t > end_ns:
                break

            # Match Timedelta.total_seconds()'s microsecond precision.
            dt_s = (event_t - current_t) // 1000 / 1_000_000
            if dt_s > 0:
                if idle_active:
                    idle_s += dt_s
                elif charging_active:
                    charging_s += dt_s
                elif relocation_active:
                    relocation_s += dt_s
                elif operational_active:
                    operational_s += dt_s
                else:
                    coupling_s += dt_s

            # Update state for subsequent interval
            if event_name == "idle_start":
                idle_active = True
            elif event_name == "idle_end":
                idle_active = False
            elif event_name == "start_charging":
                charging_active = True
            elif event_name == "end_charging":
                charging_active = False
            elif event_name == "relocation_start":
                relocation_active = True
            elif event_name == "relocation_end":
                relocation_active = False
            elif event_name == "hub_departure":
                # Relocation trips also log hub_departure/hub_arrival and must be excluded.
                if not relocation_active:
                    operational_active = True
            elif event_name == "hub_arrival":
                if not relocation_active:
                    operational_active = False

            current_t = event_t

        # Close remaining interval until simulation end.
        dt_s = (end_ns - current_t) // 1000 / 1_000_000 if current_t is not None else float("nan")
        if dt_s > 0:
            if idle_active:
                idle_s += dt_s
            elif charging_active:
                charging_s += dt_s
            elif relocation_active:
                relocation_s += dt_s
            elif operational_active:
                operational_s += dt_s
            else:
                coupling_s += dt_s

        total_s = idle_s + charging_s + relocation_s + operational_s + coupling_s

        # Guardrail: all blocks must partition the full simulation duration.
        if abs(total_s - sim_duration_s) > 1e-6:
            raise ValueError(
                f"Time block sum mismatch for {vehicle_id}: "
                f"{total_s} != {sim_duration_s} seconds"
            )

        records.append({
            "vehicle_id": vehicle_id,
            "idle_h": idle_s * sec_to_h,
            "charging_h": charging_s * sec_to_h,
            "relocation_h": relocation_s * sec_to_h,
            "operational_h": operational_s * sec_to_h,
            "coupling_h": coupling_s * sec_to_h,
            "total_h": total_s * sec_to_h
        })

    per_vehicle = pd.DataFrame(records)
    totals = {
        "idle_h": float(per_vehicle["idle_h"].sum()),
        "charging_h": float(per_vehicle["charging_h"].sum()),
        "relocation_h": float(per_vehicle["relocation_h"].sum()),
        "operational_h": float(per_vehicle["operational_h"].sum()),
        "coupling_h": float(per_vehicle["coupling_h"].sum()),
        "total_h": float(per_vehicle["total_h"].sum()),
        "n_vehicles": int(per_vehicle["vehicle_id"].nunique())
    }
    return totals, per_vehicle


def _calc_average_load_kw(energy_provision: pd.DataFrame,
                          hub_stats: pd.DataFrame,
                          sim_start: datetime,
                          sim_end: datetime) -> float:
    """
    Average load across all hubs and full simulation time.
    Missing hub-timestamp entries in energy_provision are treated as 0 kW.
    """
    sim_duration_h = (pd.to_datetime(sim_end) - pd.to_datetime(sim_start)).total_seconds() / 3600
    n_hubs = hub_stats["hub_id"].nunique()
    total_energy_kwh = float(energy_provision["energy_charged_kwh"].sum()) if not energy_provision.empty else 0.0

    if sim_duration_h <= 0 or n_hubs <= 0:
        return 0.0

    return total_energy_kwh / (sim_duration_h * n_hubs)


def _loaded_all_order_delay_averages(hub_orders, non_hub_orders, postprocessed_orders):
    """Average delays over the lead-time population (completed hub and loaded non-hub/postprocessed orders).

    Postprocessed orders have no operational delay, but their planned stops (eta - min_route_eta)
    are system delay and are already part of their lead time, so they must enter the numerator too.
    """
    populations = [
        hub_orders.loc[hub_orders.completed],
        non_hub_orders.loc[non_hub_orders.completed & non_hub_orders.loaded],
        postprocessed_orders.loc[postprocessed_orders.loaded],
    ]
    count = sum(len(frame) for frame in populations)
    averages = {
        f"avg_{kind}_delay_loaded_all_orders_h": (
            sum(_sum_timedelta_hours(frame[f"{kind}_delay"]) for frame in populations) / count
            if count else 0.
        ) for kind in ("operational", "system")
    }
    averages["avg_total_delay_loaded_all_orders_h"] = sum(averages.values())
    return averages


def _calc_storage_capacities(energy_storage: pd.DataFrame, scenario_data: ScenarioData):
    energy_storage = energy_storage.sort_values(['hub_id', 'timestamp']).copy()
    energy_storage['next_ts'] = energy_storage.groupby('hub_id')['timestamp'].shift(-1).fillna(scenario_data.end_date)
    energy_storage['duration'] = (energy_storage['next_ts'] - energy_storage['timestamp']).dt.total_seconds()

    # weighted values
    weighted = energy_storage[['storage_capacity_all_vehicles', 'storage_capacity_connected_vehicles']].multiply(energy_storage['duration'], axis=0)
    avg_storage = (
        weighted
        .groupby(energy_storage['hub_id'])
        .sum()
        .div(energy_storage.groupby('hub_id')['duration'].sum(), axis=0)
        .reset_index()
    )

    connected_storage_capacity = avg_storage['storage_capacity_connected_vehicles'].sum()
    theoretical_storage_capacity = avg_storage['storage_capacity_all_vehicles'].sum()

    return connected_storage_capacity, theoretical_storage_capacity


def _calc_non_h2h_boundary_charging(non_hub_order_data):
    completed = non_hub_order_data["completed"].astype(bool)
    before_highway_charging = non_hub_order_data["stops"].apply(
        lambda stops: sum(
            float(stop.get("energy_charged") or 0.0)
            for stop in stops
            if isinstance(stop, dict) and stop.get("break_type") == "before_highway"
        )
    ).sum()
    after_highway_charging = non_hub_order_data.loc[completed, "stops"].apply(
        lambda stops: sum(
            float(stop.get("energy_charged") or 0.0)
            for stop in stops
            if isinstance(stop, dict) and stop.get("break_type") == "after_highway"
        )
    ).sum()

    public_boundary_charging = before_highway_charging + after_highway_charging
    boundary_consumption = (
        non_hub_order_data["ec_first_leg"].sum()
        + non_hub_order_data.loc[completed, "ec_last_leg"].sum()
    )
    # MATSim's initial SOC is recorded after the first leg and its before-highway
    # charging, while the final tracked SOC precedes the non-simulated last leg
    # and any after-highway charging. Together with the non-H2H SOC inventory
    # delta, this correction reconstructs one private end-of-trip recharge over
    # the complete journey; these terms are not separate private consumptions.
    private_boundary_charging = boundary_consumption - public_boundary_charging
    return public_boundary_charging, private_boundary_charging


def _calc_public_charging(energy_provision, non_hub_order_data):
    energy_charged_sim = energy_provision["energy_charged_kwh"].sum()
    public_boundary_charging, private_boundary_charging = _calc_non_h2h_boundary_charging(
        non_hub_order_data
    )
    publicly_charged_energy = energy_charged_sim + public_boundary_charging
    return publicly_charged_energy, private_boundary_charging


def _calc_public_charging_stops_energy(stops: list[dict]) -> float:
    """Sum boundary recharges and highway battery replenishment in kWh."""
    if stops is None:
        return 0.0
    return sum(
        float(stop.get(
            "energy_charged"
            if stop.get("break_type") in {"before_highway", "after_highway"}
            else "energy_consumed"
        ) or 0.0)
        for stop in stops
        if isinstance(stop, dict)
    )


def _count_charged_non_hub_orders(orders: pd.DataFrame, order_tracking: pd.DataFrame) -> int:
    completed = orders.loc[orders["completed"].astype(bool)]
    charging_events = order_tracking.loc[order_tracking["event"].eq("charging_start"), "order_id"]
    charged_in_simulation = completed["order_id"].isin(charging_events)
    charged_off_highway = completed["stops"].map(
        lambda stops: any(
            stop["break_type"] in {"before_highway", "after_highway"} and stop["energy_charged"] > 0
            for stop in stops
        )
    )
    return int((charged_in_simulation | charged_off_highway).sum())


def _calc_l4_regional_private_charging(hub_order_data, empty_legs):
    origin_leg_consumption = hub_order_data['origin_leg_energy_consumption_loaded'].sum()
    destination_leg_consumption = hub_order_data['destination_leg_energy_consumption_loaded'].where(hub_order_data['completed']).sum()
    empty_legs_consumption = empty_legs['total_energy_consumption'].sum()
    return origin_leg_consumption + destination_leg_consumption + empty_legs_consumption


def _calc_postprocessing_charging(postprocessing_orders):
    public_charging = postprocessing_orders["public_charging_kwh"].sum()
    private_charging = postprocessing_orders["energy_consumption_kwh"].sum() - public_charging
    return public_charging, private_charging


def _calc_battery_inventory_delta(
        vehicles: pd.DataFrame,
        vehicle_tracking: pd.DataFrame,
        battery_capacity_kwh: float,
) -> tuple[float, float]:
    initial_soc = vehicles.set_index("vehicle_id")["initial_soc"].astype(float)
    final_soc = initial_soc.copy()

    if not vehicle_tracking.empty:
        tracking = vehicle_tracking.copy()
        tracking["timestamp"] = pd.to_datetime(tracking["timestamp"], errors="coerce")
        tracking = tracking.dropna(subset=["vehicle_id", "timestamp", "soc"])
        if not tracking.empty:
            last_soc = (
                tracking
                .sort_values("timestamp")
                .groupby("vehicle_id")["soc"]
                .last()
                .astype(float)
            )
            common_vehicle_ids = final_soc.index.intersection(last_soc.index)
            final_soc.loc[common_vehicle_ids] = last_soc.loc[common_vehicle_ids]

    inventory_delta_kwh = (initial_soc - final_soc) * battery_capacity_kwh
    h2h_mask = inventory_delta_kwh.index.to_series().astype("string").str.startswith(
        "h2h_truck_",
        na=False,
    )
    h2h_inventory_delta_kwh = float(inventory_delta_kwh.loc[h2h_mask].sum())
    non_h2h_inventory_delta_kwh = float(inventory_delta_kwh.loc[~h2h_mask].sum())
    return h2h_inventory_delta_kwh, non_h2h_inventory_delta_kwh


def _calc_network_comparison(scenario_id, order_frames, hub_stats, edge_usage, simulation_days):
    """Summarize planned endpoints, installed chargers and daily undirected traffic."""
    orders = pd.concat(
        [frame[["order_id", "loading_region", "unloading_region"]] for frame in order_frames],
        ignore_index=True,
    ).drop_duplicates("order_id")
    regions = orders.loading_region.value_counts().add(
        orders.unloading_region.value_counts(), fill_value=0,
    ).mul(365 / simulation_days)
    keys = [tuple(sorted((str(a), str(b)))) for a, b in
            zip(edge_usage.from_osm_id, edge_usage.to_osm_id)]
    edges = pd.Series(edge_usage.usage_count.to_numpy(dtype=float) / simulation_days,
                      index=keys).groupby(level=0).sum()
    return {
        "regions": pd.DataFrame({"scenario_id": scenario_id, "nuts_code": regions.index,
                                 "orders_per_year": regions.to_numpy(dtype=float)}),
        "hubs": pd.DataFrame({"scenario_id": scenario_id, "hub_id": hub_stats.hub_id.astype(str).to_numpy(),
                              "installed_chargers": hub_stats.available_chargers.to_numpy(dtype=float)}),
        "edges": pd.DataFrame({"scenario_id": scenario_id,
                               "from_osm_id": [key[0] for key in edges.index],
                               "to_osm_id": [key[1] for key in edges.index],
                               "daily_traversals": edges.to_numpy(dtype=float)}),
    }


def _calc_distances(vehicle_stats: pd.DataFrame, hub_order_data: pd.DataFrame, non_hub_order_data: pd.DataFrame,
                    postprocessing_order_data: pd.DataFrame, empty_legs: pd.DataFrame):

    distance_dict = {}

    finished_h2h_orders = hub_order_data[hub_order_data['completed']]
    finished_d2d_orders = non_hub_order_data[non_hub_order_data['completed']]

    # LOADED / UNLOADED
    # vehicle data, includes all directly simulated distances
    loaded_distance_vehicles = vehicle_stats["driven_distance_loaded_km"].sum()
    unloaded_distance_vehicles = vehicle_stats["driven_distance_unloaded_km"].sum()
    h2h_empty_relocation_distance = vehicle_stats.loc[
        _starts_with(vehicle_stats["vehicle_id"], "h2h"),
        "driven_distance_unloaded_km",
    ].sum()
    simulated_non_hub_unloaded_vehicle_distance = (
        unloaded_distance_vehicles - h2h_empty_relocation_distance
    )

    # h2h regional legs
    loaded_d2h_legs_distance = (hub_order_data['origin_leg_distance'].sum() + finished_h2h_orders['destination_leg_distance'].sum()) / 1000
    unloaded_d2h_legs_distance = empty_legs['total_empty_leg_distance_m'].sum() / 1000
    # d2d regional legs
    loaded_d2d_legs_distance = (non_hub_order_data[non_hub_order_data['loaded']]['len_first_leg'].sum()
                                + finished_d2d_orders[finished_d2d_orders['loaded']]['len_last_leg'].sum()) / 1000
    unloaded_d2d_legs_distance = (non_hub_order_data[non_hub_order_data['loaded'] == False]['len_first_leg'].sum()
                                + finished_d2d_orders[finished_d2d_orders['loaded'] == False]['len_last_leg'].sum()) / 1000

    # postprocessing data
    postprocessing_loaded_dist = postprocessing_order_data['len_route'].where(postprocessing_order_data['loaded']).sum() / 1000
    postprocessing_unloaded_dist = postprocessing_order_data['len_route'].where(postprocessing_order_data['loaded'] == False).sum() / 1000

    # sum all distances
    loaded_distance = loaded_distance_vehicles + postprocessing_loaded_dist + loaded_d2h_legs_distance + loaded_d2d_legs_distance
    unloaded_distance = unloaded_distance_vehicles + postprocessing_unloaded_dist + unloaded_d2h_legs_distance + unloaded_d2d_legs_distance
    simulated_unloaded_order_distance = (
        simulated_non_hub_unloaded_vehicle_distance + unloaded_d2d_legs_distance
    )
    unloaded_component_distances = {
        "h2h_empty_relocation_distance": h2h_empty_relocation_distance,
        "regional_empty_balancing_distance": unloaded_d2h_legs_distance,
        "simulated_unloaded_order_distance": simulated_unloaded_order_distance,
        "postprocessed_unloaded_order_distance": postprocessing_unloaded_dist,
    }
    unloaded_component_total = sum(unloaded_component_distances.values())
    if not math.isclose(unloaded_component_total, unloaded_distance, rel_tol=1e-9, abs_tol=1e-6):
        raise RuntimeError(
            "Unloaded distance component mismatch: "
            f"components={unloaded_component_total:.6f} km, total={unloaded_distance:.6f} km."
        )
    distance_dict['loaded_distance'] = loaded_distance
    distance_dict['unloaded_distance'] = unloaded_distance
    distance_dict.update(unloaded_component_distances)

    # AUTOMATED / MANUAL
    # vehicle data, includes all directly simulated distances
    manual_distance_d2d_vehicles = vehicle_stats.loc[_starts_with(vehicle_stats['vehicle_id'], 'manual'), 'driven_distance_total_km'].sum()
    automated_distance_h2h_vehicles = vehicle_stats.loc[_starts_with(vehicle_stats['vehicle_id'], 'h2h'), 'driven_distance_total_km'].sum()
    automated_distance_d2d_vehicles = vehicle_stats.loc[_starts_with(vehicle_stats['vehicle_id'], 'l5'), 'driven_distance_total_km'].sum()

    # h2h regional legs
    manual_distance_d2h = loaded_d2h_legs_distance + unloaded_d2h_legs_distance

    # d2d regional legs
    manual_distance_d2d_first_leg = non_hub_order_data.loc[_starts_with(non_hub_order_data['order_id'], 'manual'), 'len_first_leg'].sum() / 1000
    manual_distance_d2d_last_leg = finished_d2d_orders.loc[_starts_with(finished_d2d_orders['order_id'], 'manual'), 'len_last_leg'].sum() / 1000
    automated_distance_d2d_first_leg = non_hub_order_data.loc[_starts_with(non_hub_order_data['order_id'], 'l5'), 'len_first_leg'].sum() / 1000
    automated_distance_d2d_last_leg = finished_d2d_orders.loc[_starts_with(finished_d2d_orders['order_id'], 'l5'), 'len_last_leg'].sum() / 1000

    # postprocessing distances
    manual_distance_postprocessing = postprocessing_order_data.loc[_starts_with(postprocessing_order_data['order_id'], 'manual'), 'len_route'].sum() / 1000
    automated_distance_postprocessing = postprocessing_order_data.loc[_starts_with(postprocessing_order_data['order_id'], 'l5'), 'len_route'].sum() / 1000

    # sum all distances
    manual_distance = (manual_distance_d2d_vehicles + manual_distance_d2d_first_leg + manual_distance_d2d_last_leg + manual_distance_postprocessing
                       + manual_distance_d2h)
    automated_distance = (automated_distance_h2h_vehicles + automated_distance_d2d_vehicles +
                          automated_distance_d2d_first_leg + automated_distance_d2d_last_leg + automated_distance_postprocessing)
    distance_dict['manual_distance'] = manual_distance
    distance_dict['automated_distance'] = automated_distance

    loaded_unloaded_total = loaded_distance + unloaded_distance
    manual_automated_total = manual_distance + automated_distance
    distance_mismatch = loaded_unloaded_total - manual_automated_total
    if abs(distance_mismatch) >= 10:
        warnings.warn(
            "Distance sanity check mismatch: "
            f"loaded+unloaded={loaded_unloaded_total:.3f} km, "
            f"manual+automated={manual_automated_total:.3f} km, "
            f"delta={distance_mismatch:.3f} km. "
            f"components={{"
            f"loaded_distance_vehicles={loaded_distance_vehicles:.3f}, "
            f"unloaded_distance_vehicles={unloaded_distance_vehicles:.3f}, "
            f"loaded_d2h_legs_distance={loaded_d2h_legs_distance:.3f}, "
            f"unloaded_d2h_legs_distance={unloaded_d2h_legs_distance:.3f}, "
            f"loaded_d2d_legs_distance={loaded_d2d_legs_distance:.3f}, "
            f"unloaded_d2d_legs_distance={unloaded_d2d_legs_distance:.3f}, "
            f"postprocessing_loaded_dist={postprocessing_loaded_dist:.3f}, "
            f"postprocessing_unloaded_dist={postprocessing_unloaded_dist:.3f}, "
            f"manual_distance_d2d_vehicles={manual_distance_d2d_vehicles:.3f}, "
            f"automated_distance_h2h_vehicles={automated_distance_h2h_vehicles:.3f}, "
            f"automated_distance_d2d_vehicles={automated_distance_d2d_vehicles:.3f}, "
            f"manual_distance_d2d_first_leg={manual_distance_d2d_first_leg:.3f}, "
            f"manual_distance_d2d_last_leg={manual_distance_d2d_last_leg:.3f}, "
            f"automated_distance_d2d_first_leg={automated_distance_d2d_first_leg:.3f}, "
            f"automated_distance_d2d_last_leg={automated_distance_d2d_last_leg:.3f}, "
            f"manual_distance_postprocessing={manual_distance_postprocessing:.3f}, "
            f"automated_distance_postprocessing={automated_distance_postprocessing:.3f}"
            f"}}",
            RuntimeWarning,
            stacklevel=2,
        )

    distance_dict['h2h_distance'] = automated_distance_h2h_vehicles
    distance_dict['d2d_distance'] = (manual_distance_d2d_vehicles + automated_distance_d2d_vehicles + manual_distance_d2d_first_leg +
                                     manual_distance_d2d_last_leg + automated_distance_d2d_first_leg + automated_distance_d2d_last_leg +
                                     manual_distance_postprocessing + automated_distance_postprocessing)
    distance_dict['d2h_distance'] = manual_distance_d2h

    distance_dict['total_distance'] = manual_distance + automated_distance

    return distance_dict


def _calc_unloaded_operating_quantities(context: ScenarioEvaluationContext) -> dict:
    """Annual unloaded energy and manual hours using the existing vehicle split.

    Allocate H2H vehicle energy by recorded empty mileage, at the public rate.
    Regional balancing uses private electricity; unloaded orders retain their
    own public/private charging mix and productive manual driving hours.
    """
    tracking = context.vehicle_tracking
    battery = float(context.scenario_data.truck_battery_capacity)
    h2h = context.vehicle_stats.loc[_starts_with(context.vehicle_stats["vehicle_id"], "h2h")]
    empty_share = h2h["driven_distance_unloaded_km"].div(
        h2h["driven_distance_total_km"].replace(0, float("nan"))
    ).fillna(0)
    public_energy = (h2h["consumed_energy_kwh"] * empty_share).sum()

    empty = context.empty_legs
    private_energy = empty.total_energy_consumption.sum()
    driver_hours = empty.total_empty_travel_time.sum() / 3600

    orders = context.non_hub_order_data.loc[~context.non_hub_order_data.loaded.astype(bool)].copy()
    if not orders.empty:
        stats = context.vehicle_stats[context.vehicle_stats.vehicle_id.isin(orders.order_id)]
        energy = (stats.consumed_energy_kwh.sum() + orders.ec_first_leg.sum()
                  + orders.loc[orders.completed, "ec_last_leg"].sum())
        charging = tracking[tracking.vehicle_id.isin(orders.order_id)
                            & tracking.event.isin(["start_charging", "end_charging"])].copy()
        charging = charging.sort_values(["vehicle_id", "timestamp"], kind="stable")
        previous = charging.groupby("vehicle_id", sort=False)[["soc", "event"]].shift()
        ends = charging.event.eq("end_charging") & previous.event.eq("start_charging")
        public = (charging.loc[ends, "soc"] - previous.loc[ends, "soc"]).clip(lower=0).sum() * battery
        boundary_public, _ = _calc_non_h2h_boundary_charging(orders)
        public += boundary_public
        # SoC and vehicle energy are rounded independently in stored outputs.
        if public > energy + max(1, energy * 0.001):
            raise ValueError("Unloaded public charging exceeds consumed energy.")
        public = min(public, energy)
        public_energy += public
        private_energy += energy - public

    post = context.postprocessing_order_data.loc[~context.postprocessing_order_data.loaded.astype(bool)]
    post_public, post_private = _calc_postprocessing_charging(post)
    public_energy += post_public
    private_energy += post_private
    driver_hours += _calc_d2d_route_hours(
        orders.loc[_starts_with(orders["order_id"], "manual")],
        post.loc[_starts_with(post["order_id"], "manual")],
    )
    return {name: float(value) * context.scaling_factor for name, value in {
        "unloaded_public_energy_kwh": public_energy,
        "unloaded_private_energy_kwh": private_energy,
        "unloaded_driver_hours": driver_hours,
    }.items()}


def _calc_operating_times(time_totals: dict, hub_order_data: pd.DataFrame, non_hub_order_data: pd.DataFrame,
                          postprocessing_order_data: pd.DataFrame, empty_legs: pd.DataFrame):
    # h2h operator hours
    origin_leg_operator_hours = hub_order_data['origin_leg_travel_time'].sum() / 3600
    destination_leg_operator_hours = hub_order_data['destination_leg_travel_time'].where(hub_order_data['completed']).sum() / 3600
    empty_leg_operator_hours = empty_legs['total_empty_travel_time'].sum() / 3600
    h2h_driver_hours = origin_leg_operator_hours + destination_leg_operator_hours + empty_leg_operator_hours

    # d2d hours
    manual_orders = non_hub_order_data.loc[_starts_with(non_hub_order_data['order_id'], 'manual')]
    l5_orders = non_hub_order_data.loc[_starts_with(non_hub_order_data['order_id'], 'l5')]
    manual_postprocessing_orders = postprocessing_order_data.loc[_starts_with(postprocessing_order_data['order_id'], 'manual')]
    l5_postprocessing_orders = postprocessing_order_data.loc[_starts_with(postprocessing_order_data['order_id'], 'l5')]

    d2d_manual_driver_hours = _calc_d2d_route_hours(manual_orders, manual_postprocessing_orders)
    d2d_l5_automation_hours = _calc_d2d_route_hours(l5_orders, l5_postprocessing_orders)


    driver_hours = h2h_driver_hours + d2d_manual_driver_hours
    automation_hours = (time_totals['operational_h'] + time_totals['relocation_h'] + time_totals['coupling_h']
                        + d2d_l5_automation_hours)

    return driver_hours, automation_hours


def _calc_d2d_route_hours(non_hub_order_data, postprocessing_order_data):
    """Return productive route hours without scheduled charging or rest stops."""
    d2d_orders_travel_time = non_hub_order_data['travel_time'].sum()
    d2d_orders_scheduled_stop_time = non_hub_order_data['stops'].apply(
        lambda lst: sum(d.get('stop_duration', 0) for d in lst if isinstance(d, dict))
    ).sum()
    d2d_pending_travel_time = non_hub_order_data['travel_time_last_leg'].where(~non_hub_order_data['completed']).sum()

    d2d_order_hours = (
        d2d_orders_travel_time
        - d2d_orders_scheduled_stop_time
        - d2d_pending_travel_time
    ) / 3600
    d2d_postprocessing_hours = postprocessing_order_data['travel_time_route'].sum() / 3600

    d2d_operating_hours = d2d_order_hours + d2d_postprocessing_hours

    return d2d_operating_hours


REGIONAL_MANUAL_LEG_EVENTS = (
    ("regional_leg_departure", "trailer_dropped_off_mv"),
    ("trailer_picked_up_mv", "regional_leg_arrival"),
)


def _occupied_hours(departures, arrivals, start, end):
    elapsed = (arrivals.fillna(end).clip(upper=end) - departures.clip(lower=start)).dt.total_seconds()
    return elapsed.clip(lower=0).sum() / 3600


def manual_order_processing_hours(non_hub_orders, postprocessing_orders, order_tracking, start, end):
    """Total truck-hours occupied by direct trips and loaded manual regional legs."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    simulated = non_hub_orders.loc[_starts_with(non_hub_orders.order_id, "manual"), ["order_id", "timestamp"]]
    if not simulated.empty:
        tracking = order_tracking.loc[_starts_with(order_tracking.order_id, "manual")]
        last_event = tracking.drop_duplicates("order_id", keep="last").set_index("order_id")
        simulated = simulated.loc[simulated.order_id.isin(last_event.index)]
        arrival = last_event.timestamp.where(last_event.event.eq("non_hub_order_arrival"))
        departures = pd.to_datetime(simulated.timestamp) + pd.Timedelta(minutes=1)
        arrivals = pd.to_datetime(simulated.order_id.map(arrival))
        simulated_hours = _occupied_hours(departures, arrivals, start, end)
    else:
        simulated_hours = 0.

    modeled = postprocessing_orders.loc[_starts_with(postprocessing_orders.order_id, "manual")]
    departures = pd.to_datetime(modeled.timestamp)
    arrivals = departures + pd.to_timedelta(modeled.travel_time, unit="s")
    modeled_hours = _occupied_hours(departures, arrivals, start, end)

    regional_hours = 0.
    for departure_event, arrival_event in REGIONAL_MANUAL_LEG_EVENTS:
        departures = order_tracking.loc[order_tracking.event.eq(departure_event), ["order_id", "timestamp"]]
        arrivals = order_tracking.loc[order_tracking.event.eq(arrival_event), ["order_id", "timestamp"]]
        arrival_by_order = arrivals.drop_duplicates("order_id", keep="last").set_index("order_id").timestamp
        regional_hours += _occupied_hours(pd.to_datetime(departures.timestamp),
                                          pd.to_datetime(departures.order_id.map(arrival_by_order)), start, end)
    return simulated_hours + modeled_hours + regional_hours


def _calc_charge_point_utilization(hub_stats: pd.DataFrame):
    total_available_chargers = hub_stats['available_chargers'].sum()
    charge_point_utilization = hub_stats['avg_chargers_in_use'].sum() / total_available_chargers
    return round(charge_point_utilization * 100, 2)


def _calc_charger_peak_metrics(charging_points, hub_stats, sim_start, sim_end):
    """Find network peaks and time-weighted median occupancy in [start, end)."""
    start, end = pd.Timestamp(sim_start), pd.Timestamp(sim_end)
    if end <= start:
        raise ValueError("Charger peaks require a positive simulation duration.")
    capacity = hub_stats.set_index("hub_id")["available_chargers"]
    events = charging_points[["hub_id", "timestamp", "occupied_chargers"]].copy()
    events["timestamp"] = pd.to_datetime(events["timestamp"])
    events = events.sort_values(["hub_id", "timestamp"], kind="stable")
    # Carry pre-window occupancy forward; an event exactly at start overrides it.
    initial = events[events["timestamp"] < start].groupby("hub_id", sort=False).tail(1).copy()
    initial["timestamp"] = start
    events = pd.concat([initial, events[events["timestamp"].between(start, end, inclusive="left")]])
    events = events.drop_duplicates(["hub_id", "timestamp"], keep="last")
    events = events.sort_values(["hub_id", "timestamp"], kind="stable")
    peak = hub_peak_sum = median = 0
    if not events.empty:
        occupancy = pd.to_numeric(events["occupied_chargers"], errors="raise")
        limits = events["hub_id"].map(capacity)
        if occupancy.isna().any() or limits.isna().any() or (occupancy < 0).any() or (occupancy > limits).any():
            raise ValueError("Charger occupancy is invalid or exceeds available hub chargers.")
        events["occupied_chargers"] = occupancy
        previous = events.groupby("hub_id", sort=False)["occupied_chargers"].shift(fill_value=0)
        events["change"] = occupancy - previous
        # Apply all changes at a timestamp together to avoid artificial peaks.
        network = events.groupby("timestamp")["change"].sum().cumsum()
        peak = float(network.max())
        hub_peak_sum = float(events.groupby("hub_id")["occupied_chargers"].max().sum())
        # Include idle time before the first event and occupancy through end.
        timeline = network.reindex(network.index.union(pd.DatetimeIndex([start, end]))).sort_index().ffill().fillna(0)
        durations = (timeline.index[1:] - timeline.index[:-1]).asi8
        duration_by_occupancy = pd.Series(durations, index=timeline.iloc[:-1].to_numpy()).groupby(level=0).sum().sort_index()
        halfway = (int(durations.sum()) + 1) // 2
        median = float(duration_by_occupancy.index[duration_by_occupancy.cumsum() >= halfway][0])
    available = float(capacity.sum())
    return {
        "max_simultaneously_used_chargers": peak,
        "median_simultaneously_used_chargers": median,
        "sum_hub_peak_used_chargers": hub_peak_sum,
        "peak_charge_point_utilization": peak / available * 100 if available else float("nan"),
        "sum_hub_peak_charge_point_utilization": hub_peak_sum / available * 100 if available else float("nan"),
    }


def _calc_additional_grid_connection_kw(energy_provision: pd.DataFrame, scenario_data: ScenarioData) -> float:
    hub_peak_loads = energy_provision.groupby('hub_id')['power_kw'].max()
    hub_graph = get_osmnx_graph(scenario_data.network_data.paths["hub_network"])
    existing_grid_connections = pd.Series({
        data["hub_id"]: data["num_charging_points"] * EFFECTIVE_CHARGING_POWER_PER_GRID_CONNECTION_POINT_KW
        for _, data in hub_graph.nodes(data=True)
        if data.get("hub_id")
    })
    hub_shortfalls = hub_peak_loads.sub(existing_grid_connections, fill_value=0).clip(lower=0)
    return float(hub_shortfalls.sum())


def _calc_scaling_factor(scenario_data: ScenarioData):
    sim_duration = scenario_data.end_date - scenario_data.start_date
    scaling_interval = timedelta(days=365)
    scaling_factor = scaling_interval / sim_duration

    return scaling_factor


DIRECT_OPERATION_EVENTS = ("highway_entering", "hub_departure")


def _direct_vehicle_intervals(vehicle_tracking, vehicle_prefixes):
    intervals = vehicle_tracking.loc[
        _starts_with(vehicle_tracking["vehicle_id"], vehicle_prefixes), ["vehicle_id", "timestamp", "event"]
    ].copy()
    intervals["timestamp"] = pd.to_datetime(intervals["timestamp"], errors="coerce")
    intervals = intervals.dropna(subset=["timestamp"]).sort_values(["vehicle_id", "timestamp"])
    return intervals.assign(end_time=intervals.groupby("vehicle_id")["timestamp"].shift(-1))


def peak_l0_vehicles_in_operation(vehicle_tracking, start, end):
    """Count the largest overlap of simulated L0 driving intervals."""
    intervals = _direct_vehicle_intervals(vehicle_tracking, "manual_order_")
    driving = intervals.loc[intervals.event.isin(DIRECT_OPERATION_EVENTS)]
    starts = driving.timestamp.clip(lower=pd.Timestamp(start))
    stops = driving.end_time.fillna(pd.Timestamp(end)).clip(upper=pd.Timestamp(end))
    valid = starts.lt(stops)
    changes = pd.concat([starts[valid].value_counts(), -stops[valid].value_counts()])
    if changes.empty:
        return 0
    return int(changes.groupby(level=0).sum().cumsum().max())


def _calc_d2d_vehicle_usage_times(vehicle_tracking: pd.DataFrame, non_hub_order_data):
    travel_time_first_leg_h = non_hub_order_data['travel_time_first_leg'].sum() / 3600
    vehicle_tracking = _direct_vehicle_intervals(vehicle_tracking, ("manual_order_", "l5_order_"))
    vehicle_tracking["duration_s"] = (vehicle_tracking.end_time - vehicle_tracking.timestamp).dt.total_seconds()

    event_to_metric = {
        **dict.fromkeys(DIRECT_OPERATION_EVENTS, "operation_time"),
        "start_charging": "charging_time",
        "hub_arrival": "transition_time",
        "end_charging": "transition_time",
    }

    # unknown events default to transition_time
    vehicle_tracking["metric"] = vehicle_tracking["event"].map(event_to_metric).fillna("transition_time")

    valid_intervals = vehicle_tracking.dropna(subset=["duration_s"])
    valid_intervals = valid_intervals[valid_intervals["duration_s"] > 0]

    hours = (
        valid_intervals.groupby("metric")["duration_s"].sum()
        .reindex(["charging_time", "operation_time", "transition_time"], fill_value=0.0)
        / 3600
    )
    charging_time, operation_time, transition_time = hours
    return charging_time, operation_time + travel_time_first_leg_h, transition_time


def _average_annual_h2h_mileage(vehicle_stats: pd.DataFrame, scaling_factor: float) -> float:
    distances = vehicle_stats.loc[_starts_with(vehicle_stats["vehicle_id"], "h2h"), "driven_distance_total_km"]
    return absorb_nan(distances.mean() * scaling_factor)


def _vehicle_count_from_distance(distance_km: float, scaling_factor: float, annual_mileage_km: float) -> int:
    annual_distance_km = distance_km * scaling_factor
    if annual_distance_km <= 0:
        return 0
    return math.ceil(annual_distance_km / annual_mileage_km)


@lru_cache(maxsize=None)
def _get_conventional_route_lookup(network_id: str) -> pd.DataFrame:
    route_data = query_df_from_db(
        filename="query_hub_based_routes",
        cache_result=False,
        params={"network_id": network_id},
    )
    route_data = route_data[
        [
            "loading_region",
            "unloading_region",
            "len_route",
        ]
    ].drop_duplicates(subset=["loading_region", "unloading_region"])
    route_data["shortest_route_len_km"] = route_data["len_route"] / 1000
    return route_data.set_index(["loading_region", "unloading_region"])


def _add_shortest_route_len_from_lookup(order_data: pd.DataFrame, route_lookup: pd.DataFrame) -> pd.DataFrame:
    order_data = order_data.copy()
    if order_data.empty:
        order_data["shortest_route_len_km"] = pd.Series(dtype=float)
        return order_data
    route_index = pd.MultiIndex.from_frame(order_data[["loading_region", "unloading_region"]])
    order_data["shortest_route_len_km"] = route_index.map(route_lookup["shortest_route_len_km"])
    return order_data


@lru_cache(maxsize=None)
def _get_hub_route_energy_lookup(network_id: str) -> pd.DataFrame:
    hub_based_routes = query_df_from_db(
        "query_hub_based_routes",
        cache_result=False,
        params={"network_id": network_id},
    )
    route_lookup = hub_based_routes[
        [
            "route_id",
            "loading_region",
            "unloading_region",
            "ec_main_leg_loaded_kwh",
            "ec_main_leg_unloaded_kwh",
        ]
    ].rename(columns={
        "ec_main_leg_loaded_kwh": "hub_route_energy_loaded_kwh",
        "ec_main_leg_unloaded_kwh": "hub_route_energy_unloaded_kwh",
    })
    return route_lookup


def _add_hub_route_energy(hub_order_data: pd.DataFrame, scenario_data: ScenarioData) -> pd.DataFrame:
    hub_order_data = hub_order_data.copy()
    if hub_order_data.empty:
        hub_order_data["hub_route_energy_loaded_kwh"] = pd.Series(dtype=float)
        hub_order_data["hub_route_energy_unloaded_kwh"] = pd.Series(dtype=float)
        return hub_order_data

    route_lookup = _get_hub_route_energy_lookup(scenario_data.network_id)
    if "route_id" in hub_order_data.columns:
        indexed_lookup = route_lookup.set_index("route_id")
        route_index = hub_order_data["route_id"]
    else:
        indexed_lookup = route_lookup.set_index(["loading_region", "unloading_region"])
        route_index = pd.MultiIndex.from_frame(hub_order_data[["loading_region", "unloading_region"]])
    hub_order_data["hub_route_energy_loaded_kwh"] = route_index.map(
        indexed_lookup["hub_route_energy_loaded_kwh"]
    ).fillna(0)
    hub_order_data["hub_route_energy_unloaded_kwh"] = route_index.map(
        indexed_lookup["hub_route_energy_unloaded_kwh"]
    ).fillna(0)
    return hub_order_data


def _calc_hub_order_linehaul_hours(order_tracking: pd.DataFrame, order_ids: set[str]) -> float:
    if not order_ids:
        return 0.0

    tracking = order_tracking[order_tracking["order_id"].astype(str).isin(order_ids)].copy()
    tracking["timestamp"] = pd.to_datetime(tracking["timestamp"], errors="coerce")
    tracking = tracking.dropna(subset=["timestamp"]).sort_values(["order_id", "timestamp"])
    total_seconds = 0.0
    for _, order_events in tracking.groupby("order_id"):
        departure_time = None
        for event in order_events.itertuples(index=False):
            if event.event == "hub_departure":
                departure_time = event.timestamp
            elif event.event == "hub_arrival" and departure_time is not None:
                total_seconds += (event.timestamp - departure_time).total_seconds()
                departure_time = None
    return total_seconds / 3600


def _sum_timedelta_columns_hours(*series_list: pd.Series) -> float:
    return sum(_sum_timedelta_hours(series) for series in series_list)


def _recorded_h2h_inventory(scenario_id: str) -> float | None:
    stats_path = Path(FLEET_SIMULATION_OUTPUT_DATA_DIR, "results", "scenario_stats.parquet")
    if not stats_path.is_file():
        return None
    stats = pd.read_parquet(stats_path)
    if "available_l4_trucks" not in stats:
        return None
    scenario_ids = stats["scenario_id"].astype(str)
    recorded = stats.loc[scenario_ids.eq(scenario_id), "available_l4_trucks"]
    # CI may store an optimized run under its base ID.
    if recorded.empty and scenario_id.endswith("_opt"):
        recorded = stats.loc[scenario_ids.eq(scenario_id.removesuffix("_opt")), "available_l4_trucks"]
    return None if recorded.empty else float(recorded.iloc[-1])


def _fleet_operational_metrics(vehicles, regional_count, d2d_count, driver_hours,
                               automation_hours, coupling_hours, duration_hours, scaling_factor,
                               recorded_available=None):
    """Use supplied H2H inventory and calendar hours, not peak activity, as the fleet basis."""
    h2h_ids = vehicles.loc[_starts_with(vehicles["vehicle_id"], "h2h"), "vehicle_id"]
    if h2h_ids.duplicated().any():
        raise ValueError("Duplicate H2H vehicles in scenario inventory.")
    available = len(h2h_ids)
    if pd.notna(recorded_available) and available != recorded_available:
        raise ValueError(f"H2H inventory ({available}) disagrees with recorded fleet ({recorded_available}).")
    if duration_hours <= 0 or not math.isfinite(duration_hours):
        raise ValueError("Fleet utilization requires a positive simulation duration.")
    # Existing automation hours include coupling; all remaining hours are
    # driving/operating hours, including regional empty and cross-side legs.
    operating_hours = driver_hours + automation_hours - coupling_hours
    if not math.isfinite(operating_hours) or operating_hours < 0:
        raise ValueError("Invalid whole-fleet operating hours.")
    fleet = available + regional_count + d2d_count
    available_hours = fleet * duration_hours
    return {
        "num_available_h2h_trucks": available,
        "fleet_operational_hours": operating_hours * scaling_factor,
        "fleet_available_vehicle_hours": available_hours * scaling_factor,
        "fleet_operational_utilization_pct": operating_hours / available_hours * 100
        if available_hours > 0 else float("nan"),
    }


# Evaluation record builders

def _scenario_record_metadata(context: ScenarioEvaluationContext) -> dict:
    data = context.scenario_data
    return {
        "scenario_id": context.scenario_id,
        "opt_scenario": context.opt_scenario,
        "automation_mode": AUTOMATION_MODES[data.scenario_type],
        "reference_year": data.reference_year,
        "include_transit_traffic": data.include_transit_traffic,
        "truck_battery_capacity_kwh": data.truck_battery_capacity,
        "charging_power": data.charging_power,
        "min_soc": data.fleet_simulation_params["min_soc"],
    }


def _vehicle_time_metrics(hours, total_hours, vehicle_group, scaling_factor) -> dict:
    metrics = {}
    for activity, duration in hours.items():
        metrics[f"total_{activity}_time_{vehicle_group}_h"] = duration * scaling_factor
        metrics[f"share_{activity}_time_{vehicle_group}"] = duration / total_hours if total_hours else 0
    return metrics


def _build_long_haul_record(context: ScenarioEvaluationContext) -> dict:
    scenario_data = context.scenario_data
    scaling_factor = context.scaling_factor
    hub_order_data = context.hub_order_data
    non_hub_order_data = context.non_hub_order_data
    postprocessing_order_data = context.postprocessing_order_data
    order_tracking = context.order_tracking

    route_lookup = _get_conventional_route_lookup(scenario_data.network_id)
    hub_order_data = _add_shortest_route_len_from_lookup(hub_order_data, route_lookup)
    hub_order_data = _add_hub_route_energy(hub_order_data, scenario_data)

    non_hub_order_data = non_hub_order_data.copy()
    non_hub_order_data["shortest_route_len_km"] = non_hub_order_data["len_route"] / 1000
    postprocessing_order_data = postprocessing_order_data.copy()
    postprocessing_order_data["shortest_route_len_km"] = postprocessing_order_data["len_route"] / 1000

    hub_long = hub_order_data[
        hub_order_data["shortest_route_len_km"] > LONG_HAUL_ROUTE_LENGTH_THRESHOLD_KM
    ]
    non_hub_long = non_hub_order_data[
        non_hub_order_data["shortest_route_len_km"] > LONG_HAUL_ROUTE_LENGTH_THRESHOLD_KM
    ]
    post_long = postprocessing_order_data[
        postprocessing_order_data["shortest_route_len_km"] > LONG_HAUL_ROUTE_LENGTH_THRESHOLD_KM
    ]

    completed_hub = hub_long.loc[hub_long["completed"].astype(bool)]
    completed_non_hub = non_hub_long.loc[non_hub_long["completed"].astype(bool)]

    hub_linehaul_distance_km = completed_hub["route_len_km"].sum()
    hub_regional_distance_km = (
        completed_hub["origin_leg_distance"].sum()
        + completed_hub["destination_leg_distance"].sum()
    ) / 1000
    d2d_distance_km = completed_non_hub["len_route"].sum() / 1000 + post_long["len_route"].sum() / 1000
    total_distance_km = hub_linehaul_distance_km + hub_regional_distance_km + d2d_distance_km

    manual_non_hub = completed_non_hub.loc[_starts_with(completed_non_hub["order_id"], "manual")]
    l5_non_hub = completed_non_hub.loc[_starts_with(completed_non_hub["order_id"], "l5")]
    manual_post = post_long.loc[_starts_with(post_long["order_id"], "manual")]
    l5_post = post_long.loc[_starts_with(post_long["order_id"], "l5")]
    hub_linehaul_hours = _calc_hub_order_linehaul_hours(
        order_tracking,
        set(completed_hub["order_id"].astype(str)),
    )
    hub_regional_driver_hours = (
        completed_hub["origin_leg_travel_time"].sum()
        + completed_hub["destination_leg_travel_time"].sum()
    ) / 3600
    d2d_manual_driver_hours = _calc_d2d_route_hours(manual_non_hub, manual_post)
    d2d_l5_automation_hours = _calc_d2d_route_hours(l5_non_hub, l5_post)
    driver_hours = hub_regional_driver_hours + d2d_manual_driver_hours
    automation_hours = hub_linehaul_hours + d2d_l5_automation_hours

    d2d_public_charging = completed_non_hub["stops"].apply(_calc_public_charging_stops_energy).sum()
    d2d_route_consumption = completed_non_hub["ec_total"].sum()
    hub_public_charging = completed_hub["hub_route_energy_loaded_kwh"].sum()
    hub_private_charging = (
        completed_hub["origin_leg_energy_consumption_loaded"].sum()
        + completed_hub["destination_leg_energy_consumption_loaded"].sum()
    )
    post_public_charging, post_private_charging = _calc_postprocessing_charging(post_long)
    publicly_charged_energy = hub_public_charging + d2d_public_charging + post_public_charging
    privately_charged_energy = (
        hub_private_charging
        + (d2d_route_consumption - d2d_public_charging)
        + post_private_charging
    )

    completed_h2h_orders = len(completed_hub)
    completed_d2d_orders = len(completed_non_hub)
    completed_postprocessing_orders = len(post_long)
    completed_non_hub_orders = completed_d2d_orders + completed_postprocessing_orders
    h2h_orders = len(hub_long)
    post_long_with_charging_interaction = post_long[
        post_long["energy_consumption_kwh"] > scenario_data.truck_battery_capacity
    ]
    charged_d2d_orders = _count_charged_non_hub_orders(non_hub_long, order_tracking)
    orders_with_charging_interaction = (
        completed_h2h_orders
        + charged_d2d_orders
        + len(post_long_with_charging_interaction)
    )
    orders_without_charging_interaction = (
        completed_d2d_orders - charged_d2d_orders + len(post_long) - len(post_long_with_charging_interaction)
    )
    non_hub_orders = len(non_hub_long) + len(post_long)
    incomplete_h2h_orders = len(hub_long.loc[~hub_long["completed"].astype(bool)])
    incomplete_d2d_orders = len(non_hub_long.loc[~non_hub_long["completed"].astype(bool)])

    h2h_operational_delay = _sum_timedelta_hours(completed_hub["operational_delay"])
    d2d_operational_delay = _sum_timedelta_hours(completed_non_hub["operational_delay"])
    h2h_system_delay = _sum_timedelta_hours(completed_hub["system_delay"])
    d2d_system_delay = _sum_timedelta_columns_hours(completed_non_hub["system_delay"], post_long["system_delay"])
    h2h_total_delay = _sum_timedelta_hours(completed_hub["total_delay"])
    d2d_total_delay = _sum_timedelta_columns_hours(completed_non_hub["total_delay"], post_long["total_delay"])
    completed_delay_orders = completed_h2h_orders + completed_non_hub_orders

    lead_time_series = [
        completed_hub["lead_time"],
        completed_non_hub.loc[completed_non_hub["loaded"], "lead_time"],
        post_long.loc[post_long["loaded"], "lead_time"],
    ]
    lead_time_series = [series for series in lead_time_series if not series.empty]
    lead_times = pd.concat(lead_time_series) if lead_time_series else pd.Series(dtype="timedelta64[ns]")
    avg_lead_time_h = _mean_timedelta_hours(lead_times)
    avg_delay_h = (
        (h2h_total_delay + d2d_total_delay) / completed_delay_orders
        if completed_delay_orders else 0
    )

    h2h_mileage = _average_annual_h2h_mileage(context.vehicle_stats, scaling_factor)
    num_h2h_trucks = _vehicle_count_from_distance(hub_linehaul_distance_km, scaling_factor, h2h_mileage)
    num_d2h_trucks = _vehicle_count_from_distance(hub_regional_distance_km, scaling_factor, REGIONAL_MILEAGE)
    num_d2d_trucks = _vehicle_count_from_distance(d2d_distance_km, scaling_factor, REGIONAL_MILEAGE)
    total_num_trucks = num_h2h_trucks + num_d2h_trucks + num_d2d_trucks
    # Cost basis: allocate the available H2H inventory by the long-haul share of completed linehaul.
    available_h2h = int(_starts_with(context.vehicles["vehicle_id"], "h2h").sum())
    all_linehaul_km = hub_order_data.loc[hub_order_data["completed"].astype(bool), "route_len_km"].sum()
    num_available_h2h_trucks = (
        math.ceil(available_h2h * hub_linehaul_distance_km / all_linehaul_km) if all_linehaul_km > 0 else 0
    )
    return {
        **_scenario_record_metadata(context),
        "long_haul_threshold_km": LONG_HAUL_ROUTE_LENGTH_THRESHOLD_KM,
        "completed_h2h_orders": completed_h2h_orders * scaling_factor,
        "completed_non_hub_orders": completed_non_hub_orders * scaling_factor,
        "completed_orders": (completed_h2h_orders + completed_non_hub_orders) * scaling_factor,
        "h2h_orders": h2h_orders * scaling_factor,
        "orders_with_charging_interaction": orders_with_charging_interaction * scaling_factor,
        "orders_without_charging_interaction": orders_without_charging_interaction * scaling_factor,
        "non_hub_orders": non_hub_orders * scaling_factor,
        "orders": (h2h_orders + non_hub_orders) * scaling_factor,
        "incomplete_h2h_orders": incomplete_h2h_orders * scaling_factor,
        "incomplete_d2d_orders": incomplete_d2d_orders * scaling_factor,
        "incomplete_orders": (incomplete_h2h_orders + incomplete_d2d_orders) * scaling_factor,
        "num_h2h_trucks": num_h2h_trucks,
        "num_d2h_trucks": num_d2h_trucks,
        "num_d2d_trucks": num_d2d_trucks,
        "total_num_trucks": total_num_trucks,
        "num_available_h2h_trucks": num_available_h2h_trucks,
        "total_available_trucks": num_available_h2h_trucks + num_d2h_trucks + num_d2d_trucks,
        "h2h_distance_km": hub_linehaul_distance_km * scaling_factor,
        "d2h_distance_km": hub_regional_distance_km * scaling_factor,
        "d2d_distance_km": d2d_distance_km * scaling_factor,
        "total_distance_km": total_distance_km * scaling_factor,
        "driver_hours": driver_hours * scaling_factor,
        "automation_hours": automation_hours * scaling_factor,
        "automated_hours_share": automation_hours / (automation_hours + driver_hours)
        if automation_hours + driver_hours else 0,
        "publicly_charged_energy_kwh": publicly_charged_energy * scaling_factor,
        "privately_charged_energy_kwh": privately_charged_energy * scaling_factor,
        "share_public_charging": publicly_charged_energy / (publicly_charged_energy + privately_charged_energy)
        if publicly_charged_energy + privately_charged_energy else 0,
        "total_operational_delay_h": (h2h_operational_delay + d2d_operational_delay) * scaling_factor,
        "total_system_delay_h": (h2h_system_delay + d2d_system_delay) * scaling_factor,
        "total_delay_h": (h2h_total_delay + d2d_total_delay) * scaling_factor,
        "avg_delay_h": avg_delay_h,
        "avg_lead_time_h": avg_lead_time_h,
    }


def _build_evaluation_record(context: ScenarioEvaluationContext) -> dict:
    scenario_data = context.scenario_data
    hub_stats = context.hub_stats
    active_vehicles = context.active_vehicles
    vehicles = context.vehicles
    vehicle_stats = context.vehicle_stats
    vehicle_tracking = context.vehicle_tracking
    energy_provision = context.energy_provision
    energy_storage = context.energy_storage
    empty_legs = context.empty_legs
    hub_order_data = context.hub_order_data
    non_hub_order_data = context.non_hub_order_data
    postprocessing_order_data = context.postprocessing_order_data
    scaling_factor = context.scaling_factor

    time_totals, _ = _calc_vehicle_time_blocks(vehicle_tracking, scenario_data.start_date, scenario_data.end_date)
    distance_dict = _calc_distances(vehicle_stats, hub_order_data, non_hub_order_data, postprocessing_order_data, empty_legs)

    scn_dict = _scenario_record_metadata(context)

    scn_dict["total_num_chargers"] = hub_stats['available_chargers'].sum()
    max_active_h2h_trucks = active_vehicles['active_vehicles'].max()
    num_h2h_trucks = int(absorb_nan(max_active_h2h_trucks))
    num_d2h_vehicles = _vehicle_count_from_distance(distance_dict["d2h_distance"], scaling_factor, REGIONAL_MILEAGE)
    num_d2d_vehicles = _vehicle_count_from_distance(distance_dict["d2d_distance"], scaling_factor, REGIONAL_MILEAGE)
    scn_dict["total_num_trucks"] = num_h2h_trucks + num_d2h_vehicles + num_d2d_vehicles
    scn_dict["num_h2h_trucks"] = num_h2h_trucks
    scn_dict["num_d2h_trucks"] = num_d2h_vehicles
    scn_dict["num_d2d_trucks"] = num_d2d_vehicles
    scn_dict["max_operating_l0_trucks"] = (
        peak_l0_vehicles_in_operation(vehicle_tracking, scenario_data.start_date, scenario_data.end_date)
        if scn_dict["automation_mode"] == "L0" else 0
    )

    h2h_hours = {
        "idle": time_totals["idle_h"],
        "charging": time_totals["charging_h"],
        "operation": time_totals["operational_h"],
        "relocation": time_totals["relocation_h"],
        "coupling": time_totals["coupling_h"],
    }
    scn_dict.update(_vehicle_time_metrics(h2h_hours, time_totals["total_h"], "h2h", scaling_factor))
    scn_dict["total_vehicle_simulation_time_h2h_h"] = time_totals["total_h"] * scaling_factor

    charging, operation, transition = _calc_d2d_vehicle_usage_times(vehicle_tracking, non_hub_order_data)
    d2d_hours = {"charging": charging, "operation": operation, "transition": transition}
    scn_dict.update(_vehicle_time_metrics(d2d_hours, sum(d2d_hours.values()), "d2d", scaling_factor))

    scn_dict["min_num_chargers_at_hub"] = hub_stats['available_chargers'].min()
    scn_dict["max_num_chargers_at_hub"] = hub_stats['available_chargers'].max()
    scn_dict["mean_num_chargers_per_hub"] = hub_stats['available_chargers'].mean()
    scn_dict["mean_charge_point_utilization"] = _calc_charge_point_utilization(hub_stats)
    scn_dict.update(_calc_charger_peak_metrics(
        context.charging_points, hub_stats, scenario_data.start_date, scenario_data.end_date,
    ))

    simulated_and_public_stop_charging, non_h2h_boundary_private_charging = _calc_public_charging(
        energy_provision,
        non_hub_order_data,
    )
    l4_regional_private_charging = _calc_l4_regional_private_charging(hub_order_data, empty_legs)
    postprocessing_public_charging, postprocessing_private_charging = _calc_postprocessing_charging(
        postprocessing_order_data
    )
    h2h_battery_inventory_delta, non_h2h_battery_inventory_delta = _calc_battery_inventory_delta(
        vehicles,
        vehicle_tracking,
        scenario_data.truck_battery_capacity,
    )
    publicly_charged_energy = (
        simulated_and_public_stop_charging
        + h2h_battery_inventory_delta
        + postprocessing_public_charging
    )
    privately_charged_energy = (
        postprocessing_private_charging
        + non_h2h_battery_inventory_delta
        + non_h2h_boundary_private_charging
    )
    if scn_dict["automation_mode"] == "L4":
        privately_charged_energy += l4_regional_private_charging

    scn_dict['publicly_charged_energy_kwh'] = publicly_charged_energy * scaling_factor
    scn_dict['privately_charged_energy_kwh'] = privately_charged_energy * scaling_factor
    total_charged_energy = publicly_charged_energy + privately_charged_energy
    scn_dict['share_public_charging'] = publicly_charged_energy / total_charged_energy if total_charged_energy else 0

    scn_dict['max_total_peak_load_kw'] = energy_provision.groupby('timestamp')['power_kw'].sum().max()
    scn_dict['max_peak_load_at_hub_kw'] = energy_provision['power_kw'].max()
    scn_dict['max_average_peak_load_kw'] = energy_provision.groupby("hub_id")["power_kw"].max().mean()
    scn_dict['additional_grid_connection_kw'] = _calc_additional_grid_connection_kw(
        energy_provision,
        scenario_data,
    )
    scn_dict["average_load_kw"] = _calc_average_load_kw(
        energy_provision=energy_provision,
        hub_stats=hub_stats,
        sim_start=scenario_data.start_date,
        sim_end=scenario_data.end_date
    )
    connected_storage_capacity, theoretical_storage_capacity = _calc_storage_capacities(energy_storage, scenario_data)
    scn_dict['avg_connected_storage_capacity_kwh'] = connected_storage_capacity
    scn_dict['avg_theoretical_storage_capacity_kwh'] = theoretical_storage_capacity

    driver_hours, automation_hours = _calc_operating_times(
        time_totals,
        hub_order_data,
        non_hub_order_data,
        postprocessing_order_data,
        empty_legs,
    )
    scn_dict['driver_hours'] = driver_hours * scaling_factor
    if scn_dict["automation_mode"] in ("L0", "L4"):
        _, direct_orders, modeled_orders = context.plot_input_orders
        order_processing_hours = manual_order_processing_hours(
            direct_orders, modeled_orders, context.order_tracking, scenario_data.start_date, scenario_data.end_date,
        )
        scn_dict["manual_order_processing_hours"] = (
            order_processing_hours + empty_legs.total_empty_travel_time.sum() / 3600
        ) * scaling_factor
    scn_dict['automation_hours'] = automation_hours * scaling_factor
    scn_dict.update(_fleet_operational_metrics(
        vehicles, num_d2h_vehicles, num_d2d_vehicles, driver_hours, automation_hours,
        time_totals["coupling_h"], (scenario_data.end_date - scenario_data.start_date).total_seconds() / 3600,
        scaling_factor, recorded_available=_recorded_h2h_inventory(context.scenario_id),
    ))
    # Insurance and tax are paid for every owned truck, so costs use the available H2H inventory.
    scn_dict["total_available_trucks"] = (
        scn_dict["num_available_h2h_trucks"] + num_d2h_vehicles + num_d2d_vehicles
    )
    scn_dict['automated_hours_share'] = automation_hours / (automation_hours + driver_hours)

    scn_dict["total_distance_km"] = distance_dict['total_distance'] * scaling_factor
    scn_dict["loaded_distance_share"] = distance_dict['loaded_distance'] / distance_dict['total_distance']
    scn_dict["h2h_empty_relocation_distance_km"] = (
        distance_dict["h2h_empty_relocation_distance"] * scaling_factor
    )
    scn_dict["regional_empty_balancing_distance_km"] = (
        distance_dict["regional_empty_balancing_distance"] * scaling_factor
    )
    scn_dict["regional_cross_side_distance_km"] = empty_legs["cross_side_distance_m"].sum() / 1000 * scaling_factor
    scn_dict["regional_cross_side_driver_hours"] = empty_legs["cross_side_travel_time_s"].sum() / 3600 * scaling_factor
    scn_dict["regional_cross_side_energy_kwh"] = empty_legs["cross_side_energy_kwh"].sum() * scaling_factor
    scn_dict["regional_cross_side_transfers"] = empty_legs["cross_side_transfers"].sum() * scaling_factor
    scn_dict["simulated_unloaded_order_distance_km"] = (
        distance_dict["simulated_unloaded_order_distance"] * scaling_factor
    )
    scn_dict["postprocessed_unloaded_order_distance_km"] = (
        distance_dict["postprocessed_unloaded_order_distance"] * scaling_factor
    )
    scn_dict["automated_distance_share"] = distance_dict['automated_distance'] / distance_dict['total_distance']
    scn_dict["avg_idle_h2h_trucks"] = hub_stats['avg_idle_trucks'].mean()
    scn_dict['avg_parking_trailers'] = hub_stats['avg_parked_trailers'].mean()
    scn_dict["avg_distance_h2h_truck_km"] = _average_annual_h2h_mileage(vehicle_stats, scaling_factor)
    scn_dict['h2h_distance_km'] = distance_dict['h2h_distance'] * scaling_factor
    scn_dict['h2h_distance_share'] = distance_dict['h2h_distance'] / distance_dict['total_distance']
    scn_dict['d2h_distance_km'] = distance_dict['d2h_distance'] * scaling_factor
    scn_dict['d2h_distance_share'] = distance_dict['d2h_distance'] / distance_dict['total_distance']
    scn_dict['d2d_distance_km'] = distance_dict['d2d_distance'] * scaling_factor
    scn_dict['d2d_distance_share'] = distance_dict['d2d_distance'] / distance_dict['total_distance']

    h2h_completed_orders = hub_order_data.loc[hub_order_data["completed"]]
    d2d_completed_orders = non_hub_order_data.loc[non_hub_order_data["completed"]]
    completed_h2h_orders = len(h2h_completed_orders)
    completed_non_hub_orders = len(d2d_completed_orders) + len(postprocessing_order_data)
    scn_dict['completed_h2h_orders'] = completed_h2h_orders * scaling_factor
    scn_dict['completed_non_hub_orders'] = completed_non_hub_orders * scaling_factor
    scn_dict['completed_orders'] = (completed_h2h_orders + completed_non_hub_orders) * scaling_factor

    scn_dict["completed_hub_linehaul_km"] = h2h_completed_orders.route_len_km.sum() * scaling_factor
    scn_dict["completed_hub_regional_km"] = (
        h2h_completed_orders.origin_leg_distance.sum() + h2h_completed_orders.destination_leg_distance.sum()
    ) * scaling_factor / 1000
    scn_dict["hub_traction_kwh"] = vehicle_stats.loc[
        _starts_with(vehicle_stats.vehicle_id, "h2h"), "consumed_energy_kwh"
    ].sum() * scaling_factor
    completed_h2h_distance_km = (
        h2h_completed_orders['route_len_km'].sum()
        + (
            h2h_completed_orders['origin_leg_distance'].sum()
            + h2h_completed_orders['destination_leg_distance'].sum()
        ) / 1000
    )
    completed_non_hub_distance_km = (
        d2d_completed_orders['len_route'].sum()
        + postprocessing_order_data['len_route'].sum()
    ) / 1000
    scn_dict['completed_order_distance_km'] = (
        completed_h2h_distance_km + completed_non_hub_distance_km
    ) * scaling_factor
    h2h_operational_delay = _sum_timedelta_hours(h2h_completed_orders['operational_delay'])
    d2d_operational_delay = _sum_timedelta_hours(d2d_completed_orders['operational_delay'])
    h2h_system_delay = _sum_timedelta_hours(h2h_completed_orders['system_delay'])
    d2d_system_delay = (
        _sum_timedelta_hours(d2d_completed_orders['system_delay'])
        + _sum_timedelta_hours(postprocessing_order_data['system_delay'])
    )
    h2h_total_delay = _sum_timedelta_hours(h2h_completed_orders['total_delay'])
    d2d_total_delay = (
        _sum_timedelta_hours(d2d_completed_orders['total_delay'])
        + _sum_timedelta_hours(postprocessing_order_data['total_delay'])
    )

    avg_operational_delay_h2h = h2h_operational_delay / completed_h2h_orders if completed_h2h_orders else 0
    avg_operational_delay_d2d = (
        d2d_operational_delay / completed_non_hub_orders if completed_non_hub_orders else 0
    )
    avg_system_delay_h2h = h2h_system_delay / completed_h2h_orders if completed_h2h_orders else 0
    avg_system_delay_d2d = d2d_system_delay / completed_non_hub_orders if completed_non_hub_orders else 0
    avg_total_delay_h2h = h2h_total_delay / completed_h2h_orders if completed_h2h_orders else 0
    avg_total_delay_d2d = d2d_total_delay / completed_non_hub_orders if completed_non_hub_orders else 0

    completed_delay_orders = completed_h2h_orders + completed_non_hub_orders
    if completed_delay_orders:
        avg_operational_delay = (h2h_operational_delay + d2d_operational_delay) / completed_delay_orders
        avg_system_delay = (h2h_system_delay + d2d_system_delay) / completed_delay_orders
        avg_total_delay = (h2h_total_delay + d2d_total_delay) / completed_delay_orders
    else:
        avg_operational_delay = 0
        avg_system_delay = 0
        avg_total_delay = 0

    scn_dict['total_operational_delay_h'] = (h2h_operational_delay + d2d_operational_delay) * scaling_factor
    scn_dict['avg_operational_delay'] = avg_operational_delay
    scn_dict['total_operational_delay_h2h_h'] = h2h_operational_delay * scaling_factor
    scn_dict['avg_operational_delay_h2h_h'] = avg_operational_delay_h2h
    scn_dict['total_operational_delay_d2d_h'] = d2d_operational_delay * scaling_factor
    scn_dict['avg_operational_delay_d2d_h'] = avg_operational_delay_d2d

    scn_dict['total_system_delay_h'] = (h2h_system_delay + d2d_system_delay) * scaling_factor
    scn_dict['avg_system_delay'] = avg_system_delay
    scn_dict['total_system_delay_h2h_h'] = h2h_system_delay * scaling_factor
    scn_dict['avg_system_delay_h2h_h'] = avg_system_delay_h2h
    scn_dict['total_system_delay_d2d_h'] = d2d_system_delay * scaling_factor
    scn_dict['avg_system_delay_d2d_h'] = avg_system_delay_d2d

    scn_dict['total_delay_h'] = (h2h_total_delay + d2d_total_delay) * scaling_factor
    scn_dict['avg_delay'] = avg_total_delay
    scn_dict['total_delay_h2h_h'] = h2h_total_delay * scaling_factor
    scn_dict['avg_delay_h2h_h'] = avg_total_delay_h2h
    scn_dict['total_delay_d2d_h'] = d2d_total_delay * scaling_factor
    scn_dict['avg_delay_d2d_h'] = avg_total_delay_d2d

    # Hub orders are loaded shipments; exclude empty non-hub and postprocessed orders.
    scn_dict.update(_loaded_all_order_delay_averages(
        hub_order_data, non_hub_order_data, postprocessing_order_data,
    ))
    avg_lead_time_h2h = _mean_timedelta_hours(h2h_completed_orders['lead_time'])
    all_d2d_lead_times = pd.concat(
        [
            non_hub_order_data.loc[
                non_hub_order_data['completed'] & non_hub_order_data['loaded'], 'lead_time'
            ],
            postprocessing_order_data.loc[postprocessing_order_data['loaded'], 'lead_time'],
        ],
        ignore_index=True,
    )
    completed_lead_time_d2d_orders = len(all_d2d_lead_times)
    avg_lead_time_d2d = _mean_timedelta_hours(all_d2d_lead_times)
    completed_lead_time_orders = completed_h2h_orders + completed_lead_time_d2d_orders
    if completed_lead_time_orders:
        scn_dict['avg_lead_time_h'] = (
            ((completed_h2h_orders * avg_lead_time_h2h)
             + (completed_lead_time_d2d_orders * avg_lead_time_d2d))
            / completed_lead_time_orders
        )
    else:
        scn_dict['avg_lead_time_h'] = 0
    scn_dict['avg_lead_time_h2h_h'] = avg_lead_time_h2h
    scn_dict['avg_lead_time_d2d_h'] = avg_lead_time_d2d

    incomplete_h2h_orders = len(hub_order_data[~hub_order_data['completed']])
    incomplete_d2d_orders = len(non_hub_order_data[~non_hub_order_data['completed']])
    h2h_orders = completed_h2h_orders + incomplete_h2h_orders
    non_hub_orders = completed_non_hub_orders + incomplete_d2d_orders
    scn_dict['h2h_orders'] = h2h_orders * scaling_factor
    scn_dict['non_hub_orders'] = non_hub_orders * scaling_factor
    scn_dict['orders'] = (h2h_orders + non_hub_orders) * scaling_factor
    scn_dict['incomplete_h2h_orders'] = incomplete_h2h_orders * scaling_factor
    scn_dict['incomplete_d2d_orders'] = incomplete_d2d_orders * scaling_factor
    scn_dict['incomplete_orders'] = (incomplete_h2h_orders + incomplete_d2d_orders) * scaling_factor
    incomplete_h2h_distance_km = hub_order_data.loc[~hub_order_data['completed'], 'route_len_km'].sum()
    incomplete_d2d_distance_km = non_hub_order_data.loc[~non_hub_order_data['completed'], 'len_route'].sum() / 1000
    scn_dict['incomplete_distance_km'] = (
        incomplete_h2h_distance_km + incomplete_d2d_distance_km
    ) * scaling_factor

    scn_dict.update(_calc_unloaded_operating_quantities(context))
    return scn_dict


# Evaluation entry points and full and long-haul outputs

def evaluate_long_haul_scenarios(scenario_ids: list) -> pd.DataFrame:
    """Evaluate the long-haul results for the requested scenarios."""
    records = [_build_long_haul_record(_load_scenario_evaluation_context(scn)) for scn in scenario_ids]
    return _write_evaluation_results(pd.DataFrame(records), 'long_haul_evaluation_results.parquet')


def _write_scenario_vehicle_details(context, detail_dir):
    scenario_id = context.scenario_id
    vehicles = context.vehicle_stats.assign(
        scenario_id=scenario_id, vehicle_id=context.vehicle_stats.vehicle_id.astype(str),
    ).sort_values("vehicle_id")
    schema = DETAIL_SCHEMAS["vehicles"]
    pq.write_table(pa.Table.from_pandas(vehicles, schema=schema, preserve_index=False),
                   detail_dir / f"{scenario_id}_vehicles.parquet", compression="zstd")

def _evaluate_scenario_records(scenario_id: str, *, detail_dir: Path) -> tuple[dict, dict, dict]:
    context = _load_scenario_evaluation_context(scenario_id)
    complete, summaries = _evaluate_context(context, detail_dir)
    return complete, _build_long_haul_record(context), summaries


def _evaluate_context(context, detail_dir):
    complete = _build_evaluation_record(context)
    summaries = {**context.network_comparison_summary, **prepare_scenario_plot_summaries(context)}
    summaries["hub_stats"] = context.hub_stats.drop(columns="available_chargers").rename(
        columns={"total_arrivals": "recorded_total_arrivals"},
    ).assign(scenario_id=context.scenario_id, hub_id=context.hub_stats.hub_id.astype(str))
    summaries["grid_evaluation"] = pd.DataFrame([{
        key: complete[key] for key in [*GRID_KEYS, *GRID_EVALUATION_COLUMNS]
    }])
    _write_scenario_vehicle_details(context, detail_dir)
    return complete, summaries


def evaluate_scenarios_with_long_haul(
        scenario_ids: list, *, workers: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate fleet-wide and long-haul metrics together and write the results.

    :param scenario_ids: Scenario output IDs to evaluate in the supplied order.
    :param workers: Positive worker count. One evaluates sequentially.
    :return: Pair of DataFrames containing fleet-wide and long-haul results respectively.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    with TemporaryDirectory() as temporary:
        detail_dir = Path(temporary)
        evaluate = partial(_evaluate_scenario_records, detail_dir=detail_dir)
        if workers > 1 and len(scenario_ids) > 1:
            # Spawn avoids inheriting DB connections or other parent-process state.
            with ProcessPoolExecutor(max_workers=min(workers, len(scenario_ids)), mp_context=get_context("spawn")) as pool:
                records = list(pool.map(evaluate, scenario_ids))
        else:
            records = [evaluate(scn) for scn in scenario_ids]

        write_evaluation_summaries([summary for _, _, summary in records], scenario_ids,
                                   Path(FLEET_SIMULATION_OUTPUT_DATA_DIR, "results"), detail_dir=detail_dir)
    evaluation_results = _write_evaluation_results(
        pd.DataFrame([complete for complete, _, _ in records]),
        'evaluation_results.parquet',
    )
    long_haul_evaluation_results = _write_evaluation_results(
        pd.DataFrame([long_haul for _, long_haul, _ in records]),
        'long_haul_evaluation_results.parquet',
    )
    return evaluation_results, long_haul_evaluation_results


def _write_evaluation_results(results_df: pd.DataFrame, output_filename: str) -> pd.DataFrame:
    results_dir = Path(FLEET_SIMULATION_OUTPUT_DATA_DIR, 'results')
    results_dir.mkdir(parents=True, exist_ok=True)
    float_cols = results_df.select_dtypes(include=['float']).columns
    results_df[float_cols] = results_df[float_cols].map(round_dynamically)
    results_df.to_parquet(results_dir / output_filename, index=False)
    return results_df




def evaluate_scenarios(scenario_ids: list):
    """
    Compute scenario metrics and write the evaluation results and plot summaries.

    :param scenario_ids: Scenario output IDs to evaluate, including the optimization suffix when applicable.
    :return: Evaluation DataFrame with one row per scenario.
    """
    with TemporaryDirectory() as temporary:
        detail_dir = Path(temporary)
        records, summaries = [], []
        for scenario_id in scenario_ids:
            complete, summary = _evaluate_context(_load_scenario_evaluation_context(scenario_id), detail_dir)
            records.append(complete)
            summaries.append(summary)
        write_evaluation_summaries(summaries, scenario_ids, Path(FLEET_SIMULATION_OUTPUT_DATA_DIR, "results"),
                                   detail_dir=detail_dir)
    return _write_evaluation_results(pd.DataFrame(records), 'evaluation_results.parquet')


# Scenario evaluation summaries

def _resample_events_to_minutes(events: pd.DataFrame, value_col: str, start, end) -> pd.DataFrame:
    """Hold each hub's last event value constant and sample it on a per-minute grid."""
    minute_index = pd.date_range(start, end, freq="min")
    minute_series = []
    for hub_id, hub_events in events.groupby("hub_id"):
        series = hub_events.drop_duplicates("timestamp", keep="last").set_index("timestamp")[value_col]
        series = series.reindex(series.index.union(minute_index)).ffill().reindex(minute_index).fillna(0)
        minute_series.append(pd.DataFrame({"hub_id": hub_id, value_col: series.to_numpy()}))
    return pd.concat(minute_series, ignore_index=True) if minute_series else pd.DataFrame(columns=["hub_id", value_col])

def _weighted_kde_values(sample: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """KDE evaluated on unique values weighted by their counts, equivalent to but far faster than the
    raw sample for the highly-repeated per-minute values (millions of points, few distinct values)."""
    values, counts = np.unique(sample, return_counts=True)
    return gaussian_kde(values, weights=counts)(coords)

def _relocation_arrival_mask(arrivals, vehicle_events) -> np.ndarray:
    """Match arrivals to the latest relocation interval and its destination."""
    starts = vehicle_events.loc[vehicle_events["event"].eq("relocation_start"),
                                ["vehicle_id", "timestamp"]].drop_duplicates()
    ends = vehicle_events.loc[vehicle_events["event"].eq("relocation_end"),
                              ["vehicle_id", "timestamp", "location"]].drop_duplicates()
    if starts.empty or arrivals.empty:
        return np.zeros(len(arrivals), dtype=bool)
    starts = starts.rename(columns={"timestamp": "relocation_start"})
    ends = ends.rename(columns={"timestamp": "relocation_end", "location": "destination"})
    intervals = pd.merge_asof(
        starts.sort_values("relocation_start"), ends.sort_values("relocation_end"),
        left_on="relocation_start", right_on="relocation_end", by="vehicle_id", direction="forward",
    )
    visits = arrivals.assign(arrival_index=np.arange(len(arrivals))).sort_values("timestamp")
    matched = pd.merge_asof(
        visits, intervals.sort_values("relocation_start"), left_on="timestamp",
        right_on="relocation_start", by="vehicle_id", direction="backward",
    ).sort_values("arrival_index")
    return (matched["relocation_start"].notna() & (
        matched["relocation_end"].isna()
        | (matched["timestamp"].le(matched["relocation_end"])
           & matched["location"].eq(matched["destination"]))
    )).to_numpy()

def _count_hub_arrivals(order_events, vehicle_events, hub_ids, start, end) -> pd.DataFrame:
    """Count physical arrival events, preserving repeat visits at different times."""
    counts = pd.DataFrame(index=pd.Index(sorted(set(hub_ids)), name="hub_id"))
    orders = order_events.loc[
        order_events["event"].isin(["regional_leg_hub_arrival", "hub_arrival"])
        & order_events["location"].isin(counts.index)
        & order_events["timestamp"].ge(start) & order_events["timestamp"].lt(end)
    ].drop_duplicates(["order_id", "timestamp", "location", "vehicle"])
    regional = orders["event"].eq("regional_leg_hub_arrival")
    carried = ~regional & orders["vehicle"].str.startswith("h2h_truck", na=False)
    for name, mask in [("regional", regional), ("l4_carried", carried)]:
        counts[name] = orders.loc[mask].groupby("location").size().reindex(counts.index, fill_value=0)
    trucks = vehicle_events.loc[
        vehicle_events["event"].eq("hub_arrival")
        & vehicle_events["vehicle_id"].str.startswith("h2h_truck", na=False)
        & vehicle_events["location"].isin(counts.index)
        & vehicle_events["timestamp"].ge(start) & vehicle_events["timestamp"].lt(end)
    ].drop_duplicates(["vehicle_id", "timestamp", "location"])
    counts["trucks"] = trucks.groupby("location").size().reindex(counts.index, fill_value=0)
    relocations = trucks.loc[_relocation_arrival_mask(trucks, vehicle_events)]
    counts["relocation_trucks"] = relocations.groupby("location").size().reindex(counts.index, fill_value=0)
    counts["other_trucks"] = counts["trucks"] - counts["relocation_trucks"]
    counts["trailers"] = counts[["regional", "l4_carried"]].sum(axis=1)
    matched = counts[["trailers", "trucks"]].min(axis=1)
    regular_fraction = matched.div(counts["trailers"].replace(0, np.nan)).fillna(0)
    for name in ("regional", "l4_carried"):
        counts[f"{name}_regular"] = counts[name] * regular_fraction
        counts[f"{name}_excess"] = counts[name] - counts[f"{name}_regular"]
    counts["trucks_regular"] = matched
    counts["trucks_excess"] = counts["trucks"] - matched
    truck_fraction = matched.div(counts["trucks"].replace(0, np.nan)).fillna(0)
    for name in ("relocation_trucks", "other_trucks"):
        counts[f"{name}_regular"] = counts[name] * truck_fraction
        counts[f"{name}_excess"] = counts[name] - counts[f"{name}_regular"]
    counts["total_arrivals"] = counts["trailers"] + counts["trucks"]
    return counts.reset_index().sort_values(
        ["total_arrivals", "hub_id"], ascending=[False, True], ignore_index=True,
    )

def _regional_order_flow_counts(orders, start, end):
    """Planned orders/year and count-weighted regional leg means for both directions."""
    seconds = (pd.Timestamp(end) - pd.Timestamp(start)).total_seconds()
    if seconds <= 0:
        raise ValueError("The simulation duration must be positive.")
    columns = ["loading_region", "unloading_region", "origin_hub_id", "destination_hub_id",
               "origin_leg_distance", "destination_leg_distance"]
    if orders[columns].isna().any().any():
        raise ValueError("Regional order flows require complete region, hub and leg-distance data.")
    distances = orders[["origin_leg_distance", "destination_leg_distance"]]
    if not np.isfinite(distances.to_numpy(dtype=float)).all() or distances.lt(0).any().any():
        raise ValueError("Regional leg distances must be finite and nonnegative.")
    if orders.order_id.duplicated().any():
        raise ValueError("Each planned hub order must appear exactly once.")
    factor = 365 * 86400 / seconds
    result = {}
    for direction, region, hub, distance in [
        ("outgoing", "loading_region", "origin_hub_id", "origin_leg_distance"),
        ("arriving", "unloading_region", "destination_hub_id", "destination_leg_distance"),
    ]:
        region_counts = orders.groupby(region).size().mul(factor).rename("orders_per_year")
        hub_counts = orders.groupby(hub)[distance].agg(legs_per_year="size", mean_leg_km="mean")
        hub_counts["legs_per_year"] *= factor
        hub_counts["mean_leg_km"] /= 1000
        hub_counts.index.name = "hub_id"
        result[direction] = region_counts, hub_counts
    return result

def _regional_pickup_matching(order_events, hub_orders, graph, start, end):
    """Partition final-destination arrivals using actual trailer availability times."""
    seconds = (pd.Timestamp(end) - pd.Timestamp(start)).total_seconds()
    if seconds <= 0:
        raise ValueError("The simulation duration must be positive.")
    hub_ids = sorted(str(data["hub_id"]) for _, data in graph.nodes(data=True))
    destinations = hub_orders[["order_id", "destination_hub_id"]]
    delivered = order_events[
        order_events.event.isin(["hub_arrival", "trailer_dropped_off_av"])
        & order_events.vehicle.str.startswith("h2h", na=False)
    ].merge(destinations, on="order_id", validate="many_to_one")
    delivered = delivered[delivered.location.eq(delivered.destination_hub_id)]
    arrivals = delivered[
        delivered.event.eq("hub_arrival") & delivered.timestamp.ge(start) & delivered.timestamp.lt(end)
    ].sort_values("timestamp").drop_duplicates("order_id").set_index("order_id")
    ready = delivered[delivered.event.eq("trailer_dropped_off_av")].merge(
        arrivals[["timestamp"]].rename(columns={"timestamp": "arrival_time"}),
        left_on="order_id", right_index=True, validate="many_to_one",
    )
    ready = ready[ready.timestamp.ge(ready.arrival_time)].groupby("order_id").timestamp.min()
    available = arrivals.copy()
    available["timestamp"] = ready.reindex(available.index)
    unavailable = available.timestamp.isna() | available.timestamp.ge(end)
    supply = order_events[
        order_events.event.eq("trailer_dropped_off_mv")
        & order_events.timestamp.ge(start) & order_events.timestamp.lt(end)
    ].drop_duplicates(["order_id", "timestamp", "location"])
    events = pd.concat([
        supply[["timestamp", "location"]].assign(delta=1),
        available.loc[~unavailable, ["timestamp", "location"]].assign(delta=-1),
    ], ignore_index=True)
    if not events.location.isin(hub_ids).all() or not arrivals.location.isin(hub_ids).all():
        raise ValueError("Arrival events reference hubs missing from the scenario graph.")
    events["seconds"] = (events.timestamp - pd.Timestamp(start)).dt.total_seconds()
    by_hub = {hub: [] for hub in hub_ids}
    for hub, group in events.groupby("location", sort=False):
        by_hub[hub] = [(time, 0, 0, delta) for time, delta in zip(group.seconds, group.delta)]
    counts = process_empty_legs(by_hub, seconds, graph, arrival_matching=True).set_index("hub_id")
    counts["arriving_orders"] = arrivals.groupby("location").size().reindex(counts.index, fill_value=0)
    counts["empty_approach_orders"] += available.loc[unavailable].groupby("location").size().reindex(counts.index, fill_value=0)
    columns = ["matched_local_orders", "matched_related_orders", "empty_approach_orders"]
    if not counts[columns].sum(axis=1).eq(counts.arriving_orders).all():
        raise ValueError("Pickup matching must account for every destination arrival exactly once.")
    return counts[["arriving_orders", *columns]].mul(365 * 86400 / seconds).reset_index()

def _empty_h2h_edge_flows(vehicle_events, graph, start, end):
    """Annual completed empty trips, reconstructed along directed fastest paths."""
    seconds = (pd.Timestamp(end) - pd.Timestamp(start)).total_seconds()
    if seconds <= 0:
        raise ValueError("The simulation duration must be positive.")
    events = vehicle_events[
        vehicle_events.vehicle_id.str.startswith("h2h", na=False)
        & vehicle_events.event.isin(["order_pickup", "order_dropoff", "hub_departure", "hub_arrival"])
    ].drop_duplicates(["vehicle_id", "timestamp", "event", "location"])
    events = events.sort_values(["vehicle_id", "timestamp"], kind="stable").copy()
    events["loaded"] = events.event.map({"order_pickup": 1., "order_dropoff": 0.}).groupby(
        events.vehicle_id, sort=False,
    ).ffill().fillna(0)
    trips = events[events.event.isin(["hub_departure", "hub_arrival"])].copy()
    previous = trips.groupby("vehicle_id", sort=False)[["event", "location", "timestamp", "loaded"]].shift()
    mask = (trips.event.eq("hub_arrival") & previous.event.eq("hub_departure") & previous.loaded.eq(0)
            & previous.timestamp.ge(start) & trips.timestamp.lt(end))
    pairs = pd.DataFrame({"origin": previous.loc[mask, "location"], "destination": trips.loc[mask, "location"]})
    pairs = pairs.groupby(["origin", "destination"]).size().rename("count").reset_index()
    nodes = {str(data["hub_id"]): node for node, data in graph.nodes(data=True)}

    def weight(u, v, data):
        return (min(float(edge["travel_time"]) for edge in data.values())
                if graph.is_multigraph() else float(data["travel_time"]))

    flows = {}
    for origin, group in pairs.groupby("origin", sort=False):
        if origin not in nodes:
            raise ValueError(f"Empty trip starts at unknown hub {origin}.")
        paths = nx.single_source_dijkstra_path(graph, nodes[origin], weight=weight)
        for row in group.itertuples():
            if row.destination not in nodes or nodes[row.destination] not in paths:
                raise ValueError(f"No reconstruction route for empty trip {origin} -> {row.destination}.")
            path = paths[nodes[row.destination]]
            for u, v in zip(path, path[1:]):
                key = tuple(sorted((str(u), str(v))))
                flows[key] = flows.get(key, 0) + row.count
    return pd.DataFrame([
        {"edge_key": key, "relocations_per_year": count * 365 * 86400 / seconds}
        for key, count in flows.items()
    ], columns=["edge_key", "relocations_per_year"])

def route_distribution(hub_orders, other_orders, network_id, annual_scaling_factor):
    route_lengths = []
    if not hub_orders.empty:
        route_lookup = _get_conventional_route_lookup(network_id)
        hub_orders = _add_shortest_route_len_from_lookup(hub_orders, route_lookup)
        route_lengths.append(hub_orders["shortest_route_len_km"])

    for orders in other_orders:
        if not orders.empty:
            route_lengths.append(orders["len_route"] / 1000)

    if not route_lengths:
        print("Skipping order route length distribution: no order route lengths available.")
        return

    route_length_df = pd.DataFrame({
        "shortest_route_len_km": pd.concat(route_lengths, ignore_index=True)
    }).dropna()
    route_length_df = route_length_df[route_length_df["shortest_route_len_km"] >= 0]
    if route_length_df.empty:
        print("Skipping order route length distribution: no finite order route lengths available.")
        return

    max_length = float(route_length_df["shortest_route_len_km"].max())
    bin_width_km = 50
    bins = np.arange(0, math.ceil(max_length / bin_width_km) * bin_width_km + bin_width_km, bin_width_km)
    order_counts, bin_edges = np.histogram(route_length_df["shortest_route_len_km"], bins=bins)
    distance_sums, _ = np.histogram(
        route_length_df["shortest_route_len_km"],
        bins=bins,
        weights=route_length_df["shortest_route_len_km"],
    )

    annual_order_counts_mn = order_counts * annual_scaling_factor / 1_000_000
    annual_distance_sums_bn_km = distance_sums * annual_scaling_factor / 1_000_000_000

    return pd.DataFrame(dict(bin_left=bin_edges[:-1], bin_right=bin_edges[1:],
                             annual_orders_mn=annual_order_counts_mn, annual_distance_bn_km=annual_distance_sums_bn_km))


def cost_advantage(order_costs, annualization_factor):
    numeric_columns = ["p10_route_length_km", "l0_cost_eur", "l4_cost_eur"]
    order_costs[numeric_columns] = order_costs[numeric_columns].apply(pd.to_numeric, errors="coerce")
    order_costs = order_costs.replace([np.inf, -np.inf], np.nan).dropna(subset=["p10_route_length_km", "l0_cost_eur"])
    if order_costs.empty:
        print("Skipping order cost-advantage plot: no valid route lengths and L0 costs available.")
        return

    bin_width_km = 50.0
    min_route_length = float(order_costs["p10_route_length_km"].min())
    max_route_length = float(order_costs["p10_route_length_km"].max())
    lower_edge = math.floor(min_route_length / bin_width_km) * bin_width_km
    upper_edge = (math.floor(max_route_length / bin_width_km) + 1) * bin_width_km
    bin_edges = np.arange(lower_edge, upper_edge + bin_width_km * 0.5, bin_width_km)
    order_costs["route_length_bin"] = pd.cut(
        order_costs["p10_route_length_km"],
        bins=bin_edges,
        include_lowest=True,
        right=False,
    )
    missing_l4 = order_costs["l4_cost_eur"].isna()
    # Requested accounting convention: unavailable L4 counts as the full
    # L0 cost in favor of L0, rather than a comparable alternative cost.
    cost_delta = (order_costs["l0_cost_eur"] - order_costs["l4_cost_eur"]).where(
        ~missing_l4, -order_costs["l0_cost_eur"],
    )
    order_costs["l4_order_count"] = cost_delta.gt(0).astype(float)
    order_costs["l0_order_count"] = -(missing_l4 | cost_delta.lt(0)).astype(float)
    order_costs["cost_advantage_eur"] = cost_delta

    plot_df = (
        order_costs
        .dropna(subset=["route_length_bin"])
        .groupby("route_length_bin", observed=False)
        .agg(
            l4_order_count=("l4_order_count", "sum"),
            l0_order_count=("l0_order_count", "sum"),
            average_cost_advantage_eur=("cost_advantage_eur", "mean"),
            bin_order_count=("cost_advantage_eur", "size"),
            total_cost_advantage_eur=("cost_advantage_eur", "sum"),
        )
        .reset_index()
    )
    if plot_df.empty:
        print("Skipping order cost-advantage plot: no populated route-length buckets available.")
        return

    plot_df["route_length_km"] = plot_df["route_length_bin"].apply(
        lambda interval: interval.mid
    ).astype(float)
    plot_df["l4_orders_mn"] = plot_df["l4_order_count"] * annualization_factor / 1_000_000
    plot_df["l0_orders_mn"] = plot_df["l0_order_count"] * annualization_factor / 1_000_000
    plot_df["yearly_cost_advantage_mn_eur"] = (
        plot_df["total_cost_advantage_eur"] * annualization_factor / 1_000_000
    ).where(plot_df["bin_order_count"].gt(0))
    return plot_df.drop(columns="route_length_bin").assign(bin_left=bin_edges[:-1], bin_right=bin_edges[1:])


def bucket_order_distances_by_route_length(
        scenario_data: list[dict],
        bin_width_km: float = 50.0,
        max_length_km=None,
) -> pd.DataFrame:
    """
    Summarize annualized order counts and distances by route length.

    :param scenario_data: Scenario records with H2H, D2H, and D2D distance arrays, annualization factors, and automation levels.
    :param bin_width_km: Width of each route length bin in kilometres.
    :param max_length_km: Optional limit for bin construction. Defaults to the longest route.
    :return: DataFrame of mean annual totals across scenarios for each automation level and route length bin.
    """
    if not scenario_data:
        return pd.DataFrame()

    max_length_km = max_length_km if max_length_km is not None else max(
        float(np.concatenate([
            record["h2h_distance_km"] + record["d2h_distance_km"],
            record["d2d_distance_km"],
        ]).max())
        for record in scenario_data
    )
    bin_edges = np.arange(0, max_length_km + bin_width_km, bin_width_km)

    scenario_buckets = []
    for record in scenario_data:
        hub_total_km = record["h2h_distance_km"] + record["d2h_distance_km"]
        order_df = pd.DataFrame({
            "route_length_km": np.concatenate([hub_total_km, record["d2d_distance_km"]]),
            "h2h_distance_km": np.concatenate([record["h2h_distance_km"], np.zeros_like(record["d2d_distance_km"])]),
            "d2h_distance_km": np.concatenate([record["d2h_distance_km"], np.zeros_like(record["d2d_distance_km"])]),
            "d2d_distance_km": np.concatenate([np.zeros_like(hub_total_km), record["d2d_distance_km"]]),
            "hub_order": np.concatenate([np.ones_like(hub_total_km), np.zeros_like(record["d2d_distance_km"])]),
        })
        order_df["route_length_bin"] = pd.cut(
            order_df["route_length_km"], bins=bin_edges, include_lowest=True, right=False
        )
        bucket_summary = (
            order_df
            .groupby("route_length_bin", observed=False)
            .agg(
                h2h_distance_km=("h2h_distance_km", "sum"),
                d2h_distance_km=("d2h_distance_km", "sum"),
                d2d_distance_km=("d2d_distance_km", "sum"),
                hub_orders=("hub_order", "sum"),
                total_orders=("hub_order", "count"),
            )
            .reset_index()
        )
        bucket_summary["non_hub_orders"] = bucket_summary["total_orders"] - bucket_summary["hub_orders"]
        for column in ["h2h_distance_km", "d2h_distance_km", "d2d_distance_km", "hub_orders", "non_hub_orders"]:
            bucket_summary[column] *= record["annualization_factor"]
        bucket_summary["automation_mode"] = record["automation_mode"]
        bucket_summary["route_length_km"] = bucket_summary["route_length_bin"].apply(
            lambda interval: interval.mid
        ).astype(float)
        scenario_buckets.append(bucket_summary)

    combined = pd.concat(scenario_buckets, ignore_index=True)
    return (
        combined
        .groupby(["automation_mode", "route_length_km"], as_index=False)[
            ["h2h_distance_km", "d2h_distance_km", "d2d_distance_km", "hub_orders", "non_hub_orders"]
        ]
        .mean()
    )


def _charging_power_on_grid(power, scenario_id, start, end, timestep):
    if end <= start or not np.isfinite(timestep) or timestep <= 0:
        raise ValueError("Charging power requires a positive duration and timestep.")
    timestamps = pd.date_range(start, end, freq=pd.Timedelta(seconds=timestep), inclusive="left")
    power = power.copy()
    power["timestamp"] = pd.to_datetime(power["timestamp"])
    power["power_kw"] = pd.to_numeric(power["power_kw"], errors="raise")
    power = power[power["timestamp"].ge(start) & power["timestamp"].lt(end)]
    if not power["timestamp"].isin(timestamps).all():
        raise ValueError(f"Charging power timestamps do not match the simulation timestep grid: {scenario_id}")
    return power, timestamps


def network_power_summary(power, scenario_id, start, end, timestep):
    """Total network MW on the full simulation grid, including idle timesteps."""
    power, timestamps = _charging_power_on_grid(
        power[["timestamp", "power_kw"]], scenario_id, start, end, timestep)
    values = power.groupby("timestamp")["power_kw"].sum().reindex(timestamps, fill_value=0).to_numpy() / 1000
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"Invalid total network power: {scenario_id}")
    return pd.DataFrame(dict(timestamp=timestamps.append(pd.DatetimeIndex([end])),
                             load_mw=np.append(values, values[-1])))




def constant_network_load_mw(curve):
    """Spread a post-step load curve's energy evenly over its actual duration."""
    times = pd.DatetimeIndex(curve.index)
    durations = times.to_series().diff().dt.total_seconds().iloc[1:].to_numpy()
    values = curve.to_numpy(dtype=float)[:-1]
    if (not len(durations) or not np.isfinite(durations).all() or (durations <= 0).any()
            or not np.isfinite(values).all() or (values < 0).any()):
        raise ValueError("Constant load requires finite nonnegative loads and increasing timestamps.")
    # The final sample only closes the post-step plot; it has no duration of its own.
    return float(np.dot(values, durations) / durations.sum())


def grid_connection_ids(related_hubs):
    """Map each hub to the first hub ID in its connected group."""
    links = nx.Graph()
    links.add_nodes_from(related_hubs)
    links.add_edges_from(
        (hub_id, str(related)) for hub_id, related in related_hubs.items() if str(related) in related_hubs
    )
    groups = (sorted(group) for group in nx.connected_components(links))
    return {hub_id: group[0] for group in groups for hub_id in group}


def _grid_connection_peak_loads(power, related_hubs):
    """Return each connection's peak simultaneous charging load in MW."""
    connection_ids = grid_connection_ids(related_hubs)
    load = power.assign(hub_id=power.hub_id.astype(str).map(connection_ids))
    simultaneous_kw = load.groupby(["hub_id", "timestamp"]).power_kw.sum()
    return (simultaneous_kw.groupby(level="hub_id").max() / 1000).rename("connection_peak_load_mw").reset_index()


def peak_load_scenario_pairs(power, scenarios, stats):
    """Choose fixed low/high peak scenarios for each automation level, never a rolling envelope."""
    scenarios = scenarios[scenarios.opt_scenario & scenarios.automation_mode.isin(["L0", "L4", "L5"])][
        ["scenario_id", "automation_mode"]].drop_duplicates()
    if scenarios.empty:
        return {}
    if scenarios.scenario_id.duplicated().any():
        raise ValueError("Each scenario must have exactly one automation level.")
    selected_stats = stats.loc[scenarios.scenario_id.str.removesuffix("_opt")]
    for column in ("network_id", "start_date", "end_date", "timestep_size"):
        if selected_stats[column].isna().any() or selected_stats[column].nunique() != 1:
            raise ValueError("Peak-load comparison requires a shared network and simulation time grid.")
    row = selected_stats.iloc[0]
    start, end = pd.Timestamp(row.start_date), pd.Timestamp(row.end_date)
    timestep = float(row.timestep_size)
    if end <= start or not np.isfinite(timestep) or timestep <= 0:
        raise ValueError("Peak-load comparison requires a positive duration and timestep.")
    expected = pd.date_range(start, end, freq=pd.Timedelta(seconds=timestep), inclusive="left").append(pd.DatetimeIndex([end]))
    curves = {}
    for scenario_id in scenarios.scenario_id:
        frame = power[power.scenario_id.eq(scenario_id)].sort_values("timestamp") if "scenario_id" in power else pd.DataFrame()
        if frame.empty or not pd.DatetimeIndex(frame.timestamp).equals(expected):
            raise RuntimeError(f"Missing or incomplete network power for {scenario_id}. Rerun evaluation.")
        values = frame.load_mw.to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid network load summary: {scenario_id}")
        curves[scenario_id] = pd.Series(values, index=expected)
    pairs = {}
    for mode in ("L0", "L4", "L5"):
        ids = scenarios.loc[scenarios.automation_mode.eq(mode), "scenario_id"]
        if ids.empty:
            continue
        ranked = pd.DataFrame([dict(scenario_id=sid, peak=float(curves[sid].max())) for sid in ids])
        low = ranked.sort_values(["peak", "scenario_id"]).iloc[0].scenario_id
        high = ranked.sort_values(["peak", "scenario_id"], ascending=[False, True]).iloc[0].scenario_id
        pairs[mode] = (low, high, curves[low], curves[high])
    return pairs






def prepare_scenario_plot_summaries(context):
    """Reuse the full evaluation context before it is released or long-haul filtered."""
    c = context
    data = c.scenario_data
    scenario_id = c.scenario_id
    if not c.opt_scenario:
        return {}
    hub_orders, non_hub, postprocessing = c.plot_input_orders
    mode = AUTOMATION_MODES[data.scenario_type]
    start, end = pd.Timestamp(data.start_date), pd.Timestamp(data.end_date)
    hours = (end - start).total_seconds() / 3600
    if hours <= 0:
        raise ValueError("Plot summaries require a positive simulation duration.")
    factor = 365 * 24 / hours
    summaries = {}
    summaries["grid_utilization"] = grid_utilization(c.energy_provision, hours,
        float(data.charging_power), float(data.truck_battery_capacity), mode)
    graph = nx.read_graphml(data.network_data.paths["hub_network"])
    related_hubs = {str(node["hub_id"]): node.get("related_hub") for _, node in graph.nodes(data=True)}
    summaries["grid_connection_peaks"] = _grid_connection_peak_loads(c.energy_provision, related_hubs)
    summaries["route_distribution"] = route_distribution(hub_orders,
        [non_hub, postprocessing], data.network_id, factor)
    h2h = hub_orders.route_len_km.to_numpy(dtype=float)
    d2h = (hub_orders.origin_leg_distance.astype(float) + hub_orders.destination_leg_distance.astype(float)).to_numpy() / 1000
    d2d = non_hub.loc[non_hub.loaded, "len_route"].to_numpy(dtype=float) / 1000
    # Retain per-scenario buckets, padding absent upper bins when averaging in the writer.
    if len(h2h) + len(d2d):
        maximum = float(np.concatenate([h2h + d2h, d2d]).max())
        summaries["distance_buckets"] = bucket_order_distances_by_route_length([dict(
            automation_mode=mode, annualization_factor=factor,
            h2h_distance_km=h2h, d2h_distance_km=d2h, d2d_distance_km=d2d)],
            max_length_km=maximum + 50).assign(max_route_length_km=maximum)
    if mode == "L4":
        counts = _count_hub_arrivals(c.order_tracking, c.vehicle_tracking, c.hub_stats.hub_id, start, end)
        transfers = c.empty_legs.set_index("hub_id")["cross_side_transfers"]
        counts["cross_side_transfers"] = counts.hub_id.map(transfers).fillna(0)
        summaries["arrivals"] = counts
        regions, flow_hubs = [], []
        for direction, (region_counts, hub_counts) in _regional_order_flow_counts(hub_orders, start, end).items():
            regions.append(region_counts.rename_axis("nuts_code").reset_index().assign(direction=direction))
            flow_hubs.append(hub_counts.reset_index().assign(direction=direction))
        summaries["flow_regions"] = pd.concat(regions, ignore_index=True)
        summaries["flow_hubs"] = pd.concat(flow_hubs, ignore_index=True)
        summaries["matching_hubs"] = _regional_pickup_matching(c.order_tracking, hub_orders, graph, start, end)
        edges = _empty_h2h_edge_flows(c.vehicle_tracking, graph, start, end)
        edges["from_osm_id"] = edges.edge_key.map(lambda key: key[0])
        edges["to_osm_id"] = edges.edge_key.map(lambda key: key[1])
        summaries["matching_edges"] = edges.drop(columns="edge_key")
        events = pd.read_parquet(Path(data.paths["output"], "parking_spots.parquet"),
                                 columns=["hub_id", "timestamp", "parking_trailers_count"])
        samples = _resample_events_to_minutes(events, "parking_trailers_count", start, end).parking_trailers_count
        values, counts = np.unique(samples.to_numpy(dtype=float), return_counts=True)
        summaries["parking_counts"] = pd.DataFrame(dict(value=values, count=counts,
            charging_power=float(data.charging_power), truck_battery_capacity_kwh=float(data.truck_battery_capacity)))
        path = Path(data.paths["input"], "order_cost_comparison.parquet")
        if path.is_file():
            summaries["cost_advantage"] = cost_advantage(pd.read_parquet(path,
                columns=["p10_route_length_km", "l0_cost_eur", "l4_cost_eur"]), factor)
    summaries["network_power"] = network_power_summary(c.energy_provision, scenario_id, start, end,
        float(data.fleet_simulation_params["timestep_size"]))
    return {name: frame.assign(scenario_id=scenario_id) for name, frame in summaries.items()
            if frame is not None}


def _histogram_percentile(values, counts, percentile):
    """NumPy's linear percentile on repeated samples without expanding them."""
    rank = (int(counts.sum()) - 1) * percentile / 100
    indices = np.searchsorted(np.cumsum(counts), [math.floor(rank), math.ceil(rank)], side="right")
    return float(np.interp(rank - math.floor(rank), [0, 1], values[indices]))


def parking_violin_summaries(histogram):
    rows = []
    if histogram.empty:
        return pd.DataFrame()
    for parameter in ("charging_power", "truck_battery_capacity_kwh"):
        pooled = histogram.groupby("value")["count"].sum().sort_index()
        p99 = _histogram_percentile(pooled.index.to_numpy(), pooled.to_numpy(), 99)
        for value, group in histogram.groupby(parameter, sort=True):
            hist = group.groupby("value")["count"].sum().sort_index()
            values, counts = hist.index.to_numpy(dtype=float), hist.to_numpy()
            coords = np.linspace(values[0], values[-1], 100)
            density = (np.ones(100) if len(values) == 1 else gaussian_kde(values, weights=counts)(coords))
            rows.append(dict(parameter=parameter, parameter_value=value, coords=coords, vals=density,
                mean=np.average(values, weights=counts), median=_histogram_percentile(values, counts, 50),
                min=values[0], max=values[-1], p99=p99))
    return pd.DataFrame(rows)


def write_evaluation_summaries(summaries, scenario_ids, results_dir, *, detail_dir=None):
    """Publish domain files with explicit scenario coverage at full precision."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    combined = {}
    names = [*PLOT_SUMMARY_FILES.values(), *ROUTE_LENGTH_METRICS, "hubs", "hub_stats", "arrivals", "flow_hubs", "matching_hubs",
             "regions", "flow_regions", "edges", "matching_edges", "grid_evaluation", "grid_connection_peaks"]
    for name in [*names, "parking_counts"]:
        frames = [summary[name] for summary in summaries if name in summary and not summary[name].empty]
        combined[name] = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["scenario_id"])
    buckets = combined["distance_buckets"]
    if not buckets.empty:
        maximum = float(buckets.max_route_length_km.max())
        end = np.arange(0, maximum + 50, 50)[-1]
        centers = np.arange(25, end, 50)
        padded = []
        for scenario_id, group in buckets.groupby("scenario_id", sort=False):
            frame = group.drop(columns="max_route_length_km").set_index("route_length_km").reindex(centers)
            frame["scenario_id"] = scenario_id
            frame["automation_mode"] = group.automation_mode.iloc[0]
            padded.append(frame.fillna(0).rename_axis("route_length_km").reset_index())
        combined["distance_buckets"] = pd.concat(padded, ignore_index=True)
    combined["parking"] = parking_violin_summaries(combined.pop("parking_counts"))
    _write_flat_summaries(combined, scenario_ids, results_dir, detail_dir)


def _merge_summaries(base, additional, keys, columns=None):
    if columns is not None:
        additional = additional.reindex(columns=[*keys, *columns])
    else:
        additional = additional.copy()
    if additional.empty:
        return base.reindex(columns=[*base.columns, *(c for c in additional if c not in base)])
    for key in keys:
        additional[key] = additional[key].astype(str)
    return base.merge(additional, on=keys, how="outer")


def _add_direction_columns(base, flows, keys, metrics):
    flows = flows.reindex(columns=[*keys, "direction", *metrics])
    for direction in ("outgoing", "arriving"):
        columns = {metric: f"{direction}_{metric}" for metric in metrics}
        directional = flows.loc[flows.direction.eq(direction), [*keys, *metrics]].rename(columns=columns)
        base = _merge_summaries(base, directional, keys)
    return base


def _route_length_summary(summaries):
    distance_buckets = summaries["distance_buckets"].reindex(columns=["scenario_id", "route_length_km",
                                                                       *ROUTE_LENGTH_METRICS["distance_buckets"]])
    distance_buckets = distance_buckets.assign(
        bin_left=distance_buckets.route_length_km - 25,
        bin_right=distance_buckets.route_length_km + 25,
    )
    routes = summaries["route_distribution"].reindex(columns=[*ROUTE_LENGTH_KEYS,
                                                               *ROUTE_LENGTH_METRICS["route_distribution"]])
    for name, frame in (("distance_buckets", distance_buckets), ("cost_advantage", summaries["cost_advantage"])):
        routes = routes.merge(frame.reindex(columns=[*ROUTE_LENGTH_KEYS, *ROUTE_LENGTH_METRICS[name]]),
                              on=ROUTE_LENGTH_KEYS, how="outer")
    routes = routes.astype({"bin_left": "int64", "bin_right": "int64"})
    return routes.sort_values(ROUTE_LENGTH_KEYS, ignore_index=True)


def _write_flat_summaries(combined, scenario_ids, results_dir, detail_dir):
    hubs = combined["hubs"].reindex(columns=[*HUB_KEYS, "installed_chargers"])
    hubs = _merge_summaries(hubs, combined["grid_connection_peaks"], HUB_KEYS, ["connection_peak_load_mw"])
    for name, columns in (("hub_stats", None), ("arrivals", ARRIVAL_COLUMNS), ("matching_hubs", MATCHING_COLUMNS)):
        hubs = _merge_summaries(hubs, combined[name], HUB_KEYS, columns)
    hubs = _add_direction_columns(hubs, combined["flow_hubs"], HUB_KEYS, HUB_FLOW_COLUMNS)
    regions = _add_direction_columns(combined["regions"].reindex(columns=[*REGION_KEYS, "orders_per_year"]),
                                     combined["flow_regions"], REGION_KEYS, REGION_FLOW_COLUMNS)
    edges = _merge_summaries(combined["edges"].reindex(columns=[*EDGE_KEYS, "daily_traversals"]),
                             combined["matching_edges"], EDGE_KEYS, ["relocations_per_year"])
    utilization = combined["grid_utilization"].reindex(columns=[*GRID_KEYS, *GRID_UTILIZATION_COLUMNS])
    grid = _merge_summaries(utilization, combined["grid_evaluation"], GRID_KEYS, GRID_EVALUATION_COLUMNS)
    parking = combined["parking"].reindex(columns=[*PARKING_KEYS, "coords", "vals", *PARKING_STATS])
    parking = parking.explode(["coords", "vals"], ignore_index=True)
    parking.insert(2, "point_index", parking.groupby(PARKING_KEYS, sort=False).cumcount())
    parking = parking.rename(columns={"coords": "parked_trailers", "vals": "density"})
    frames = {
        "hubs.parquet": hubs.sort_values(HUB_KEYS).rename(columns=HUB_ARRIVAL_EXPORT_NAMES),
        "regions.parquet": regions.sort_values(REGION_KEYS),
        "network_edges.parquet": edges.sort_values(EDGE_KEYS),
        "grid.parquet": grid,
        "grid_load.parquet": combined["network_power"],
        "parking_distribution.parquet": parking,
        ROUTE_LENGTH_FILE: _route_length_summary(combined),
    }
    metadata = {b"evaluation_summary_version": SUMMARY_VERSION, b"scenario_ids": json.dumps(list(scenario_ids)).encode()}
    with TemporaryDirectory(dir=results_dir) as temporary:
        staging_dir = Path(temporary)
        for filename, frame in frames.items():
            if "scenario_id" in frame:
                columns = ["scenario_id", *frame.columns.drop("scenario_id")]
                frame = frame[columns]
            table = pa.Table.from_pandas(frame, preserve_index=False)
            for key in ("scenario_id", "hub_id", "nuts_code", "from_osm_id", "to_osm_id"):
                if key in frame and table.schema.field(key).type != pa.string():
                    index = table.schema.get_field_index(key)
                    table = table.set_column(index, key, table[key].cast(pa.string()))
            table = table.replace_schema_metadata({**(table.schema.metadata or {}), **metadata})
            pq.write_table(table, staging_dir / filename, compression="zstd")
        filenames = list(frames)
        if detail_dir is not None:
            for name, schema in DETAIL_SCHEMAS.items():
                filename = f"{name}.parquet"
                with pa.output_stream(staging_dir / filename, buffer_size=8 * 1024 * 1024) as sink, \
                        pq.ParquetWriter(sink, schema.with_metadata(metadata), compression="zstd") as writer:
                    for scenario_id in sorted(scenario_ids):
                        with pq.ParquetFile(detail_dir / f"{scenario_id}_{filename}") as shard:
                            for batch in shard.iter_batches():
                                writer.write_batch(batch)
                filenames.append(filename)
        for filename in filenames:
            (staging_dir / filename).replace(results_dir / filename)
    for filename in LEGACY_EVALUATION_SUMMARY_FILES:
        (results_dir / filename).unlink(missing_ok=True)


def _read_summary(results_dir, filename, scenario_ids, *, network_only=False):
    """Load a saved plot summary."""
    path = Path(results_dir, filename)
    if not path.is_file():
        raise RuntimeError(f"Missing {filename}. Rerun evaluation to prepare evaluation summaries.")
    metadata = pq.read_schema(path).metadata or {}
    covered = set(json.loads(metadata.get(b"scenario_ids", b"[]")))
    requested = set(scenario_ids)
    has_coverage = requested <= covered if network_only else requested == covered
    if metadata.get(b"evaluation_summary_version") != SUMMARY_VERSION or not has_coverage:
        raise RuntimeError(f"Incompatible or incomplete {filename}. Rerun evaluation for all selected scenarios.")
    return pq.read_table(path).to_pandas()


def _select_summary(frame, keys, metrics):
    return frame[[*keys, *metrics]].dropna(subset=metrics, how="all").reset_index(drop=True)


def _direction_summary(frame, keys, metrics):
    parts = []
    for direction in ("outgoing", "arriving"):
        columns = {f"{direction}_{metric}": metric for metric in metrics}
        part = _select_summary(frame, keys, list(columns)).rename(columns=columns)
        parts.append(part.assign(direction=direction))
    return pd.concat(parts, ignore_index=True)


def _split_route_length_summary(routes):
    tables = {name: _select_summary(routes, ROUTE_LENGTH_KEYS, metrics)
              for name, metrics in ROUTE_LENGTH_METRICS.items()}
    for name in ("distance_buckets", "cost_advantage"):
        frame = tables[name]
        frame["route_length_km"] = (frame.bin_left + frame.bin_right) / 2
    tables["distance_buckets"] = tables["distance_buckets"].drop(columns=["bin_left", "bin_right"])
    tables["cost_advantage"] = tables["cost_advantage"].astype({"bin_left": "float64", "bin_right": "float64"})
    return tables


def read_plot_summaries(results_dir, scenario_ids):
    """Load flat exports and shape their columns for the existing plot interfaces."""
    hubs, regions, edges = (_read_summary(results_dir, filename, scenario_ids) for filename in NETWORK_SUMMARY_FILES)
    tables = {name: _read_summary(results_dir, filename, scenario_ids)
              for filename, name in PLOT_SUMMARY_FILES.items()}
    tables.update(_split_route_length_summary(_read_summary(results_dir, ROUTE_LENGTH_FILE, scenario_ids)))
    arrival_names = {exported: original for original, exported in HUB_ARRIVAL_EXPORT_NAMES.items()}
    tables["arrivals"] = _select_summary(hubs.rename(columns=arrival_names), HUB_KEYS, ARRIVAL_COLUMNS).sort_values(
        ["total_arrivals", "hub_id"], ascending=[False, True], ignore_index=True,
    )
    tables["matching_hubs"] = _select_summary(hubs, HUB_KEYS, MATCHING_COLUMNS)
    tables["flow_hubs"] = _direction_summary(hubs, HUB_KEYS, HUB_FLOW_COLUMNS)
    tables["flow_regions"] = _direction_summary(regions, REGION_KEYS, REGION_FLOW_COLUMNS)
    tables["matching_edges"] = _select_summary(edges, EDGE_KEYS, ["relocations_per_year"])
    tables["grid_utilization"] = _select_summary(tables["grid_utilization"], GRID_KEYS, GRID_UTILIZATION_COLUMNS)
    parking = tables["parking"].sort_values("point_index").rename(columns={"parked_trailers": "coords", "density": "vals"})
    tables["parking"] = parking.groupby(PARKING_KEYS, as_index=False).agg({
        "coords": list, "vals": list, **dict.fromkeys(PARKING_STATS, "first"),
    })
    return tables


def read_network_comparison_results(results_dir, scenario_ids, *, hub_metric="installed_chargers"):
    tables = {}
    for filename, name, keys, metric in zip(
        NETWORK_SUMMARY_FILES, ("hubs", "regions", "edges"), (HUB_KEYS, REGION_KEYS, EDGE_KEYS),
        (hub_metric, "orders_per_year", "daily_traversals"),
    ):
        frame = _read_summary(results_dir, filename, scenario_ids, network_only=True)
        tables[name] = _select_summary(frame[frame.scenario_id.isin(scenario_ids)], keys, [metric])
    return tables


def grid_utilization(energy_provision, hours, charging_power, battery, mode):
    """Compare mean hub load with the sum of the individual observed hub peaks."""
    energy = pd.to_numeric(energy_provision.energy_charged_kwh, errors="coerce")
    power = pd.to_numeric(energy_provision.power_kw, errors="coerce")
    capacity = float(power.groupby(energy_provision.hub_id).max().sum())
    if (np.isfinite(energy).all() and energy.ge(0).all() and np.isfinite(power).all()
            and power.ge(0).all() and np.isfinite(capacity) and capacity > 0 and np.isfinite(hours) and hours > 0
            and np.isfinite(battery) and battery > 0 and charging_power > 0):
        return pd.DataFrame([dict(
            automation_mode=mode, charging_power=charging_power,
            truck_battery_capacity_kwh=battery,
            total_connection_gw=capacity / 1e6,
            mean_grid_utilization_pct=100 * float(energy.sum()) / hours / capacity)])
    return pd.DataFrame()


# Cost evaluation

def _completed_hub_basis(full, input_dir, output_dir):
    if hasattr(full, "completed_hub_linehaul_km"):
        return full.completed_hub_linehaul_km, full.completed_hub_regional_km, full.hub_traction_kwh
    # Older evaluations do not persist these three aggregates.
    scenario = full.scenario_id
    orders = pd.read_parquet(input_dir / scenario / "hub_orders.parquet", columns=[
        "order_id", "route_len_km", "origin_leg_distance", "destination_leg_distance"])
    arrivals = pd.read_parquet(output_dir / scenario / "order_tracking.parquet", columns=["order_id"],
                               filters=[("event", "==", "regional_leg_arrival")])
    tracked = pd.read_parquet(input_dir / scenario / "eta_tracker.parquet", columns=["order_id"])
    completed = orders[orders.order_id.isin(arrivals.order_id) & orders.order_id.isin(tracked.order_id)]
    stats = pd.read_parquet(output_dir / scenario / "vehicle_stats.parquet",
                            columns=["vehicle_id", "consumed_energy_kwh"])
    if completed.order_id.duplicated().any() or (completed.empty and full.completed_h2h_orders):
        raise ValueError(f"Inconsistent completed hub orders for {scenario}.")
    scale = full.completed_h2h_orders / len(completed) if len(completed) else 0.
    return (completed.route_len_km.sum() * scale,
            (completed.origin_leg_distance.sum() + completed.destination_leg_distance.sum()) * scale / 1000,
            stats.loc[_starts_with(stats.vehicle_id, "h2h"), "consumed_energy_kwh"].sum() * scale)


def marginal_battery_scenarios(evaluation, long_haul=None, *, input_dir, output_dir, equal_energy_price=False):
    """Price the observed fleet or its distance-allocated long-haul share per scenario."""
    full_runs = evaluation.loc[evaluation.opt_scenario]
    if long_haul is not None:
        long_runs = long_haul.loc[long_haul.opt_scenario].set_index("scenario_id", verify_integrity=True)
        settings = ["automation_mode", "charging_power", "min_soc", "reference_year",
                    "include_transit_traffic", "truck_battery_capacity_kwh"]
        pd.testing.assert_frame_equal(full_runs.set_index("scenario_id")[settings].sort_index(),
                                      long_runs[settings].sort_index(), check_dtype=False)
        if not long_runs.long_haul_threshold_km.eq(LONG_HAUL_ROUTE_LENGTH_THRESHOLD_KM).all():
            raise ValueError("Unexpected route length threshold in long-haul evaluation.")

    def fraction(part, whole):
        if part == whole == 0:
            return 0.
        if whole <= 0 or not 0 <= part <= whole * (1 + 1e-6):
            raise ValueError(f"Invalid long-haul allocation {part} of {whole}")
        return min(part / whole, 1.)

    records = []
    for full in full_runs.itertuples(index=False):
        demand = full
        regional, direct = full.d2h_distance_km, full.d2d_distance_km
        public, private = full.publicly_charged_energy_kwh, full.privately_charged_energy_kwh
        distance = full.total_distance_km
        hub_fleet = round(full.num_available_h2h_trucks)
        if long_haul is not None:
            demand = long_runs.loc[full.scenario_id]
            hub_share = regional_share = hub_public = 0.
            direct_basis = full.completed_order_distance_km
            if full.automation_mode == "L4":
                linehaul, legs, traction = _completed_hub_basis(full, input_dir, output_dir)
                hub_share = fraction(demand.h2h_distance_km, linehaul)
                regional_share = fraction(demand.d2h_distance_km, legs)
                direct_basis -= linehaul + legs
                hub_public = min(public, traction)
            direct_share = fraction(demand.d2d_distance_km, direct_basis)
            direct *= direct_share
            regional *= regional_share
            hub = full.h2h_distance_km * hub_share
            distance = hub + regional + direct
            public = hub_public * hub_share + (public - hub_public) * direct_share
            private *= fraction(regional + direct, full.d2h_distance_km + full.d2d_distance_km)
            # Same basis as the long-haul evaluation: available inventory times linehaul share.
            hub_fleet = math.ceil(full.num_available_h2h_trucks * hub_share) if hub else 0
        fleet = hub_fleet + math.ceil(regional / REGIONAL_MILEAGE) + math.ceil(direct / AVERAGE_MILEAGE)
        records.append(dict(scenario_id=full.scenario_id, opt_scenario=True, automation_mode=full.automation_mode,
                            charging_power=full.charging_power, min_soc=full.min_soc, reference_year=full.reference_year,
                            include_transit_traffic=full.include_transit_traffic,
                            truck_battery_capacity_kwh=full.truck_battery_capacity_kwh, total_num_trucks=fleet,
                            total_available_trucks=fleet,
                            publicly_charged_energy_kwh=public, privately_charged_energy_kwh=private,
                            driver_hours=demand.driver_hours, total_distance_km=distance,
                            total_operational_delay_h=demand.total_operational_delay_h,
                            total_system_delay_h=demand.total_system_delay_h))
    quantities = pd.DataFrame.from_records(records)
    costs = _calculate_costs(quantities)
    quantities["total_opex"] = costs["total_opex"]
    if equal_energy_price:
        reference_year = int(quantities["reference_year"].iloc[0])
        private_price = get_cost_params(reference_year)["energy_private"][1]
        charged_energy = quantities["publicly_charged_energy_kwh"] + quantities["privately_charged_energy_kwh"]
        quantities["total_opex"] = costs["total_opex"] - costs["total_energy_costs"] + charged_energy * private_price
    quantities["opex_without_system_delay"] = quantities["total_opex"] - costs["system_delay_costs"]
    return quantities


def _calculate_costs(results_df):
    id_columns = ['scenario_id', 'opt_scenario', 'automation_mode',
                  'include_transit_traffic', 'truck_battery_capacity_kwh', 'charging_power',
                  'min_soc', 'reference_year']
    if "long_haul_threshold_km" in results_df.columns:
        id_columns.append("long_haul_threshold_km")
    costs_df = results_df[id_columns].copy()
    reference_years = results_df["reference_year"].unique()
    if len(reference_years) != 1:
        raise ValueError(f"Cost evaluation expects exactly one reference year, got {reference_years.tolist()}")
    cost_params = get_cost_params(reference_year=int(reference_years[0]))
    # COSTS
    # energy costs
    # - public charging
    costs_df['public_charging_costs'] = results_df['publicly_charged_energy_kwh'] * cost_params['energy_public'][1]
    costs_df['public_charging_costs_lb'] = results_df['publicly_charged_energy_kwh'] * cost_params['energy_public'][0]
    costs_df['public_charging_costs_ub'] = results_df['publicly_charged_energy_kwh'] * cost_params['energy_public'][2]
    # - private charging
    costs_df['private_charging_costs'] = results_df['privately_charged_energy_kwh'] * cost_params['energy_private'][1]
    costs_df['private_charging_costs_lb'] = results_df['privately_charged_energy_kwh'] * cost_params['energy_private'][0]
    costs_df['private_charging_costs_ub'] = results_df['privately_charged_energy_kwh'] * cost_params['energy_private'][2]
    # - total energy costs
    costs_df['total_energy_costs'] = costs_df['public_charging_costs'] + costs_df['private_charging_costs']
    costs_df['total_energy_costs_lb'] = costs_df['public_charging_costs_lb'] + costs_df['private_charging_costs_lb']
    costs_df['total_energy_costs_ub'] = costs_df['public_charging_costs_ub'] + costs_df['private_charging_costs_ub']
    # driver costs
    costs_df['driver_costs'] = results_df['driver_hours'] * cost_params['driver_salary'][1]
    costs_df['driver_costs_lb'] = results_df['driver_hours'] * cost_params['driver_salary'][0]
    costs_df['driver_costs_ub'] = results_df['driver_hours'] * cost_params['driver_salary'][2]
    # truck usage costs (no sensitivities)
    costs_df['maintenance_costs'] = results_df['total_distance_km'] * cost_params['truck_maintenance'][1]
    costs_df['tire_costs'] = results_df['total_distance_km'] * cost_params['truck_tires'][1]
    # Fixed truck costs apply to every owned truck (available fleet), not the peak active count.
    costs_df['insurance_costs'] = results_df["total_available_trucks"] * cost_params['truck_insurance'][1]
    costs_df['tax_costs'] = results_df['total_available_trucks'] * cost_params['truck_tax'][1]
    costs_df['truck_usage_costs'] = (costs_df['maintenance_costs'] + costs_df['tire_costs']
                                     + costs_df['insurance_costs'] + costs_df['tax_costs'])

    # delay costs
    operational_delay_costs = cost_params['delay']['operational_delay_costs']
    system_delay_costs = cost_params['delay']['system_delay_costs']
    costs_df['operational_delay_costs'] = results_df['total_operational_delay_h'] * operational_delay_costs[1]
    costs_df['operational_delay_costs_lb'] = results_df['total_operational_delay_h'] * operational_delay_costs[0]
    costs_df['operational_delay_costs_ub'] = results_df['total_operational_delay_h'] * operational_delay_costs[2]
    costs_df['system_delay_costs'] = results_df['total_system_delay_h'] * system_delay_costs[1]
    costs_df['system_delay_costs_lb'] = results_df['total_system_delay_h'] * system_delay_costs[0]
    costs_df['system_delay_costs_ub'] = results_df['total_system_delay_h'] * system_delay_costs[2]
    costs_df['total_delay_costs'] = costs_df['operational_delay_costs'] + costs_df['system_delay_costs']
    costs_df['total_delay_costs_lb'] = costs_df['operational_delay_costs_lb'] + costs_df['system_delay_costs_lb']
    costs_df['total_delay_costs_ub'] = costs_df['operational_delay_costs_ub'] + costs_df['system_delay_costs_ub']
    # total opex
    costs_df['total_opex'] = (
            costs_df['total_energy_costs'] + costs_df['driver_costs'] + costs_df['truck_usage_costs']
            + costs_df['total_delay_costs']
    )
    costs_df['total_opex_lb'] = (
            costs_df['total_energy_costs_lb'] + costs_df['driver_costs_lb'] + costs_df['truck_usage_costs']
            + costs_df['total_delay_costs_lb']
    )
    costs_df['total_opex_ub'] = (
            costs_df['total_energy_costs_ub'] + costs_df['driver_costs_ub'] + costs_df['truck_usage_costs']
            + costs_df['total_delay_costs_ub']
    )

    # Long-haul-only evaluation omits these unloaded-trip quantities.
    unloaded_columns = ["unloaded_public_energy_kwh", "unloaded_private_energy_kwh", "unloaded_driver_hours"]
    if all(column in results_df for column in unloaded_columns):
        unloaded_distance = results_df[[
            "h2h_empty_relocation_distance_km", "regional_empty_balancing_distance_km",
            "simulated_unloaded_order_distance_km", "postprocessed_unloaded_order_distance_km",
        ]].sum(axis=1)
        costs_df["unloaded_operating_costs"] = (
            results_df["unloaded_public_energy_kwh"] * cost_params["energy_public"][1]
            + results_df["unloaded_private_energy_kwh"] * cost_params["energy_private"][1]
            + results_df["unloaded_driver_hours"] * cost_params["driver_salary"][1]
            + unloaded_distance * (cost_params["truck_maintenance"][1] + cost_params["truck_tires"][1])
        )
    elif any(column in results_df for column in unloaded_columns):
        raise ValueError("Incomplete unloaded-cost quantities; rerun evaluation.")

    return costs_df


def cost_evaluation(results_df, output_filename: str = "cost_results.parquet"):
    """
    Compute operating costs and write them to a Parquet file.

    :param results_df: Evaluation DataFrame containing scenario activity and energy metrics.
    :param output_filename: Parquet filename under the evaluation results directory.
    :return: DataFrame with operating cost components by scenario.
    """
    costs_df = _calculate_costs(results_df)
    float_cols = costs_df.select_dtypes(include=['float']).columns
    costs_df[float_cols] = costs_df[float_cols].map(round_dynamically)

    results_dir = Path(FLEET_SIMULATION_OUTPUT_DATA_DIR, 'results')
    costs_df.to_parquet(Path(results_dir, output_filename), index=False)

    return costs_df


if __name__ == "__main__":
    results = evaluate_scenarios(['s-t04', 's-t07', 's-t08', 's-t04_opt', 's-t07_opt', 's-t08_opt'])
    costs = cost_evaluation(results)
