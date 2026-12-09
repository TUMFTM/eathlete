"""Run the bundled mixed-automation example without shared infrastructure."""

import json
import shutil
import time
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from eathlete.filepaths_config import FLEET_SIMULATION_DIR, PROCESSED_DATA_DIR
from eathlete.preprocessing.matsim.config_file_generation import generate_matsim_config_file
from eathlete.preprocessing.matsim.network_generation import generate_charger_xml
from eathlete.preprocessing.matsim.vehicles_generation import generate_dvrp_vehicles_xml, generate_evehicles_xml
from eathlete.utils.access import get_osmnx_graph
from eathlete.utils.schemas import LocationConfig, NetworkData, ScenarioData

from .params import EVALUATION_MODE, INITIAL_HUB_SIZE
from .simulation import run_prepared_matsim, size_fleet_and_chargers, update_scenario_data


EXAMPLE_ID = "s-example"
EXAMPLE_ROOT = Path(PROCESSED_DATA_DIR, "fleet_simulation")
EXAMPLE_INPUT_DIR = EXAMPLE_ROOT / "input" / EXAMPLE_ID
EXAMPLE_OUTPUT_ROOT = EXAMPLE_ROOT / "output" / EVALUATION_MODE
FIXED_MATSIM_INPUTS = ("hub_graph.xml", "input_plan.xml", "link_travel_times.csv.gz")


def _load_example(input_dir: Path) -> ScenarioData:
    settings = json.loads((EXAMPLE_INPUT_DIR / "scenario.json").read_text(encoding="utf-8"))
    graph_path = EXAMPLE_INPUT_DIR / "hub_network.graphml"
    graph = get_osmnx_graph(graph_path)
    hubs = {attributes["hub_id"]: attributes for _, attributes in graph.nodes(data=True)}
    network_id = settings["network_id"]
    reference_year = settings["reference_year"]
    start = datetime.fromisoformat(settings["start_date"])
    end = datetime.fromisoformat(settings["end_date"])
    network = NetworkData(
        network_id=network_id,
        nuts_version=2021,
        min_battery_capacity=settings["truck_battery_capacity"],
        location_config=LocationConfig("example", "DE", {}, {}),
        is_test_network=True,
        paths={"hub_network": graph_path},
        num_plugs={hub: node["num_charging_points"] for hub, node in hubs.items()},
        num_parking_spaces={hub: node["num_truck_parking_spaces"] for hub, node in hubs.items()},
        grid_connection_power={hub: node["grid_connection_power"] for hub, node in hubs.items()},
        related_facilities={hub: node["related_hub"] for hub, node in hubs.items()},
        names={hub: node["name"] for hub, node in hubs.items()},
    )
    return ScenarioData(
        scenario_id=EXAMPLE_ID,
        mode=EVALUATION_MODE,
        network_id=network_id,
        network_data=network,
        reference_year=reference_year,
        include_transit_traffic=False,
        share_hub_based=settings["share_hub_based"],
        truck_battery_capacity=settings["truck_battery_capacity"],
        charging_power=settings["charging_power_kw"],
        start_date=start,
        end_date=end,
        scenario_type="hub",
        paths={
            "input": input_dir,
            "output": EXAMPLE_OUTPUT_ROOT / EXAMPLE_ID,
            "matsim_jar": Path(FLEET_SIMULATION_DIR, "eathlete-matsim.jar"),
        },
        fleet_simulation_params={
            "num_autonomous_trucks": settings["baseline_fleet_size"],
            "min_soc": settings["min_soc"],
            "timestep_size": settings["timestep_size"],
            "sim_timesteps": int((end - start).total_seconds()),
        },
        opt_params={
            "num_chargers": dict.fromkeys(hubs, INITIAL_HUB_SIZE),
            "initial_hub_departures": settings["initial_hub_weights"],
            "opt_chargers_factor": settings["opt_chargers_factor"],
            "opt_vehicles_factor": settings["opt_vehicles_factor"],
        },
    )


def _run_example_pass(scenario_data: ScenarioData, start: float) -> None:
    for filename in FIXED_MATSIM_INPUTS:
        shutil.copy2(EXAMPLE_INPUT_DIR / filename, scenario_data.paths["input"] / filename)
    generate_matsim_config_file(scenario_data)
    generate_charger_xml(scenario_data)
    generate_evehicles_xml(scenario_data)
    generate_dvrp_vehicles_xml(scenario_data)
    run_prepared_matsim(scenario_data, start, time.perf_counter() - start, java_heap="1g")


def run_example_scenario() -> None:
    """Run the prepared example and its optimized counterpart."""
    with TemporaryDirectory(prefix="eathlete-example-") as work_dir:
        start = time.perf_counter()
        input_dir = Path(work_dir, EXAMPLE_ID)
        input_dir.mkdir()
        scenario_data = _load_example(input_dir)
        for path in EXAMPLE_INPUT_DIR.glob("*.parquet"):
            shutil.copy2(path, input_dir / path.name)

        _run_example_pass(scenario_data, start)
        opt_params = size_fleet_and_chargers(scenario_data)

        start = time.perf_counter()
        optimized = update_scenario_data(scenario_data, opt_params)
        _run_example_pass(optimized, start)
