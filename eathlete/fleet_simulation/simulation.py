"""Run and optimize a single fleet simulation scenario."""

import shutil
import subprocess
import time
from pathlib import Path

import pandas as pd

from eathlete.filepaths_config import FLEET_SIMULATION_INPUT_DATA_DIR
from eathlete.utils.access import get_scenario_data
from eathlete.utils.schemas import ScenarioData
from eathlete.utils.store import clear_directory_contents, save_scenario_processing_times
from eathlete.preprocessing.scenario import (
    prepare_matsim_input,
    preprocess_general_data,
    preprocess_scenario,
    preprocess_scenario_orders,
)

from .params import INITIAL_HUB_SIZE, TESTING_MODE
from .postprocessing.processing.scenario_processing import postprocess_scenario
from .rerun import (
    is_evaluation_rerun,
    is_network_rerun,
    is_plotting_rerun,
    is_scenario_rerun,
    normalize_rerun,
    scenario_rerun_after_general_preprocessing,
)


def clear_scenario_input_dir(scenario_id: str) -> None:
    input_root = Path(FLEET_SIMULATION_INPUT_DATA_DIR).resolve()
    input_dir = Path(FLEET_SIMULATION_INPUT_DATA_DIR, scenario_id).resolve()
    if input_root not in input_dir.parents and input_dir != input_root:
        raise RuntimeError(f"Refusing to clear input directory outside input root: {input_dir}")

    if not input_dir.exists():
        return

    clear_directory_contents(input_dir)
    print(f"Cleared scenario input directory because rerun is set: {input_dir}")


def run_local_scenario(scenario_id: str, *, rerun: str | None = None) -> None:
    """
    Prepare local inputs and run the baseline and optimized scenario.

    :param scenario_id: Base scenario ID configured in the database.
    :param rerun: Optional scope for regenerating local inputs.
    """
    if is_network_rerun(rerun):
        scenario_data = get_scenario_data(scenario_id)
        preprocess_general_data(scenario_data, rerun=rerun, use_cached_data=False)
        run_optimize(
            scenario_id,
            rerun=scenario_rerun_after_general_preprocessing(rerun),
            shared_order_data_ready=True,
        )
        return

    run_optimize(scenario_id, rerun=rerun)


def run_optimize(
        scenario_id,
        rerun: str = None,
        shared_order_data_ready: bool = False,
):
    """
    Run the baseline simulation and use its observed demand to configure the optimized run.

    :param scenario_id: Base scenario ID without the optimization suffix.
    :param rerun: Scope controlling which inputs are refreshed or whether the run is skipped.
    :param shared_order_data_ready: Whether shared order inputs have already been prepared.
    """
    rerun = normalize_rerun(rerun)
    if is_evaluation_rerun(rerun) or is_plotting_rerun(rerun):
        print(f"Skipping scenario run for {scenario_id} because rerun is set to {rerun}.")
        return

    scenario_data = get_scenario_data(scenario_id)
    if is_scenario_rerun(rerun):
        clear_scenario_input_dir(f"{scenario_data.scenario_id}_opt")
    # The first optimization run uses quasi-infinite charger capacity so observed
    # charger demand is not constrained by the network's configured capacities.
    run_matsim(
        scenario_id,
        rerun=rerun,
        use_initial_chargers=True,
        shared_order_data_ready=shared_order_data_ready,
    )

    opt_params = size_fleet_and_chargers(scenario_data)
    run_matsim(scenario_id, opt_params=opt_params, rerun=None)


def size_fleet_and_chargers(scenario_data: ScenarioData) -> dict:
    """Derive optimized capacities and initial fleet placement from baseline results."""
    opt_chargers_factor = scenario_data.opt_params["opt_chargers_factor"]
    opt_vehicles_factor = scenario_data.opt_params["opt_vehicles_factor"]
    used_charger_df = pd.read_parquet(Path(scenario_data.paths["output"], 'hub_stats.parquet'))
    used_charger_df = used_charger_df.set_index('hub_id')
    max_used_chargers = used_charger_df['max_used_chargers'].to_dict()
    max_used_trucks_df = pd.read_parquet(Path(scenario_data.paths["output"], 'active_vehicles.parquet'))
    max_used_trucks = max_used_trucks_df['active_vehicles'].max()
    max_used_trucks = 0 if pd.isna(max_used_trucks) else max_used_trucks

    opt_chargers = {
        hub_id: max(1, round(max_used_chargers.get(hub_id, 0) * opt_chargers_factor))
        for hub_id in scenario_data.network_data.num_plugs
    }
    opt_num_trucks = round(max_used_trucks * opt_vehicles_factor)

    return {
        'num_chargers': opt_chargers,
        'opt_num_trucks': opt_num_trucks,
        'initial_hub_departures': used_charger_df['l4_loaded_departures'].to_dict(),
    }


def run_matsim(
        scenario_id,
        rerun: str = None,
        opt_params: dict = None,
        use_initial_chargers: bool = False,
        shared_order_data_ready: bool = False,
):
    """
    Launch MATSim with the prepared inputs and postprocess the event output.

    :param scenario_id: Scenario ID to run.
    :param rerun: Scope controlling input regeneration and simulation execution.
    :param opt_params: Optional scenario overrides from a prior optimization run.
    :param use_initial_chargers: Use the initial charger capacity for measuring unconstrained demand.
    :param shared_order_data_ready: Whether preprocessing can reuse shared order inputs.
    """
    rerun = normalize_rerun(rerun)
    if is_evaluation_rerun(rerun) or is_plotting_rerun(rerun):
        print(f"Skipping MATSim run for {scenario_id} because rerun is set to {rerun}.")
        return

    total_start = time.perf_counter()
    print("Running preprocessing...")
    scenario_data = get_scenario_data(scenario_id)
    if use_initial_chargers:
        # INITIAL_HUB_SIZE is the quasi-infinite capacity used only to measure
        # unconstrained charger demand during the first optimization run.
        scenario_data.opt_params["num_chargers"] = {
            hub_id: INITIAL_HUB_SIZE
            for hub_id in scenario_data.network_data.num_plugs
        }
    preprocessing_start = time.perf_counter()
    if opt_params:
        scenario_data = update_scenario_data(scenario_data, opt_params)
        prepare_matsim_input(scenario_data)
    else:
        if is_scenario_rerun(rerun):
            clear_scenario_input_dir(scenario_data.scenario_id)
        if shared_order_data_ready:
            preprocess_scenario_orders(scenario_data, rerun, use_cached_data=False)
        else:
            preprocess_scenario(scenario_data, rerun, use_cached_data=False)
        prepare_matsim_input(scenario_data)
    preprocessing_time_s = time.perf_counter() - preprocessing_start
    run_prepared_matsim(scenario_data, total_start, preprocessing_time_s)


def run_prepared_matsim(
    scenario_data: ScenarioData,
    total_start: float,
    preprocessing_time_s: float,
    *,
    java_heap: str = "16g",
) -> None:
    """Run Java against prepared MATSim inputs, then write scenario statistics."""
    print(f"Running MATSim simulation for scenario {scenario_data.scenario_id}...", flush=True)
    config_path = str(Path(scenario_data.paths["input"], "config.xml"))
    simulation_start = time.perf_counter()
    subprocess.run([
        "java",
        f"-Xms{java_heap}",
        "-jar", str(scenario_data.paths["matsim_jar"]),
        config_path
    ], check=True)
    simulation_time_s = time.perf_counter() - simulation_start


    print("Running postprocessing...")
    debug = scenario_data.mode == TESTING_MODE
    postprocessing_start = time.perf_counter()
    postprocess_scenario(scenario_data, debug=debug)
    postprocessing_time_s = time.perf_counter() - postprocessing_start
    total_processing_time_s = time.perf_counter() - total_start

    save_scenario_processing_times(
        scenario_data.scenario_id,
        {
            'preprocessing_time_s': preprocessing_time_s,
            'simulation_time_s': simulation_time_s,
            'postprocessing_time_s': postprocessing_time_s,
            'total_processing_time_s': total_processing_time_s,
        },
        output_root=scenario_data.paths["output"].parent,
    )


def update_scenario_data(scenario_data: ScenarioData, opt_params):
    opt_input = Path(str(scenario_data.paths['input']) + '_opt')
    opt_output = Path(str(scenario_data.paths['output']) + '_opt')

    # Reuse the baseline order inputs for the optimized run.
    opt_input.mkdir(parents=True, exist_ok=True)
    for file in scenario_data.paths['input'].glob("*.parquet"):
        shutil.copy2(file, opt_input / file.name)

    scenario_data.scenario_id = scenario_data.scenario_id + "_opt"
    scenario_data.paths['input'] = opt_input
    scenario_data.paths['output'] = opt_output
    scenario_data.opt_params = {
        **opt_params,
        "opt_chargers_factor": scenario_data.opt_params["opt_chargers_factor"],
        "opt_vehicles_factor": scenario_data.opt_params["opt_vehicles_factor"],
    }

    scenario_data.fleet_simulation_params["num_autonomous_trucks"] = opt_params['opt_num_trucks']

    return scenario_data
