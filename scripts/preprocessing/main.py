"""Run a local preprocessing stage using the settings below."""

import os


STAGE = "scenario"  # hub-network, orders, or scenario
SCENARIO_ID = "s-"  # Set a scenario ID from the database, such as "s-t04".
MODE = "evaluation"  # testing, calibration, or evaluation
RERUN = None  # orders or traffic_flow for shared orders, scenarios for scenario inputs
WRITE_MATSIM_INPUTS = True  # Only used by the scenario stage.


def main() -> None:
    """Load one scenario and dispatch the configured preprocessing stage."""
    if not SCENARIO_ID:
        raise SystemExit("Set SCENARIO_ID in scripts/preprocessing/main.py.")

    rerun_options = {
        "hub-network": (None, "all"),
        "orders": (None, "orders", "traffic_flow"),
        "scenario": (None, "scenarios"),
    }
    if STAGE not in rerun_options:
        raise SystemExit("STAGE must be hub-network, orders, or scenario.")
    if RERUN not in rerun_options[STAGE]:
        raise SystemExit(f"RERUN for {STAGE} must be one of {rerun_options[STAGE]}.")

    os.environ["FLEET_SIM_MODE"] = MODE

    from eathlete.preprocessing.scenario import (
        prepare_matsim_input,
        preprocess_graph_data,
        preprocess_scenario_orders,
        preprocess_shared_order_data,
    )
    from eathlete.utils.access import get_scenario_data

    scenario_data = get_scenario_data(SCENARIO_ID)
    if STAGE == "hub-network":
        preprocess_graph_data(scenario_data, rerun="all")
    elif STAGE == "orders":
        phase = "after-truncation" if RERUN == "traffic_flow" else "all"
        preprocess_shared_order_data(scenario_data, rerun=RERUN, phase=phase)
    else:
        preprocess_scenario_orders(scenario_data, rerun=RERUN)
        if WRITE_MATSIM_INPUTS:
            prepare_matsim_input(scenario_data)


if __name__ == "__main__":
    main()
