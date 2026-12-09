"""Prepare model inputs for a batch of hub-location scenarios."""

import argparse
import os
from eathlete.filepaths_config import HUB_LOCATION_OUTPUT_DATA_DIR
from eathlete.hub_location.preprocessing import HubLocationPreprocessor, HLPScenarios


def run_scenario(scenarios, scenario_id, output_dir):
    """Prepare optimization inputs for one hub-location scenario."""
    print(f"Preprocessing the data for scenario {scenario_id} ...", flush=True)
    hlp_scenarios = HLPScenarios(scenarios)
    print("=== Loaded HLPScenarios ===", flush=True)
    scn_params = hlp_scenarios.get_params(scenario_id)
    print("=== Loaded params ===", flush=True)
    hlp = HubLocationPreprocessor(scn_params)
    hlp.preprocess_data()



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", default="scenarios")
    parser.add_argument("--output-dir", default=HUB_LOCATION_OUTPUT_DATA_DIR)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    hlp_scenarios = HLPScenarios(args.scenarios)

    for scenario_id in hlp_scenarios.scenario_ids:
        try:
            run_scenario(args.scenarios, scenario_id, args.output_dir)
        except Exception as e:
            print(f"Scenario {scenario_id} failed: {e}")
            continue
