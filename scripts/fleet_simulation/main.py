"""Run one local fleet scenario through optimized output generation."""

import argparse
import os


def main() -> None:
    """Parse the local run options and launch scenario optimization."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario-id", required=True, help="Base scenario ID from the database or s-example.")
    parser.add_argument(
        "--mode",
        choices=("testing", "calibration", "evaluation"),
        default=os.getenv("FLEET_SIM_MODE", "evaluation"),
        help="Scenario mode. Defaults to FLEET_SIM_MODE or evaluation.",
    )
    parser.add_argument(
        "--rerun",
        choices=("scenarios", "orders", "traffic_flow", "all"),
        help="Input regeneration scope. By default, reuse available inputs.",
    )
    args = parser.parse_args()
    if args.scenario_id == "s-example" and (args.mode != "evaluation" or args.rerun is not None):
        parser.error("s-example requires --mode evaluation and no --rerun argument.")
    os.environ["FLEET_SIM_MODE"] = args.mode

    if args.scenario_id == "s-example":
        from eathlete.fleet_simulation.example import run_example_scenario

        run_example_scenario()
        return

    from eathlete.fleet_simulation.simulation import run_local_scenario

    run_local_scenario(args.scenario_id, rerun=args.rerun)


if __name__ == "__main__":
    main()
