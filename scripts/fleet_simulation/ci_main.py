"""Command-line entry point for fleet simulation CI stages."""

import argparse
from pathlib import Path

from eathlete.fleet_simulation.ci.scenario_selection import get_scenario_list


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fleet simulation CI entrypoint.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate_parser = subparsers.add_parser(
        "generate-child-pipeline", help="Generate child pipeline yaml."
    )
    generate_parser.add_argument("--output", required=True, type=Path)

    run_parser = subparsers.add_parser("run-scenario", help="Run optimize for one scenario.")
    run_parser.add_argument("--scenario-id", required=True)
    run_parser.add_argument("--prepared-inputs", action="store_true")
    input_parser = subparsers.add_parser("prepare-inputs", help="Package shared inputs for scenario jobs.")
    input_parser.add_argument("--scenario-ids", required=True)
    graph_parser = subparsers.add_parser(
        "graph-generation", help="Run scenario-independent graph preprocessing for network reruns."
    )
    graph_parser.add_argument("--scenario-ids", required=True, help="Comma/space separated scenario ids.")
    order_parser = subparsers.add_parser(
        "order-processing", help="Run shared location/year order processing ahead of optimize."
    )
    order_parser.add_argument("--scenario-ids", required=True, help="Comma/space separated scenario ids.")

    order_parser.add_argument("--phase", choices=["all", "until-truncation", "after-truncation"], default="all")

    eval_parser = subparsers.add_parser("evaluate", help="Run evaluation from SMB outputs.")
    eval_parser.add_argument("--scenario-ids", required=True, help="Comma/space separated scenario ids.")
    plot_parser = subparsers.add_parser("plot", help="Generate plots from evaluation results on SMB.")
    plot_parser.add_argument("--single-scenario", action="store_true",
                             help="Generate detailed scenario plots only (downloads raw scenario outputs).")
    plot_parser.add_argument(
        "--export-format",
        default="png",
        choices=["png", "pdf", "both"],
        help="Plot export format.",
    )

    return parser


def main() -> int:
    """Parse CLI arguments and dispatch the requested pipeline stage."""
    args = _build_parser().parse_args()

    if args.command == "generate-child-pipeline":
        from eathlete.fleet_simulation.ci.pipeline_builder import write_child_pipeline

        write_child_pipeline(args.output)
        return 0

    if args.command == "run-scenario":
        from eathlete.fleet_simulation.ci import run_scenario_job

        run_scenario_job(args.scenario_id, prepared_inputs=args.prepared_inputs)
        return 0

    if args.command == "prepare-inputs":
        from eathlete.fleet_simulation.ci.input_preparation import prepare_inputs

        prepare_inputs(get_scenario_list(args.scenario_ids))
        return 0

    if args.command == "graph-generation":
        from eathlete.fleet_simulation.ci import run_graph_generation_job

        scenario_ids = get_scenario_list(args.scenario_ids)
        if not scenario_ids:
            raise ValueError("At least one scenario id is required.")
        run_graph_generation_job(scenario_ids)
        return 0

    if args.command == "order-processing":
        from eathlete.fleet_simulation.ci import run_order_processing_job

        scenario_ids = get_scenario_list(args.scenario_ids)
        if not scenario_ids:
            raise ValueError("At least one scenario id is required.")
        run_order_processing_job(scenario_ids, phase=args.phase)
        return 0

    if args.command == "evaluate":
        from eathlete.fleet_simulation.ci import run_evaluate_job

        scenario_ids = get_scenario_list(args.scenario_ids)
        if not scenario_ids:
            raise ValueError("At least one scenario id is required.")
        run_evaluate_job(scenario_ids)
        return 0

    if args.command == "plot":
        from eathlete.fleet_simulation.ci import run_plot_job

        run_plot_job(single_scenario=args.single_scenario, export_format=args.export_format)
        return 0

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
