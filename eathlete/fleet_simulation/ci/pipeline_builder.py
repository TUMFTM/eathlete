"""Build the GitLab child pipeline for the selected fleet simulation mode."""

import os
import re
from pathlib import Path

from ..rerun import (
    is_evaluation_rerun,
    is_network_rerun,
    is_order_rerun,
    is_plotting_rerun,
    normalize_rerun,
)
from .scenario_selection import get_run_selection


def write_child_pipeline(output: Path) -> None:
    """Resolve the configured scenarios and write the GitLab child pipeline."""
    selection = get_run_selection()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        build_child_pipeline(
            selection.scenario_ids,
            mode=selection.mode,
            single_scenario=selection.single_scenario,
        ),
        encoding="utf-8",
    )
    print("Generated child pipeline for scenarios: " + ", ".join(selection.scenario_ids))


def _job_suffix(scenario_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", scenario_id).strip("_").lower()
    if not cleaned:
        raise ValueError(f"Invalid scenario id for job naming: {scenario_id}")
    return cleaned


def build_child_pipeline(scenarios: list[str], mode: str, single_scenario: bool = False) -> str:
    """
    Render the GitLab child pipeline using the configured rerun scope.

    :param scenarios: Scenario IDs to include in the generated jobs.
    :param mode: Fleet simulation mode for the child pipeline.
    :param single_scenario: Whether to request per-scenario plots instead of comparison plots.
    :return: GitLab CI YAML text.
    """
    scenario_csv = ",".join(scenarios)
    rerun = normalize_rerun(os.getenv("RERUN"))
    track_resources = os.getenv("RESOURCE_TRACKING", "false").lower() == "true"
    docker_run = (
        "python3 eathlete/fleet_simulation/ci/track_resources.py"
        if track_resources else "docker run --rm"
    )
    workload_prefix = "python -m eathlete.fleet_simulation.ci.track_io " if track_resources else ""
    tracking_flags = (
        "--cap-add=NET_ADMIN -e RESOURCE_SAMPLE_INTERVAL_SECONDS " if track_resources else ""
    )
    tracking_config = [
        "  before_script:",
        "    - apk add --no-cache python3",
        "  artifacts:",
        "    when: always",
        "    expire_in: 30 days",
        "    paths:",
        "      - ci_artifacts/resources/$CI_JOB_ID/",
    ] if track_resources else []
    run_graph_generation = is_network_rerun(rerun)
    run_order_processing = run_graph_generation or is_order_rerun(rerun)
    run_truncation = run_order_processing and rerun != "traffic_flow"
    run_evaluation_only = is_evaluation_rerun(rerun)
    run_plotting_only = is_plotting_rerun(rerun)
    order_processing_needs_job = "graph_generation" if run_graph_generation else "build_image"
    prepare_needs_job = "order_processing" if run_order_processing else order_processing_needs_job

    lines: list[str] = [
        "stages:",
        "  - build",
    ]
    if run_graph_generation:
        lines.append("  - graph_generation")
    if run_truncation:
        lines.append("  - truncation")
    if run_order_processing:
        lines.append("  - order_processing")
    if not run_evaluation_only and not run_plotting_only:
        lines.append("  - prepare_inputs")
        lines.append("  - optimize")
    if not run_plotting_only:
        lines.append("  - evaluate")
    lines.extend([
        "  - plot",
        "",
        "variables:",
        "  DOCKER_HOST: tcp://docker:2375",
        "  DOCKER_TLS_CERTDIR: \"\"",
        f"  FLEET_SIM_MODE: \"{mode}\"",
        *([
            f'  RESOURCE_SAMPLE_INTERVAL_SECONDS: "{os.getenv("RESOURCE_SAMPLE_INTERVAL_SECONDS", "5")}"',
        ] if track_resources else []),
        "",
        "build_image:",
        "  stage: build",
        "  image: docker:28.0.0",
        "  services:",
        "    - name: docker:28.0.0-dind",
        "      alias: docker",
        "  script:",
        "    - docker info",
        "    - echo \"$CI_REGISTRY_PASSWORD\" | docker login -u \"$CI_REGISTRY_USER\" --password-stdin \"$CI_REGISTRY\"",
        "    - docker build -t \"$CI_REGISTRY_IMAGE:$CI_COMMIT_SHA\" .",
        "    - docker push \"$CI_REGISTRY_IMAGE:$CI_COMMIT_SHA\"",
        "",
    ])

    docker_env_flags = (
        "-e SMB_HOST -e SMB_SHARE -e SMB_USERNAME -e SMB_PASSWORD -e SMB_DOMAIN "
        "-e SMB_RESULTS_SUBDIR "
        "-e DB_USER -e DB_PASSWORD -e DB_URL -e DB_PORT -e DB_NAME "
        "-e CI_PIPELINE_ID -e CI_PROJECT_PATH_SLUG "
        "-e FLEET_SIM_MODE -e RERUN -e PLOT_EXPORT_FORMAT"
    )
    docker_env_flags = tracking_flags + docker_env_flags

    if run_graph_generation:
        lines.extend(
            [
                "graph_generation:",
                "  stage: graph_generation",
                *tracking_config,
                "  image: docker:28.0.0",
                "  services:",
                "    - name: docker:28.0.0-dind",
                "      alias: docker",
                "  needs:",
                "    - job: build_image",
                "  script:",
                "    - echo \"$CI_REGISTRY_PASSWORD\" | docker login -u \"$CI_REGISTRY_USER\" --password-stdin \"$CI_REGISTRY\"",
                "    - docker pull \"$CI_REGISTRY_IMAGE:$CI_COMMIT_SHA\"",
                (
                    f"    - {docker_run} "
                    "-w /app "
                    f"{docker_env_flags} "
                    "\"$CI_REGISTRY_IMAGE:$CI_COMMIT_SHA\" "
                    f"{workload_prefix}python -m scripts.fleet_simulation.ci_main graph-generation --scenario-ids \"{scenario_csv}\""
                ),
                "",
            ]
        )

    if run_order_processing:
        for job_name, phase, parent in [
            ("truncation", "until-truncation", order_processing_needs_job),
            ("order_processing", "after-truncation", "truncation" if run_truncation else order_processing_needs_job),
        ]:
            if job_name == "truncation" and not run_truncation:
                continue
            lines.extend(
                [
                    f"{job_name}:",
                    f"  stage: {job_name}",
                    *tracking_config,
                    "  image: docker:28.0.0",
                    "  services:",
                    "    - name: docker:28.0.0-dind",
                    "      alias: docker",
                    "  needs:",
                    f"    - job: {parent}",
                    "  script:",
                    "    - echo \"$CI_REGISTRY_PASSWORD\" | docker login -u \"$CI_REGISTRY_USER\" --password-stdin \"$CI_REGISTRY\"",
                    "    - docker pull \"$CI_REGISTRY_IMAGE:$CI_COMMIT_SHA\"",
                    (
                        f"    - {docker_run} "
                        "-w /app "
                        f"{docker_env_flags} "
                        "\"$CI_REGISTRY_IMAGE:$CI_COMMIT_SHA\" "
                        f"{workload_prefix}python -m scripts.fleet_simulation.ci_main order-processing --phase {phase} --scenario-ids \"{scenario_csv}\""
                    ),
                    "",
                ]
            )

    if not run_evaluation_only and not run_plotting_only:
        preparation_command = (
            f'-w /app {docker_env_flags} "$CI_REGISTRY_IMAGE:$CI_COMMIT_SHA" '
            f'{workload_prefix}python -m scripts.fleet_simulation.ci_main prepare-inputs --scenario-ids "{scenario_csv}"'
        )
        export_source = "/app/ci_artifacts/prepared-inputs.tar"
        export_target = "prepared-input-image/inputs.tar"
        lines.extend([
            "prepare_inputs:",
            "  stage: prepare_inputs",
            *tracking_config,
            "  image: docker:28.0.0",
            "  services:",
            "    - name: docker:28.0.0-dind",
            "      alias: docker",
            "  needs:",
            f"    - job: {prepare_needs_job}",
            "  script:",
            '    - echo "$CI_REGISTRY_PASSWORD" | docker login -u "$CI_REGISTRY_USER" --password-stdin "$CI_REGISTRY"',
            '    - docker pull "$CI_REGISTRY_IMAGE:$CI_COMMIT_SHA"',
            '    - INPUT_CONTAINER="prepare-inputs-$CI_JOB_ID"',
            "    - mkdir -p prepared-input-image",
            "    - |",
            "      set -e",
            "      trap 'rm -f prepared-input-image/inputs.tar; rmdir prepared-input-image' EXIT",
        ])
        if track_resources:
            lines.append(
                f"      {docker_run} --copy-output {export_source} {export_target} "
                f'--name "$INPUT_CONTAINER" {preparation_command}'
            )
        else:
            lines.extend([
                "      trap 'docker rm -f \"$INPUT_CONTAINER\"; rm -f prepared-input-image/inputs.tar; rmdir prepared-input-image' EXIT",
                f'      docker create --name "$INPUT_CONTAINER" {preparation_command}',
                '      docker start --attach "$INPUT_CONTAINER"',
                f'      docker cp "$INPUT_CONTAINER:{export_source}" {export_target}',
            ])
        lines.extend([
            "      docker build -f eathlete/fleet_simulation/ci/input_image.Dockerfile "
            '--build-arg BASE_IMAGE="$CI_REGISTRY_IMAGE:$CI_COMMIT_SHA" '
            '-t "$CI_REGISTRY_IMAGE:inputs-$CI_PIPELINE_ID" prepared-input-image',
            '      docker push "$CI_REGISTRY_IMAGE:inputs-$CI_PIPELINE_ID"',
            "",
        ])
        for scenario_id in scenarios:
            optimize_job_name = f"optimize_{_job_suffix(scenario_id)}"
            lines.extend(
                [
                    f"{optimize_job_name}:",
                    "  stage: optimize",
                    *tracking_config,
                    "  image: docker:28.0.0",
                    "  services:",
                    "    - name: docker:28.0.0-dind",
                    "      alias: docker",
                    "  needs:",
                    "    - job: prepare_inputs",
                    "  retry:",
                    "    max: 2",
                    "    when:",
                    "      - stuck_or_timeout_failure",
                    "  script:",
                    "    - echo \"$CI_REGISTRY_PASSWORD\" | docker login -u \"$CI_REGISTRY_USER\" --password-stdin \"$CI_REGISTRY\"",
                    "    - docker pull \"$CI_REGISTRY_IMAGE:inputs-$CI_PIPELINE_ID\"",
                    (
                        f"    - {docker_run} "
                        "-w /app "
                        f"{docker_env_flags} "
                        "\"$CI_REGISTRY_IMAGE:inputs-$CI_PIPELINE_ID\" "
                        f"{workload_prefix}python -m scripts.fleet_simulation.ci_main run-scenario --scenario-id \"{scenario_id}\" --prepared-inputs"
                    ),
                    "",
                ]
            )

    if not run_plotting_only:
        lines.extend(
            [
                "evaluate_scenarios:",
                "  stage: evaluate",
                *tracking_config,
                "  image: docker:28.0.0",
                "  services:",
                "    - name: docker:28.0.0-dind",
                "      alias: docker",
            ]
        )
        if run_evaluation_only:
            lines.extend(
                [
                    "  needs:",
                    "    - job: build_image",
                ]
            )

        lines.extend(
            [
                "  script:",
                "    - echo \"$CI_REGISTRY_PASSWORD\" | docker login -u \"$CI_REGISTRY_USER\" --password-stdin \"$CI_REGISTRY\"",
                "    - docker pull \"$CI_REGISTRY_IMAGE:$CI_COMMIT_SHA\"",
                (
                    f"    - {docker_run} "
                    "-w /app "
                    f"{docker_env_flags} "
                    "-e CI_EVALUATION_SQL_CACHE_DIR=/app/data/cache/sql "
                    "\"$CI_REGISTRY_IMAGE:$CI_COMMIT_SHA\" "
                    f"{workload_prefix}python -m scripts.fleet_simulation.ci_main evaluate --scenario-ids \"{scenario_csv}\""
                ),
            ]
        )
    lines.extend(
        [
            "",
            "plot_results:",
            "  stage: plot",
            *tracking_config,
            "  image: docker:28.0.0",
            "  services:",
            "    - name: docker:28.0.0-dind",
            "      alias: docker",
            "  needs:",
            f"    - job: {'build_image' if run_plotting_only else 'evaluate_scenarios'}",
            "  script:",
            "    - echo \"$CI_REGISTRY_PASSWORD\" | docker login -u \"$CI_REGISTRY_USER\" --password-stdin \"$CI_REGISTRY\"",
            "    - docker pull \"$CI_REGISTRY_IMAGE:$CI_COMMIT_SHA\"",
            (
                f"    - {docker_run} "
                "-w /app "
                f"{docker_env_flags} "
                "-e CI_EVALUATION_SQL_CACHE_DIR=/app/data/cache/sql "
                "\"$CI_REGISTRY_IMAGE:$CI_COMMIT_SHA\" "
                f"{workload_prefix}python -m scripts.fleet_simulation.ci_main plot"
                " --export-format \"$PLOT_EXPORT_FORMAT\""
                + (" --single-scenario" if single_scenario else "")
            ),
        ]
    )

    return "\n".join(lines) + "\n"
