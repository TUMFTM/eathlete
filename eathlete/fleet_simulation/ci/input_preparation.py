"""Collect shared scenario inputs for a pipeline-specific Docker image."""

import json
from pathlib import Path
import tarfile
import pandas as pd

from eathlete.filepaths_config import (
    CACHE, DATA_DIR, FLEET_SIMULATION_MODE_DIR, HIGHWAY_NETWORK_ARTIFACT_FILE_TEMPLATES, NUTS_GEOJSON_TEMPLATE,
    RAW_INPUT_COMMON_FILE_PATHS, RAW_INPUT_SCENARIO_FILE_TEMPLATES,
)


MANIFEST = "prepared_inputs.json"
INPUT_ARCHIVE = Path("/app/ci_artifacts/prepared-inputs.tar")


def input_requirements(scenario_ids, scenarios, networks, locations):
    """
    Resolve shared input paths for the selected scenarios.

    :param scenario_ids: IDs of scenarios included in the pipeline.
    :param scenarios: Scenario records with network IDs and reference years.
    :param networks: Network records with location configuration IDs.
    :param locations: Location configuration records with location codes.
    :return: Pair of deduplicated file and directory lists relative to the data root.
    """
    scenarios = {str(row["scenario_id"]): row for row in scenarios}
    networks = {str(row["network_id"]): row for row in networks}
    locations = {str(row["location_config_id"]): row for row in locations}
    files = list(RAW_INPUT_COMMON_FILE_PATHS)
    files.extend(NUTS_GEOJSON_TEMPLATE.format(nuts_version=year) for year in (2021, 2024))
    directories = []
    for scenario_id in scenario_ids:
        scenario = scenarios[scenario_id]
        network_id = str(scenario["network_id"])
        network = networks[network_id]
        location_id = str(network["location_config_id"])
        location_code = str(locations[location_id]["location_code"])
        files.extend(template.format(reference_year=int(scenario["reference_year"]))
                     for template in RAW_INPUT_SCENARIO_FILE_TEMPLATES)
        files.extend(template.format(location_code=location_code)
                     for template in HIGHWAY_NETWORK_ARTIFACT_FILE_TEMPLATES)
        directories.extend([f"processed/hub_network/{network_id}",
                            f"processed/hub_location/location_configs/{location_id}"])
    return list(dict.fromkeys(files)), list(dict.fromkeys(directories))


def package_inputs(data_dir, scenario_ids, files, archive_path):
    """
    Validate prepared inputs and write a tar archive with a manifest.

    :param data_dir: Root containing the prepared files and destination for the manifest.
    :param scenario_ids: Scenario IDs to record in the manifest.
    :param files: Paths relative to the data root. Each must point to a nonempty regular file.
    :param archive_path: Destination path for the tar archive.
    """
    sizes = {}
    for relative in sorted(set(files)):
        path = data_dir / relative
        if not path.is_file() or path.stat().st_size == 0 or path.is_symlink():
            raise RuntimeError(f"Missing, empty, or symlinked prepared input: {path}")
        sizes[relative] = path.stat().st_size
    manifest = {"scenario_ids": list(scenario_ids), "files": sizes}
    (data_dir / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w") as archive:
        for relative in [*sizes, MANIFEST]:
            archive.add(data_dir / relative, arcname=relative, recursive=False)
    print(f"Prepared {len(sizes)} shared input files ({sum(sizes.values())} bytes).")


def prepare_inputs(scenario_ids):
    """
    Fetch shared inputs and package them for the pipeline-specific Docker image.

    :param scenario_ids: IDs of scenarios whose input files and caches should be included.
    """
    from eathlete.fleet_simulation.ci.smb import (
        clear_remote_dir, download_directory, download_file, ensure_remote_dir,
        list_remote_directories, load_smb_config, run_smb_command_with_retries,
    )
    from eathlete.utils.sql import query_df_from_db
    from eathlete.preprocessing.parser.parser_01_nuts_geodata import read_in_01_nuts_geodata

    scenario_ids = list(dict.fromkeys(scenario_ids))
    if not scenario_ids:
        raise ValueError("At least one scenario id is required.")
    tables = [query_df_from_db(name, cache_result=False).to_dict("records") for name in (
        "scenario_config", "query_network_configs", "query_location_configs"
    )]
    files, directories = input_requirements(scenario_ids, *tables)
    config = load_smb_config()
    data_dir = Path(DATA_DIR)
    for relative in files:
        path = data_dir / relative
        if not path.is_file() or path.stat().st_size == 0:
            download_file(config, f"{config.results_subdir.rstrip('/')}/{relative}", path)
    for relative in directories:
        directory = data_dir / relative
        download_directory(config, f"{config.results_subdir.rstrip('/')}/{relative}", directory)
        contents = [path for path in directory.rglob("*") if path.is_file()]
        if not contents:
            raise RuntimeError(f"Empty prepared input directory: {directory}")
        files.extend(path.relative_to(data_dir).as_posix() for path in contents)
        required = ("hub_network.graphml", "network_config.pkl") if relative.startswith(
            "processed/hub_network/"
        ) else ("location_config.pkl",)
        files.extend(f"{relative}/{name}" for name in required)
    scenarios, networks, locations = [
        {str(row[key]): row for row in rows}
        for key, rows in zip(("scenario_id", "network_id", "location_config_id"), tables)
    ]
    nuts_years = {int(scenarios[scenario_id]["reference_year"]) for scenario_id in scenario_ids}
    for network_id in {str(scenarios[scenario_id]["network_id"]) for scenario_id in scenario_ids}:
        nuts_years.add(read_in_01_nuts_geodata(
            reference_year=int(networks[network_id]["reference_year"]), return_type="version"))
    for year in sorted(nuts_years):
        print(f"Preparing NUTS dataframe for reference year {year}", flush=True)
        read_in_01_nuts_geodata(reference_year=year, return_type="df")
    seen = set()
    for scenario_id in scenario_ids:
        scenario = scenarios[scenario_id]
        network = networks[str(scenario["network_id"])]
        location = locations[str(network["location_config_id"])]
        params = {"reference_year": int(scenario["reference_year"]),
                  "location_code": str(location["location_code"]),
                  "start_date": pd.Timestamp(scenario["start_date"]).to_pydatetime(),
                  "end_date": pd.Timestamp(scenario["end_date"]).to_pydatetime()}
        key = tuple(params.values())
        if key not in seen:
            print(f"Preparing scheduled orders: {params}", flush=True)
            query_df_from_db("query_scheduled_traffic_flow", cache_result=True, params=params)
            seen.add(key)
    for cache_name in ("sql", "parsed_data"):
        files.extend(path.relative_to(data_dir).as_posix()
                     for path in Path(CACHE, cache_name).rglob("*") if path.is_file())
    package_inputs(data_dir, scenario_ids, files, INPUT_ARCHIVE)
    selected = {scenario_id.removesuffix("_opt") for scenario_id in scenario_ids}
    keep = selected | {f"{scenario_id}_opt" for scenario_id in selected} | {"results"}
    for direction in ("input", "output"):
        remote_dir = (
            f"{config.results_subdir.rstrip('/')}/processed/fleet_simulation/"
            f"{direction}/{FLEET_SIMULATION_MODE_DIR}"
        )
        ensure_remote_dir(config, remote_dir)
        for name in list_remote_directories(config, remote_dir):
            if name in keep:
                continue
            print(f"Removing unselected SMB scenario directory: {remote_dir}/{name}")
            clear_remote_dir(config, f"{remote_dir}/{name}")
            run_smb_command_with_retries(config, f'cd "{remote_dir}"; rmdir "{name}"')


def validate_prepared_inputs(scenario_id, data_dir):
    """Check that the required prepared inputs are available."""
    manifest = json.loads((data_dir / MANIFEST).read_text(encoding="utf-8"))
    if scenario_id not in manifest["scenario_ids"]:
        raise ValueError(f"Scenario {scenario_id!r} is not included in the prepared input image.")
    if not manifest["files"]:
        raise ValueError("Prepared input manifest contains no files.")
    for relative, size in manifest["files"].items():
        path = data_dir / relative
        if not path.is_file() or size <= 0 or path.stat().st_size != size:
            raise RuntimeError(f"Missing or incomplete prepared input: {path}")
