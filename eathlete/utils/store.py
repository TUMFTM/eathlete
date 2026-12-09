from eathlete.fleet_simulation.postprocessing.models import DashboardStats
from eathlete.utils.schemas import PROCESSING_TIME_COLUMNS
from eathlete.filepaths_config import FLEET_SIMULATION_OUTPUT_DATA_DIR

import osmnx as ox
import pandas as pd
import shutil
from pathlib import Path


def clear_directory_contents(directory: Path, *, keep: Path | None = None) -> None:
    """
    Remove the contents of a directory while preserving the directory itself.

    :param directory: Existing directory to clear.
    :param keep: Optional direct child to preserve.
    """
    for item in directory.iterdir():
        if item == keep:
            continue
        if item.is_symlink() or not item.is_dir():
            item.unlink()
        else:
            shutil.rmtree(item)


def save_scenario_stats(scenario_id: str, stats: DashboardStats, *, output_root=FLEET_SIMULATION_OUTPUT_DATA_DIR):
    """
    Write scenario statistics and update the aggregate when scenario-level statistics are available.

    :param scenario_id: Scenario whose output directory receives the statistics.
    :param stats: Processed dashboard statistics to write.
    :param output_root: Directory containing scenario outputs and aggregate results.
    """
    scenario_dir_path = Path(output_root, scenario_id)
    scenario_dir_path.mkdir(parents=True, exist_ok=True)

    individual_dataframes = {
        'active_vehicles.parquet': stats.active_vehicles_df,
        'energy_provision.parquet': stats.energy_provision_df,
        'energy_storage.parquet': stats.energy_storage_df,
        'charging_points.parquet': stats.charging_points_df,
        'parking_spots.parquet': stats.parking_spots_df,
        'empty_legs.parquet': stats.empty_legs_df,
        'hub_stats.parquet': stats.hub_stats_df,
        'order_tracking.parquet': stats.order_tracking_df,
        'edge_usage.parquet': stats.edge_usage_df,
        'vehicle_stats.parquet': stats.vehicle_stats_df,
        'vehicle_tracking.parquet': stats.vehicle_tracking_df,
        'missing_energy.parquet': stats.missing_energy_df,
        'incomplete_orders.parquet': stats.incomplete_order_df,
        'incomplete_order_list.parquet': stats.incomplete_order_list_df,
    }

    for filename, df in individual_dataframes.items():
        if df is not None:
            df.to_parquet(scenario_dir_path / filename, index=False)

    base_scenario_dir = Path(output_root)

    if stats.scenario_stats_df is not None:
        stats.scenario_stats_df.to_parquet(scenario_dir_path / 'scenario_stats_row.parquet', index=False)

        network_stats_path = base_scenario_dir / 'results' / 'scenario_stats.parquet'
        network_stats_path.parent.mkdir(parents=True, exist_ok=True)

        if network_stats_path.exists():
            existing_network_stats = pd.read_parquet(network_stats_path)
            filtered_stats = existing_network_stats[existing_network_stats['scenario_id'].astype(str) != str(scenario_id)]
            combined_network_stats = pd.concat([filtered_stats, stats.scenario_stats_df], ignore_index=True)
            combined_network_stats.to_parquet(network_stats_path, index=False)
        else:
            stats.scenario_stats_df.to_parquet(network_stats_path, index=False)


def save_scenario_processing_times(scenario_id: str, processing_times: dict, *, output_root=FLEET_SIMULATION_OUTPUT_DATA_DIR):
    """
    Update the saved scenario row and aggregate with processing times.

    :param scenario_id: Scenario whose saved row should be updated.
    :param processing_times: Mapping of timing column names to seconds. Missing entries default to zero.
    :param output_root: Directory containing scenario outputs and aggregate results.
    """
    scenario_dir_path = Path(output_root, scenario_id)
    scenario_stats_row_path = scenario_dir_path / 'scenario_stats_row.parquet'

    if not scenario_stats_row_path.exists():
        return

    scenario_stats_row = pd.read_parquet(scenario_stats_row_path)
    for column in PROCESSING_TIME_COLUMNS:
        scenario_stats_row[column] = processing_times.get(column, 0.0)
    scenario_stats_row.to_parquet(scenario_stats_row_path, index=False)

    network_stats_path = Path(output_root, 'results', 'scenario_stats.parquet')
    network_stats_path.parent.mkdir(parents=True, exist_ok=True)

    if network_stats_path.exists():
        existing_network_stats = pd.read_parquet(network_stats_path)
        filtered_stats = existing_network_stats[existing_network_stats['scenario_id'].astype(str) != str(scenario_id)]
        combined_network_stats = pd.concat([filtered_stats, scenario_stats_row], ignore_index=True)
        combined_network_stats.to_parquet(network_stats_path, index=False)
    else:
        scenario_stats_row.to_parquet(network_stats_path, index=False)


def save_graph_to_file(G, dir_path, filename, generate_html=True, generate_geojson=False,
                       include_nodes_in_html=False):
    """
    Write a GraphML file and any requested companion views.

    :param G: Graph to export.
    :param dir_path: Destination directory, created if needed.
    :param filename: Output filename stem.
    :param generate_html: Whether to write an interactive map.
    :param generate_geojson: Whether to write edge geometries in WGS 84.
    :param include_nodes_in_html: Whether to show nodes on the interactive map.
    """
    dir_path = Path(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)

    if generate_html or generate_geojson:
        nodes, edges = ox.graph_to_gdfs(G, nodes=True, edges=True)

    if generate_html:
        # Export an interactive HTML view for inspection.
        m = edges.explore(color="maroon", tiles="cartodbdarkmatter")
        if include_nodes_in_html:
            nodes.explore(m=m, color="white")
        m.save(Path(dir_path, f"{filename}.html"))

    if generate_geojson:
        # Export edges in longitude/latitude, retaining u, v, and key.
        geojson = edges.to_crs(epsg=4326).reset_index().to_json()
        (dir_path / f"{filename}.geojson").write_text(
            geojson, encoding="utf-8"
        )

    # Always write GraphML for later graph loading.
    ox.save_graphml(G, filepath=Path(dir_path, f"{filename}.graphml"))
