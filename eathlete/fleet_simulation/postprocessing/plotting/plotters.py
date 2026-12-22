"""Render scenario diagnostics and publication figures from evaluation results."""

from pathlib import Path
from types import SimpleNamespace
import math

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cbook
from matplotlib.transforms import Bbox as matplotlib_bbox
from matplotlib.transforms import offset_copy
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerBase, HandlerPatch
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter
from matplotlib.colors import to_rgb
from matplotlib.collections import PolyCollection
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, Patch, Rectangle, Wedge
from matplotlib.path import Path as MplPath
import numpy as np
import networkx as nx
import geopandas as gpd
from shapely import wkt
from shapely.geometry import LineString
import requests

from eathlete.filepaths_config import (
    FLEET_SIMULATION_INPUT_DATA_DIR,
    FLEET_SIMULATION_MODE,
    FLEET_SIMULATION_OUTPUT_DATA_DIR,
    HUB_NETWORK_DIR,
)
from eathlete.fleet_simulation.params import (
    AVERAGE_MILEAGE, CALIBRATION_MODE, DEFAULT_SCENARIO_SETTINGS, DEFAULT_CHARGER_REDUCTION_FACTORS,
    NUM_MANUAL_TRUCKS, REGIONAL_MILEAGE, TRANSITION_SETTINGS,
)
from eathlete.fleet_simulation.postprocessing.plotting.config import (
    ADDITIONAL_SYSTEM_ANALYSIS_PLOTS, PLOT_FONT_FAMILY, PUBLICATION_DPI,
    AXIS_LABEL_FONT_SIZE, COLORS, LEGEND_FONT_SIZE, TICK_LABEL_FONT_SIZE,
    SINGLE_COLUMN_FIGURE_SIZE,
    DOUBLE_COLUMN_WIDTH_IN, DOUBLE_COLUMN_FIGURE_SIZE, DOUBLE_COLUMN_TALL_FIGURE_SIZE,
    DOUBLE_COLUMN_COMPACT_FIGURE_SIZE, DOUBLE_COLUMN_STACKED_FIGURE_SIZE,
    MM_PER_INCH,
    DOUBLE_COLUMN_PORTRAIT_FIGURE_SIZE, DOUBLE_COLUMN_TALL_MAP_FIGURE_SIZE,
    DOUBLE_COLUMN_PAIRED_MAP_FIGURE_SIZE,
    BATTERY_COST_EUR_PER_KWH, BATTERY_COST_SENSITIVITY_EUR_PER_KWH, BATTERY_LIFETIME_YEARS,
)
from eathlete.fleet_simulation.postprocessing.processing.evaluation_processing import (
    _resample_events_to_minutes, _weighted_kde_values, _relocation_arrival_mask,
    _count_hub_arrivals, _regional_order_flow_counts, _regional_pickup_matching, _empty_h2h_edge_flows,
    read_network_comparison_results, read_plot_summaries, peak_load_scenario_pairs, constant_network_load_mw,
    grid_connection_ids,
)
from eathlete.utils.parameterization import get_cost_params



def _configure_plot_style() -> None:
    plt.rcParams["font.family"] = PLOT_FONT_FAMILY
    plt.rcParams["mathtext.fontset"] = "cm"
    plt.rcParams["axes.formatter.use_mathtext"] = True
    plt.rcParams["axes.labelsize"] = AXIS_LABEL_FONT_SIZE
    plt.rcParams["xtick.labelsize"] = TICK_LABEL_FONT_SIZE
    plt.rcParams["ytick.labelsize"] = TICK_LABEL_FONT_SIZE
    plt.rcParams["legend.fontsize"] = LEGEND_FONT_SIZE
    plt.rcParams["legend.title_fontsize"] = LEGEND_FONT_SIZE


# Prepared network-comparison data

def zero_inclusive_mean(summaries, valid_ids):
    """Average scenarios equally, including absent IDs as zero."""
    if not summaries:
        raise ValueError("At least one scenario is required.")
    valid_ids = pd.Index(valid_ids, tupleize_cols=False)
    frames = []
    for summary in summaries:
        if not summary.index.is_unique:
            raise ValueError("Scenario summaries must have unique IDs.")
        if not summary.index.isin(valid_ids).all():
            raise ValueError("Scenario data references IDs missing from the map geometry.")
        values = summary.to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Scenario summaries must be finite and nonnegative.")
        frames.append(summary.reindex(valid_ids, fill_value=0).astype(float))
    return pd.concat(frames, axis=1).mean(axis=1)


def _pool_related_grid_capacities(hubs, summaries):
    """Pool related facilities before calculating connection shortfalls."""
    related = hubs.set_index("hub_id").get("related_hub", pd.Series(index=hubs.hub_id, dtype=object))
    connections = grid_connection_ids(related.to_dict())
    indexed = hubs.set_index("hub_id")
    records, pooled_values = [], {mode: [] for mode in summaries}
    for connection_id, group in indexed.groupby(connections):
        records.append({"hub_id": connection_id,
                        "planned_capacity_mw": group.planned_capacity_mw.sum(),
                        "geometry": gpd.points_from_xy([group.geometry.x.mean()],
                                                       [group.geometry.y.mean()])[0]})
        for mode, (_, required, _) in summaries.items():
            # Evaluation stores the coincident peak on the representative hub only.
            pooled_values[mode].append(required.reindex(group.index).sum())
    pooled_hubs = gpd.GeoDataFrame(records, geometry="geometry", crs=hubs.crs)
    pooled_summaries = {
        mode: (regional, pd.Series(pooled_values[mode], index=pooled_hubs.hub_id), traffic)
        for mode, (regional, _, traffic) in summaries.items()
    }
    return pooled_hubs, pooled_summaries


# Shared styling, axis, and scenario helpers

def _battery_capacity_colors(color, capacities, minimum, maximum):
    """Shade a shared capacity scale from 65% white through base to 35% black."""
    values = np.asarray(capacities, dtype=float)
    fraction = ((values - minimum) / (maximum - minimum)
                if maximum > minimum else np.full_like(values, 0.5))
    base = np.asarray(to_rgb(color))
    light = base + 0.65 * (1 - base)
    dark = base * 0.65
    fraction = fraction[:, None]
    return np.where(fraction <= 0.5,
                    light + 2 * fraction * (base - light),
                    base + 2 * (fraction - 0.5) * (dark - base))


def _base_scenario_id(scenario_id: str) -> str:
    return str(scenario_id).removesuffix("_opt")


def _network_paths(network_id: str) -> dict[str, Path]:
    network_dir = Path(HUB_NETWORK_DIR, network_id)
    return {
        "hub_network_dir": network_dir,
        "hub_network": network_dir / "hub_network.graphml",
        "nuts_regions": network_dir / "nuts_regions.geojson",
    }


def _first_existing_value(row: pd.Series, columns: list[str], default=None):
    for column in columns:
        if column in row.index and pd.notna(row[column]):
            return row[column]
    return default


def _bar_label_text_color(fill_color: str) -> str:
    red, green, blue = to_rgb(fill_color)
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return "black" if luminance >= 0.58 else "white"


def _bar_segment_label_fits(segment_height: float, axis_height: float, min_axis_fraction: float = 0.035) -> bool:
    return axis_height != 0 and abs(segment_height) / abs(axis_height) >= min_axis_fraction


class _StackedLineLegendHandler(HandlerBase):
    def create_artists(self, legend, lines, xdescent, ydescent, width, height, fontsize, trans):
        centers = height * (0.5 + 0.32 * ((len(lines) - 1) / 2 - np.arange(len(lines)))) - ydescent
        return [
            Line2D([-xdescent, width - xdescent], [y, y], transform=trans,
                   color=line.get_color(), linestyle=line.get_linestyle(), linewidth=line.get_linewidth())
            for line, y in zip(lines, centers)
        ]


def _bar_and_line_legend_box(bar_heading, bars, line_heading, lines, *, line_spacing=None, heading_renderer=None):
    """Draw two headings above aligned swatch and line entries."""
    default_spacing = 65 if len(lines) == 2 else 53
    line_spacing = default_spacing if line_spacing is None else line_spacing
    extra_width = len(lines) * (line_spacing - default_spacing)
    box = DrawingArea(338 + extra_width, 31)
    line_start = 238 - default_spacing * (len(lines) - 1) / 2
    heading_groups = (
        (bar_heading, 79, 5, 53, bars),
        (line_heading, 259 + extra_width / 2, line_start, line_spacing, lines),
    )
    for heading, center, start, spacing, entries in heading_groups:
        title = Text(center, 24, heading, ha="center", va="center", fontsize=LEGEND_FONT_SIZE)
        if heading_renderer is not None:
            label_width, _, _ = heading_renderer.get_text_width_height_descent(
                entries[-1][0], title.get_fontproperties(), ismath=False,
            )
            group_width = (len(entries) - 1) * spacing + 30 + label_width / heading_renderer.points_to_pixels(1)
            title.set_x(start + group_width / 2)
        box.add_artist(title)
    for index, (label, fills) in enumerate(bars):
        x = 5 + 53 * index
        box.add_artist(Text(x + 30, 8, label, va="center", fontsize=LEGEND_FONT_SIZE))
        height = 8 / len(fills)
        for layer, fill in enumerate(fills):
            box.add_artist(Rectangle((x, 4 + layer * height), 25, height, facecolor=fill, edgecolor="none"))
    for index, (label, color, linestyle, marker) in enumerate(lines):
        x = line_start + index * line_spacing
        box.add_artist(Text(x + 30, 8, label, va="center", fontsize=LEGEND_FONT_SIZE))
        box.add_artist(Line2D([x, x + 12.5, x + 25], [8, 8, 8], color=color, linestyle=linestyle,
                              linewidth=1.4, marker=marker, markersize=4, markevery=[1]))
    return box


def _round_axis_ticks(max_value: float, target_steps: tuple[float, ...]) -> np.ndarray:
    if max_value <= 0 or not np.isfinite(max_value):
        return np.array([0, target_steps[0]])
    step = next((candidate for candidate in target_steps if max_value / candidate <= 5), target_steps[-1])
    axis_top = math.ceil(max_value / step) * step
    return np.arange(0, axis_top + step * 0.5, step)


def _percentile_axis_ticks(
        distributions: list[np.ndarray],
        percentile: float,
        target_steps: tuple[float, ...],
        margin: float = 1.15,
) -> np.ndarray:
    """Round axis ticks based on a percentile of the pooled data, so a few extreme outliers in a
    long-tailed per-minute distribution don't squash the bulk of the violins to the axis bottom."""
    pooled = np.concatenate(distributions) if distributions else np.array([0.0])
    display_max = np.percentile(pooled, percentile)
    return _round_axis_ticks(display_max * margin, target_steps)


def _round_up_axis_step(min_step: float) -> float:
    if min_step <= 0 or not np.isfinite(min_step):
        return 1.0

    magnitude = 10 ** math.floor(math.log10(min_step))
    normalized_step = min_step / magnitude
    round_multiplier = next(
        multiplier for multiplier in (1.0, 2.0, 2.5, 5.0, 10.0)
        if normalized_step <= multiplier + 1e-12
    )
    return round_multiplier * magnitude


def _align_secondary_yaxis_ticks(primary_ax: plt.Axes, secondary_ax: plt.Axes) -> None:
    """Align round secondary-axis ticks with the primary axis's horizontal gridlines."""
    primary_bottom, primary_top = primary_ax.get_ylim()
    secondary_bottom, secondary_top = secondary_ax.get_ylim()
    primary_span = primary_top - primary_bottom
    if primary_span <= 0 or not np.isfinite(primary_span):
        raise ValueError("Primary y-axis must have finite, increasing limits.")
    if not np.isclose(primary_bottom, 0):
        raise ValueError("Aligned twin y-axes must start at zero.")
    if not np.isclose(secondary_bottom, 0):
        raise ValueError("Aligned twin y-axes must start at zero.")

    tolerance = primary_span * 1e-9
    primary_ticks = np.asarray(primary_ax.get_yticks(), dtype=float)
    visible_primary_ticks = primary_ticks[
        np.isfinite(primary_ticks)
        & (primary_ticks >= primary_bottom - tolerance)
        & (primary_ticks <= primary_top + tolerance)
    ]
    if len(visible_primary_ticks) < 2:
        raise ValueError("Primary y-axis needs at least two visible major ticks.")

    normalized_positions = (visible_primary_ticks - primary_bottom) / primary_span
    normalized_intervals = np.diff(normalized_positions)
    grid_fraction = float(np.median(normalized_intervals))
    if grid_fraction <= 0 or not np.allclose(normalized_intervals, grid_fraction):
        raise ValueError("Primary y-axis major ticks must be uniformly spaced.")
    if not np.isclose(normalized_positions[0], 0):
        raise ValueError("The first visible primary y-axis tick must be zero.")

    secondary_step = _round_up_axis_step(secondary_top * grid_fraction)
    aligned_secondary_top = secondary_step / grid_fraction
    secondary_ticks = np.arange(len(visible_primary_ticks), dtype=float) * secondary_step
    secondary_ax.set_ylim(bottom=0, top=aligned_secondary_top)
    secondary_ax.set_yticks(secondary_ticks)
    secondary_ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))


def _axis_multiplier(exponent, format_tick=lambda value, _: FuncFormatter.fix_minus(f"{value:g}")):
    """Display the power of ten for ticks already expressed in scaled units."""
    formatter = FuncFormatter(format_tick)
    formatter.set_offset_string(rf"$\times 10^{{{exponent}}}$")
    return formatter


def _format_axis_thousands(axis, *, absolute=False):
    """Display continuous ticks of at least one thousand with a shared multiplier."""
    magnitude = max(abs(value) for value in axis.get_view_interval())
    if magnitude >= 1000:
        axis.set_major_formatter(_axis_multiplier(
            3, lambda value, _: FuncFormatter.fix_minus(f"{(abs(value) if absolute else value) / 1000:g}"),
        ))
    elif absolute:
        axis.set_major_formatter(FuncFormatter(lambda value, _: f"{abs(value):g}"))


def _format_thousands(value: float, decimals: int = 0) -> str:
    return f"{value:,.{decimals}f}".replace(",", " ")






def _draw_minute_violin(ax, distributions, positions, widths, facecolor, median_color, prepared=False):
    vpstats = distributions if prepared else cbook.violin_stats(distributions, _weighted_kde_values)
    violin = ax.violin(vpstats, positions=positions, widths=widths, showmeans=False, showmedians=True, showextrema=False)
    for body in violin["bodies"]:
        body.set_facecolor(facecolor)
        body.set_edgecolor("white")
        body.set_linewidth(0.6)
        body.set_alpha(0.78)
    violin["cmedians"].set_color(median_color)
    violin["cmedians"].set_linewidth(1.0)


def _build_plot_scenario_data(
        scenario_id: str,
        scenario_stats_df: pd.DataFrame,
        evaluation_df: pd.DataFrame,
):
    base_id = _base_scenario_id(scenario_id)
    stats_row = scenario_stats_df.loc[base_id]
    result_rows = evaluation_df[evaluation_df["scenario_id"].astype(str) == str(scenario_id)]
    result_row = result_rows.iloc[0] if not result_rows.empty else pd.Series(dtype=object)

    network_id = str(stats_row["network_id"])
    network_data = SimpleNamespace(
        network_id=network_id,
        paths=_network_paths(network_id),
    )
    return SimpleNamespace(
        scenario_id=base_id,
        network_id=network_id,
        network_data=network_data,
        truck_battery_capacity=_first_existing_value(
            stats_row,
            ["truck_battery_capacity", "truck_battery_capacity_kwh"],
            _first_existing_value(result_row, ["truck_battery_capacity", "truck_battery_capacity_kwh"], ""),
        ),
        charging_power=_first_existing_value(
            stats_row,
            ["charging_power_kw", "charging_power"],
            _first_existing_value(result_row, ["charging_power_kw", "charging_power"], ""),
        ),
        start_date=pd.Timestamp(stats_row["start_date"]),
        end_date=pd.Timestamp(stats_row["end_date"]),
        scenario_type=_first_existing_value(stats_row, ["scenario_type"], "hub"),
    )


# Shared map geometry readers

def _load_hub_locations_and_outline(paths: dict[str, Path]) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    graph_path = paths["hub_network"]
    nuts_path = paths["nuts_regions"]
    hub_network = nx.read_graphml(graph_path)
    hub_nodes = pd.DataFrame(
        [
            {
                "hub_id": node_data.get("hub_id"),
                "x": float(node_data.get("x")),
                "y": float(node_data.get("y")),
            }
            for _, node_data in hub_network.nodes(data=True)
        ]
    ).dropna(subset=["hub_id", "x", "y"])
    hub_gdf = gpd.GeoDataFrame(
        hub_nodes,
        geometry=gpd.points_from_xy(hub_nodes["x"], hub_nodes["y"]),
        crs="EPSG:4326",
    ).to_crs("EPSG:3035")
    germany_outline = gpd.read_file(nuts_path).to_crs("EPSG:3035").dissolve()
    return hub_gdf, germany_outline

def _load_hub_edge_geometries_and_outline(paths: dict[str, Path]) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    graph_path = paths["hub_network"]
    nuts_path = paths["nuts_regions"]
    hub_network = nx.read_graphml(graph_path)
    edge_records = []
    seen_edges = set()
    for from_node, to_node, edge_data in hub_network.edges(data=True):
        edge_key = tuple(sorted((str(from_node), str(to_node))))
        if edge_key in seen_edges:
            continue
        seen_edges.add(edge_key)

        geometry_raw = edge_data.get("geometry")
        if geometry_raw:
            geometry = wkt.loads(geometry_raw)
        else:
            from_data = hub_network.nodes[from_node]
            to_data = hub_network.nodes[to_node]
            geometry = LineString(
                [
                    (float(from_data["x"]), float(from_data["y"])),
                    (float(to_data["x"]), float(to_data["y"])),
                ]
            )
        edge_records.append(
            {
                "from_osm_id": edge_key[0],
                "to_osm_id": edge_key[1],
                "edge_key": edge_key,
                "geometry": geometry,
            }
        )

    edge_gdf = gpd.GeoDataFrame(edge_records, geometry="geometry", crs="EPSG:4326").to_crs("EPSG:3035")
    germany_outline = gpd.read_file(nuts_path).to_crs("EPSG:3035").dissolve()
    return edge_gdf, germany_outline


class ResultsPlotter:
    # Initialization, export, and shared scenario helpers

    """Produce comparisons and publication figures from evaluated scenarios."""
    def __init__(self, export_format: str = "png"):
        _configure_plot_style()
        export_format = export_format.lower()
        if export_format not in {"png", "pdf", "both"}:
            raise ValueError("export_format must be one of: 'png', 'pdf', 'both'.")
        self.export_format = export_format
        results_dir = Path(FLEET_SIMULATION_OUTPUT_DATA_DIR, 'results')
        plots_dir = Path(results_dir, 'plots')
        plots_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir = plots_dir
        if FLEET_SIMULATION_MODE == CALIBRATION_MODE:
            self.operational_plots_dir = plots_dir
            self.infrastructure_plots_dir = plots_dir
            self.energy_plots_dir = plots_dir
            self.costs_plots_dir = plots_dir
            self.transition_plots_dir = plots_dir
            self.param_calibration_plots_dir = plots_dir
        else:
            self.operational_plots_dir = plots_dir / "system_analysis"
            self.infrastructure_plots_dir = self.operational_plots_dir
            self.energy_plots_dir = self.infrastructure_plots_dir
            self.costs_plots_dir = plots_dir / "costs"
            self.transition_plots_dir = plots_dir / "transition"
            self.param_calibration_plots_dir = plots_dir
        self.publication_dpi = PUBLICATION_DPI
        self.full_page_width_in = DOUBLE_COLUMN_WIDTH_IN
        self.operational_figure_size = DOUBLE_COLUMN_FIGURE_SIZE
        self.operational_figure_size_tall = DOUBLE_COLUMN_TALL_FIGURE_SIZE
        self.infrastructure_figure_size = DOUBLE_COLUMN_FIGURE_SIZE
        evaluation_df = pd.read_parquet(results_dir / 'evaluation_results.parquet')
        costs_df = pd.read_parquet(results_dir / 'cost_results.parquet')
        self.evaluation_df = evaluation_df[evaluation_df["opt_scenario"]].copy()
        self.costs_df = costs_df[costs_df["opt_scenario"]].copy()
        self.scenario_stats_df = pd.read_parquet(results_dir / "scenario_stats.parquet")
        self.scenario_stats_df["scenario_id"] = self.scenario_stats_df["scenario_id"].astype(str)
        self.scenario_stats_df = self.scenario_stats_df.drop_duplicates(
            subset="scenario_id", keep="last"
        ).set_index("scenario_id")
        self.color_scheme = COLORS
        self.plot_summaries = read_plot_summaries(
            results_dir, evaluation_df["scenario_id"].dropna().astype(str).tolist())
        self.light_color_scheme = {
            "blue_light": "#D4E4F2",
            "blue_mid": "#A7C9E8",
            "blue_dark": "#7FB2DE",
            "blue_primary": "#7FB2DE",
            "orange": "#F0B891",
            "green": "#D0D680",
        }
        self._require_scenario_stats_columns(
            [
                "min_soc",
                "opt_vehicles",
                "opt_chargers",
                "scenario_type",
            ]
        )

        self.min_soc_vals = sorted(
            self._with_scenario_stats_columns(self.evaluation_df, ["min_soc"])["min_soc"]
            .dropna()
            .unique()
            .tolist()
        )

    def _plot_summary(self, name, scenario_id=None):
        frame = self.plot_summaries[name]
        if scenario_id is not None and "scenario_id" in frame:
            frame = frame[frame.scenario_id.eq(str(scenario_id))]
        return frame.drop(columns="scenario_id", errors="ignore").copy()

    def _require_scenario_stats_columns(self, columns: list[str]) -> None:
        missing_columns = [column for column in columns if column not in self.scenario_stats_df.columns]
        if missing_columns:
            raise RuntimeError(
                "scenario_stats.parquet is missing calibration config columns: "
                + ", ".join(missing_columns)
                + ". Rerun evaluation with the current code before plotting calibration results."
            )

    def _with_calibration_parameters(self, results_df: pd.DataFrame) -> pd.DataFrame:
        return self._with_scenario_stats_columns(
            results_df,
            ["min_soc", "opt_vehicles", "opt_chargers"],
        )

    def _with_scenario_stats_columns(self, results_df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        results_df = results_df.copy()
        for column in columns:
            results_df[column] = results_df["scenario_id"].astype(str).apply(
                lambda scenario_id: self.scenario_stats_df.loc[_base_scenario_id(scenario_id), column]
            )
        return results_df

    def _scenario_stats_default_value(self, column: str):
        if column in DEFAULT_SCENARIO_SETTINGS:
            return DEFAULT_SCENARIO_SETTINGS[column]
        values = self.scenario_stats_df[column].dropna()
        numeric_values = pd.to_numeric(values, errors="coerce").dropna()
        if not numeric_values.empty:
            modes = numeric_values.mode()
            if not modes.empty:
                return modes.sort_values().iloc[0]
        modes = values.mode()
        return modes.sort_values().iloc[0]

    def _matches_scenario_charger_default(self, frame: pd.DataFrame) -> pd.Series:
        scenario_types = frame["automation_mode"].map({"L0": "manual", "L4": "hub", "L5": "autonomous"})
        defaults = scenario_types.map(DEFAULT_CHARGER_REDUCTION_FACTORS)
        return pd.Series(
            np.isclose(pd.to_numeric(frame["opt_chargers"], errors="coerce"), defaults),
            index=frame.index,
        )

    def _matches_scenario_stats_default(self, series: pd.Series, column: str) -> pd.Series:
        default_value = self._scenario_stats_default_value(column)
        numeric_series = pd.to_numeric(series, errors="coerce")
        if pd.notna(pd.to_numeric(pd.Series([default_value]), errors="coerce").iloc[0]):
            return np.isclose(numeric_series, float(default_value))
        return series.astype(str) == str(default_value)

    def _save_publication_figure(self, fig: plt.Figure, output_base: Path) -> None:
        if (output_base.parent == self.plots_dir / "system_analysis"
                and output_base.name in ADDITIONAL_SYSTEM_ANALYSIS_PLOTS):
            output_base = output_base.parent / "additional" / output_base.name
        _export_publication_figure(fig, output_base, self.export_format, self.publication_dpi)

    @staticmethod
    def _format_battery_capacity_axis(
            ax: plt.Axes,
            min_capacity: float,
            max_capacity: float,
            capacities: list[float],
    ) -> None:
        capacities = [capacity for capacity in capacities if np.isfinite(capacity)]
        if not capacities or not np.isfinite(min_capacity) or not np.isfinite(max_capacity):
            return

        x_padding = max((max_capacity - min_capacity) * 0.04, 10)
        ax.set_xlim(left=min_capacity - x_padding, right=max_capacity + x_padding)
        ax.set_xticks(capacities)
        ax.set_ylim(bottom=0)

        x_break = min_capacity - x_padding * 0.45
        slash_width = x_padding * 0.18
        for x_offset in (x_break - slash_width * 0.4, x_break + slash_width * 0.4):
            ax.plot(
                [x_offset, x_offset + slash_width],
                [-0.015, 0.015],
                transform=ax.get_xaxis_transform(),
                color="black",
                linewidth=1.2,
                clip_on=False,
            )

    def _get_l4_map_scenario(self, scenario_id: str):
        """Resolve an explicitly selected optimized L4 hub scenario for result maps."""
        rows = self.evaluation_df[
            self.evaluation_df["scenario_id"].astype(str).eq(str(scenario_id))
            & self.evaluation_df["opt_scenario"]
            & self.evaluation_df["automation_mode"].eq("L4")
        ]
        base_id = _base_scenario_id(scenario_id)
        if (rows.empty or base_id not in self.scenario_stats_df.index
                or self.scenario_stats_df.loc[base_id, "scenario_type"] != "hub"):
            raise ValueError(f"Map requires an existing optimized L4 hub scenario: {scenario_id}")
        return (
            _build_plot_scenario_data(scenario_id, self.scenario_stats_df, self.evaluation_df),
            self.scenario_stats_df.loc[base_id],
        )

    def _get_hub_locations_and_outline(self, network_id: str) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
        return _load_hub_locations_and_outline(_network_paths(network_id))

    def _get_hub_edge_geometries_and_outline(self, network_id: str) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
        return _load_hub_edge_geometries_and_outline(_network_paths(network_id))

    # Operational plots

    def plot_operational_perspective(self):
        """Export figures on transport demand, truck travel, and fleet activity."""
        plot_df = self.evaluation_df.copy()
        plot_calls = [
            self._plot_order_shortest_route_length_distribution,
            self._plot_unloaded_distance_components_by_battery_capacity,
            self._plot_avg_delay_and_lead_time_comparison,
            self._plot_hours_by_battery_capacity,
            self._plot_l4_avg_h2h_mileage_heatmap,
            self._plot_h2h_usage_time_by_battery_capacity,
            self._plot_h2h_usage_time_by_charging_power,
        ]
        for plot_fn in plot_calls:
            plot_fn(plot_df, None)
        self.plot_hub_arrivals()
        self._plot_distance_types_by_route_length()
        l4_scenarios = plot_df[plot_df["opt_scenario"] & plot_df["automation_mode"].eq("L4")]
        if not l4_scenarios.empty:
            scenario_id = self._select_representative_order_input_scenario()
            self.plot_regional_order_flows_map()
            self.plot_relocation_matching_map(scenario_id)
        return

    def plot_hub_arrivals(self) -> None:
        """Compare trailer arrivals with L4 truck arrivals for one hub scenario."""
        scenarios = self._with_scenario_stats_columns(self.evaluation_df, ["scenario_type"])
        scenarios = scenarios[
            scenarios["opt_scenario"] & scenarios["automation_mode"].eq("L4")
            & scenarios["scenario_type"].eq("hub")
        ].sort_values("scenario_id")
        if scenarios.empty:
            return
        scenario_id = str(scenarios.iloc[0]["scenario_id"])
        counts = self._plot_summary("arrivals", scenario_id)
        if counts.empty:
            raise ValueError("No hubs available for the hub arrivals plot.")
        fig, (ax, transfer_ax) = plt.subplots(
            2, 1, sharex=True, figsize=DOUBLE_COLUMN_STACKED_FIGURE_SIZE,
            gridspec_kw={"height_ratios": [3, 1], "hspace": 0.15},
        )
        positions = np.arange(len(counts))
        types = [("regional", "Regional trailer deliveries", self.color_scheme["blue_primary"]),
                 ("l4_carried", "L4-carried trailers", self.color_scheme["blue_light"])]
        bottom = np.zeros(len(counts))
        for suffix in ("regular", "excess"):
            for name, label, color in types:
                fill = tuple(0.45 * value + 0.55 for value in to_rgb(color)) if suffix == "excess" else color
                heights = counts[f"{name}_{suffix}"].to_numpy()
                ax.bar(positions, heights, bottom=bottom, width=0.9, color=fill, linewidth=0,
                       label=label if suffix == "regular" else None)
                bottom += heights
        bottom = np.zeros(len(counts))
        truck_types = [
            ("other_trucks", "Other L4 arrivals", self.color_scheme["gray_dark"]),
            ("relocation_trucks", "L4 relocation arrivals", self.color_scheme["orange"]),
        ]
        for suffix in ("regular", "excess"):
            for name, label, color in truck_types:
                fill = tuple(0.45 * value + 0.55 for value in to_rgb(color)) if suffix == "excess" else color
                heights = -counts[f"{name}_{suffix}"].to_numpy()
                ax.bar(positions, heights, bottom=bottom, width=0.9, color=fill, linewidth=0,
                       label=label if suffix == "regular" else None)
                bottom += heights
        ax.axhline(0, color=self.color_scheme["black"], linewidth=0.7)
        ax.set_xlim(-0.5, len(counts) - 0.5)
        ax.set_xticks([])
        ax.set_ylabel("Arrivals during simulation in arrivals", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        _format_axis_thousands(ax.yaxis, absolute=True)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        transfer_ax.bar(positions, counts["cross_side_transfers"], width=0.9, linewidth=0,
                        color=self.color_scheme["green"], label="Regional transfers to related facility")
        transfer_ax.set_ylabel("Regional transfers\nin transfers", fontsize=AXIS_LABEL_FONT_SIZE)
        transfer_ax.set_xlabel("Hubs, ordered by total arrivals", fontsize=AXIS_LABEL_FONT_SIZE)
        transfer_ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        transfer_ax.set_ylim(bottom=0)
        _format_axis_thousands(transfer_ax.yaxis)
        transfer_ax.set_axisbelow(True)
        transfer_ax.grid(axis="y", color="#D9D9D9", linewidth=0.6)
        transfer_ax.spines[["top", "right"]].set_visible(False)
        handles, _ = ax.get_legend_handles_labels()
        handles.extend(transfer_ax.get_legend_handles_labels()[0])
        handles.append(Patch(facecolor="#D9D9D9", label="Lighter shades: excess arrivals"))
        fig.legend(handles=handles, frameon=False, fontsize=LEGEND_FONT_SIZE, ncol=2,
                   loc="lower center", bbox_to_anchor=(0.5, 0.015))
        fig.subplots_adjust(left=0.15, right=0.98, top=0.98, bottom=0.25)
        self._save_publication_figure(fig, self.operational_plots_dir / "hub_arrivals")
        plt.close(fig)

    def _select_representative_order_input_scenario(self) -> str | None:
        scenario_df = self.evaluation_df[self.evaluation_df["opt_scenario"]].copy()
        l4_scenarios = scenario_df[scenario_df["automation_mode"] == "L4"].sort_values("scenario_id")
        if not l4_scenarios.empty:
            return str(l4_scenarios.iloc[0]["scenario_id"])
        if scenario_df.empty:
            return None
        return str(scenario_df.sort_values("scenario_id").iloc[0]["scenario_id"])

    def _plot_order_shortest_route_length_distribution(
            self,
            results_df: pd.DataFrame,
            min_soc_val: float,
    ) -> None:
        scenario_id = self._select_representative_order_input_scenario()
        if scenario_id is None:
            print("Skipping order route length distribution: no optimized scenario available.")
            return

        prepared = self._plot_summary("route_distribution", scenario_id)
        if prepared.empty:
            return
        bin_width_km = 50
        bin_edges = np.r_[prepared.bin_left.to_numpy(), prepared.bin_right.iloc[-1]]
        bin_centers = (prepared.bin_left.to_numpy() + prepared.bin_right.to_numpy()) / 2
        annual_order_counts_mn = prepared.annual_orders_mn.to_numpy()
        annual_distance_sums_bn_km = prepared.annual_distance_bn_km.to_numpy()

        fig, ax_orders = plt.subplots(figsize=self.operational_figure_size)
        ax_distance = ax_orders.twinx()
        ax_orders.bar(
            bin_centers,
            annual_order_counts_mn,
            width=bin_width_km * 0.9,
            color=self.color_scheme["blue_mid"],
            edgecolor="white",
            linewidth=0.4,
            label="Orders",
        )
        ax_distance.plot(
            bin_centers,
            annual_distance_sums_bn_km,
            color=self.color_scheme["orange"],
            linewidth=2,
            marker="o",
            markersize=3,
            label="Summed distance",
        )

        ax_orders.set_xlabel("Shortest route length in km", fontsize=AXIS_LABEL_FONT_SIZE, labelpad=6)
        ax_orders.set_ylabel("Orders in orders/a", fontsize=AXIS_LABEL_FONT_SIZE)
        ax_orders.yaxis.set_major_formatter(_axis_multiplier(6))
        ax_distance.set_ylabel("Summed distance in km/a", fontsize=AXIS_LABEL_FONT_SIZE)
        ax_orders.set_xlim(left=0, right=bin_edges[-1])
        _format_axis_thousands(ax_orders.xaxis)
        ax_orders.set_ylim(bottom=0)
        ax_distance.set_ylim(bottom=0)
        _align_secondary_yaxis_ticks(ax_orders, ax_distance)
        ax_distance.yaxis.set_major_formatter(_axis_multiplier(9))
        ax_distance.yaxis.set_offset_position("right")
        ax_orders.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax_distance.tick_params(axis="y", labelsize=TICK_LABEL_FONT_SIZE)
        ax_orders.grid(True, axis="y", color="#D9D9D9", linewidth=0.8)
        ax_orders.spines["top"].set_visible(False)
        ax_distance.spines["top"].set_visible(False)
        ax_distance.spines["right"].set_visible(True)
        order_handles, order_labels = ax_orders.get_legend_handles_labels()
        distance_handles, distance_labels = ax_distance.get_legend_handles_labels()
        ax_orders.legend(
            [*order_handles, *distance_handles],
            [*order_labels, *distance_labels],
            frameon=False,
            ncol=2,
            fontsize=LEGEND_FONT_SIZE,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
        )
        fig.tight_layout()
        fig.subplots_adjust(left=0.10, right=0.88, bottom=0.22)

        output_base = self.operational_plots_dir / "order_shortest_route_length_distribution"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def _get_order_distance_scenario_data(self, scenario_df):
        return self._plot_summary("distance_buckets")

    def _bucket_order_distances_by_route_length(self, scenario_data, bin_width_km=50.0):
        # Per-scenario bins are padded during evaluation so every scenario is weighted equally.
        if scenario_data.empty:
            return scenario_data
        return scenario_data.groupby(["automation_mode", "route_length_km"], as_index=False)[
            ["h2h_distance_km", "d2h_distance_km", "d2d_distance_km", "hub_orders", "non_hub_orders"]
        ].mean()

    def _plot_distance_types_by_route_length(self) -> None:
        scenario_df = self.evaluation_df[self.evaluation_df["opt_scenario"]].copy()
        scenario_data = self._get_order_distance_scenario_data(scenario_df)
        plot_df = self._bucket_order_distances_by_route_length(scenario_data)
        if plot_df.empty:
            print("Skipping distance_types_by_route_length: no order distance data available.")
            return
        for distance_col in ["h2h_distance_km", "d2h_distance_km", "d2d_distance_km"]:
            plot_df[f"{distance_col}_bn"] = plot_df[distance_col] / 1_000_000_000

        line_config = [
            ("L4", "h2h_distance_km_bn", "L4 H2H", self.color_scheme["blue_dark"], "o", "solid"),
            ("L4", "d2h_distance_km_bn", "L4 D2H", self.color_scheme["blue_mid"], "s", "dashed"),
            ("L4", "d2d_distance_km_bn", "L4 D2D", self.color_scheme["blue_light"], "D", "dotted"),
            ("L0", "d2d_distance_km_bn", "L0 total", self.color_scheme["orange"], "^", "solid"),
            ("L5", "d2d_distance_km_bn", "L5 total", self.light_color_scheme["orange"], "v", "solid"),
        ]

        fig, ax = plt.subplots(figsize=self.operational_figure_size)
        for automation_mode, metric_col, label, color, marker, linestyle in line_config:
            mode_df = plot_df[plot_df["automation_mode"] == automation_mode].sort_values("route_length_km")
            if mode_df.empty or np.isclose(mode_df[metric_col], 0).all():
                continue
            ax.plot(
                mode_df["route_length_km"],
                mode_df[metric_col],
                color=color,
                marker=marker,
                linestyle=linestyle,
                linewidth=2,
                markersize=4,
                label=label,
            )

        ax.set_xlabel("Route length in km", fontsize=AXIS_LABEL_FONT_SIZE, labelpad=6)
        _format_axis_thousands(ax.xaxis)
        ax.set_ylabel("Distance in km/a", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.yaxis.set_major_formatter(_axis_multiplier(9))
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax.set_ylim(bottom=0)
        ax.grid(True, color="#D9D9D9", linewidth=0.8)
        ax.legend(frameon=False, ncol=3, fontsize=LEGEND_FONT_SIZE, loc="upper center", bbox_to_anchor=(0.5, -0.18))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.subplots_adjust(bottom=0.24)

        output_base = self.operational_plots_dir / "distance_types_by_route_length"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def _regional_order_flow_map_data(self, scenario_id=None):
        """Average annual counts equally across scenarios and weight distances by legs."""
        if scenario_id is None:
            selected = self.evaluation_df[
                self.evaluation_df.opt_scenario & self.evaluation_df.automation_mode.eq("L4")
            ]
            scenario_ids = sorted(selected.scenario_id.dropna().astype(str).unique())
        else:
            scenario_ids = [str(scenario_id)]
        if not scenario_ids:
            return None, pd.DataFrame(), pd.DataFrame()
        scenarios = [self._get_l4_map_scenario(sid)[0] for sid in scenario_ids]
        reference = scenarios[0]
        if any(data.network_id != reference.network_id
               or data.network_data.paths["nuts_regions"] != reference.network_data.paths["nuts_regions"]
               for data in scenarios[1:]):
            raise ValueError("Regional order flow averages require the same network and NUTS geography.")
        frames = []
        for name in ("flow_regions", "flow_hubs"):
            source = self.plot_summaries[name]
            selected = source[source.scenario_id.astype(str).isin(scenario_ids)].copy()
            missing = set(scenario_ids) - set(selected.scenario_id.astype(str))
            if missing:
                raise ValueError(f"Missing {name} summaries for L4 scenarios: {sorted(missing)}")
            frames.append(selected)
        regions, hubs = frames
        regions = regions.groupby(["direction", "nuts_code"], as_index=False).orders_per_year.sum()
        regions["orders_per_year"] /= len(scenario_ids)
        hubs["annual_leg_km"] = hubs.legs_per_year * hubs.mean_leg_km
        hubs = hubs.groupby(["direction", "hub_id"], as_index=False)[["legs_per_year", "annual_leg_km"]].sum()
        hubs["mean_leg_km"] = hubs.annual_leg_km.div(hubs.legs_per_year.where(hubs.legs_per_year > 0)).fillna(0)
        hubs["legs_per_year"] /= len(scenario_ids)
        return reference, regions, hubs.drop(columns="annual_leg_km")

    def plot_regional_order_flows_map(self, scenario_id: str | None = None) -> None:
        """Compare outgoing and arriving flows, averaged over optimized L4 scenarios by default."""
        from matplotlib.lines import Line2D

        scenario_data, region_data, hub_data = self._regional_order_flow_map_data(scenario_id)
        if scenario_data is None:
            print("Skipping regional order flows: no optimized L4 scenarios.")
            return
        flows = {direction: (
            region_data[region_data.direction.eq(direction)].set_index("nuts_code")["orders_per_year"],
            hub_data[hub_data.direction.eq(direction)].drop(columns="direction").set_index("hub_id"),
        ) for direction in ("outgoing", "arriving")}
        regions = gpd.read_file(scenario_data.network_data.paths["nuts_regions"]).to_crs("EPSG:3035")
        hubs, outline = self._get_hub_locations_and_outline(scenario_data.network_id)
        edges, _ = self._get_hub_edge_geometries_and_outline(scenario_data.network_id)
        for direction, (region_counts, hub_counts) in flows.items():
            if not region_counts.index.isin(regions.nuts_code).all():
                raise ValueError(f"Some {direction} regions are missing from the NUTS map.")
            if not hub_counts.index.isin(hubs.hub_id).all():
                raise ValueError(f"Some {direction} regional legs reference unknown hubs.")
        max_orders = max((float(regions.max()) for regions, _ in flows.values() if not regions.empty), default=1.)
        max_legs = max((float(h.legs_per_year.max()) for _, h in flows.values() if not h.empty), default=1.)
        max_distance = max((float(h.mean_leg_km.max()) for _, h in flows.values() if not h.empty), default=1.)
        region_norm = plt.Normalize(0, max(max_orders, 1.))
        leg_norm = plt.Normalize(0, max(max_distance, 1.))
        max_legs = max(max_legs, 1.)
        max_bubble_area = 110.
        bounds = outline.total_bounds
        width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
        key_padding_mm = 4
        figure_height_mm = 151 + key_padding_mm
        figure_size = (DOUBLE_COLUMN_WIDTH_IN, figure_height_mm / MM_PER_INCH)
        fig, axes = plt.subplots(1, 2, figsize=figure_size)
        fig.subplots_adjust(left=.025, right=.975, top=1 - 4.4 / figure_height_mm,
                            bottom=(16.9 + key_padding_mm) / figure_height_mm, wspace=.025)
        for ax, (direction, title) in zip(axes, [
            ("outgoing", "First mile legs"),
            ("arriving", "Last mile legs"),
        ]):
            region_counts, hub_counts = flows[direction]
            polygons = regions.assign(orders_per_year=regions.nuts_code.map(region_counts).fillna(0))
            nodes = hubs.merge(hub_counts, left_on="hub_id", right_index=True, how="inner", validate="one_to_one")
            expected = float(region_data[region_data.direction.eq(direction)].orders_per_year.sum())
            if not np.isclose(polygons.orders_per_year.sum(), expected) or not np.isclose(nodes.legs_per_year.sum(), expected):
                raise ValueError("Region and hub totals must account for every planned order.")
            polygons.plot(ax=ax, column="orders_per_year", cmap="Blues", norm=region_norm,
                          edgecolor="#D5D5D5", linewidth=.15, zorder=0)
            outline.boundary.plot(ax=ax, color="#555555", linewidth=.65, zorder=1)
            edges.plot(ax=ax, color="#777777", linewidth=.2, alpha=.35, zorder=2)
            if not nodes.empty:
                ax.scatter(nodes.geometry.x, nodes.geometry.y,
                           s=max_bubble_area * nodes.legs_per_year / max_legs,
                           c=nodes.mean_leg_km, cmap="Oranges", norm=leg_norm,
                           edgecolors="#4D4D4D", linewidths=.3, zorder=3)
            ax.set_xlim(bounds[0] - width * .04, bounds[2] + width * .04)
            ax.set_ylim(bounds[1] - height * .04, bounds[3] + height * .04)
            ax.set_aspect("equal")
            ax.set_axis_off()
            ax.set_title(title, fontsize=AXIS_LABEL_FONT_SIZE, fontweight="normal", pad=8)
        key_y = (11.64 + key_padding_mm) / figure_height_mm
        caption_y = (19.7 + key_padding_mm) / figure_height_mm
        circle_x = .81
        for center_x, norm, cmap, label, formatter in [
            (.17, region_norm, "Blues", "Orders in orders/a", _axis_multiplier(6, lambda value, _: f"{value / 1e6:g}")),
            (.485, leg_norm, "Oranges", "Average regional leg distance in km", None),
        ]:
            bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                               cax=fig.add_axes([center_x - .125, key_y - 1.42 / figure_height_mm,
                                                 .25, 2.84 / figure_height_mm]),
                               orientation="horizontal", format=formatter)
            fig.text(center_x, caption_y, label, ha="center", va="top", fontsize=LEGEND_FONT_SIZE)
            bar.ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE)
        reference = _round_up_axis_step(max_legs)
        fig.text(circle_x, caption_y, "Regional legs in million legs/a",
                 ha="center", va="top", fontsize=LEGEND_FONT_SIZE)
        fig.legend(handles=[Line2D([], [], linestyle="none", marker="o", markerfacecolor="#FDD0A2",
                                  markeredgecolor="#4D4D4D",
                                  markersize=np.sqrt(max_bubble_area * value / max_legs),
                                  label=f"{value / 1e6:g}")
                            for value in reference * np.array([.25, .5, 1.])],
                   fontsize=LEGEND_FONT_SIZE, loc="center", bbox_to_anchor=(circle_x, key_y),
                   ncol=3, handlelength=1., handletextpad=.35, columnspacing=.8, borderaxespad=0, frameon=False)
        self._save_publication_figure(fig, self.operational_plots_dir / "regional_order_flows_map")
        plt.close(fig)
        print(f"{scenario_id or 'All optimized L4 scenarios'}: planned hub-order direction totals verified.")

    def plot_relocation_matching_map(self, scenario_id: str) -> None:
        """Map one L4 scenario's reconstructed empty flows and regional pickup potential."""
        from matplotlib.lines import Line2D

        scenario_data, stats_row = self._get_l4_map_scenario(scenario_id)
        counts = self._plot_summary("matching_hubs", scenario_id)
        flows = self._plot_summary("matching_edges", scenario_id)
        if flows.empty:
            flows = pd.DataFrame(columns=["edge_key", "relocations_per_year"])
        else:
            flows["edge_key"] = [tuple(sorted((str(a), str(b)))) for a, b in zip(flows.from_osm_id, flows.to_osm_id)]
            flows = flows[["edge_key", "relocations_per_year"]]
        hubs, outline = self._get_hub_locations_and_outline(scenario_data.network_id)
        edges, _ = self._get_hub_edge_geometries_and_outline(scenario_data.network_id)
        hubs = hubs.merge(counts, on="hub_id", validate="one_to_one")
        edges = edges.merge(flows, on="edge_key", how="left", validate="one_to_one")
        edges["relocations_per_year"] = edges.relocations_per_year.fillna(0)
        used = edges[edges.relocations_per_year.gt(0)]
        bounds = outline.total_bounds
        map_width, map_height = bounds[2] - bounds[0], bounds[3] - bounds[1]
        fig, ax = plt.subplots(figsize=DOUBLE_COLUMN_TALL_MAP_FIGURE_SIZE)
        fig.subplots_adjust(left=0.04, right=0.96, bottom=0.27, top=0.92)
        outline.plot(ax=ax, color="#F2F2F2", edgecolor="none", zorder=0)
        outline.boundary.plot(ax=ax, color="#555555", linewidth=0.7, zorder=1)
        edges.plot(ax=ax, color="#D7DDE5", linewidth=0.25, alpha=0.65, zorder=2)
        max_flow = max(float(edges.relocations_per_year.max()), 1.)
        if not used.empty:
            used.plot(ax=ax, color=self.color_scheme["blue_dark"],
                      linewidth=4 * used.relocations_per_year / max_flow, alpha=0.85, zorder=3)
        max_orders = max(float(hubs.arriving_orders.max()), 1.)
        max_radius = map_width * 0.018
        slices = [
            ("matched_local_orders", "Local arriving regional truck", "blue_primary"),
            ("matched_related_orders", "Truck from related facility", "green"),
            ("empty_approach_orders", "Empty approach / unmatched", "orange"),
        ]
        for row in hubs.sort_values("arriving_orders", ascending=False).itertuples():
            if row.arriving_orders <= 0:
                continue
            radius = max_radius * np.sqrt(row.arriving_orders / max_orders)
            angle = 90.
            for column, _, color in slices:
                fraction = getattr(row, column) / row.arriving_orders
                if fraction <= 0:
                    continue
                ax.add_patch(Wedge((row.geometry.x, row.geometry.y), radius,
                                   angle, angle + 360 * fraction,
                                   facecolor=self.color_scheme[color], edgecolor="white",
                                   linewidth=0.35, zorder=4))
                angle += 360 * fraction
        ax.set_xlim(bounds[0] - map_width * .04, bounds[2] + map_width * .04)
        ax.set_ylim(bounds[1] - map_height * .04, bounds[3] + map_height * .04)
        ax.set_aspect("equal")
        ax.set_axis_off()
        fig.suptitle(
            "Empty H2H relocations and regional pickup matching\n"
            f"{scenario_id} | {scenario_data.truck_battery_capacity:g} kWh | "
            f"{scenario_data.charging_power:g} kW | min. SoC {stats_row['min_soc']:g}",
            fontsize=AXIS_LABEL_FONT_SIZE, y=.985,
        )
        fig.text(.5, .235, "Edges: completed empty trips on reconstructed fastest paths.\n"
                 "Pies: potential pickup matching; unmatched includes arrivals pending at simulation end.",
                 ha="center", va="center", fontsize=8)
        fig.legend(handles=[Patch(facecolor=self.color_scheme[color], label=label)
                            for _, label, color in slices],
                   loc="lower left", bbox_to_anchor=(.035, .10), frameon=False,
                   title="Destination orders: potential pickup", fontsize=LEGEND_FONT_SIZE,
                   title_fontsize=LEGEND_FONT_SIZE)
        flow_reference = _round_up_axis_step(max_flow)
        fig.legend(handles=[Line2D([], [], color=self.color_scheme["blue_dark"],
                                  linewidth=4 * value / max_flow, label=_format_thousands(value))
                            for value in flow_reference * np.array([.25, .5, 1.])],
                   loc="lower left", bbox_to_anchor=(.62, .10), frameon=False,
                   title="Empty H2H trips in trips/a", fontsize=LEGEND_FONT_SIZE,
                   title_fontsize=LEGEND_FONT_SIZE)
        fig.canvas.draw()
        pixels_per_unit = ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0]
        order_reference = _round_up_axis_step(max_orders)
        fig.legend(handles=[Line2D([], [], linestyle="none", marker="o", markerfacecolor="none",
                                  markeredgecolor=self.color_scheme["gray_dark"],
                                  markersize=2 * max_radius * np.sqrt(value / max_orders)
                                  * pixels_per_unit * 72 / fig.dpi,
                                  label=_format_thousands(value))
                            for value in order_reference * np.array([.25, .5, 1.])],
                   loc="lower left", bbox_to_anchor=(.035, .015), ncol=3, frameon=False,
                   title="Circle area: destination orders in orders/a", fontsize=LEGEND_FONT_SIZE,
                   title_fontsize=LEGEND_FONT_SIZE)
        self._save_publication_figure(fig, self.operational_plots_dir / "relocation_matching_map")
        plt.close(fig)
        print(f"{scenario_id}: {counts.arriving_orders.sum():,.0f} destination arrivals/year; "
              f"{len(used)} edges carry reconstructed empty H2H trips.")

    def _plot_unloaded_distance_components_by_battery_capacity(
            self,
            results_df: pd.DataFrame,
            min_soc_val: float,
    ) -> None:
        component_cols = [
            "h2h_empty_relocation_distance_km",
            "regional_empty_balancing_distance_km",
            "simulated_unloaded_order_distance_km",
            "postprocessed_unloaded_order_distance_km",
        ]
        missing_cols = [column for column in component_cols if column not in results_df.columns]
        if missing_cols:
            raise RuntimeError(
                "evaluation_results.parquet is missing unloaded-distance component columns: "
                + ", ".join(missing_cols)
                + ". Rerun evaluation postprocessing before generating plots."
            )

        cost_columns = ["unloaded_operating_costs", "total_opex"]
        if not all(column in self.costs_df for column in cost_columns):
            raise RuntimeError("cost_results.parquet is missing unloaded operating costs or total OpEx. "
                               "Rerun evaluation postprocessing before generating this plot.")
        scenario_df = results_df[results_df["opt_scenario"]].copy()
        scenario_df = scenario_df.merge(
            self.costs_df[["scenario_id", *cost_columns]],
            on="scenario_id", how="left", validate="one_to_one",
        )
        if not np.isfinite(scenario_df[cost_columns].to_numpy(dtype=float)).all():
            raise ValueError("Missing or nonfinite costs for plotted scenarios.")
        if scenario_df["total_opex"].le(0).any():
            raise ValueError("Total OpEx must be positive for plotted scenarios.")
        scenario_df["unloaded_opex_percent"] = (
            100 * scenario_df["unloaded_operating_costs"] / scenario_df["total_opex"]
        )
        scenario_df["unloaded_order_distance_km"] = (
            scenario_df["simulated_unloaded_order_distance_km"]
            + scenario_df["postprocessed_unloaded_order_distance_km"]
        )

        plot_df = (
            scenario_df
            .groupby(["truck_battery_capacity_kwh", "automation_mode"], as_index=False)[[
                "unloaded_opex_percent",
                *component_cols,
                "unloaded_order_distance_km",
            ]]
            .mean()
            .sort_values(["truck_battery_capacity_kwh", "automation_mode"])
        )
        distance_cols = [*component_cols, "unloaded_order_distance_km"]
        for column in distance_cols:
            plot_df[column.removesuffix("_km") + "_bn_km"] = plot_df[column] / 1_000_000_000

        capacities = sorted(plot_df["truck_battery_capacity_kwh"].dropna().unique())
        automation_modes = ["L0", "L4", "L5"]
        group_positions = np.arange(len(capacities), dtype=float)
        bar_width = 0.22
        offsets = {"L0": -bar_width * 1.05, "L4": 0, "L5": bar_width * 1.05}
        automation_colors = {
            "L0": self.color_scheme["blue_light"],
            "L4": self.color_scheme["blue_mid"],
            "L5": self.color_scheme["blue_dark"],
        }
        cost_styles = {
            "L0": ("#8C360B", "-"),
            "L4": (self.color_scheme["orange"], (0, (6, 3))),
            "L5": ("#F5A65B", (0, (3, 2))),
        }
        stack_config = {
            "L0": ["unloaded_order_distance_bn_km"],
            "L4": [
                "h2h_empty_relocation_distance_bn_km",
                "regional_empty_balancing_distance_bn_km",
            ],
            "L5": ["unloaded_order_distance_bn_km"],
        }

        component_styles = {
            "h2h_empty_relocation_distance_bn_km": (automation_colors["L4"], "Hub-to-hub relocation"),
            "regional_empty_balancing_distance_bn_km": (self.light_color_scheme["blue_mid"], "Regional leg balancing"),
        }

        stack_totals = pd.concat([
            plot_df.loc[plot_df["automation_mode"].eq(mode), columns].sum(axis=1, skipna=False)
            for mode, columns in stack_config.items()
        ])
        tallest_stack = stack_totals[np.isfinite(stack_totals)].max()
        distance_limit = tallest_stack * 1.3 if tallest_stack > 0 else 1.0
        fig, ax = plt.subplots(figsize=(DOUBLE_COLUMN_WIDTH_IN, 120 / MM_PER_INCH))
        cost_ax = ax.twinx()
        ax.set_axisbelow(True)
        for automation_mode in automation_modes:
            mode_df = (
                plot_df[plot_df["automation_mode"].eq(automation_mode)]
                .set_index("truck_battery_capacity_kwh")
                .reindex(capacities)
            )
            x_positions = group_positions + offsets[automation_mode]
            color = automation_colors[automation_mode]
            bottom = np.zeros(len(mode_df))
            target = None
            if automation_mode == "L4":
                visible_counts = mode_df[stack_config["L4"]].gt(0).sum(axis=1)
                if visible_counts.max() > 0:
                    candidates = np.flatnonzero(visible_counts.eq(visible_counts.max()))
                    target = min(candidates, key=lambda index: abs(capacities[index] - 600))
            for component_col in stack_config[automation_mode]:
                values = mode_df[component_col].to_numpy(dtype=float)
                fill_color, description = component_styles.get(component_col, (color, ""))
                ax.bar(
                    x_positions,
                    values,
                    bottom=bottom,
                    width=bar_width,
                    color=fill_color,
                    edgecolor="white",
                    linewidth=0.4,
                )
                if target is not None and values[target] > 0 and np.isfinite(bottom[target]):
                    text_x = 0.24 if component_col == stack_config["L4"][0] else 0.72
                    ax.annotate(
                        description,
                        xy=(x_positions[target], bottom[target] + values[target] * 0.76),
                        xytext=(text_x, 0.96), textcoords="axes fraction",
                        ha="center", va="center", fontsize=LEGEND_FONT_SIZE, color="black",
                        bbox=dict(facecolor="white", edgecolor="none", pad=2),
                        arrowprops=dict(arrowstyle="-", color="black", linewidth=0.65,
                                        connectionstyle="arc3,rad=0", shrinkA=3, shrinkB=0),
                    )
                for x, base, value in zip(x_positions, bottom, values):
                    visible_height = np.minimum(value, distance_limit - base)
                    is_bottom_segment = base == 0
                    minimum_fraction = .065 if is_bottom_segment else .05
                    if visible_height >= minimum_fraction * distance_limit:
                        cost_ax.annotate(
                            f"{value:.1f}", xy=(x, base + visible_height / 2), xycoords=ax.transData,
                            ha="center", va="center", fontsize=9,
                            color=_bar_label_text_color(fill_color),
                            bbox=dict(facecolor=fill_color, edgecolor="none", pad=0.8),
                        )
                bottom += values
            cost_color, cost_linestyle = cost_styles[automation_mode]
            cost_ax.plot(
                x_positions, mode_df["unloaded_opex_percent"].to_numpy(dtype=float),
                color=cost_color, linestyle=cost_linestyle,
                linewidth=1.4, label=f"{automation_mode} unloaded OpEx share",
            )

        ax.set_xlabel("Battery capacity in kWh", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_ylabel("Distance in km/a", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.yaxis.set_major_formatter(_axis_multiplier(9))
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax.set_xlim(left=-0.55, right=len(capacities) - 0.45)
        ax.set_xticks(group_positions)
        ax.set_xticklabels([f"{capacity:g}" for capacity in capacities], fontsize=TICK_LABEL_FONT_SIZE)
        ax.set_ylim(bottom=0, top=distance_limit)
        ax.grid(True, axis="y", color="#D9D9D9", linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        cost_ax.set_ylabel("Unloaded cost share in % of total OpEx", fontsize=AXIS_LABEL_FONT_SIZE)
        cost_ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        cost_ax.tick_params(axis="y", which="both", length=0)
        max_cost = plot_df["unloaded_opex_percent"].max()
        cost_ax.set_ylim(0, max_cost * 1.16 if max_cost > 0 else 1)
        _align_secondary_yaxis_ticks(ax, cost_ax)
        cost_ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}%"))
        cost_ax.spines["top"].set_visible(False)
        cost_ax.grid(False)
        bar_entries = [(mode, [color for color, _ in component_styles.values()]
                        if mode == "L4" else [automation_colors[mode]]) for mode in automation_modes]
        line_entries = [(mode, *cost_styles[mode], None) for mode in automation_modes]
        legend_box = _bar_and_line_legend_box("Unloaded orders", bar_entries, "Unloaded OpEx share", line_entries)
        ax.add_artist(
            AnchoredOffsetbox(loc="upper center", child=legend_box, frameon=False, pad=0,
                              bbox_to_anchor=(0.5, -0.14), bbox_transform=ax.transAxes)
        )
        fig.tight_layout()

        output_base = self.operational_plots_dir / "unloaded_distance_components_by_battery_capacity"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def _plot_hours_by_battery_capacity(
            self,
            results_df: pd.DataFrame,
            min_soc_val: float,
    ) -> None:
        automation_modes = ["L0", "L4", "L5"]
        plot_df = (
            results_df[results_df["opt_scenario"]]
            .groupby(["truck_battery_capacity_kwh", "automation_mode"], as_index=False)[
                ["driver_hours", "automation_hours", "automated_distance_share"]
            ]
            .mean()
            .sort_values(["truck_battery_capacity_kwh", "automation_mode"])
        )
        plot_df["driver_hours_bn"] = plot_df["driver_hours"] / 1_000_000_000
        plot_df["automation_hours_bn"] = plot_df["automation_hours"] / 1_000_000_000

        capacities = sorted(plot_df["truck_battery_capacity_kwh"].unique())
        group_positions = np.arange(len(capacities))
        bar_width = 0.22
        offsets = {"L0": -bar_width, "L4": 0, "L5": bar_width}
        max_hours = (plot_df["driver_hours_bn"] + plot_df["automation_hours_bn"]).max()

        fig, ax = plt.subplots(figsize=self.operational_figure_size_tall)
        ax.set_axisbelow(True)
        for automation_mode in automation_modes:
            scenario_df = (
                plot_df[plot_df["automation_mode"] == automation_mode]
                .set_index("truck_battery_capacity_kwh")
                .reindex(capacities)
            )
            x_positions = group_positions + offsets[automation_mode]
            manual_bars = ax.bar(
                x_positions,
                scenario_df["driver_hours_bn"],
                width=bar_width,
                bottom=scenario_df["automation_hours_bn"] if automation_mode == "L4" else 0,
                color=self.color_scheme["blue_light"],
                edgecolor="white",
                label="manual hours" if automation_mode == "L0" else None,
            )
            automation_bars = ax.bar(
                x_positions,
                scenario_df["automation_hours_bn"],
                width=bar_width,
                bottom=0 if automation_mode == "L4" else scenario_df["driver_hours_bn"],
                color=self.color_scheme["blue_dark"],
                edgecolor="white",
                label="automation hours" if automation_mode == "L0" else None,
            )
            if automation_mode == "L4":
                shares = scenario_df["automated_distance_share"].to_numpy()
                ax.plot(
                    x_positions, shares, transform=ax.get_xaxis_transform(),
                    color=self.color_scheme["orange"],
                    marker="o", markersize=5, linestyle="none",
                    markeredgecolor="white", markeredgewidth=.5,
                    label=f"{automation_mode} automated distance", clip_on=False,
                    zorder=4,
                )
                for xpos, share in zip(x_positions, shares):
                    if np.isfinite(share):
                        ax.annotate(f"{share * 100:.0f}%", (xpos, share),
                                    xycoords=ax.get_xaxis_transform(), xytext=(0, 5),
                                    textcoords="offset points", ha="center", va="bottom",
                                    fontsize=8, color=self.color_scheme["orange"], zorder=5)

            for manual_bar, automation_bar in zip(manual_bars, automation_bars):
                total_height = manual_bar.get_height() + automation_bar.get_height()
                if automation_mode == "L4" and total_height > 0:
                    for bar, color in [
                        (manual_bar, self.color_scheme["blue_light"]),
                        (automation_bar, self.color_scheme["blue_dark"]),
                    ]:
                        value = bar.get_height()
                        if value <= 0:
                            continue
                        ax.text(
                            bar.get_x() + bar.get_width() / 2,
                            bar.get_y() + value / 2,
                            f"{value / total_height * 100:.0f}%",
                            ha="center",
                            va="center",
                            fontsize=6.5,
                            color=_bar_label_text_color(color),
                        )
                ax.text(
                    manual_bar.get_x() + manual_bar.get_width() / 2,
                    total_height + max_hours * 0.015,
                    automation_mode,
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        ax.set_xlabel("Battery capacity in kWh", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_ylabel("Hours in h/a", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.yaxis.set_major_formatter(_axis_multiplier(9))
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax.set_xticks(group_positions)
        ax.set_xticklabels([f"{capacity:g}" for capacity in capacities], fontsize=TICK_LABEL_FONT_SIZE)
        ax.set_ylim(bottom=0, top=max_hours * 1.12)
        ax.grid(True, axis="y", color="#D9D9D9", linewidth=0.8)
        handles, labels = ax.get_legend_handles_labels()
        legend_items = dict(zip(labels, handles))
        legend_labels = ["manual hours", "automation hours", "L4 automated distance"]
        ax.legend([legend_items[label] for label in legend_labels], legend_labels, frameon=False,
                  ncol=2, fontsize=LEGEND_FONT_SIZE, loc="upper center", bbox_to_anchor=(0.5, -0.16))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.subplots_adjust(bottom=0.30)

        output_base = self.operational_plots_dir / "hours_by_battery_capacity"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def _plot_l4_avg_h2h_mileage_heatmap(
            self,
            results_df: pd.DataFrame,
            min_soc_val: float,
    ) -> None:
        l4_df = results_df[results_df["automation_mode"] == "L4"].copy()
        heatmap_df = (
            l4_df
            .pivot_table(
                index="charging_power",
                columns="truck_battery_capacity_kwh",
                values="avg_distance_h2h_truck_km",
                aggfunc="mean",
            )
            .sort_index()
            .sort_index(axis=1)
        )

        fig, ax = plt.subplots(figsize=self.operational_figure_size_tall)
        image = ax.imshow(heatmap_df.to_numpy(), cmap="Blues", aspect="auto", origin="lower")
        colorbar = fig.colorbar(image, ax=ax)
        colorbar.set_label("Average H2H mileage per vehicle in km/a", fontsize=AXIS_LABEL_FONT_SIZE)
        _format_axis_thousands(colorbar.ax.yaxis)
        colorbar.ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE)

        ax.set_xlabel("Battery capacity in kWh", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_ylabel("Charging power in kW", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax.set_xticks(np.arange(len(heatmap_df.columns)))
        ax.set_xticklabels([f"{capacity:g}" for capacity in heatmap_df.columns], fontsize=TICK_LABEL_FONT_SIZE)
        ax.set_yticks(np.arange(len(heatmap_df.index)))
        ax.set_yticklabels([f"{charging_power:g}" for charging_power in heatmap_df.index], fontsize=TICK_LABEL_FONT_SIZE)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for row_idx, charging_power in enumerate(heatmap_df.index):
            for col_idx, capacity in enumerate(heatmap_df.columns):
                value = heatmap_df.loc[charging_power, capacity]
                red, green, blue, _ = image.cmap(image.norm(value))
                luminance = 0.299 * red + 0.587 * green + 0.114 * blue
                text_color = "black" if luminance > 0.55 else "white"
                ax.text(
                    col_idx,
                    row_idx,
                    _format_thousands(value),
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=9,
                )

        fig.tight_layout()

        output_base = self.operational_plots_dir / "l4_avg_h2h_mileage_heatmap"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def _plot_h2h_usage_time_by_battery_capacity(
            self,
            results_df: pd.DataFrame,
            min_soc_val: float,
    ) -> None:
        usage_config = [
            ("total_idle_time_h2h_h", "Idle"),
            ("total_charging_time_h2h_h", "Charging"),
            ("total_operation_time_h2h_h", "Operation"),
            ("total_relocation_time_h2h_h", "Relocation"),
            ("total_coupling_time_h2h_h", "Coupling"),
        ]
        usage_cols = [col for col, _ in usage_config]

        self._plot_h2h_usage_time_by_dimension(
            results_df[results_df["opt_scenario"]].copy(),
            usage_config,
            usage_cols,
            x_col="truck_battery_capacity_kwh",
            x_label="Battery capacity in kWh",
            output_stem="h2h_usage_time_by_battery_capacity",
        )

    def _plot_h2h_usage_time_by_charging_power(
            self,
            results_df: pd.DataFrame,
            min_soc_val: float,
    ) -> None:
        usage_config = [
            ("total_idle_time_h2h_h", "Idle"),
            ("total_charging_time_h2h_h", "Charging"),
            ("total_operation_time_h2h_h", "Operation"),
            ("total_relocation_time_h2h_h", "Relocation"),
            ("total_coupling_time_h2h_h", "Coupling"),
        ]
        usage_cols = [col for col, _ in usage_config]

        self._plot_h2h_usage_time_by_dimension(
            results_df[results_df["opt_scenario"]].copy(),
            usage_config,
            usage_cols,
            x_col="charging_power",
            x_label="Charging power in kW",
            output_stem="h2h_usage_time_by_charging_power",
        )

    def _plot_h2h_usage_time_by_dimension(
            self,
            results_df: pd.DataFrame,
            usage_config: list[tuple[str, str]],
            usage_cols: list[str],
            x_col: str,
            x_label: str,
            output_stem: str,
    ) -> None:
        automation_modes = ["L0", "L4", "L5"]
        plot_df = (
            results_df
            .groupby([x_col, "automation_mode"], as_index=False)[usage_cols]
            .mean()
            .sort_values([x_col, "automation_mode"])
        )
        if plot_df.empty:
            return

        x_values = sorted(plot_df[x_col].dropna().unique())
        for usage_col in usage_cols:
            plot_df[f"{usage_col}_bn"] = plot_df[usage_col] / 1_000_000_000
        usage_cols_bn = [f"{usage_col}_bn" for usage_col in usage_cols]
        group_positions = np.arange(len(x_values), dtype=float)
        bar_width = 0.24
        offsets = {"L0": -bar_width * 1.05, "L4": 0, "L5": bar_width * 1.05}
        colors = [
            self.color_scheme["blue_light"],
            self.color_scheme["blue_mid"],
            self.color_scheme["blue_dark"],
            self.light_color_scheme["orange"],
            self.color_scheme["orange"],
        ]

        fig, ax = plt.subplots(figsize=self.operational_figure_size)
        ax.set_axisbelow(True)
        max_total = 0
        legend_labels = set()
        for automation_mode in automation_modes:
            scenario_df = (
                plot_df[plot_df["automation_mode"] == automation_mode]
                .set_index(x_col)
                .reindex(x_values)
                .fillna(0)
            )
            x_positions = group_positions + offsets[automation_mode]
            bottom = np.zeros(len(scenario_df))
            totals = scenario_df[usage_cols_bn].sum(axis=1).to_numpy()
            max_total = max(max_total, float(np.nanmax(totals)) if len(totals) else 0)
            leader_line_idx = 0
            for (metric_col, label), color in zip(usage_config, colors):
                metric_col_bn = f"{metric_col}_bn"
                values = scenario_df[metric_col].to_numpy()
                values_bn = scenario_df[metric_col_bn].to_numpy()
                bars = ax.bar(
                    x_positions,
                    values_bn,
                    bottom=bottom,
                    width=bar_width,
                    label=label if label not in legend_labels else None,
                    color=color,
                    edgecolor="white",
                    linewidth=0.4,
                )
                legend_labels.add(label)
                for bar, value, value_bn, segment_bottom, total in zip(bars, values, values_bn, bottom, totals):
                    if total <= 0 or value <= 0:
                        continue
                    percentage = value_bn / total * 100
                    bar_center = bar.get_x() + bar.get_width() / 2
                    segment_center = segment_bottom + value_bn / 2
                    if _bar_segment_label_fits(value_bn, max_total * 1.15):
                        ax.text(
                            bar_center,
                            segment_center,
                            f"{percentage:.0f}%",
                            ha="center",
                            va="center",
                            fontsize=7,
                            color=_bar_label_text_color(color),
                        )
                    elif percentage > 0:
                        label_x = bar_center + bar_width * (1.55 + 0.25 * (leader_line_idx % 2))
                        label_y = segment_center + max_total * (0.025 * ((leader_line_idx % 3) - 1))
                        ax.annotate(
                            f"{percentage:.0f}%",
                            xy=(bar_center, segment_center),
                            xytext=(label_x, label_y),
                            ha="left",
                            va="center",
                            fontsize=6.5,
                            color=self.color_scheme["black"],
                            arrowprops={
                                "arrowstyle": "-",
                                "color": self.color_scheme["black"],
                                "linewidth": 0.6,
                            },
                        )
                        leader_line_idx += 1
                bottom += values_bn
            for x_position, total in zip(x_positions, totals):
                if total <= 0:
                    continue
                ax.text(
                    x_position,
                    total + max_total * 0.015,
                    automation_mode,
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        ax.set_xlabel(x_label, fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_ylabel("Usage time in h/a", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.yaxis.set_major_formatter(_axis_multiplier(9))
        ax.grid(True, axis="y", color="#D9D9D9", linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlim(left=-0.55, right=len(x_values) - 0.45)
        ax.set_xticks(group_positions)
        ax.set_xticklabels([f"{x_value:g}" for x_value in x_values], fontsize=TICK_LABEL_FONT_SIZE)
        ax.set_ylim(bottom=0, top=max_total * 1.16 if max_total else 1)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax.legend(frameon=False, ncol=5, fontsize=LEGEND_FONT_SIZE, loc="upper center", bbox_to_anchor=(0.5, -0.16))
        fig.tight_layout()
        fig.subplots_adjust(bottom=0.24)

        output_base = self.operational_plots_dir / output_stem
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def _plot_avg_delay_and_lead_time_comparison(self, results_df, min_soc_val) -> None:
        """Compare observed lead times and total delays by automation level."""
        lead_column = "avg_lead_time_h"
        delay_column = "avg_total_delay_loaded_all_orders_h"
        selected = results_df[results_df.opt_scenario & results_df.automation_mode.isin(["L0", "L4", "L5"])]
        missing = {lead_column, delay_column} - set(selected.columns)
        if missing:
            raise RuntimeError(f"Missing evaluation columns: {', '.join(sorted(missing))}. Update evaluation results.")
        scenario_df = selected.dropna(subset=[lead_column, delay_column, "truck_battery_capacity_kwh", "charging_power"])
        if scenario_df.empty:
            raise ValueError("No data available for avg_delay_and_lead_time_comparison")

        automation_config = [
            ("L0", self.color_scheme["blue_primary"]),
            ("L4", self.color_scheme["orange"]),
            ("L5", self.color_scheme["green"]),
        ]
        # (column, label, marker, area factor): diamonds look larger than circles at equal area.
        measures = [(lead_column, "Lead time", "o", 1.),
                    (delay_column, "Total delay", "D", .6)]
        marker_area_scale = 260 / float(scenario_df["charging_power"].max())
        min_battery = float(scenario_df["truck_battery_capacity_kwh"].min())
        max_battery = float(scenario_df["truck_battery_capacity_kwh"].max())
        capacities = np.sort(scenario_df["truck_battery_capacity_kwh"].unique())
        # Spread battery capacities side by side inside each automation column.
        spread = .6
        capacity_offsets = dict(zip(capacities, np.linspace(-spread / 2, spread / 2, len(capacities))
                                    if len(capacities) > 1 else [0.]))

        fig, ax = plt.subplots(figsize=self.operational_figure_size)
        try:
            for column, _, marker, area_factor in measures:
                for index, (mode, color) in enumerate(automation_config):
                    mode_df = scenario_df[scenario_df.automation_mode.eq(mode)]
                    if mode_df.empty:
                        continue
                    # Draw large markers first so smaller ones stay visible on top.
                    mode_df = mode_df.sort_values("charging_power", ascending=False, kind="stable")
                    ax.scatter(
                        index + mode_df["truck_battery_capacity_kwh"].map(capacity_offsets),
                        mode_df[column],
                        s=mode_df["charging_power"] * marker_area_scale * area_factor,
                        marker=marker,
                        color=_battery_capacity_colors(
                            color, mode_df["truck_battery_capacity_kwh"], min_battery, max_battery,
                        ),
                        edgecolors="white", linewidths=0.35, zorder=3, clip_on=False,
                    )
            ax.set_xticks(range(len(automation_config)), [mode for mode, _ in automation_config])
            ax.set_xlim(-.6, len(automation_config) - .4)
            y_ticks = _round_axis_ticks(
                float(scenario_df[[lead_column, delay_column]].max().max()) * 1.08,
                (.5, 1., 2., 5., 10.),
            )
            ax.set_ylim(0, y_ticks[-1])
            ax.set_yticks(y_ticks)
            ax.set_xlabel("Automation level", fontsize=AXIS_LABEL_FONT_SIZE, labelpad=6)
            ax.set_ylabel("Average time in h", fontsize=AXIS_LABEL_FONT_SIZE)
            ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
            ax.tick_params(axis="x", length=0, pad=9)  # keep labels clear of near-zero delay markers
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#D9D9D9", linewidth=0.8, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            measure_handles = [
                plt.Line2D([0], [0], marker=marker, linestyle="", markerfacecolor=self.color_scheme["gray_dark"],
                           markeredgecolor="white", markersize=8 * np.sqrt(area_factor), label=label)
                for _, label, marker, area_factor in measures
            ]
            self._add_automation_battery_size_legends(
                fig, scenario_df, automation_config, "charging_power", "Charging power in kW", marker_area_scale,
                extra_groups=[("Time", measure_handles, 1.0)],
                show_automation=False, legend_borderpad=0.1,
            )
            fig.canvas.draw()
            chart_bounds = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
            horizontal_shift = (1 - chart_bounds.x0 - chart_bounds.x1) / 2
            ax.set_position(ax.get_position().translated(horizontal_shift, 0))
            self._save_publication_figure(
                fig, self.operational_plots_dir / "avg_delay_and_lead_time_comparison",
            )
        finally:
            plt.close(fig)

    # Infrastructure plots

    def plot_infrastructure_perspective(self):
        """Export figures on parking, fleet size, and infrastructure."""
        plot_calls = [
            self._plot_hub_charging_power_timeseries,
            self._plot_vehicle_count_and_battery_capacity_by_battery_capacity,
            self._plot_parking_trailers_by_charging_power,
            self._plot_parking_trailers_by_battery_capacity,
        ]
        for plot_fn in plot_calls:
            plot_fn(self.evaluation_df, None)
        return




    def _plot_hub_charging_power_timeseries(self, results_df, min_soc_val) -> None:
        """Compare summed network peak-load extremes and energy-equivalent constant loads."""
        pairs = peak_load_scenario_pairs(self.plot_summaries["network_power"], results_df, self.scenario_stats_df)
        if not pairs:
            print("Skipping hub charging power time series: no optimized scenarios.")
            return
        selected_ids = {sid for pair in pairs.values() for sid in pair[:2]}
        network_capacities = self._network_grid_connection_capacities(selected_ids)
        planned_connection_mw = next(iter(network_capacities.values())) * 1000
        rows = results_df.drop_duplicates("scenario_id").set_index("scenario_id")
        connection_mw = self.plot_summaries["grid_utilization"].set_index("scenario_id").total_connection_gw * 1000
        high_connections = {mode: connection_mw.loc[high_id] for mode, (_, high_id, _, _) in pairs.items()
                            if high_id in connection_mw.index}
        constant_loads = {mode: constant_network_load_mw(high)
                          for mode, (_, _, _, high) in pairs.items() if mode in ("L4", "L5")}

        def curve_legend_label(which, title):
            configurations = [(mode, float(rows.loc[pair[which], "truck_battery_capacity_kwh"]),
                                float(rows.loc[pair[which], "charging_power"])) for mode, pair in pairs.items()]
            unique = {(battery, power) for _, battery, power in configurations}
            if len(unique) == 1:
                battery, power = next(iter(unique))
                return f"{title} ({battery:g} kWh / {power:g} kW)"
            return title + "\n" + "\n".join(
                f"{mode}: {battery:g} kWh / {power:g} kW" for mode, battery, power in configurations)

        low_label = curve_legend_label(0, "Low-peak scenario")
        high_label = curve_legend_label(1, "High-peak scenario")
        has_references = bool(high_connections or constant_loads)
        extra_legend_lines = max(low_label.count("\n"), high_label.count("\n"), int(has_references))
        fig, axes = plt.subplots(3, 1, figsize=(DOUBLE_COLUMN_WIDTH_IN, 190 / MM_PER_INCH),
                                 sharex=True, sharey=True)
        mode_colors = {"L0": self.color_scheme["blue_primary"],
                       "L4": self.color_scheme["orange"], "L5": self.color_scheme["green"]}
        reference_color = self.color_scheme["black"]
        first = next(iter(pairs.values()))[2]
        day_starts = pd.date_range(first.index[0], first.index[-1], freq="24h", inclusive="left")
        day_ticks = [day + (min(day + pd.Timedelta(days=1), first.index[-1]) - day) / 2
                     for day in day_starts]
        day_labels = [day.strftime("%a") for day in day_starts]
        maximum = max(planned_connection_mw, *high_connections.values(),
                      *(float(high.max()) for _, _, _, high in pairs.values()))
        for ax, mode in zip(axes, ("L0", "L4", "L5")):
            color = mode_colors[mode]
            ax.text(.02, .96, mode, transform=ax.transAxes,
                    ha="left", va="top", fontsize=12, zorder=6,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
            ax.axhspan(0, planned_connection_mw, color="gray", alpha=.10, zorder=-1)
            if mode in pairs:
                low_id, high_id, low, high = pairs[mode]
                ax.fill_between(low.index, np.minimum(low, high), np.maximum(low, high),
                                step="post", color=color, alpha=.15, linewidth=0, zorder=1)
                ax.step(low.index, low, where="post", color=color, linestyle="--", linewidth=1.1, zorder=3)
                ax.step(high.index, high, where="post", color=color, linestyle="-", linewidth=1.1, zorder=3)
                grid_connection = high_connections.get(mode)
                if grid_connection is not None:
                    ax.axhline(grid_connection, color=color, linestyle=":", linewidth=1.1, zorder=2)
                if mode in ("L4", "L5"):
                    constant_load = constant_loads[mode]
                    ax.axhline(constant_load, color=reference_color, linestyle="-", linewidth=.6, zorder=4)
                    dimensions = []
                    transform = ax.get_yaxis_transform()
                    if grid_connection is not None and not np.isclose(grid_connection, constant_load):
                        dimensions.append((1.065, constant_load))
                    if grid_connection is not None and not np.isclose(grid_connection, planned_connection_mw):
                        dimensions.append((1.025, planned_connection_mw))
                    if dimensions:
                        end_x = max(x for x, _ in dimensions) + .015
                        ax.plot([1., end_x], [grid_connection, grid_connection], transform=transform,
                                color=color, linestyle=":", linewidth=1.1, clip_on=False, zorder=4)
                    for dimension_x, target_load in dimensions:
                        ax.plot([1., dimension_x + .015], [target_load, target_load],
                                transform=transform, color=reference_color, linewidth=.6,
                                clip_on=False, zorder=4)
                        ax.annotate("", xy=(dimension_x, target_load), xytext=(dimension_x, grid_connection),
                                    xycoords=transform, textcoords=transform, annotation_clip=False, zorder=4,
                                    arrowprops={"arrowstyle": "-|>", "color": reference_color,
                                                "linewidth": .7, "mutation_scale": 6,
                                                "shrinkA": 0, "shrinkB": 0})
                        reduction_pct = 100 * (grid_connection - target_load) / grid_connection
                        short_dimension = (grid_connection - target_load) / maximum < .2
                        ax.text(dimension_x - .018 if short_dimension else dimension_x,
                                (grid_connection + target_load) / 2, f"-{reduction_pct:.1f}%", transform=transform,
                                rotation=0 if short_dimension else 90,
                                ha="right" if short_dimension else "center", va="center", fontsize=9,
                                color=reference_color, clip_on=False, zorder=5,
                                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
                    print(f"{mode} constant load: high-peak {constant_load:.2f} MW")
                print(f"{mode} network load: lowest peak {low_id} ({low.max():.2f} MW); "
                      f"highest peak {high_id} ({high.max():.2f} MW)")
            else:
                ax.text(.5, .5, "No scenarios", transform=ax.transAxes,
                        ha="center", va="center", fontsize=TICK_LABEL_FONT_SIZE)
            ax.annotate("Planned grid connection", xy=(.98, planned_connection_mw),
                        xycoords=("axes fraction", "data"), xytext=(0, -3), textcoords="offset points",
                        ha="right", va="top", fontsize=TICK_LABEL_FONT_SIZE, color="#555555", zorder=5)
            ax.set_xlim(first.index[0], first.index[-1])
            ax.set_ylim(0, max(maximum * 1.08, planned_connection_mw * 1.16, .1))
            ax.set_xticks(day_ticks, day_labels)
            ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
            ax.set_axisbelow(True)
            ax.grid(True, color="#D9D9D9", linewidth=.8)
            ax.spines[["top", "right"]].set_visible(False)
        _format_axis_thousands(axes[0].yaxis)
        handles = [
            tuple(Line2D([], [], color=mode_colors[mode], linestyle=style, linewidth=1.1) for mode in pairs)
            for style in ("-", "--")
        ]
        fig.supylabel("Total network charging load in MW", fontsize=AXIS_LABEL_FONT_SIZE, x=.05)
        fig.legend(handles=handles, labels=[high_label, low_label], frameon=False, fontsize=LEGEND_FONT_SIZE, ncol=2,
                   handler_map={tuple: _StackedLineLegendHandler()}, handleheight=1.2,
                   loc="lower center", bbox_to_anchor=(.5, .052 if has_references else .015))
        references = []
        if high_connections:
            references.append(tuple(Line2D([], [], color=mode_colors[mode], linestyle=":", linewidth=1.1)
                                    for mode in high_connections))
        if constant_loads:
            references.append(Line2D([], [], color=reference_color, linewidth=.6))
        if references:
            reference_labels = ["High-peak grid connection"] * bool(high_connections)
            reference_labels += ["Constant load reduction potential"] * bool(constant_loads)
            fig.legend(handles=references, labels=reference_labels, frameon=False, fontsize=LEGEND_FONT_SIZE,
                       ncol=len(references), handler_map={tuple: _StackedLineLegendHandler()}, handleheight=1.2,
                       loc="lower center", bbox_to_anchor=(.5, .015))
        fig.subplots_adjust(left=.10, right=.90, top=.96, bottom=.12 + extra_legend_lines * .04, hspace=.12)
        self._save_publication_figure(fig, self.infrastructure_plots_dir / "hub_charging_power_timeseries")
        plt.close(fig)


    def _get_hub_minute_parking_trailers_scenario_data(self, scenario_df):
        return self._plot_summary("parking")

    def _plot_parking_trailers_by_charging_power(
            self,
            results_df: pd.DataFrame,
            min_soc_val: float,
    ) -> None:
        self._plot_parking_trailers_by_parameter(
            results_df,
            min_soc_val,
            x_col="charging_power",
            x_label="Charging power in kW",
            output_stem="parking_trailers_by_charging_power",
        )

    def _plot_parking_trailers_by_battery_capacity(
            self,
            results_df: pd.DataFrame,
            min_soc_val: float,
    ) -> None:
        self._plot_parking_trailers_by_parameter(
            results_df,
            min_soc_val,
            x_col="truck_battery_capacity_kwh",
            x_label="Battery capacity in kWh",
            output_stem="parking_trailers_by_battery_capacity",
        )

    def _plot_parking_trailers_by_parameter(
            self,
            results_df: pd.DataFrame,
            min_soc_val: float,
            x_col: str,
            x_label: str,
            output_stem: str,
    ) -> None:
        scenario_df = results_df[results_df["opt_scenario"] & results_df["automation_mode"].eq("L4")].copy()
        parameter_cols = ["charging_power", "truck_battery_capacity_kwh"]
        for parameter_col in parameter_cols:
            scenario_df[parameter_col] = pd.to_numeric(scenario_df[parameter_col], errors="coerce")
        scenario_df = scenario_df.dropna(subset=parameter_cols + ["scenario_id"])

        prepared = self._get_hub_minute_parking_trailers_scenario_data(scenario_df)
        if prepared.empty:
            return
        prepared = prepared[prepared.parameter.eq(x_col)].sort_values("parameter_value")
        x_values = prepared.parameter_value.to_numpy()
        positions = np.arange(len(x_values))
        y_ticks = _round_axis_ticks(float(prepared.p99.max()) * 1.15, (2, 5, 10, 20, 50, 100, 200, 500, 1000))
        vpstats = prepared[["coords", "vals", "mean", "median", "min", "max"]].to_dict("records")
        fig, ax = plt.subplots(figsize=SINGLE_COLUMN_FIGURE_SIZE)
        _draw_minute_violin(ax, vpstats, positions, 0.72, self.color_scheme["green"], self.color_scheme["black"], prepared=True)

        ax.set_xticks(positions)
        ax.set_xticklabels([f"{value:g}" for value in x_values], fontsize=TICK_LABEL_FONT_SIZE)
        ax.set_title("L4", fontsize=10, pad=7)
        ax.set_ylim(0, y_ticks[-1])
        ax.set_yticks(y_ticks)
        ax.set_xlabel(x_label, fontsize=AXIS_LABEL_FONT_SIZE, labelpad=6)
        ax.set_ylabel("Parked trailers\nin trailers/hub", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax.grid(True, axis="y", color="#D9D9D9", linewidth=0.7, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()

        output_base = self.infrastructure_plots_dir / output_stem
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def _plot_vehicle_count_and_battery_capacity_by_battery_capacity(
            self,
            results_df: pd.DataFrame,
            min_soc_val: float,
    ) -> None:
        x_col = "truck_battery_capacity_kwh"
        l4 = results_df.loc[results_df.opt_scenario & results_df.automation_mode.eq("L4")].copy()
        if l4.empty:
            return
        l4["num_h2h_trucks_thousand"] = l4["num_h2h_trucks"] / 1_000
        l4["num_d2h_trucks_thousand"] = np.ceil(l4["d2h_distance_km"] / REGIONAL_MILEAGE) / 1_000
        l4["num_d2d_trucks_thousand"] = np.ceil(l4["d2d_distance_km"] / AVERAGE_MILEAGE) / 1_000
        h2h_total_hours = l4.total_vehicle_simulation_time_h2h_h
        l4["h2h_utilization_pct"] = 100 * (1 - l4.total_idle_time_h2h_h / h2h_total_hours.where(h2h_total_hours > 0))
        bar_width = 0.58
        stack_config = [
            ("num_h2h_trucks_thousand", "H2H vehicles", self.color_scheme["blue_dark"]),
            ("num_d2h_trucks_thousand", "D2H vehicles", self.color_scheme["blue_mid"]),
            ("num_d2d_trucks_thousand", "D2D vehicles", self.color_scheme["blue_light"]),
        ]
        fleet_columns = [column for column, _, _ in stack_config]
        total_trucks = 1_000 * l4[fleet_columns].sum(axis=1)
        annual_charged_energy = l4.publicly_charged_energy_kwh + l4.privately_charged_energy_kwh
        l4["battery_usage_pct"] = 100 * annual_charged_energy / (365 * total_trucks * l4[x_col])
        plot_df = l4.groupby(x_col)[fleet_columns + ["h2h_utilization_pct", "battery_usage_pct"]].mean()
        group_positions = np.arange(len(plot_df))
        l0_position = -1
        l0_fleet = NUM_MANUAL_TRUCKS / 1_000

        fig, ax = plt.subplots(figsize=DOUBLE_COLUMN_FIGURE_SIZE)
        ax_utilization = ax.twinx()
        utilization_color = self.color_scheme["orange"]
        d2h_labels = []
        ax.set_axisbelow(True)
        totals = plot_df[fleet_columns].sum(axis=1).to_numpy()
        max_bar_height = max(l0_fleet, totals.max())
        vehicle_ticks = _round_axis_ticks(max_bar_height * 1.18, (2.5, 5, 7.5, 10, 15, 20, 25, 50))

        ax.bar(l0_position, l0_fleet, width=bar_width, color=self.color_scheme["blue_light"], edgecolor="white")
        bottom = np.zeros(len(plot_df))
        for metric_col, label, color in stack_config:
            values = plot_df[metric_col].to_numpy()
            ax.bar(group_positions, values, width=bar_width, bottom=bottom, color=color, edgecolor="white", label=label)
            for x_position, segment_bottom, value, total in zip(group_positions, bottom, values, totals):
                if value > 0 and _bar_segment_label_fits(value, vehicle_ticks[-1], min_axis_fraction=.05):
                    segment_label = ax_utilization.text(
                        x_position,
                        segment_bottom + value / 2,
                        f"{value / total:.0%}",
                        transform=ax.transData,
                        ha="center",
                        va="center",
                        fontsize=TICK_LABEL_FONT_SIZE,
                        color=_bar_label_text_color(color),
                        bbox=dict(facecolor=color, edgecolor="none", pad=.6),
                    )
                    if metric_col == "num_d2h_trucks_thousand":
                        d2h_labels.append((segment_label, segment_bottom, segment_bottom + value))
            bottom += values
        for x_position, total in zip(group_positions, totals):
            ax.text(x_position, total + .02 * vehicle_ticks[-1], "L4", ha="center", va="bottom",
                    fontsize=TICK_LABEL_FONT_SIZE)

        utilization_curves = [
            ("H2H vehicles", "h2h_utilization_pct", utilization_color),
            ("Battery (cycles)", "battery_usage_pct", self.light_color_scheme["orange"]),
        ]
        for label, column, color in utilization_curves:
            ax_utilization.plot(
                group_positions, plot_df[column], color=color,
                marker="o", markersize=4, linestyle="-", linewidth=1.4,
                label=label,
            )

        ax.set_xlabel("Battery capacity in kWh", fontsize=AXIS_LABEL_FONT_SIZE, labelpad=6)
        ax.set_ylabel("Number of vehicles", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.yaxis.set_major_formatter(_axis_multiplier(3))
        ax.set_xticks([l0_position, *group_positions], ["L0", *[f"{capacity:g}" for capacity in plot_df.index]])
        ax.tick_params(axis="x", pad=4)
        ax.set_ylim(bottom=0, top=vehicle_ticks[-1])
        ax.set_yticks(vehicle_ticks)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax.grid(True, axis="y", color="#D9D9D9", linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        gap_center = (l0_position + group_positions[0]) / 2
        ax.plot([gap_center - .07, gap_center + .07], [0, 0], transform=ax.get_xaxis_transform(),
                color="white", linewidth=1.5, solid_capstyle="butt", clip_on=False, zorder=3)
        # Interrupt the grid lines at the axis break as well.
        ax.axvspan(gap_center - .07, gap_center + .07, color="white", linewidth=0, zorder=.9)

        ax_utilization.set_ylabel("Utilization in %", fontsize=AXIS_LABEL_FONT_SIZE, color=utilization_color)
        max_usage = max(100, 1.05 * plot_df.battery_usage_pct.max())
        usage_step = 5 * math.ceil(max_usage / (5 * (len(vehicle_ticks) - 1)))
        usage_ticks = np.arange(len(vehicle_ticks)) * usage_step
        ax_utilization.set_ylim(0, usage_ticks[-1])
        ax_utilization.set_yticks(usage_ticks)
        ax_utilization.tick_params(axis="y", labelsize=TICK_LABEL_FONT_SIZE, colors=utilization_color)
        ax_utilization.spines["top"].set_visible(False)
        ax_utilization.spines["bottom"].set_visible(False)
        ax_utilization.spines["right"].set_color(utilization_color)

        bar_entries = [(label.removesuffix(" vehicles"), [color]) for _, label, color in stack_config]
        line_entries = [(label, color, "-", "o") for label, _, color in utilization_curves]
        legend_box = _bar_and_line_legend_box(
            "Vehicle count", bar_entries, "Utilization", line_entries, line_spacing=110,
            heading_renderer=fig.canvas.get_renderer(),
        )
        fig.tight_layout()
        fig.subplots_adjust(left=0.10, right=0.86, bottom=0.28)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        # Match the unloaded-distance export's bottom margin and clearance below the x-axis label.
        points_to_pixels = fig.dpi / 72
        legend_bottom = 13.55 * points_to_pixels
        legend_top = legend_bottom + legend_box.get_bbox(renderer).height
        label_bottom = ax.xaxis.label.get_window_extent(renderer).y0
        bottom_shift = (legend_top + 6.44 * points_to_pixels - label_bottom) / fig.bbox.height
        fig.subplots_adjust(bottom=fig.subplotpars.bottom + bottom_shift)
        fig.canvas.draw()
        curve_paths = [line.get_path().transformed(line.get_transform()) for line in ax_utilization.lines]
        for label, bottom, top in d2h_labels:
            box = label.get_bbox_patch().get_window_extent(renderer).padded(2)
            lower, upper = ax.transData.transform([(0, bottom), (0, top)])[:, 1]
            for shift in (0, 10, 16, 22, -10, -16, -22, 28, -28):
                shifted = box.translated(0, shift * points_to_pixels)
                if (lower <= shifted.y0 and shifted.y1 <= upper
                        and not any(path.intersects_bbox(shifted, filled=False) for path in curve_paths)):
                    label.set_transform(offset_copy(ax.transData, fig=fig, y=shift, units="points"))
                    break
        chart_bounds = matplotlib_bbox.union([axis.get_tightbbox(renderer) for axis in (ax, ax_utilization)])
        horizontal_shift = (fig.bbox.width - chart_bounds.x0 - chart_bounds.x1) / (2 * fig.bbox.width)
        ax.set_position(ax.get_position().translated(horizontal_shift, 0))
        legend = AnchoredOffsetbox(loc="lower center", child=legend_box, frameon=False, pad=0,
                                  borderpad=0,
                                  bbox_to_anchor=((ax.get_position().x0 + ax.get_position().x1) / 2,
                                                  legend_bottom / fig.bbox.height),
                                  bbox_transform=fig.transFigure)
        legend.set_in_layout(False)
        ax.add_artist(legend)

        output_base = self.infrastructure_plots_dir / "vehicle_count_and_battery_capacity_by_battery_capacity"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    # Energy plots

    def plot_energy_perspective(self):
        """Export figures on charging, grid utilization, and battery capacity."""
        plot_calls = [
            self._plot_mean_grid_utilization_charging_power,
            self._plot_available_storage_capacity_by_battery_capacity,
            self._plot_available_storage_capacity_by_charging_power,
        ]
        for plot_fn in plot_calls:
            plot_fn(self.evaluation_df, None)
        return

    def _grid_connection_utilization_data(self, results_df):
        frame = self.plot_summaries["grid_utilization"]
        if frame.empty:
            return frame.copy()
        return frame[frame.scenario_id.isin(results_df.loc[results_df.opt_scenario, "scenario_id"])].copy()

    def _plot_mean_grid_utilization_charging_power(self, results_df, min_soc_val):
        self._plot_mean_grid_utilization(
            results_df, "charging_power", "Charging power in kW",
            "mean_grid_utilization_by_total_connection_charging_power",
        )

    def _annotate_grid_utilization(self, ax, scenario_df):
        """Label the L0 and L5 battery groups and the two L4 extremes."""
        groups = scenario_df[scenario_df.automation_mode.isin(["L0", "L5"])]
        endpoints = groups.sort_values("charging_power", kind="stable").drop_duplicates(
            ["automation_mode", "truck_battery_capacity_kwh"], keep="last",
        )
        l4 = scenario_df[scenario_df.automation_mode.eq("L4")]
        extremes = pd.concat([
            l4.sort_values(["mean_grid_utilization_pct", "total_connection_gw"], ascending=[False, True]).head(1),
            l4.sort_values(["total_connection_gw", "mean_grid_utilization_pct"], ascending=[False, True]).head(1),
        ]).drop_duplicates()
        labels = []
        for capacity, group in endpoints.groupby("truck_battery_capacity_kwh"):
            anchor = group.sort_values("mean_grid_utilization_pct", kind="stable").iloc[0]
            modes = "/".join(sorted(group.automation_mode))
            labels.append((f"{modes}: {capacity:g} kWh", anchor.total_connection_gw, anchor.mean_grid_utilization_pct))
        for row in extremes.itertuples():
            labels.append((f"L4: {row.truck_battery_capacity_kwh:g} kWh battery\n{row.charging_power:g} kW charging",
                           row.total_connection_gw, row.mean_grid_utilization_pct))
        labels.sort(key=lambda label: label[2])

        # Selected L0 points can be hidden by almost coincident L5 points.
        l0 = endpoints[endpoints.automation_mode.eq("L0")]
        if not l0.empty:
            ax.scatter(
                l0.total_connection_gw, l0.mean_grid_utilization_pct,
                s=260 * l0.charging_power / scenario_df.charging_power.max(),
                color=_battery_capacity_colors(
                    self.color_scheme["blue_primary"], l0.truck_battery_capacity_kwh,
                    scenario_df.truck_battery_capacity_kwh.min(), scenario_df.truck_battery_capacity_kwh.max(),
                ), edgecolors="white", linewidths=0.35, zorder=4,
            )

        # Resolve label boxes in display coordinates after the axes layout is final.
        fig = ax.figure
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        point_boxes = []
        for collection in ax.collections:
            for point, area in zip(ax.transData.transform(collection.get_offsets()), collection.get_sizes()):
                radius = np.sqrt(area) * fig.dpi / 144 + 2
                point_boxes.append(matplotlib_bbox.from_extents(
                    point[0] - radius, point[1] - radius,
                    point[0] + radius, point[1] + radius,
                ))
        occupied = []
        leaders = []
        candidates = [
            (x, y)
            for y in (-10, -14, -20, -27, -38, -54, -74, -98)
            for x in (0, -12, 12, -24, 24, -36, 36, -48, 48, -56, 56, -72, 72, -90, 90)
        ]
        arrow_style = dict(arrowstyle="-", color="black", linestyle=":", linewidth=0.7, shrinkA=3, shrinkB=7)
        for text, x, y in labels:
            point = (x, y)
            display_point = ax.transData.transform(point)
            annotation = ax.annotate(
                text, xy=point,
                xytext=(0, -14), textcoords="offset points",
                ha="center", va="top", fontsize=LEGEND_FONT_SIZE, color="black",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.95),
                arrowprops=arrow_style,
                zorder=5,
            )
            best = None
            for offset in candidates:
                annotation.set_position(offset)
                annotation.update_positions(renderer)
                annotation.update_bbox_position_size(renderer)
                box = annotation.get_bbox_patch().get_window_extent(renderer).padded(5).frozen()
                outside = not (ax.bbox.contains(box.x0, box.y0) and ax.bbox.contains(box.x1, box.y1))
                label_top = ((box.x0 + box.x1) / 2, box.y1)
                leader = MplPath([display_point, label_top])
                score = (10_000 * outside + 1000 * sum(box.overlaps(other) for other in occupied)
                         + 100 * sum(leader.intersects_bbox(other, filled=True) for other in occupied)
                         + 100 * sum(other.intersects_bbox(box, filled=True) for other in leaders)
                         + 10 * sum(box.overlaps(other) for other in point_boxes)
                         + 10 * sum(leader.intersects_path(other, filled=False) for other in leaders)
                         + sum(leader.intersects_bbox(other, filled=True)
                               for other in point_boxes if not other.contains(*display_point))
                         + (abs(offset[0]) + 0.4 * abs(offset[1])) / 20)
                if best is None or score < best[0]:
                    best = (score, offset, box, leader)
            annotation.set_position(best[1])
            occupied.append(best[2])
            leaders.append(best[3])

    def _network_grid_connection_capacities(self, scenario_ids) -> dict[str, float]:
        """Return existing graph capacity in GW for each represented network."""
        network_ids = sorted({
            str(self.scenario_stats_df.loc[_base_scenario_id(str(scenario_id)), "network_id"])
            for scenario_id in scenario_ids
        })
        capacities = {}
        for network_id in network_ids:
            graph = nx.read_graphml(_network_paths(network_id)["hub_network"])
            values = pd.to_numeric(pd.Series([
                node.get("grid_connection_power") for _, node in graph.nodes(data=True)
            ], dtype=object), errors="coerce").to_numpy(dtype=float)
            if not len(values) or not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"Network {network_id} requires finite, nonnegative grid_connection_power at every node.")
            capacities[network_id] = float(values.sum()) / 1_000_000
        return capacities

    def _add_automation_battery_size_legends(
            self, fig, scenario_df, automation_config, size_column, size_label, marker_area_scale,
            extra_groups=(), show_automation=True, legend_font_size=LEGEND_FONT_SIZE, legend_borderpad=0.4,
    ) -> None:
        """Bottom legend row: optional extra groups, automation color, battery-capacity shade, marker-size scale."""
        min_battery = float(scenario_df["truck_battery_capacity_kwh"].min())
        max_battery = float(scenario_df["truck_battery_capacity_kwh"].max())
        automation_handles = [
            plt.Line2D(
                [0], [0], marker="o", linestyle="", markerfacecolor=color,
                markeredgecolor="white", markersize=10, label=mode,
            )
            for mode, color in automation_config
        ]
        battery_handles = [
            plt.Line2D(
                [0], [0], marker="o", linestyle="",
                markerfacecolor=_battery_capacity_colors(
                    "#777777", [capacity], min_battery, max_battery,
                )[0], markeredgecolor="white", markersize=6, label=f"{capacity:g}",
            )
            for capacity in np.sort(scenario_df["truck_battery_capacity_kwh"].unique())
        ]
        size_handles = [
            plt.Line2D(
                [0], [0], marker="o", linestyle="",
                markerfacecolor=self.color_scheme["gray_dark"], markeredgecolor="white",
                markersize=np.sqrt(value * marker_area_scale), label=f"{value:g}",
            )
            for value in np.sort(scenario_df[size_column].unique())
        ]
        legends = []
        for title, handles, handlelength in [
            *extra_groups,
            *([("Automation level", automation_handles, 1.2)] if show_automation else []),
            ("Battery capacity in kWh", battery_handles, 0.8),
            (size_label, size_handles, 1.6),
        ]:
            legends.append(fig.legend(
                handles=handles, title=title,
                title_fontsize=legend_font_size, frameon=False,
                fontsize=legend_font_size, ncol=len(handles),
                handlelength=handlelength, handletextpad=0.3, columnspacing=0.35,
                borderpad=legend_borderpad,
                loc="lower center", bbox_to_anchor=(0.5, 0.01),
            ))
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        widths = [legend.get_window_extent(renderer).width / fig.bbox.width for legend in legends]
        gap = (0.96 - sum(widths)) / (len(legends) - 1)
        left = 0.02
        for legend, width in zip(legends, widths):
            legend.set_bbox_to_anchor((left + width / 2, 0.01))
            left += width + gap
        fig.canvas.draw()
        fig.tight_layout()
        fig.subplots_adjust(left=0.11, right=0.98, bottom=0.26)

    def _plot_mean_grid_utilization(self, results_df, size_column, size_label, output_stem):
        scenario_df = self._grid_connection_utilization_data(results_df)
        if scenario_df.empty:
            print(f"Skipping {output_stem}: no valid grid utilization data.")
            return

        scenario_ids = (scenario_df["scenario_id"] if "scenario_id" in scenario_df
                        else results_df.loc[results_df["opt_scenario"], "scenario_id"])
        network_capacities = self._network_grid_connection_capacities(scenario_ids)

        automation_config = [
            ("L0", self.color_scheme["blue_primary"]),
            ("L4", self.color_scheme["orange"]),
            ("L5", self.color_scheme["green"]),
        ]
        max_size = float(
            scenario_df[size_column].max()
        )
        marker_area_scale = 260 / max_size

        min_battery = float(scenario_df["truck_battery_capacity_kwh"].min())
        max_battery = float(scenario_df["truck_battery_capacity_kwh"].max())

        fig, ax = plt.subplots(figsize=self.operational_figure_size)
        ax.axvspan(0, min(network_capacities.values()), color="gray", alpha=.10, zorder=-1)
        for index, (network_id, capacity) in enumerate(network_capacities.items()):
            ax.axvline(capacity, color="#555555", linestyle="--", linewidth=1, zorder=2)
            prefix = f"{network_id}: " if len(network_capacities) > 1 else ""
            ax.annotate(
                f"{prefix}Planned grid connection: {capacity:.2f} GW",
                xy=(.02, .98 - index * .06), xycoords="axes fraction",
                xytext=(0, 0), textcoords="offset points",
                ha="left", va="top", fontsize=TICK_LABEL_FONT_SIZE, color="#555555",
                zorder=5,
            )
        for automation_mode, color in automation_config:
            mode_df = scenario_df[scenario_df["automation_mode"].eq(automation_mode)]
            if mode_df.empty:
                continue
            ax.scatter(
                mode_df["total_connection_gw"],
                mode_df["mean_grid_utilization_pct"],
                s=mode_df[size_column] * marker_area_scale,
                color=_battery_capacity_colors(
                    color, mode_df["truck_battery_capacity_kwh"], min_battery, max_battery,
                ),
                alpha=1.0,
                edgecolors="white",
                linewidths=0.35,
                zorder=3,
            )

        x_ticks = _round_axis_ticks(
            max(float(scenario_df["total_connection_gw"].max()), max(network_capacities.values())) * 1.08,
            (0.25, 0.5, 1, 2, 5),
        )
        y_ticks = _round_axis_ticks(
            float(scenario_df["mean_grid_utilization_pct"].max()) * 1.08,
            (1, 2, 5, 10, 20, 25, 50, 100),
        )
        ax.set_xlim(0, x_ticks[-1])
        ax.set_xticks(x_ticks)
        ax.set_ylim(0, y_ticks[-1])
        ax.set_yticks(y_ticks)
        ax.set_xlabel("Total grid connection in GW", fontsize=AXIS_LABEL_FONT_SIZE, labelpad=6)
        ax.set_ylabel("Mean grid utilization in %", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax.grid(True, color="#D9D9D9", linewidth=0.8, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        self._add_automation_battery_size_legends(
            fig, scenario_df, automation_config, size_column, size_label, marker_area_scale,
        )

        self._annotate_grid_utilization(ax, scenario_df)
        fig.canvas.draw()
        chart_bounds = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        horizontal_shift = (1 - chart_bounds.x0 - chart_bounds.x1) / 2
        ax.set_position(ax.get_position().translated(horizontal_shift, 0))

        output_base = self.energy_plots_dir / output_stem
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def _plot_average_charging_cycles_per_vehicle_by_battery_capacity(
            self,
            results_df: pd.DataFrame,
            min_soc_val: float,
    ) -> None:
        scenario_df = results_df[results_df["opt_scenario"]].copy()
        scenario_df["charged_energy_kwh"] = (
            pd.to_numeric(scenario_df["publicly_charged_energy_kwh"], errors="coerce")
            + pd.to_numeric(scenario_df["privately_charged_energy_kwh"], errors="coerce")
        )
        scenario_df["truck_battery_capacity_kwh"] = pd.to_numeric(
            scenario_df["truck_battery_capacity_kwh"], errors="coerce"
        )
        scenario_df["total_num_trucks"] = pd.to_numeric(scenario_df["total_num_trucks"], errors="coerce")
        scenario_df["avg_full_charging_cycles_per_vehicle_day"] = (
            scenario_df["charged_energy_kwh"]
            / scenario_df["truck_battery_capacity_kwh"]
            / scenario_df["total_num_trucks"]
            / 365
        )
        scenario_df = scenario_df.replace([np.inf, -np.inf], np.nan).dropna(
            subset=[
                "truck_battery_capacity_kwh",
                "automation_mode",
                "avg_full_charging_cycles_per_vehicle_day",
            ]
        )
        if scenario_df.empty:
            print("Skipping average full charging cycles plot: no finite energy results available.")
            return

        plot_df = (
            scenario_df
            .groupby(["truck_battery_capacity_kwh", "automation_mode"], as_index=False)[
                "avg_full_charging_cycles_per_vehicle_day"
            ]
            .mean()
            .sort_values(["truck_battery_capacity_kwh", "automation_mode"])
        )

        line_config = [
            ("L0", "blue_light"),
            ("L4", "blue_mid"),
            ("L5", "blue_dark"),
        ]
        fig, ax = plt.subplots(figsize=SINGLE_COLUMN_FIGURE_SIZE)
        for automation_mode, color_key in line_config:
            line_df = plot_df[plot_df["automation_mode"] == automation_mode]
            if line_df.empty:
                continue
            ax.plot(
                line_df["truck_battery_capacity_kwh"],
                line_df["avg_full_charging_cycles_per_vehicle_day"],
                marker="o",
                linewidth=2,
                color=self.color_scheme[color_key],
                label=automation_mode,
            )

        capacities = sorted(plot_df["truck_battery_capacity_kwh"].unique())
        min_capacity = min(capacities)
        max_capacity = max(capacities)
        ax.set_xlabel("Battery capacity in kWh", fontsize=AXIS_LABEL_FONT_SIZE, labelpad=6)
        ax.set_ylabel("Equivalent full charging cycles\nin cycles/(vehicle·day)", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax.set_ylim(bottom=0)
        ax.grid(True, color="#D9D9D9", linewidth=0.8)
        fig.legend(*ax.get_legend_handles_labels(), frameon=False, ncol=3, fontsize=LEGEND_FONT_SIZE,
                   loc="lower center", bbox_to_anchor=(0.5, 0.015),
                   borderaxespad=0, borderpad=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        self._format_battery_capacity_axis(ax, min_capacity, max_capacity, capacities)
        fig.tight_layout()
        fig.subplots_adjust(left=0.22, right=0.97, top=0.97, bottom=0.27)

        output_base = self.energy_plots_dir / "average_full_charging_cycles_per_vehicle"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def _plot_available_storage_capacity_by_charging_power(
            self,
            results_df: pd.DataFrame,
            min_soc_val: float,
    ) -> None:
        self._plot_available_storage_capacity(
            results_df,
            min_soc_val,
            x_col="charging_power",
            x_label="Charging power in kW",
            output_stem="available_storage_capacity_by_charging_power",
        )

    def _plot_available_storage_capacity_by_battery_capacity(
            self,
            results_df: pd.DataFrame,
            min_soc_val: float,
    ) -> None:
        self._plot_available_storage_capacity(
            results_df,
            min_soc_val,
            x_col="truck_battery_capacity_kwh",
            x_label="Battery capacity in kWh",
            output_stem="available_storage_capacity_by_battery_capacity",
        )

    def _plot_available_storage_capacity(
            self,
            results_df: pd.DataFrame,
            min_soc_val: float,
            x_col: str,
            x_label: str,
            output_stem: str,
    ) -> None:
        automation_modes = ["L0", "L4", "L5"]
        opt_results_df = results_df[results_df["opt_scenario"]].copy()
        opt_results_df["total_battery_capacity_kwh"] = (
            opt_results_df["total_num_trucks"] * opt_results_df["truck_battery_capacity_kwh"]
        )
        plot_df = (
            opt_results_df
            .groupby([x_col, "automation_mode"], as_index=False)[
                [
                    "avg_connected_storage_capacity_kwh",
                    "avg_theoretical_storage_capacity_kwh",
                    "total_battery_capacity_kwh",
                ]
            ]
            .mean()
            .sort_values([x_col, "automation_mode"])
        )
        plot_df["connected_storage_gwh"] = plot_df["avg_connected_storage_capacity_kwh"] / 1_000_000
        plot_df["unconnected_storage_gwh"] = (
            plot_df["avg_theoretical_storage_capacity_kwh"] - plot_df["avg_connected_storage_capacity_kwh"]
        ).clip(lower=0) / 1_000_000
        plot_df["total_battery_capacity_gwh"] = plot_df["total_battery_capacity_kwh"] / 1_000_000

        x_values = sorted(plot_df[x_col].unique())
        group_positions = np.arange(len(x_values))
        bar_width = 0.18
        offsets = np.linspace(-bar_width * 1.3, bar_width * 1.3, len(automation_modes))
        max_available_storage = (
            plot_df["connected_storage_gwh"] + plot_df["unconnected_storage_gwh"]
        ).max()
        max_battery_capacity = plot_df["total_battery_capacity_gwh"].max()
        storage_ticks = _round_axis_ticks(max_available_storage * 1.16, (0.5, 1, 2, 2.5, 5, 10, 15, 20, 25, 50))
        capacity_ticks = _round_axis_ticks(max_battery_capacity * 1.16, (1, 2, 3, 5, 10, 15, 20, 25, 50))

        fig, ax = plt.subplots(figsize=self.infrastructure_figure_size)
        ax_capacity = ax.twinx()
        ax.set_axisbelow(True)
        for offset, automation_mode in zip(offsets, automation_modes):
            mode_df = (
                plot_df[plot_df["automation_mode"] == automation_mode]
                .set_index(x_col)
                .reindex(x_values)
            )
            x_positions = group_positions + offset
            connected_bars = ax.bar(
                x_positions,
                mode_df["connected_storage_gwh"],
                width=bar_width,
                color=self.color_scheme["blue_dark"],
                edgecolor="white",
                label="Connected storage" if automation_mode == "L0" else None,
            )
            ax.bar(
                x_positions,
                mode_df["unconnected_storage_gwh"],
                width=bar_width,
                bottom=mode_df["connected_storage_gwh"],
                color=self.color_scheme["blue_light"],
                edgecolor="white",
                label="Additional unconnected storage" if automation_mode == "L0" else None,
            )
            ax_capacity.scatter(
                x_positions,
                mode_df["total_battery_capacity_gwh"],
                color=self.color_scheme["black"],
                marker="o",
                s=22,
                zorder=5,
                label="Total systemic battery capacity" if automation_mode == "L0" else None,
            )

            for bar, connected_storage, unconnected_storage in zip(
                    connected_bars,
                    mode_df["connected_storage_gwh"],
                    mode_df["unconnected_storage_gwh"],
            ):
                bar_center = bar.get_x() + bar.get_width() / 2
                total_height = bar.get_height() + unconnected_storage
                for segment_bottom, value in [(0, connected_storage), (connected_storage, unconnected_storage)]:
                    if value > 0 and _bar_segment_label_fits(value, storage_ticks[-1]):
                        ax.text(
                            bar_center,
                            segment_bottom + value / 2,
                            f"{value:.1f}",
                            ha="center",
                            va="center",
                            fontsize=6.5,
                            color="white",
                        )
                ax.text(
                    bar_center,
                    total_height + 0.02 * storage_ticks[-1],
                    automation_mode,
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        ax.set_xlabel(x_label, fontsize=AXIS_LABEL_FONT_SIZE, labelpad=6)
        ax.set_ylabel("Average available storage in GWh", fontsize=AXIS_LABEL_FONT_SIZE)
        ax_capacity.set_ylabel("Total systemic battery capacity in GWh", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_xticks(group_positions)
        ax.set_xticklabels([f"{x_value:g}" for x_value in x_values], fontsize=TICK_LABEL_FONT_SIZE)
        ax.tick_params(axis="x", pad=4)
        ax.set_ylim(bottom=0, top=storage_ticks[-1])
        ax.set_yticks(storage_ticks)
        ax_capacity.set_ylim(bottom=0, top=capacity_ticks[-1])
        ax_capacity.set_yticks(capacity_ticks)
        _align_secondary_yaxis_ticks(ax, ax_capacity)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax_capacity.tick_params(axis="y", labelsize=TICK_LABEL_FONT_SIZE)
        ax.grid(True, axis="y", color="#D9D9D9", linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax_capacity.spines["top"].set_visible(False)
        ax_capacity.spines["right"].set_visible(True)

        bar_handles, bar_labels = ax.get_legend_handles_labels()
        capacity_handles, capacity_labels = ax_capacity.get_legend_handles_labels()
        ax.legend(
            bar_handles + capacity_handles,
            bar_labels + capacity_labels,
            frameon=False,
            ncol=3,
            fontsize=LEGEND_FONT_SIZE,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
        )
        fig.tight_layout()
        fig.subplots_adjust(left=0.10, right=0.88, bottom=0.24)

        output_base = self.energy_plots_dir / output_stem
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    # Cost plots

    def plot_costs_perspective(self):
        """Export OpEx, cost sensitivity, and long-haul comparisons."""
        plot_calls = [
            self._plot_marginal_opex_reduction_by_battery_capacity,
            self._plot_marginal_opex_reduction_by_battery_capacity_equal_energy_price,
            self._plot_marginal_opex_reduction_by_battery_capacity_panels,
            self._plot_long_haul_marginal_opex_reduction_by_battery_capacity,
            self._plot_marginal_opex_reduction_by_charging_power,
            self._plot_opex_components_by_battery_capacity,
            self._plot_opex_components_by_battery_capacity_panels,
            self._plot_order_cost_advantage_by_p10_route_length,
            self._plot_long_haul_costs_by_battery_capacity,
            self._plot_opex_components_by_battery_capacity_equal_energy_price,
            self._plot_opex_components_by_charging_power,
            self._plot_opex_sensitivity_bounds_by_automation_level,
        ]
        for plot_fn in plot_calls:
            plot_fn(self.costs_df, None)
        return

    def _plot_marginal_opex_reduction_by_battery_capacity(self, costs_df, min_soc_val=None) -> None:
        self._plot_marginal_battery_cost_reduction("marginal_opex_reduction_by_battery_capacity")

    def _plot_marginal_opex_reduction_by_battery_capacity_equal_energy_price(self, costs_df, min_soc_val=None) -> None:
        self._plot_marginal_battery_cost_reduction(
            "marginal_opex_reduction_by_battery_capacity_equal_energy_price", equal_energy_price=True,
        )

    def _plot_long_haul_marginal_opex_reduction_by_battery_capacity(self, costs_df, min_soc_val=None) -> None:
        long_runs = pd.read_parquet(Path(FLEET_SIMULATION_OUTPUT_DATA_DIR, "results",
                                         "long_haul_evaluation_results.parquet"))
        self._plot_marginal_battery_cost_reduction("long_haul_marginal_opex_reduction_by_battery_capacity", long_runs)

    def _plot_marginal_opex_reduction_by_battery_capacity_panels(self, costs_df, min_soc_val=None) -> None:
        fig, axes = plt.subplots(1, 2, figsize=DOUBLE_COLUMN_TALL_FIGURE_SIZE, sharey=True)
        try:
            # System delay callout on the left, battery price explanation on the right.
            # Both cost change labels sit left of the steep L0 curves, where the right panel is empty.
            right_price_callouts = [("L0", 260, 215, "left", True), ("L4", 330, 300, "left", False)]
            for ax, equal_energy_price, title in [(axes[0], False, "Market energy prices"),
                                                  (axes[1], True, "Equal energy prices")]:
                legend = _draw_marginal_battery(
                    ax, *self._marginal_battery_curves(equal_energy_price=equal_energy_price),
                    price_callouts=right_price_callouts if equal_energy_price else [],
                    delay_callout=not equal_energy_price)
                ax.set_title(title, fontsize=AXIS_LABEL_FONT_SIZE, pad=8)
            axes[1].set_ylabel("")
            fig.legend(*legend, frameon=False, fontsize=LEGEND_FONT_SIZE, ncol=2,
                       loc="lower center", bbox_to_anchor=(.5, .01))
            fig.subplots_adjust(left=.12, right=.98, bottom=.3, top=.93, wspace=.15)
            fig.subplots_adjust(bottom=.26)
            self._save_publication_figure(fig, self.costs_plots_dir / "marginal_opex_reduction_by_battery_capacity_panels")
        finally:
            plt.close(fig)

    def _plot_marginal_battery_cost_reduction(self, output_stem, long_runs=None, *, equal_energy_price=False) -> None:
        # The long-haul battery cost bands sit lower, so its labels use the free space around them.
        layout = {} if long_runs is None else dict(
            price_callouts=[("L0", 450, 450, "center", True), ("L4", 820, 820, "center", False)],
            label_fractions=(.48, .66, .48),
        )
        fig = _marginal_battery_figure(*self._marginal_battery_curves(long_runs, equal_energy_price=equal_energy_price),
                                       **layout)
        try:
            self._save_publication_figure(fig, self.costs_plots_dir / output_stem)
        finally:
            plt.close(fig)

    def _marginal_battery_curves(self, long_runs=None, *, equal_energy_price=False):
        from eathlete.fleet_simulation.postprocessing.processing.evaluation_processing import marginal_battery_scenarios

        scenarios = marginal_battery_scenarios(self.evaluation_df, long_runs,
                                               input_dir=Path(FLEET_SIMULATION_INPUT_DATA_DIR),
                                               output_dir=Path(FLEET_SIMULATION_OUTPUT_DATA_DIR),
                                               equal_energy_price=equal_energy_price)
        # With identical capacity grids, differencing group means equals averaging paired differences.
        keys = ["automation_mode", "charging_power", "min_soc", "reference_year", "include_transit_traffic"]
        grid = sorted(scenarios.truck_battery_capacity_kwh.unique())
        if not scenarios.groupby(keys, dropna=False).truck_battery_capacity_kwh.apply(
                lambda capacities: sorted(capacities) == grid).all():
            raise ValueError("Marginal battery curves require matched capacity intervals.")
        trucks = scenarios["total_num_trucks"]
        if not np.isfinite(trucks.to_numpy(dtype=float)).all() or trucks.le(0).any():
            raise ValueError("Battery investment needs positive, finite truck counts.")
        mean_costs = scenarios.groupby(
            ["automation_mode", "truck_battery_capacity_kwh"], as_index=False,
        )[["total_opex", "opex_without_system_delay", "total_num_trucks"]].mean()
        operating = {}
        for mode in ("L0", "L4", "L5"):
            points = mean_costs[mean_costs.automation_mode.eq(mode)].sort_values("truck_battery_capacity_kwh")
            savings = _interval_cost_savings(points, ["total_opex", "opex_without_system_delay"])
            capacity, annual = _extend_marginal_curve(savings.index, savings.total_opex / 1e6)
            operating[mode] = capacity, annual
            if mode == "L0":
                operating["L0 without system delay"] = _extend_marginal_curve(
                    savings.index, savings.opex_without_system_delay / 1e6)
        fleet_table = mean_costs.pivot(index="truck_battery_capacity_kwh", columns="automation_mode",
                                       values="total_num_trucks").sort_index()
        if fleet_table[["L0", "L4", "L5"]].isna().any().any():
            raise ValueError("Investment curves require fleet counts at matching capacities for all modes.")
        known = fleet_table.index.to_numpy(dtype=float)
        fleet_midpoints = (known[:-1] + known[1:]) / 2
        # The full-fleet L0 investment uses the KBA truck stock; long-haul keeps the allocated fleet.
        l0_fleet = fleet_table["L0"] if long_runs is not None else pd.Series(NUM_MANUAL_TRUCKS, fleet_table.index)
        fleets = {"L0": l0_fleet, "L4": fleet_table["L4"]}
        groups = {"L0": "#8E8E8E", "L4": COLORS["orange"]}
        boundaries = {}
        for price in (BATTERY_COST_EUR_PER_KWH, BATTERY_COST_SENSITIVITY_EUR_PER_KWH):
            for mode, fleet_counts in fleets.items():
                # Average both interval ends, matching the interval-average OpEx savings.
                fleet = fleet_counts.to_numpy(dtype=float)
                interval_fleet = (fleet[:-1] + fleet[1:]) / 2
                investment = interval_fleet * price / BATTERY_LIFETIME_YEARS / 1e6
                battery_capacity, boundaries[mode, price] = _extend_marginal_curve(fleet_midpoints, investment)
        return operating, battery_capacity, boundaries, groups, fleet_midpoints

    def _plot_marginal_opex_reduction_by_charging_power(self, costs_df, min_soc_val=None) -> None:
        """Interval-average savings per kW at interval midpoints; hub peak load at the simulated powers."""
        scenarios = costs_df.loc[costs_df["opt_scenario"]].merge(
            self.evaluation_df[["scenario_id", "max_average_peak_load_kw"]],
            on="scenario_id", how="left", validate="one_to_one",
        )
        peak = scenarios.max_average_peak_load_kw
        if not np.isfinite(peak.to_numpy(dtype=float)).all() or peak.lt(0).any():
            raise ValueError("Hub peak loads must be finite and nonnegative.")
        mean_costs = scenarios.groupby(["automation_mode", "charging_power"], as_index=False)[
            ["total_opex", "max_average_peak_load_kw"]
        ].mean()
        fig, ax = plt.subplots(figsize=DOUBLE_COLUMN_TALL_FIGURE_SIZE)
        peak_ax = ax.twinx()
        # Twin axes draw as separate layers; keep OpEx curves in front.
        ax.set_zorder(peak_ax.get_zorder() + 1)
        ax.patch.set_visible(False)
        operating_lines, peak_lines = [], []
        power_limits = (200, 1000)
        try:
            for mode, color in [("L0", "blue_light"), ("L4", "blue_mid"), ("L5", "blue_dark")]:
                points = mean_costs[mean_costs.automation_mode.eq(mode)].sort_values("charging_power")
                known = points.charging_power.to_numpy()
                savings = _interval_cost_savings(
                    points, ["total_opex"], parameter_column="charging_power",
                )
                power, annual = _extend_marginal_curve(savings.index, savings.total_opex / 1e6, power_limits)
                mean_peak = points.max_average_peak_load_kw.to_numpy() / 1000
                operating_lines.extend(ax.plot(
                    power, annual, color=self.color_scheme[color], linewidth=1.6,
                    label=f"{mode} marginal OpEx savings",
                ))
                # Use primary-axis coordinates on the background twin axis so
                # the fills stay behind both sets of curves without rescaling it.
                fill_vertices = np.column_stack((
                    np.r_[power[0], power, power[-1]],
                    np.r_[0, annual, 0],
                ))
                peak_ax.add_collection(PolyCollection(
                    [fill_vertices], facecolors=self.color_scheme[color],
                    edgecolors="none", alpha=.08, zorder=.4, transform=ax.transData,
                ), autolim=False)
                peak_lines.extend(peak_ax.plot(
                    known, mean_peak, color=self.color_scheme[color], linewidth=1.4,
                    linestyle=":",
                    label=f"{mode} average peak load",
                ))
            ax.axhline(0, color="#B0B0B0", linewidth=.7)
            ax.set_xlabel("Charging power per charger in kW", fontsize=AXIS_LABEL_FONT_SIZE)
            ax.set_ylabel("Marginal OpEx savings\nin EUR/($\\mathrm{a}\\cdot\\mathrm{kW}$)",
                          fontsize=AXIS_LABEL_FONT_SIZE)
            ax.yaxis.set_major_formatter(_axis_multiplier(6))
            peak_ax.set_ylabel("Average peak load per hub in MW", fontsize=AXIS_LABEL_FONT_SIZE)
            ax.set_ylim(bottom=0)
            peak_ax.set_ylim(bottom=0)
            _align_secondary_yaxis_ticks(ax, peak_ax)
            for axis in (ax, peak_ax):
                axis.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
                axis.spines["top"].set_visible(False)
            ax.set_xticks(np.sort(mean_costs.charging_power.unique()))
            ax.set_xlim(*power_limits)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#D9D9D9", linewidth=.7)
            peak_ax.grid(False)
            ax.legend(handles=[operating_lines[2], peak_lines[2]],
                      labels=["Marginal OpEx savings", "Average peak load per hub"],
                      frameon=False, fontsize=LEGEND_FONT_SIZE,
                      ncol=2, loc="upper center", bbox_to_anchor=(.5, -.14))
            for axis, lines, fractions in [
                (ax, operating_lines, [.12, .35, .40]),
                (peak_ax, peak_lines, [.76, .76, .76]),
            ]:
                for mode, line, fraction in zip(["L0", "L4", "L5"], lines, fractions):
                    x = line.get_xdata()
                    label_x = x[0] + fraction * (x[-1] - x[0])
                    label_y = np.interp(label_x, x, line.get_ydata())
                    # The L5 peak load runs just below L0, so its label sits below the line.
                    below = axis is peak_ax and mode == "L5"
                    # Draw on the front axis so its grid lines never cross the labels.
                    ax.annotate(mode, xy=(label_x, label_y), xycoords=axis.transData, xytext=(0, -8 if below else 8),
                                  textcoords="offset points", ha="center", va="top" if below else "bottom",
                                  color=line.get_color(), fontsize=10, fontweight="bold",
                                  fontfamily="DejaVu Serif", usetex=False, zorder=5,
                                  bbox=dict(facecolor="white", edgecolor="none", pad=1))
            fig.subplots_adjust(left=.15, right=.85, bottom=.22, top=.94)
            self._save_publication_figure(fig, self.costs_plots_dir / "marginal_opex_reduction_by_charging_power")
        finally:
            plt.close(fig)

    def _plot_opex_sensitivity_bounds_by_automation_level(
            self,
            costs_df: pd.DataFrame,
            min_soc_val: float,
    ) -> None:
        automation_modes = ["L0", "L4", "L5"]
        scenario_df = costs_df[costs_df["opt_scenario"]].copy()
        scenario_df["distance_based_truck_costs"] = scenario_df["maintenance_costs"] + scenario_df["tire_costs"]
        scenario_df["fixed_truck_costs"] = scenario_df["insurance_costs"] + scenario_df["tax_costs"]
        component_config = [
            ("total_energy_costs", "Energy costs", self.color_scheme["blue_dark"], True),
            ("driver_costs", "Driver costs", self.color_scheme["blue_mid"], True),
            ("distance_based_truck_costs", "Distance truck costs", self.color_scheme["blue_primary"], False),
            ("fixed_truck_costs", "Fixed truck costs", self.color_scheme["blue_light"], False),
            ("system_delay_costs", "System delay costs", self.light_color_scheme["orange"], True),
            ("operational_delay_costs", "Operational delay costs", self.color_scheme["orange"], True),
        ]
        sensitivity_levels = [
            ("lb", "lb", "Low-cost\nscenario", 0.52, "///"),
            ("val", "", "", 1.0, None),
            ("ub", "ub", "High-cost\nscenario", 0.52, "///"),
        ]
        component_cols = []
        for component_col, _, _, has_bounds in component_config:
            component_cols.append(component_col)
            if has_bounds:
                component_cols.extend([f"{component_col}_lb", f"{component_col}_ub"])
        total_cols = ["total_opex", "total_opex_lb", "total_opex_ub"]
        agg_cols = component_cols + total_cols

        mean_df = (
            scenario_df
            .groupby("automation_mode", as_index=False)[agg_cols]
            .mean()
            .set_index("automation_mode")
            .reindex(automation_modes)
        )
        min_df = (
            scenario_df
            .groupby("automation_mode", as_index=False)[total_cols]
            .min()
            .set_index("automation_mode")
            .reindex(automation_modes)
        )
        max_df = (
            scenario_df
            .groupby("automation_mode", as_index=False)[total_cols]
            .max()
            .set_index("automation_mode")
            .reindex(automation_modes)
        )
        for df in [mean_df, min_df, max_df]:
            for col in df.columns:
                df[f"{col}_bn"] = df[col] / 1_000_000_000

        group_positions = np.arange(len(automation_modes))
        bar_width = 0.19
        offsets = {"lb": -bar_width, "val": 0, "ub": bar_width}
        max_opex = max(max_df["total_opex_ub_bn"].max(), mean_df["total_opex_ub_bn"].max())

        fig, ax = plt.subplots(figsize=self.infrastructure_figure_size)
        ax.set_axisbelow(True)
        total_bar_tops = []
        for level_key, suffix, level_label, alpha, hatch in sensitivity_levels:
            x_positions = group_positions + offsets[level_key]
            bottom = np.zeros(len(automation_modes))
            total_col = "total_opex" if level_key == "val" else f"total_opex_{level_key}"
            total_mean = mean_df[f"{total_col}_bn"].to_numpy()
            for component_col, label, color, has_bounds in component_config:
                source_col = f"{component_col}_{suffix}" if suffix and has_bounds else component_col
                values = mean_df[f"{source_col}_bn"].to_numpy()
                ax.bar(
                    x_positions,
                    values,
                    width=bar_width,
                    bottom=bottom,
                    color=color,
                    alpha=alpha,
                    hatch=hatch,
                    edgecolor="white",
                    linewidth=0.4,
                )
                shares = np.divide(
                    values,
                    total_mean,
                    out=np.zeros_like(values, dtype=float),
                    where=total_mean > 0,
                )
                for x_position, segment_bottom, value, share in zip(
                        x_positions,
                        bottom,
                        values,
                        shares,
                ):
                    if _bar_segment_label_fits(value, max_opex * 1.12, min_axis_fraction=0.05):
                        ax.text(
                            x_position,
                            segment_bottom + value / 2,
                            f"{share * 100:.0f}%",
                            ha="center",
                            va="center",
                            fontsize=9,
                            color=self.color_scheme["black"] if hatch else _bar_label_text_color(color),
                            bbox=dict(facecolor="white", edgecolor="none", alpha=1, pad=.35) if hatch else None,
                        )
                bottom += values

            lower_error = total_mean - min_df[f"{total_col}_bn"].to_numpy()
            upper_error = max_df[f"{total_col}_bn"].to_numpy() - total_mean
            variation_x_positions = x_positions - bar_width * 0.48
            lower_variation_pct = np.divide(
                lower_error,
                total_mean,
                out=np.zeros_like(lower_error, dtype=float),
                where=total_mean > 0,
            ) * 100
            upper_variation_pct = np.divide(
                upper_error,
                total_mean,
                out=np.zeros_like(upper_error, dtype=float),
                where=total_mean > 0,
            ) * 100
            for x_position, total_height, lower_pct, upper_pct in zip(
                    variation_x_positions,
                    total_mean,
                    lower_variation_pct,
                    upper_variation_pct,
            ):
                upper_height = upper_pct / 100 * total_height
                lower_height = lower_pct / 100 * total_height
                ax.add_patch(
                    FancyArrowPatch(
                        (x_position, total_height),
                        (x_position, total_height + upper_height),
                        arrowstyle="-|>",
                        color=self.color_scheme["black"],
                        linewidth=0.55,
                        mutation_scale=4.8,
                        shrinkA=0,
                        shrinkB=0,
                        zorder=4,
                    )
                )
                ax.add_patch(
                    FancyArrowPatch(
                        (x_position, total_height),
                        (x_position, total_height - lower_height),
                        arrowstyle="-|>",
                        color=self.color_scheme["black"],
                        linewidth=0.55,
                        mutation_scale=4.8,
                        shrinkA=0,
                        shrinkB=0,
                        zorder=4,
                    )
                )
                ax.annotate(
                    f"+{upper_pct:.1f}%\n-{lower_pct:.1f}%",
                    xy=(x_position, total_height + upper_height),
                    xytext=(-6, 5),
                    textcoords="offset points",
                    arrowprops=dict(
                        arrowstyle="-", color=self.color_scheme["black"],
                        linewidth=0.5, shrinkA=1.5, shrinkB=1.5,
                        connectionstyle="angle,angleA=0,angleB=90,rad=2",
                    ),
                    ha="right",
                    va="bottom",
                    fontsize=10,
                    color=self.color_scheme["black"],
                    linespacing=0.9,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 0.25},
                )
            total_bar_tops.extend(bottom)

            if level_label:
                for x_position in x_positions:
                    ax.text(
                        x_position,
                        -0.035,
                        level_label,
                        ha="center",
                        va="top",
                        fontsize=10,
                        rotation=35,
                        transform=ax.get_xaxis_transform(),
                    )

        max_opex = max(max_opex, max(total_bar_tops))

        ax.set_ylabel("OpEx in EUR/a", fontsize=AXIS_LABEL_FONT_SIZE + 1)
        ax.yaxis.set_major_formatter(_axis_multiplier(9))
        ax.set_xticks(group_positions)
        ax.set_xticklabels(automation_modes)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE + 1)
        # Reserve space inside the axes for the left-aligned variation labels.
        ax.set_xlim(-.65, len(automation_modes) - 1 + .40)
        ax.set_ylim(bottom=0, top=max_opex * 1.12)
        ax.grid(True, axis="y", color="#D9D9D9", linewidth=0.8)
        legend_handles = [
            Patch(facecolor=color, edgecolor="white", label=label)
            for _, label, color, _ in component_config
        ]
        class ScenarioVariationHandler(HandlerPatch):
            def create_artists(self, legend, orig_handle, xdescent, ydescent,
                               width, height, fontsize, trans):
                arrow = FancyArrowPatch(
                    (width / 2 - xdescent, -ydescent),
                    (width / 2 - xdescent, height - ydescent),
                    arrowstyle="<|-|>", mutation_scale=6,
                    linewidth=0.55, color=orig_handle.get_edgecolor(),
                    shrinkA=0, shrinkB=0, transform=trans,
                )
                return [arrow]

        scenario_variation_handle = FancyArrowPatch(
            (0, 0), (0, 1), arrowstyle="<|-|>",
            color=self.color_scheme["black"], label="Scenario\nvariation",
        )
        component_legend = ax.legend(
            handles=legend_handles,
            frameon=False, ncol=2, fontsize=LEGEND_FONT_SIZE + 1,
            loc="upper left", bbox_to_anchor=(0, -0.33), borderaxespad=0,
        )
        ax.add_artist(component_legend)
        variation_legend = ax.legend(
            handles=[scenario_variation_handle],
            handler_map={scenario_variation_handle: ScenarioVariationHandler()},
            frameon=False, fontsize=LEGEND_FONT_SIZE + 1,
            handleheight=2.4, handlelength=1.4,
            loc="upper left", bbox_to_anchor=(0, -0.33), borderaxespad=0,
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.subplots_adjust(left=0.10, right=0.90, bottom=0.37, top=0.94)
        fig.canvas.draw()
        component_width = component_legend.get_window_extent().width / ax.bbox.width
        variation_width = variation_legend.get_window_extent().width / ax.bbox.width
        gap = (6 / 72) * fig.dpi / ax.bbox.width
        legend_left = (1 - component_width - gap - variation_width) / 2
        component_legend.set_bbox_to_anchor((legend_left, -0.33))
        variation_legend.set_bbox_to_anchor((legend_left + component_width + gap, -0.33))

        output_base = self.costs_plots_dir / "opex_sensitivity_bounds_by_automation_level"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def _plot_opex_components_by_charging_power(
            self,
            costs_df: pd.DataFrame,
            min_soc_val: float,
    ) -> None:
        self._plot_opex_components(
            costs_df,
            min_soc_val,
            x_col="charging_power",
            x_label="Charging power in kW",
            output_stem="opex_components_by_charging_power",
            bar_width=0.22,
            percentage_font_size=9,
            top_label_font_size=10,
        )

    def _plot_opex_components_by_battery_capacity(
            self,
            costs_df: pd.DataFrame,
            min_soc_val: float,
    ) -> None:
        self._plot_opex_components(
            costs_df,
            min_soc_val,
            x_col="truck_battery_capacity_kwh",
            x_label="Battery capacity in kWh",
            output_stem="opex_components_by_battery_capacity",
            bar_width=0.22,
            percentage_font_size=9,
            top_label_font_size=10,
        )

    def _plot_opex_components_by_battery_capacity_panels(self, costs_df, min_soc_val) -> None:
        self._plot_opex_components(
            costs_df, min_soc_val,
            x_col="truck_battery_capacity_kwh", x_label="Battery capacity in kWh",
            output_stem="opex_components_by_battery_capacity_panels", panels=True,
        )

    def _plot_order_cost_advantage_by_p10_route_length(
            self,
            costs_df: pd.DataFrame,
            min_soc_val: float,
    ) -> None:
        l4_scenarios = (
            self.evaluation_df[
                self.evaluation_df["opt_scenario"]
                & self.evaluation_df["automation_mode"].eq("L4")
            ]
            .sort_values("scenario_id")
        )
        prepared = self.plot_summaries["cost_advantage"]
        ids = l4_scenarios.scenario_id.astype(str)
        ids = ids[ids.isin(prepared.scenario_id)] if "scenario_id" in prepared else ids.iloc[:0]
        if ids.empty:
            print("Skipping order cost-advantage plot: no optional comparison summary. Rerun order preprocessing and evaluation.")
            return
        selected_scenario_id = ids.iloc[0]
        plot_df = self._plot_summary("cost_advantage", selected_scenario_id)
        stats_row = self.scenario_stats_df.loc[_base_scenario_id(selected_scenario_id)]
        bin_width_km = 50.0
        lower_edge, upper_edge = float(plot_df.bin_left.min()), float(plot_df.bin_right.max())
        bin_edges = np.r_[plot_df.bin_left.to_numpy(), upper_edge]
        fig, ax_orders = plt.subplots(figsize=self.infrastructure_figure_size)
        ax_costs = ax_orders.twinx()
        ax_yearly = ax_orders.twinx()
        yearly_axis_offset = 58
        ax_yearly.spines["right"].set_position(("outward", yearly_axis_offset))
        x_values = plot_df["route_length_km"].to_numpy(dtype=float)
        bar_width = bin_width_km * 0.78
        l4_bars = ax_orders.bar(
            x_values,
            plot_df["l4_orders_mn"],
            width=bar_width,
            color=self.color_scheme["blue_mid"],
            edgecolor="white",
            linewidth=0.4,
            label="Orders with L4 advantage",
        )
        l0_bars = ax_orders.bar(
            x_values,
            plot_df["l0_orders_mn"],
            width=bar_width,
            color=self.color_scheme["blue_light"],
            edgecolor="white",
            linewidth=0.4,
            label="Orders with L0 advantage",
        )
        advantage_line, = ax_costs.plot(
            x_values,
            plot_df["average_cost_advantage_eur"],
            color=self.color_scheme["orange"],
            marker="o",
            markersize=3.5,
            linewidth=1.2,
            label="Average advantage",
        )

        yearly_line, = ax_yearly.plot(
            x_values, plot_df["yearly_cost_advantage_mn_eur"],
            color=self.light_color_scheme["orange"], linestyle="--", marker="s",
            markersize=3.5, linewidth=1.2,
            label="Yearly advantage per bin",
        )

        tick_intervals_per_side = 4
        max_order_magnitude = float(
            np.nanmax(np.abs(plot_df[["l4_orders_mn", "l0_orders_mn"]].to_numpy()))
        )
        order_tick_step = _round_up_axis_step(max_order_magnitude / tick_intervals_per_side)
        order_limit = order_tick_step * tick_intervals_per_side
        signed_tick_indexes = np.arange(-tick_intervals_per_side, tick_intervals_per_side + 1)
        ax_orders.set_ylim(-order_limit, order_limit)
        ax_orders.set_yticks(signed_tick_indexes * order_tick_step)

        max_cost_magnitude = float(
            np.nanmax(np.abs(plot_df["average_cost_advantage_eur"].to_numpy()))
        )
        cost_tick_step = _round_up_axis_step(max_cost_magnitude / tick_intervals_per_side)
        cost_limit = cost_tick_step * tick_intervals_per_side
        ax_costs.set_ylim(-cost_limit, cost_limit)
        ax_costs.set_yticks(signed_tick_indexes * cost_tick_step)

        max_yearly_magnitude = float(np.nanmax(np.abs(plot_df["yearly_cost_advantage_mn_eur"])))
        yearly_tick_step = _round_up_axis_step(max_yearly_magnitude / tick_intervals_per_side)
        yearly_limit = yearly_tick_step * tick_intervals_per_side
        ax_yearly.set_ylim(-yearly_limit, yearly_limit)
        ax_yearly.set_yticks(signed_tick_indexes * yearly_tick_step)

        ax_orders.set_xlim(left=lower_edge, right=upper_edge)
        ax_orders.set_xticks(bin_edges)
        _format_axis_thousands(ax_orders.xaxis)
        plt.setp(ax_orders.get_xticklabels(), rotation=45, ha="right", fontsize=TICK_LABEL_FONT_SIZE)
        ax_orders.axhline(0, color=self.color_scheme["gray_dark"], linewidth=0.8)
        ax_orders.xaxis.set_ticks_position("bottom")
        ax_orders.set_xlabel("Region-to-region route length in km", fontsize=AXIS_LABEL_FONT_SIZE)
        ax_orders.xaxis.set_label_coords(0.5, -0.14)
        ax_orders.set_ylabel("Orders with cost advantage in orders/a", fontsize=AXIS_LABEL_FONT_SIZE)
        ax_costs.set_ylabel("Average cost advantage in EUR/order", fontsize=AXIS_LABEL_FONT_SIZE, color=self.color_scheme["black"])
        ax_yearly.set_ylabel("Yearly cost advantage in EUR/a", fontsize=AXIS_LABEL_FONT_SIZE, color=self.color_scheme["black"])
        ax_costs.spines["right"].set_color(self.color_scheme["black"])
        ax_yearly.spines["right"].set_color(self.color_scheme["black"])
        ax_orders.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax_costs.tick_params(axis="y", labelsize=TICK_LABEL_FONT_SIZE, colors=self.color_scheme["black"])
        ax_yearly.tick_params(axis="y", labelsize=TICK_LABEL_FONT_SIZE, colors=self.color_scheme["black"])
        for axis in (ax_orders, ax_costs, ax_yearly):
            axis.xaxis.label.set_color(self.color_scheme["black"])
            axis.yaxis.label.set_color(self.color_scheme["black"])
            axis.tick_params(axis="both", colors=self.color_scheme["black"])
            for spine in axis.spines.values():
                spine.set_color(self.color_scheme["black"])
        ax_costs.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{abs(value):g}"))
        ax_orders.yaxis.set_major_formatter(_axis_multiplier(6, lambda value, _: f"{abs(value):g}"))
        ax_yearly.yaxis.set_major_formatter(_axis_multiplier(6, lambda value, _: f"{abs(value):g}"))
        ax_yearly.yaxis.set_offset_position("right")
        yearly_multiplier = ax_yearly.yaxis.get_offset_text()
        yearly_multiplier.set_transform(offset_copy(yearly_multiplier.get_transform(), fig=fig,
                                                    x=yearly_axis_offset, units="points"))
        ax_orders.axhspan(-order_limit, 0, facecolor="#F2F2F2", edgecolor="none", zorder=-1)
        for label, y_position in (("L4 advantage", 0.95), ("L0 advantage", 0.05)):
            ax_yearly.text(
                0.5, y_position, label, transform=ax_yearly.transAxes,
                ha="center", va="center", fontsize=10, color=self.color_scheme["black"],
            )
        ax_yearly.text(
            0.98, 0.04,
            f"Battery: {stats_row['truck_battery_capacity']:g} kWh\n"
            f"Charging power: {stats_row['charging_power_kw']:g} kW",
            transform=ax_yearly.transAxes, ha="right", va="bottom",
            fontsize=8, color=self.color_scheme["black"],
        )
        ax_orders.set_axisbelow(True)
        ax_orders.grid(True, axis="y", color="#D9D9D9", linewidth=0.8)
        ax_orders.spines["top"].set_visible(False)
        ax_orders.spines["right"].set_visible(False)
        ax_costs.spines["top"].set_visible(False)
        ax_yearly.spines["top"].set_visible(False)
        ax_orders.legend(
            handles=[l4_bars, l0_bars, advantage_line, yearly_line],
            frameon=False,
            ncol=2,
            fontsize=LEGEND_FONT_SIZE,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.20),
        )
        fig.tight_layout()
        fig.subplots_adjust(left=0.11, right=0.76, bottom=0.28)

        output_base = self.costs_plots_dir / "order_cost_advantage_by_p10_route_length"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def _plot_long_haul_costs_by_battery_capacity(
            self,
            costs_df: pd.DataFrame,
            min_soc_val: float,
    ) -> None:
        results_dir = Path(FLEET_SIMULATION_OUTPUT_DATA_DIR, "results")
        long_eval_df = pd.read_parquet(results_dir / "long_haul_evaluation_results.parquet")
        long_costs_df = pd.read_parquet(results_dir / "long_haul_cost_results.parquet")
        full_eval_df = self.evaluation_df.copy()
        long_eval_df = long_eval_df[long_eval_df["opt_scenario"]].copy()
        long_costs_df = long_costs_df[long_costs_df["opt_scenario"]].copy()

        automation_modes = ["L0", "L4", "L5"]
        component_config = [
            ("total_energy_costs", "Energy costs", self.color_scheme["blue_dark"]),
            ("driver_costs", "Driver costs", self.color_scheme["blue_mid"]),
            ("distance_based_truck_costs", "Distance truck costs", self.color_scheme["blue_primary"]),
            ("fixed_truck_costs", "Fixed truck costs", self.color_scheme["blue_light"]),
            ("operational_delay_costs", "Operational delay costs", self.color_scheme["orange"]),
            ("system_delay_costs", "System delay costs", self.light_color_scheme["orange"]),
        ]

        long_costs_df["distance_based_truck_costs"] = (
            long_costs_df["maintenance_costs"] + long_costs_df["tire_costs"]
        )
        long_costs_df["fixed_truck_costs"] = (
            long_costs_df["insurance_costs"] + long_costs_df["tax_costs"]
        )
        component_cols = [col for col, _, _ in component_config]
        cost_df = (
            long_costs_df
            .groupby(["truck_battery_capacity_kwh", "automation_mode"], as_index=False)[component_cols]
            .mean()
            .sort_values(["truck_battery_capacity_kwh", "automation_mode"])
        )
        for component_col in component_cols:
            cost_df[f"{component_col}_bn"] = cost_df[component_col] / 1_000_000_000

        order_df = (
            long_eval_df
            .groupby(["truck_battery_capacity_kwh", "automation_mode"], as_index=False)[
                ["orders_with_charging_interaction", "orders_without_charging_interaction"]
            ]
            .mean()
            .sort_values(["truck_battery_capacity_kwh", "automation_mode"])
        )
        order_df["orders_with_charging_interaction_mn"] = (
            order_df["orders_with_charging_interaction"] / 1_000_000
        )
        order_df["orders_without_charging_interaction_mn"] = (
            order_df["orders_without_charging_interaction"] / 1_000_000
        )

        haul_mix_df = full_eval_df[
            ["scenario_id", "completed_order_distance_km", "completed_orders"]
        ].rename(columns={"completed_orders": "completed_orders_all"}).merge(
            long_eval_df[["scenario_id", "total_distance_km", "completed_orders"]].rename(
                columns={
                    "total_distance_km": "completed_long_distance_km",
                    "completed_orders": "completed_orders_long",
                }
            ),
            on="scenario_id",
            validate="one_to_one",
        )
        haul_mix_modes = full_eval_df[["scenario_id", "automation_mode"]]
        haul_mix_df = haul_mix_df.merge(haul_mix_modes, on="scenario_id", how="left", validate="one_to_one")
        baseline_mix_df = haul_mix_df[haul_mix_df["automation_mode"] == "L0"]
        if baseline_mix_df.empty:
            baseline_mix_df = haul_mix_df
        long_distance = baseline_mix_df["completed_long_distance_km"].mean()
        short_distance = (
            baseline_mix_df["completed_order_distance_km"]
            - baseline_mix_df["completed_long_distance_km"]
        ).clip(lower=0).mean()
        long_orders = baseline_mix_df["completed_orders_long"].mean()
        short_orders = (
            baseline_mix_df["completed_orders_all"] - baseline_mix_df["completed_orders_long"]
        ).clip(lower=0).mean()

        x_values = sorted(cost_df["truck_battery_capacity_kwh"].unique())
        group_positions = np.arange(len(x_values))
        mode_offsets = np.linspace(-0.22, 0.22, len(automation_modes))
        bar_width = 0.18
        max_total_opex = cost_df[[f"{col}_bn" for col in component_cols]].sum(axis=1).max()

        fig = plt.figure(figsize=self.infrastructure_figure_size)
        grid = fig.add_gridspec(
            2,
            2,
            width_ratios=[0.95, 1.9],
            height_ratios=[1.45, 0.75],
            wspace=0.58,
            hspace=0.34,
        )
        ax_ring = fig.add_subplot(grid[:, 0])
        ax_cost = fig.add_subplot(grid[0, 1])
        ax_orders = fig.add_subplot(grid[1, 1], sharex=ax_cost)

        threshold_km = float(long_eval_df["long_haul_threshold_km"].dropna().iloc[0])
        ring_colors = [self.light_color_scheme["blue_light"], self.color_scheme["blue_dark"]]
        ring_width = 0.34
        inner_wedges, _ = ax_ring.pie(
            [short_orders, long_orders],
            radius=1.0,
            startangle=90,
            colors=ring_colors,
            wedgeprops={"width": ring_width, "edgecolor": "white"},
        )
        outer_wedges, _ = ax_ring.pie(
            [short_distance, long_distance],
            radius=1.36,
            startangle=90,
            colors=ring_colors,
            wedgeprops={"width": ring_width, "edgecolor": "white"},
        )
        for wedges, values, total, radius in [
            (
                inner_wedges,
                [short_orders, long_orders],
                short_orders + long_orders,
                1.0 - ring_width / 2,
            ),
            (
                outer_wedges,
                [short_distance, long_distance],
                short_distance + long_distance,
                1.36 - ring_width / 2,
            ),
        ]:
            for wedge, value in zip(wedges, values):
                if total <= 0 or value <= 0:
                    continue
                angle = np.deg2rad((wedge.theta1 + wedge.theta2) / 2)
                x_position = radius * np.cos(angle)
                y_position = radius * np.sin(angle)
                ax_ring.text(
                    x_position,
                    y_position,
                    f"{value / total * 100:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=LEGEND_FONT_SIZE,
                    fontweight="bold",
                    color=self.color_scheme["black"],
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
                    clip_on=False,
                )
        ax_ring.annotate(
            f"Long-haul\ndistance\n({long_distance / 1_000_000_000:.1f} billion km)",
            xy=(1.26, -0.10),
            xytext=(1.62, -0.38),
            arrowprops={"arrowstyle": "-", "color": self.color_scheme["black"], "linewidth": 0.45},
            ha="left",
            va="center",
            fontsize=LEGEND_FONT_SIZE,
            clip_on=False,
        )
        long_order_wedge = inner_wedges[1]
        # Point toward the wedge's lower-angle side, clear of its centre label.
        order_pointer_angle = np.deg2rad(
            long_order_wedge.theta1 + 0.15 * (long_order_wedge.theta2 - long_order_wedge.theta1)
        )
        order_pointer_radius = 1.0 - ring_width / 2
        ax_ring.annotate(
            f"Long-haul\ntransport orders\n({long_orders / 1_000_000:.1f} mn)",
            xy=(order_pointer_radius * np.cos(order_pointer_angle),
                order_pointer_radius * np.sin(order_pointer_angle)),
            xytext=(1.46, 0.84),
            arrowprops={"arrowstyle": "-", "color": self.color_scheme["black"], "linewidth": 0.45},
            ha="left",
            va="center",
            fontsize=LEGEND_FONT_SIZE,
            clip_on=False,
        )
        ax_ring.text(0, 0, "transport\norders", ha="center", va="center", fontsize=LEGEND_FONT_SIZE)
        ax_ring.set(aspect="equal")
        ax_ring.set_xlim(-1.55, 2.10)
        ax_ring.set_ylim(-1.58, 1.58)
        ax_ring.legend(
            handles=[
                Patch(facecolor=ring_colors[0], edgecolor="white", label=f"Short haul ($< {threshold_km:.0f}$ km)"),
                Patch(facecolor=ring_colors[1], edgecolor="white", label=f"Long haul ($\\geq {threshold_km:.0f}$ km)"),
            ],
            frameon=True,
            facecolor="white",
            edgecolor="none",
            framealpha=0.95,
            fontsize=LEGEND_FONT_SIZE,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.05),
        )
        long_haul_outer_wedge = outer_wedges[1]
        long_haul_border_angles = sorted([long_haul_outer_wedge.theta1, long_haul_outer_wedge.theta2])
        long_haul_outer_radius = 1.36
        zoom_start_points = [
            (
                long_haul_outer_radius * np.cos(np.deg2rad(long_haul_border_angles[1])),
                long_haul_outer_radius * np.sin(np.deg2rad(long_haul_border_angles[1])),
            ),
            (
                long_haul_outer_radius * np.cos(np.deg2rad(long_haul_border_angles[0])),
                long_haul_outer_radius * np.sin(np.deg2rad(long_haul_border_angles[0])),
            ),
        ]
        zoom_end_points = [
            (ax_cost, (-0.21, 1.0)),
            (ax_orders, (-0.21, 0.0)),
        ]
        for start_point, (target_ax, end_point) in zip(zoom_start_points, zoom_end_points):
            fig.add_artist(
                ConnectionPatch(
                    xyA=start_point,
                    coordsA=ax_ring.transData,
                    xyB=end_point,
                    coordsB=target_ax.transAxes,
                    color="#555555",
                    alpha=0.65,
                    linewidth=0.6,
                    linestyle="--",
                    zorder=0,
                    clip_on=False,
                )
            )

        ax_cost.set_axisbelow(True)
        for mode_offset, automation_mode in zip(mode_offsets, automation_modes):
            mode_df = (
                cost_df[cost_df["automation_mode"] == automation_mode]
                .set_index("truck_battery_capacity_kwh")
                .reindex(x_values)
            )
            x_positions = group_positions + mode_offset
            bottom = np.zeros(len(mode_df))
            valid_positions = mode_df[component_cols].notna().all(axis=1).to_numpy()
            totals = mode_df[[f"{col}_bn" for col in component_cols]].sum(axis=1).to_numpy()
            for component_col, _, color in component_config:
                values = mode_df[f"{component_col}_bn"].to_numpy()
                ax_cost.bar(
                    x_positions[valid_positions],
                    values[valid_positions],
                    width=bar_width,
                    bottom=bottom[valid_positions],
                    color=color,
                    edgecolor="white",
                    linewidth=0.5,
                )
                bottom[valid_positions] += values[valid_positions]

            for x_position, total_height in zip(
                    x_positions[valid_positions],
                    bottom[valid_positions],
            ):
                ax_cost.text(
                    x_position,
                    total_height + 0.02 * max_total_opex,
                    automation_mode,
                    ha="center",
                    va="bottom",
                    fontsize=10,
                )

        ax_cost.set_ylabel("Long-haul OpEx\nin EUR/a", fontsize=AXIS_LABEL_FONT_SIZE, labelpad=7)
        ax_cost.yaxis.set_major_formatter(_axis_multiplier(9))
        ax_cost.set_xlabel("Battery capacity in kWh", fontsize=AXIS_LABEL_FONT_SIZE, labelpad=2)
        ax_cost.set_xticks(group_positions, [f"{x_value:g}" for x_value in x_values])
        ax_cost.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax_cost.tick_params(axis="x", labelbottom=True, bottom=True)
        ax_cost.set_ylim(bottom=0, top=max_total_opex * 1.16)
        ax_cost.grid(True, axis="y", color="#D9D9D9", linewidth=0.8)
        ax_cost.spines["top"].set_visible(False)
        ax_cost.spines["right"].set_visible(False)

        ax_orders.set_axisbelow(True)
        max_order_total = 0.0
        orders_with_interaction_color = "#6F7F8D"
        orders_without_interaction_color = "#C7CDD3"
        for mode_offset, automation_mode in zip(mode_offsets, automation_modes):
            mode_df = (
                order_df[order_df["automation_mode"] == automation_mode]
                .set_index("truck_battery_capacity_kwh")
                .reindex(x_values)
            )
            x_positions = group_positions + mode_offset
            interaction_values = mode_df["orders_with_charging_interaction_mn"].fillna(0).to_numpy()
            no_interaction_values = mode_df["orders_without_charging_interaction_mn"].fillna(0).to_numpy()
            ax_orders.bar(
                x_positions,
                -interaction_values,
                width=bar_width,
                color=orders_with_interaction_color,
                edgecolor="white",
                linewidth=0.5,
            )
            ax_orders.bar(
                x_positions,
                -no_interaction_values,
                width=bar_width,
                bottom=-interaction_values,
                color=orders_without_interaction_color,
                edgecolor="white",
                linewidth=0.5,
            )
            totals = interaction_values + no_interaction_values
            max_order_total = max(max_order_total, float(totals.max()))
        ax_orders.set_ylabel("Long-haul orders\nin orders/a", fontsize=AXIS_LABEL_FONT_SIZE, labelpad=7)
        ax_orders.yaxis.label.set_bbox(
            {"facecolor": "white", "edgecolor": "none", "alpha": 0.95, "pad": 2}
        )
        ax_orders.yaxis.label.set_zorder(5)
        ax_orders.set_ylim(bottom=-max_order_total * 1.18 if max_order_total else -1, top=0)
        ax_orders.yaxis.set_major_formatter(_axis_multiplier(6, lambda value, _: f"{abs(value):g}"))
        ax_orders.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax_orders.tick_params(axis="x", top=True, bottom=False, labeltop=False, labelbottom=False)
        ax_orders.grid(True, axis="y", color="#D9D9D9", linewidth=0.8)
        ax_orders.spines["top"].set_visible(True)
        ax_orders.spines["bottom"].set_visible(False)
        ax_orders.spines["right"].set_visible(False)

        legend_handles = [
            *[Patch(facecolor=color, edgecolor="white", label=label) for _, label, color in component_config],
            Patch(facecolor=orders_with_interaction_color, edgecolor="white", label="Orders with charging interaction"),
            Patch(facecolor=orders_without_interaction_color, edgecolor="white", label="Orders without charging interaction"),
        ]
        fig.legend(
            handles=legend_handles,
            frameon=False,
            ncol=3,
            fontsize=LEGEND_FONT_SIZE,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.02),
        )
        fig.subplots_adjust(left=0.04, right=0.98, top=0.94, bottom=0.22)

        output_base = self.costs_plots_dir / "long_haul_costs_by_battery_capacity"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def _plot_opex_components_by_battery_capacity_equal_energy_price(
            self,
            costs_df: pd.DataFrame,
            min_soc_val: float,
    ) -> None:
        self._plot_opex_components_equal_energy_price(
            costs_df,
            min_soc_val,
            x_col="truck_battery_capacity_kwh",
            x_label="Battery capacity in kWh",
            output_stem="opex_components_by_battery_capacity_equal_energy_price",
        )

    def _plot_opex_components_equal_energy_price(
            self,
            costs_df: pd.DataFrame,
            min_soc_val: float,
            x_col: str,
            x_label: str,
            output_stem: str,
    ) -> None:
        """Compare OpEx with the same energy price across automation levels."""
        automation_modes = ["L0", "L4", "L5"]
        scenario_df = costs_df[costs_df["opt_scenario"]].copy()
        energy_df = self.evaluation_df[
            [
                "scenario_id",
                "publicly_charged_energy_kwh",
                "privately_charged_energy_kwh",
            ]
        ].copy()
        scenario_df = scenario_df.merge(energy_df, on="scenario_id", how="left", validate="one_to_one")

        reference_years = scenario_df["reference_year"].dropna().unique()
        if len(reference_years) != 1:
            raise ValueError(f"Expected exactly one reference year, got {reference_years.tolist()}")
        private_energy_price = get_cost_params(int(reference_years[0]))["energy_private"][1]

        scenario_df["distance_based_truck_costs"] = scenario_df["maintenance_costs"] + scenario_df["tire_costs"]
        scenario_df["fixed_truck_costs"] = scenario_df["insurance_costs"] + scenario_df["tax_costs"]
        scenario_df["equal_price_energy_costs"] = (
            (
                scenario_df["publicly_charged_energy_kwh"]
                + scenario_df["privately_charged_energy_kwh"]
            )
            * private_energy_price
        )
        common_component_cols = [
            "driver_costs", "distance_based_truck_costs", "fixed_truck_costs",
            "operational_delay_costs", "system_delay_costs",
        ]
        scenario_df["non_energy_costs"] = scenario_df[common_component_cols].sum(axis=1)
        scenario_df["public_charging_premium"] = (
            scenario_df["total_energy_costs"] - scenario_df["equal_price_energy_costs"]
        )
        component_config = [
            ("non_energy_costs", "Non-energy OpEx", "#9A9A9A"),
            ("equal_price_energy_costs", "Energy costs at private tariff", self.color_scheme["blue_dark"]),
            ("public_charging_premium", "Public charging premium", self.color_scheme["blue_light"]),
        ]
        component_cols = [col for col, _, _ in component_config]
        values = scenario_df[component_cols].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < -1e-6).any():
            raise ValueError("Energy-price stacks require finite, nonnegative cost components.")
        # Remove only numerical roundoff in a theoretically nonnegative premium.
        scenario_df["public_charging_premium"] = scenario_df["public_charging_premium"].clip(lower=0)
        plot_df = scenario_df.groupby([x_col, "automation_mode"])[component_cols].mean()
        x_values = sorted(scenario_df[x_col].unique())
        group_positions = np.arange(len(x_values))
        bar_width = .22
        mode_offsets = (np.arange(len(automation_modes)) - 1) * .24
        max_total_opex = plot_df.sum(axis=1).max() / 1e9

        fig, ax = plt.subplots(figsize=self.infrastructure_figure_size)
        ax.set_axisbelow(True)
        for mode_offset, mode in zip(mode_offsets, automation_modes):
            if mode not in plot_df.index.get_level_values("automation_mode"):
                continue
            mode_df = plot_df.xs(mode, level="automation_mode").reindex(x_values) / 1e9
            valid = mode_df.notna().all(axis=1).to_numpy()
            positions = (group_positions + mode_offset)[valid]
            totals = mode_df.sum(axis=1).to_numpy()[valid]
            bottom = np.zeros(len(positions))
            for column, _, color in component_config:
                heights = mode_df[column].to_numpy()[valid]
                ax.bar(positions, heights, width=bar_width, bottom=bottom,
                       color=color, edgecolor="white", linewidth=.4)
                for x, base, height, total in zip(positions, bottom, heights, totals):
                    if total > 0 and _bar_segment_label_fits(height, max_total_opex * 1.15):
                        ax.text(x, base + height / 2, f"{height / total * 100:.0f}%",
                                ha="center", va="center", fontsize=9,
                                color=_bar_label_text_color(color))
                bottom += heights
            for x, total in zip(positions, totals):
                ax.text(x, total + .02 * max_total_opex, mode,
                        ha="center", va="bottom", fontsize=10)

        ax.set_xlabel(x_label, fontsize=AXIS_LABEL_FONT_SIZE, labelpad=6)
        ax.set_ylabel("OpEx in EUR/a", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.yaxis.set_major_formatter(_axis_multiplier(9))
        ax.set_xticks(group_positions)
        ax.set_xticklabels([f"{value:g}" for value in x_values])
        ax.tick_params(axis="x", pad=4)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax.set_ylim(0, max_total_opex * 1.20)
        ax.grid(True, axis="y", color="#D9D9D9", linewidth=.8)
        ax.legend(handles=[Patch(facecolor=color, edgecolor="white", label=label)
                           for _, label, color in component_config],
                  frameon=False, ncol=3, fontsize=LEGEND_FONT_SIZE,
                  loc="upper center", bbox_to_anchor=(.5, -.16))
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.subplots_adjust(left=.10, bottom=.25)

        output_name = output_stem
        if min_soc_val is not None:
            min_soc_label = f"{min_soc_val:g}".replace(".", "p")
            output_name += f"_min_soc_{min_soc_label}"
        output_base = self.costs_plots_dir / output_name
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def _plot_opex_components(
            self,
            costs_df: pd.DataFrame,
            min_soc_val: float,
            x_col: str,
            x_label: str,
            output_stem: str,
            output_dir: Path | None = None,
            single_reference_scenarios: bool = False,
            panels: bool = False,
            bar_width: float = 0.16,
            percentage_font_size: float = 6.5,
            top_label_font_size: float = 8,
    ) -> None:
        automation_modes = ["L0", "L4", "L5"]
        scenario_df = costs_df[costs_df["opt_scenario"]].copy()
        if single_reference_scenarios:
            reference_df = (
                scenario_df[scenario_df["automation_mode"].isin(["L0", "L5"])]
                .sort_values("scenario_id")
                .drop_duplicates(subset="automation_mode", keep="first")
            )
            scenario_df = pd.concat([
                scenario_df[scenario_df["automation_mode"] == "L4"],
                reference_df,
            ])
        scenario_df["distance_based_truck_costs"] = scenario_df["maintenance_costs"] + scenario_df["tire_costs"]
        scenario_df["fixed_truck_costs"] = scenario_df["insurance_costs"] + scenario_df["tax_costs"]
        component_config = [
            ("total_energy_costs", "Energy costs", self.color_scheme["blue_dark"]),
            ("driver_costs", "Driver costs", self.color_scheme["blue_mid"]),
            ("distance_based_truck_costs", "Distance truck costs", self.color_scheme["blue_primary"]),
            ("fixed_truck_costs", "Fixed truck costs", self.color_scheme["blue_light"]),
            ("operational_delay_costs", "Operational delay costs", self.color_scheme["orange"]),
            ("system_delay_costs", "System delay costs", self.light_color_scheme["orange"]),
        ]
        legend_handles = [Patch(facecolor=color, edgecolor="white", label=label) for _, label, color in component_config]
        component_cols = [col for col, _, _ in component_config]
        plot_df = (
            scenario_df
            .groupby([x_col, "automation_mode"], as_index=False)[component_cols]
            .mean()
            .sort_values([x_col, "automation_mode"])
        )
        for component_col in component_cols:
            plot_df[f"{component_col}_bn"] = plot_df[component_col] / 1_000_000_000

        x_values = sorted(plot_df[x_col].unique())
        group_positions = np.arange(len(x_values))
        mode_offsets = np.linspace(-0.24, 0.24, len(automation_modes))
        max_total_opex = plot_df[[f"{col}_bn" for col in component_cols]].sum(axis=1).max()

        if panels:
            fig, axes = plt.subplots(1, 3, sharex=True, sharey=True,
                                     figsize=DOUBLE_COLUMN_FIGURE_SIZE)
            panel_bar_width = 0.64
            for ax, automation_mode in zip(axes, automation_modes):
                mode_df = plot_df[plot_df["automation_mode"].eq(automation_mode)].set_index(x_col).reindex(x_values)
                valid = mode_df[component_cols].notna().all(axis=1).to_numpy()
                totals = mode_df[[f"{col}_bn" for col in component_cols]].sum(axis=1).to_numpy()
                bottom = np.zeros(len(mode_df))
                for component_col, _, color in component_config:
                    values = mode_df[f"{component_col}_bn"].to_numpy()
                    ax.bar(group_positions[valid], values[valid], width=panel_bar_width,
                           bottom=bottom[valid], color=color, edgecolor="white", linewidth=0.5,
                           zorder=3)
                    for position, base, value, total in zip(group_positions[valid], bottom[valid], values[valid], totals[valid]):
                        if total > 0 and _bar_segment_label_fits(value, max_total_opex * 1.15):
                            ax.text(position, base + value / 2, f"{value / total * 100:.0f}%",
                                    ha="center", va="center", fontsize=8.5,
                                    color=_bar_label_text_color(color), zorder=4)
                    top = bottom + values
                    # Connect bar edges rather than drawing through the bars.
                    for index in range(len(x_values) - 1):
                        if valid[index] and valid[index + 1]:
                            ax.plot([group_positions[index] + panel_bar_width / 2,
                                     group_positions[index + 1] - panel_bar_width / 2],
                                    [top[index], top[index + 1]], color=self.color_scheme["gray_dark"],
                                    linestyle="--", linewidth=0.6, alpha=0.7, zorder=2)
                    bottom = top
                ax.set_title(automation_mode, fontsize=10)
                ax.set_xticks(group_positions)
                ax.set_xticklabels([f"{value:g}" for value in x_values], rotation=45, ha="right", fontsize=TICK_LABEL_FONT_SIZE)
                ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
                ax.set_ylim(0, max_total_opex * 1.15)
                ax.set_xlim(-0.6, len(x_values) - 0.4)
                ax.set_axisbelow(True)
                ax.grid(True, axis="y", color="#D9D9D9", linewidth=0.8)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
            axes[0].set_ylabel("OpEx in EUR/a", fontsize=AXIS_LABEL_FONT_SIZE)
            axes[0].yaxis.set_major_formatter(_axis_multiplier(9))
            for panel in axes[1:]:
                panel.yaxis.get_offset_text().set_visible(False)
                panel.spines["left"].set_visible(False)
                panel.tick_params(axis="y", left=False)
            fig.supxlabel(x_label, fontsize=AXIS_LABEL_FONT_SIZE, y=0.19)
            fig.legend(handles=legend_handles, frameon=False, ncol=3, fontsize=LEGEND_FONT_SIZE,
                       loc="lower center", bbox_to_anchor=(0.5, 0.02))
            fig.subplots_adjust(left=0.09, right=0.98, top=0.91, bottom=0.32, wspace=0.16)
            output_name = output_stem
            if min_soc_val is not None:
                output_name += f"_min_soc_{min_soc_val:g}".replace(".", "p")
            self._save_publication_figure(fig, (output_dir or self.costs_plots_dir) / output_name)
            plt.close(fig)
            return

        fig, ax = plt.subplots(figsize=self.infrastructure_figure_size)
        ax.set_axisbelow(True)
        for mode_offset, automation_mode in zip(mode_offsets, automation_modes):
            mode_df = (
                plot_df[plot_df["automation_mode"] == automation_mode]
                .set_index(x_col)
                .reindex(x_values)
            )
            x_positions = group_positions + mode_offset
            bottom = np.zeros(len(mode_df))
            valid_positions = mode_df[component_cols].notna().all(axis=1).to_numpy()
            totals = mode_df[[f"{col}_bn" for col in component_cols]].sum(axis=1).to_numpy()
            for component_col, label, color in component_config:
                values = mode_df[f"{component_col}_bn"].to_numpy()
                ax.bar(
                    x_positions[valid_positions],
                    values[valid_positions],
                    width=bar_width,
                    bottom=bottom[valid_positions],
                    color=color,
                    edgecolor="white",
                )
                shares = np.divide(
                    values,
                    totals,
                    out=np.zeros_like(values, dtype=float),
                    where=totals > 0,
                )
                for x_position, segment_bottom, value, share in zip(
                        x_positions[valid_positions],
                        bottom[valid_positions],
                        values[valid_positions],
                        shares[valid_positions],
                ):
                    if _bar_segment_label_fits(value, max_total_opex * 1.15):
                        ax.text(
                            x_position,
                            segment_bottom + value / 2,
                            f"{share * 100:.0f}%",
                            ha="center",
                            va="center",
                            fontsize=percentage_font_size,
                            color=_bar_label_text_color(color),
                        )
                bottom[valid_positions] += values[valid_positions]

            label_positions = x_positions[valid_positions]
            label_heights = bottom[valid_positions]
            for x_position, total_height in zip(label_positions, label_heights):
                ax.text(
                    x_position,
                    total_height + 0.02 * max_total_opex,
                    automation_mode,
                    ha="center",
                    va="bottom",
                    fontsize=top_label_font_size,
                )

        ax.set_xlabel(x_label, fontsize=AXIS_LABEL_FONT_SIZE, labelpad=6)
        ax.set_ylabel("OpEx in EUR/a", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.yaxis.set_major_formatter(_axis_multiplier(9))
        ax.set_xticks(group_positions)
        ax.set_xticklabels([f"{x_value:g}" for x_value in x_values], fontsize=TICK_LABEL_FONT_SIZE)
        ax.tick_params(axis="x", pad=4)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax.set_ylim(bottom=0, top=max_total_opex * 1.15)
        ax.grid(True, axis="y", color="#D9D9D9", linewidth=0.8)
        fig.legend(
            handles=legend_handles,
            frameon=False,
            ncol=3,
            fontsize=LEGEND_FONT_SIZE,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.015),
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.subplots_adjust(left=0.10, bottom=0.28)

        output_name = output_stem
        if min_soc_val is not None:
            min_soc_label = f"{min_soc_val:g}".replace(".", "p")
            output_name += f"_min_soc_{min_soc_label}"
        output_base = (output_dir or self.costs_plots_dir) / output_name
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    # Calibration plots

    def plot_param_calibration_perspective(self) -> None:
        """Export calibration plots for vehicle and charger opt factors."""
        calibration_opex_component_plots = [
            ("opt_vehicles", "Fleet optimization factor", "Fleet optimization Factor"),
            ("opt_chargers", "Charger optimization factor", "Charger optimization Factor"),
        ]
        for x_col, x_label, title_label in calibration_opex_component_plots:
            self._plot_calibration_opex_components(self.costs_df, x_col, x_label, title_label)
        self._plot_total_opex_by_opt_vehicles_and_opt_chargers()
        self._plot_total_chargers_and_utilization_by_opt_chargers()
        self._plot_vehicle_count_and_utilization_by_opt_vehicles()
        self._plot_empty_distance_by_opt_vehicles()
        self._plot_average_total_delay_by_optimization_factor()
        self._plot_average_unconnected_storage_by_optimization_factor()

    def _plot_calibration_opex_components(
            self,
            costs_df: pd.DataFrame,
            x_col: str,
            x_label: str,
            title_label: str,
    ) -> None:
        if x_col == "min_soc":
            costs_df = self._min_soc_cost_calibration_scenarios(costs_df)
            self._plot_opex_components_by_min_soc(costs_df)
            return
        if x_col == "opt_vehicles":
            costs_df = self._optimization_factor_calibration_scenarios(costs_df)
            costs_df = costs_df[
                self._matches_scenario_charger_default(costs_df)
            ].copy()
            self._plot_opex_components_with_reference_groups(
            costs_df,
            x_col="opt_vehicles",
            x_label=x_label,
            output_stem="opex_components_by_opt_vehicles",
        )
            return
        single_reference_scenarios = True
        if x_col in {"opt_vehicles", "opt_chargers"}:
            costs_df = self._optimization_factor_calibration_scenarios(costs_df)
            other_opt_col = "opt_chargers" if x_col == "opt_vehicles" else "opt_vehicles"
            costs_df = costs_df[
                (self._matches_scenario_charger_default(costs_df) if other_opt_col == "opt_chargers"
                 else self._matches_scenario_stats_default(costs_df[other_opt_col], other_opt_col))
            ].copy()
            single_reference_scenarios = False
        self._plot_opex_components(
            costs_df,
            None,
            x_col=x_col,
            x_label=x_label,
            output_stem=f"opex_components_by_{x_col}",
            output_dir=self.param_calibration_plots_dir,
            single_reference_scenarios=single_reference_scenarios,
        )

    def _plot_opex_components_with_reference_groups(
            self,
            costs_df: pd.DataFrame,
            x_col: str,
            x_label: str,
            output_stem: str,
    ) -> None:
        """
        Plot one OpEx stack per L4 setting between L0 and L5 reference stacks.

        :param costs_df: Scenario cost table containing optimized rows and annual cost components.
        :param x_col: Numeric parameter column used to order the L4 stacks.
        :param x_label: Text displayed on the horizontal axis.
        :param output_stem: Filename stem under the parameter calibration plot directory.
        """
        scenario_df = costs_df[costs_df["opt_scenario"]].copy()
        scenario_df[x_col] = pd.to_numeric(scenario_df[x_col], errors="coerce")
        scenario_df["distance_based_truck_costs"] = scenario_df["maintenance_costs"] + scenario_df["tire_costs"]
        scenario_df["fixed_truck_costs"] = scenario_df["insurance_costs"] + scenario_df["tax_costs"]

        component_config = [
            ("total_energy_costs", "Energy costs", self.color_scheme["blue_dark"]),
            ("driver_costs", "Driver costs", self.color_scheme["blue_mid"]),
            ("distance_based_truck_costs", "Distance truck costs", self.color_scheme["blue_primary"]),
            ("fixed_truck_costs", "Fixed truck costs", self.color_scheme["blue_light"]),
            ("operational_delay_costs", "Operational delay costs", self.color_scheme["orange"]),
            ("system_delay_costs", "System delay costs", self.light_color_scheme["orange"]),
        ]
        component_cols = [col for col, _, _ in component_config]

        l4_df = scenario_df[
            scenario_df["automation_mode"].eq("L4")
        ].dropna(subset=[x_col, *component_cols]).sort_values(x_col).copy()
        duplicate_l4_values = l4_df.loc[l4_df.duplicated(subset=x_col, keep=False), x_col].dropna().unique()
        if len(duplicate_l4_values) > 0:
            raise ValueError(
                f"{output_stem} has multiple L4 scenarios for {x_col}: "
                + ", ".join(f"{value:g}" for value in sorted(duplicate_l4_values))
            )
        reference_df = (
            scenario_df[scenario_df["automation_mode"].isin(["L0", "L5"])]
            .dropna(subset=component_cols)
            .sort_values("scenario_id")
            .drop_duplicates(subset="automation_mode", keep="first")
        )
        if l4_df.empty and reference_df.empty:
            print(f"Skipping {output_stem}: no finite cost results available.")
            return

        for component_col in component_cols:
            l4_df[f"{component_col}_bn"] = l4_df[component_col] / 1_000_000_000
            reference_df[f"{component_col}_bn"] = reference_df[component_col] / 1_000_000_000

        x_values = sorted(l4_df[x_col].dropna().unique())
        x_labels = ["None (L0)", *[f"{value:g}" for value in x_values], "None (L5)"]
        group_positions = np.arange(len(x_labels))
        bar_width = 0.42
        max_total_opex = 0.0
        if not l4_df.empty:
            max_total_opex = max(max_total_opex, l4_df[[f"{col}_bn" for col in component_cols]].sum(axis=1).max())
        if not reference_df.empty:
            max_total_opex = max(
                max_total_opex,
                reference_df[[f"{col}_bn" for col in component_cols]].sum(axis=1).max(),
            )

        fig, ax = plt.subplots(figsize=self.infrastructure_figure_size)
        ax.set_axisbelow(True)
        legend_handles = [Patch(facecolor=color, edgecolor="white", label=label) for _, label, color in component_config]

        def plot_stacked_bar(x_position: float, row: pd.Series) -> None:
            bottom = 0.0
            total = row[[f"{col}_bn" for col in component_cols]].sum()
            for component_col, _, color in component_config:
                value = row[f"{component_col}_bn"]
                ax.bar(
                    x_position,
                    value,
                    width=bar_width,
                    bottom=bottom,
                    color=color,
                    edgecolor="white",
                )
                share = value / total if total > 0 else 0
                if _bar_segment_label_fits(value, max_total_opex * 1.15):
                    ax.text(
                        x_position,
                        bottom + value / 2,
                        f"{share * 100:.0f}%",
                        ha="center",
                        va="center",
                        fontsize=6.5,
                        color=_bar_label_text_color(color),
                    )
                bottom += value

        for automation_mode, x_position in [("L0", group_positions[0]), ("L5", group_positions[-1])]:
            mode_df = reference_df[reference_df["automation_mode"] == automation_mode]
            if mode_df.empty:
                print(f"Skipping {automation_mode} OpEx component comparison: no finite cost results available.")
                continue
            plot_stacked_bar(float(x_position), mode_df.iloc[0])

        l4_by_x = l4_df.set_index(x_col)
        for group_idx, x_value in enumerate(x_values, start=1):
            if x_value not in l4_by_x.index:
                continue
            plot_stacked_bar(float(group_positions[group_idx]), l4_by_x.loc[x_value])

        ax.set_xlabel(x_label, fontsize=AXIS_LABEL_FONT_SIZE, labelpad=6)
        ax.set_ylabel("OpEx in EUR/a", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.yaxis.set_major_formatter(_axis_multiplier(9))
        ax.set_xticks(group_positions)
        ax.set_xticklabels(x_labels, fontsize=TICK_LABEL_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax.set_ylim(bottom=0, top=max_total_opex * 1.18)
        ax.grid(True, axis="y", color="#D9D9D9", linewidth=0.8)
        ax.legend(
            handles=legend_handles,
            frameon=False,
            ncol=3,
            fontsize=LEGEND_FONT_SIZE,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.subplots_adjust(left=0.10, bottom=0.22)

        output_base = self.param_calibration_plots_dir / output_stem
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def _plot_opex_components_by_min_soc(self, costs_df: pd.DataFrame) -> None:
        """
        Plot mean L4 OpEx by minimum state of charge alongside L0 and L5 reference stacks.

        :param costs_df: Calibration cost table with optimized scenario flags, min_soc, and annual cost components.
        """
        scenario_df = costs_df[costs_df["opt_scenario"]].copy()
        scenario_df["min_soc"] = pd.to_numeric(scenario_df["min_soc"], errors="coerce")
        scenario_df["distance_based_truck_costs"] = scenario_df["maintenance_costs"] + scenario_df["tire_costs"]
        scenario_df["fixed_truck_costs"] = scenario_df["insurance_costs"] + scenario_df["tax_costs"]

        component_config = [
            ("total_energy_costs", "Energy costs", self.color_scheme["blue_dark"]),
            ("driver_costs", "Driver costs", self.color_scheme["blue_mid"]),
            ("distance_based_truck_costs", "Distance truck costs", self.color_scheme["blue_primary"]),
            ("fixed_truck_costs", "Fixed truck costs", self.color_scheme["blue_light"]),
            ("operational_delay_costs", "Operational delay costs", self.color_scheme["orange"]),
            ("system_delay_costs", "System delay costs", self.light_color_scheme["orange"]),
        ]
        legend_handles = [Patch(facecolor=color, edgecolor="white", label=label) for _, label, color in component_config]
        component_cols = [col for col, _, _ in component_config]

        l4_df = (
            scenario_df[scenario_df["automation_mode"] == "L4"]
            .dropna(subset=["min_soc", *component_cols])
            .groupby("min_soc", as_index=False)[component_cols]
            .mean()
            .sort_values("min_soc")
        )
        reference_df = (
            scenario_df[scenario_df["automation_mode"].isin(["L0", "L5"])]
            .dropna(subset=component_cols)
            .sort_values("scenario_id")
            .drop_duplicates(subset="automation_mode", keep="first")
        )
        if l4_df.empty and reference_df.empty:
            print("Skipping min_soc OpEx component plot: no finite cost results available.")
            return

        for component_col in component_cols:
            l4_df[f"{component_col}_bn"] = l4_df[component_col] / 1_000_000_000
            reference_df[f"{component_col}_bn"] = reference_df[component_col] / 1_000_000_000

        min_soc_values = sorted(l4_df["min_soc"].dropna().unique())
        x_labels = ["None (L0)", *[f"{value:g}" for value in min_soc_values], "None (L5)"]
        group_positions = np.arange(len(x_labels))
        bar_width = 0.42
        max_total_opex = 0.0
        if not l4_df.empty:
            max_total_opex = max(max_total_opex, l4_df[[f"{col}_bn" for col in component_cols]].sum(axis=1).max())
        if not reference_df.empty:
            max_total_opex = max(
                max_total_opex,
                reference_df[[f"{col}_bn" for col in component_cols]].sum(axis=1).max(),
            )

        fig, ax = plt.subplots(figsize=self.infrastructure_figure_size)
        ax.set_axisbelow(True)
        legend_handles = [Patch(facecolor=color, edgecolor="white", label=label) for _, label, color in component_config]

        def plot_stacked_bar(x_position: float, row: pd.Series) -> None:
            bottom = 0.0
            total = row[[f"{col}_bn" for col in component_cols]].sum()
            for component_col, _, color in component_config:
                value = row[f"{component_col}_bn"]
                ax.bar(
                    x_position,
                    value,
                    width=bar_width,
                    bottom=bottom,
                    color=color,
                    edgecolor="white",
                )
                share = value / total if total > 0 else 0
                if _bar_segment_label_fits(value, max_total_opex * 1.15):
                    ax.text(
                        x_position,
                        bottom + value / 2,
                        f"{share * 100:.0f}%",
                        ha="center",
                        va="center",
                        fontsize=6.5,
                        color=_bar_label_text_color(color),
                    )
                bottom += value

        for automation_mode, x_position in [("L0", group_positions[0]), ("L5", group_positions[-1])]:
            mode_df = reference_df[reference_df["automation_mode"] == automation_mode]
            if mode_df.empty:
                print(f"Skipping {automation_mode} OpEx component comparison: no finite cost results available.")
                continue
            plot_stacked_bar(float(x_position), mode_df.iloc[0])

        l4_by_min_soc = l4_df.set_index("min_soc")
        for group_idx, min_soc_val in enumerate(min_soc_values, start=1):
            if min_soc_val not in l4_by_min_soc.index:
                continue
            plot_stacked_bar(float(group_positions[group_idx]), l4_by_min_soc.loc[min_soc_val])

        ax.set_xlabel("Minimum SoC", fontsize=AXIS_LABEL_FONT_SIZE, labelpad=6)
        ax.set_ylabel("OpEx in EUR/a", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.yaxis.set_major_formatter(_axis_multiplier(9))
        ax.set_xticks(group_positions)
        ax.set_xticklabels(x_labels, fontsize=TICK_LABEL_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax.set_ylim(bottom=0, top=max_total_opex * 1.18)
        ax.grid(True, axis="y", color="#D9D9D9", linewidth=0.8)
        ax.legend(
            handles=legend_handles,
            frameon=False,
            ncol=3,
            fontsize=LEGEND_FONT_SIZE,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.subplots_adjust(left=0.10, bottom=0.22)

        output_base = self.costs_plots_dir / "opex_components_by_min_soc"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def _plot_total_opex_by_opt_vehicles_and_opt_chargers(self) -> None:
        costs_df = self._optimization_factor_calibration_scenarios(self.costs_df)
        self._plot_calibration_total_opex_heatmap(
            costs_df,
            x_col="opt_chargers",
            y_col="opt_vehicles",
            x_label="Charger optimization factor",
            y_label="Fleet optimization factor",
            title="Total OpEx by Vehicle and Charger Optimization Factors",
            output_stem="total_opex_by_opt_vehicles_and_opt_chargers",
        )

    def _plot_calibration_total_opex_heatmap(
            self,
            costs_df: pd.DataFrame,
            x_col: str,
            y_col: str,
            x_label: str,
            y_label: str,
            title: str,
            output_stem: str,
    ) -> None:
        """
        Compare L4 optimization factors with separate rows for L0 and L5 reference scenarios.

        :param costs_df: Calibration cost table with optimized scenario flags and annual total OpEx.
        :param x_col: Parameter column defining heatmap columns.
        :param y_col: Parameter column defining L4 rows.
        :param x_label: Horizontal axis label.
        :param y_label: Vertical axis label.
        :param title: Title supplied by the caller. The heatmap leaves the title blank.
        :param output_stem: Filename stem under the parameter calibration plot directory.
        """
        scenario_df = costs_df[
            costs_df["opt_scenario"] & costs_df["automation_mode"].isin(["L0", "L4", "L5"])
        ].copy()
        scenario_df["total_opex_bn"] = pd.to_numeric(scenario_df["total_opex"], errors="coerce") / 1_000_000_000
        scenario_df[x_col] = pd.to_numeric(scenario_df[x_col], errors="coerce")
        scenario_df[y_col] = pd.to_numeric(scenario_df[y_col], errors="coerce")
        valid = np.isfinite(scenario_df[[x_col, "total_opex_bn"]]).all(axis=1)
        is_l4 = scenario_df["automation_mode"].eq("L4")
        scenario_df = scenario_df[valid & (~is_l4 | np.isfinite(scenario_df[y_col]))].copy()
        if scenario_df.empty:
            print(f"Skipping {output_stem}: no finite total OpEx results available.")
            return

        # The vehicle factor applies only to L4; references occupy one row each.
        l4_factors = sorted(scenario_df.loc[scenario_df["automation_mode"].eq("L4"), y_col].unique())
        row_labels = ["L0", *[f"{value:g}" for value in l4_factors], "L5"]
        factor_rows = {value: index + 1 for index, value in enumerate(l4_factors)}
        scenario_df["heatmap_row"] = [
            factor_rows[factor] if mode == "L4" else (0 if mode == "L0" else len(row_labels) - 1)
            for mode, factor in zip(scenario_df["automation_mode"], scenario_df[y_col])
        ]
        duplicate_cells = scenario_df.loc[
            scenario_df.duplicated(subset=[x_col, "heatmap_row"], keep=False),
            [x_col, "heatmap_row"],
        ].drop_duplicates()
        if not duplicate_cells.empty:
            duplicate_labels = [
                f"({row[x_col]:g}, {row_labels[int(row['heatmap_row'])]})"
                for _, row in duplicate_cells.sort_values([x_col, "heatmap_row"]).iterrows()
            ]
            raise ValueError(
                f"{output_stem} has multiple scenarios for heatmap cells: "
                + ", ".join(duplicate_labels)
            )
        heatmap_df = (
            scenario_df
            .pivot(index="heatmap_row", columns=x_col, values="total_opex_bn")
            .reindex(range(len(row_labels)))
            .sort_index(axis=1)
        )

        fig, ax = plt.subplots(figsize=self.infrastructure_figure_size)
        values = heatmap_df.to_numpy()
        finite_values = values[np.isfinite(values)]
        norm = plt.Normalize(vmin=finite_values.min(), vmax=finite_values.max())
        gap = 0.25
        row_positions = np.arange(len(row_labels), dtype=float)
        row_positions[1:] += gap
        row_positions[-1] += gap
        # Render the reference bands separately so the gaps are true white space.
        bands = [(0, 1), (1, len(row_labels) - 1), (len(row_labels) - 1, len(row_labels))]
        for start, stop in bands:
            if start == stop:
                continue
            image = ax.imshow(
                values[start:stop], cmap="Blues", norm=norm, aspect="auto", origin="lower",
                extent=(-0.5, len(heatmap_df.columns) - 0.5,
                        row_positions[start] - 0.5, row_positions[stop - 1] + 0.5),
            )
        ax.set_ylim(row_positions[0] - 0.5, row_positions[-1] + 0.5)
        colorbar = fig.colorbar(image, ax=ax, format=_axis_multiplier(9))
        colorbar.set_label("Total OpEx in EUR/a", fontsize=AXIS_LABEL_FONT_SIZE)
        colorbar.ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE)

        ax.set_xlabel(x_label, fontsize=AXIS_LABEL_FONT_SIZE, labelpad=6)
        ax.set_ylabel(y_label, fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_xticks(np.arange(len(heatmap_df.columns)))
        ax.set_xticklabels([f"{value:g}" for value in heatmap_df.columns], fontsize=TICK_LABEL_FONT_SIZE)
        ax.set_yticks(row_positions[1:-1])
        ax.set_yticklabels(row_labels[1:-1], fontsize=TICK_LABEL_FONT_SIZE)
        automation_axis = ax.secondary_yaxis("left", functions=(lambda y: y, lambda y: y))
        automation_axis.spines["left"].set_position(("outward", 48))
        automation_axis.spines["left"].set_visible(False)
        group_positions = [row_positions[0], row_positions[1:-1].mean() if l4_factors else 0,
                           row_positions[-1]]
        group_labels = ["L0", "L4", "L5"]
        if not l4_factors:
            group_positions = [row_positions[0], row_positions[-1]]
            group_labels = ["L0", "L5"]
        automation_axis.set_yticks(group_positions, labels=group_labels)
        automation_axis.tick_params(axis="y", length=0, labelsize=TICK_LABEL_FONT_SIZE)
        automation_axis.set_ylabel("Automation level", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        for start, stop in bands:
            if start == stop:
                continue
            ax.plot(
                [0, 0], [row_positions[start] - 0.5, row_positions[stop - 1] + 0.5],
                transform=ax.get_yaxis_transform(), color=plt.rcParams["axes.edgecolor"],
                linewidth=plt.rcParams["axes.linewidth"], solid_capstyle="butt", clip_on=False,
            )

        for row_idx, y_value in enumerate(heatmap_df.index):
            for col_idx, x_value in enumerate(heatmap_df.columns):
                value = heatmap_df.loc[y_value, x_value]
                if pd.isna(value):
                    continue
                red, green, blue, _ = image.cmap(image.norm(value))
                luminance = 0.299 * red + 0.587 * green + 0.114 * blue
                ax.text(
                    col_idx,
                    row_positions[row_idx],
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    color="black" if luminance > 0.55 else "white",
                    fontsize=12,
                )

        fig.tight_layout()
        output_base = self.param_calibration_plots_dir / output_stem
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def _plot_total_chargers_and_utilization_by_opt_chargers(self) -> None:
        peak_cols = ["max_simultaneously_used_chargers", "median_simultaneously_used_chargers"]
        if any(column not in self.evaluation_df for column in peak_cols):
            raise RuntimeError("Charger peak and median markers require updated evaluation results. Rerun evaluation.")
        scenario_df = self._optimization_factor_calibration_scenarios(self.evaluation_df)
        scenario_df = scenario_df[scenario_df["opt_scenario"]].copy()
        scenario_df["total_num_chargers_thousand"] = scenario_df["total_num_chargers"] / 1_000
        metric_cols = ["total_num_chargers_thousand", *peak_cols]
        plot_df = scenario_df.dropna(subset=["opt_chargers", "automation_mode", *metric_cols]).sort_values(
            ["opt_chargers", "automation_mode"]
        )
        plot_df = plot_df[np.isfinite(plot_df[metric_cols]).all(axis=1)].copy()
        # The H2H vehicle factor applies only to L4. Prefer evaluated 1.3
        # results per charger factor, retaining 1.1 as the fallback.
        l4_mask = plot_df["automation_mode"].eq("L4")
        factors = pd.to_numeric(plot_df["opt_vehicles"], errors="coerce")
        l4_candidates = plot_df[l4_mask & (np.isclose(factors, 1.1) | np.isclose(factors, 1.3))].copy()
        l4_candidates["opt_vehicles"] = factors.loc[l4_candidates.index]
        preferred_factors = l4_candidates.groupby("opt_chargers")["opt_vehicles"].transform("max")
        selected_l4 = l4_candidates[np.isclose(l4_candidates["opt_vehicles"], preferred_factors)]
        plot_df = pd.concat([
            plot_df[plot_df["automation_mode"].isin(["L0", "L5"])], selected_l4,
        ]).sort_values(["opt_chargers", "automation_mode"])
        duplicate_cells = plot_df.loc[
            plot_df.duplicated(subset=["opt_chargers", "automation_mode"], keep=False),
            ["opt_chargers", "automation_mode"],
        ].drop_duplicates()
        if not duplicate_cells.empty:
            duplicate_labels = [
                f"({row['opt_chargers']:g}, {row['automation_mode']})"
                for _, row in duplicate_cells.sort_values(["opt_chargers", "automation_mode"]).iterrows()
            ]
            raise ValueError(
                "total_chargers_and_utilization_by_opt_chargers has multiple scenarios for cells: "
                + ", ".join(duplicate_labels)
            )
        if plot_df.empty:
            print("Skipping charger utilization calibration plot: no finite scenario results available.")
            return

        automation_modes = ["L0", "L4", "L5"]
        x_values = sorted(plot_df["opt_chargers"].unique())
        group_positions = np.arange(len(x_values))
        bar_width = 0.18
        offsets = np.linspace(-bar_width * 1.3, bar_width * 1.3, len(automation_modes))

        fig, ax = plt.subplots(figsize=self.infrastructure_figure_size)
        ax.set_axisbelow(True)
        automation_colors = {
            "L0": self.color_scheme["blue_light"],
            "L4": self.color_scheme["blue_mid"],
            "L5": self.color_scheme["blue_dark"],
        }

        for offset, automation_mode in zip(offsets, automation_modes):
            mode_df = (
                plot_df[plot_df["automation_mode"] == automation_mode]
                .set_index("opt_chargers")
                .reindex(x_values)
            )
            valid_positions = mode_df["total_num_chargers_thousand"].notna().to_numpy()
            x_positions = group_positions + offset
            bars = ax.bar(
                x_positions[valid_positions],
                mode_df.loc[mode_df.index[valid_positions], "total_num_chargers_thousand"],
                width=bar_width,
                color=automation_colors[automation_mode],
                edgecolor="white",
                label=automation_mode,
            )
            for bar, (_, row) in zip(bars, mode_df.loc[mode_df.index[valid_positions]].iterrows()):
                bar_center = bar.get_x() + bar.get_width() / 2
                bar_height = bar.get_height()
                axis_top = plot_df["total_num_chargers_thousand"].max() * 1.16
                label_y = bar_height + 0.02 * max(plot_df["total_num_chargers_thousand"].max(), 1)
                ax.text(
                    bar_center,
                    label_y,
                    _format_thousands(bar_height * 1_000),
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color="black",
                    zorder=10,
                )

                peak_heights = [row[column] / 1000 for column in peak_cols]
                if not 0 <= peak_heights[1] <= peak_heights[0] <= bar_height:
                    raise ValueError("Charger usage must satisfy median <= network peak <= capacity.")
                for height, style, color in zip(peak_heights, ("-", (0, (2, 1.5))), (self.color_scheme["orange"], "black")):
                    ax.hlines(height, bar_center - bar_width * 0.45, bar_center + bar_width * 0.45,
                              color="white", linewidth=2.5, zorder=6)
                    ax.hlines(height, bar_center - bar_width * 0.45, bar_center + bar_width * 0.45,
                              color=color, linestyle=style, linewidth=1.5, zorder=7)
                label_y = bar_height * 0.2
                obstacles = peak_heights
                if min(abs(label_y - height) for height in obstacles) < axis_top * 0.025:
                    label_y = max([bar_height * fraction for fraction in (0.12, 0.3, 0.4)],
                                  key=lambda y: min(abs(y - height) for height in obstacles))
                ax.text(bar_center, label_y, automation_mode, ha="center", va="center", fontsize=9,
                        color=_bar_label_text_color(automation_colors[automation_mode]), zorder=10)

        ax.set_xlabel("Charger optimization factor", fontsize=AXIS_LABEL_FONT_SIZE, labelpad=6)
        ax.set_ylabel("Total public chargers", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.yaxis.set_major_formatter(_axis_multiplier(3))
        ax.set_xticks(group_positions)
        ax.set_xticklabels([f"{x_value:g}" for x_value in x_values], fontsize=TICK_LABEL_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax.set_ylim(bottom=0, top=plot_df["total_num_chargers_thousand"].max() * 1.16)
        ax.grid(True, axis="y", color="#D9D9D9", linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        charger_handles = [
            plt.Line2D([0], [0], color=self.color_scheme["orange"], linestyle="-", linewidth=1.5),
            plt.Line2D([0], [0], color="black", linestyle=(0, (2, 1.5)), linewidth=1.5),
        ]
        charger_labels = ["Peak public chargers in use", "Median public chargers in use"]
        ax.legend(
            charger_handles,
            charger_labels,
            frameon=False,
            ncol=2,
            fontsize=LEGEND_FONT_SIZE,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
        )
        fig.tight_layout()
        fig.subplots_adjust(bottom=0.20)

        output_base = self.param_calibration_plots_dir / "total_chargers_and_utilization_by_opt_chargers"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def _plot_vehicle_count_and_utilization_by_opt_vehicles(self) -> None:
        required = ["num_available_h2h_trucks", "fleet_operational_utilization_pct"]
        missing = [column for column in required if column not in self.evaluation_df]
        if missing:
            raise RuntimeError("Vehicle calibration plot requires updated evaluation: " + ", ".join(missing))
        l4_df = self._optimization_factor_calibration_scenarios(
            self.evaluation_df[self.evaluation_df["automation_mode"].eq("L4")]
        )
        l4_df = l4_df[
            l4_df["opt_scenario"] & self._matches_scenario_charger_default(l4_df)
        ].copy()
        l4_df["h2h_vehicle_utilization"] = l4_df["share_operation_time_h2h"] * 100
        metric_cols = [
            "num_h2h_trucks",
            "num_available_h2h_trucks",
            "num_d2h_trucks",
            "num_d2d_trucks",
            "h2h_vehicle_utilization",
        ]
        vehicle_count_cols = ["num_available_h2h_trucks", "num_d2h_trucks", "num_d2d_trucks"]
        for col in vehicle_count_cols:
            l4_df[f"{col}_thousand"] = l4_df[col] / 1_000
        l4_df = l4_df.dropna(subset=["opt_vehicles", *metric_cols]).sort_values("opt_vehicles")
        duplicate_l4_values = l4_df.loc[
            l4_df.duplicated(subset="opt_vehicles", keep=False), "opt_vehicles"
        ].dropna().unique()
        if len(duplicate_l4_values) > 0:
            raise ValueError(
                "vehicle_count_and_utilization_by_opt_vehicles has multiple L4 scenarios for opt_vehicles: "
                + ", ".join(f"{value:g}" for value in sorted(duplicate_l4_values))
            )
        if l4_df.empty:
            print("Skipping vehicle count calibration plot: no finite scenario results available.")
            return

        d2d_counts = l4_df["num_d2d_trucks"].unique()
        if len(d2d_counts) > 1:
            raise ValueError("Vehicle calibration plot requires a constant D2D fleet across L4 scenarios.")

        x_labels = [f"{value:g}" for value in l4_df["opt_vehicles"]]
        group_positions = np.arange(len(x_labels))
        bar_width = 0.42
        stack_config = [
            ("num_available_h2h_trucks_thousand", "Number of H2H vehicles", self.color_scheme["blue_dark"]),
            ("num_d2h_trucks_thousand", "Number of D2H vehicles", self.color_scheme["blue_mid"]),
            ("num_d2d_trucks_thousand", "Number of D2D vehicles", self.color_scheme["blue_light"]),
        ]
        stack_cols = [metric_col for metric_col, _, _ in stack_config]

        fig, ax = plt.subplots(figsize=self.infrastructure_figure_size)
        ax_utilization = ax.twinx()
        ax.set_axisbelow(True)
        max_vehicle_count = l4_df[stack_cols].sum(axis=1).max()
        vehicle_axis_top = max_vehicle_count * 1.16
        legend_handles = [Patch(facecolor=color, edgecolor="white", label=label) for _, label, color in stack_config]
        utilization_handles = [
            plt.Line2D(
                [0], [0], marker="o", linestyle="-", color=self.light_color_scheme["orange"],
                label="H2H utilization", markersize=5,
            ),
        ]

        legend_handles.append(plt.Line2D([0], [0], color="black", linestyle="--", linewidth=1,
                                          label="Peak H2H vehicles in use"))
        utilization_handles.append(plt.Line2D([0], [0], marker="D", linestyle="-", markersize=5,
                                             color=self.color_scheme["orange"],
                                             label="Whole-fleet utilization"))

        h2h_points = []
        fleet_points = []
        bar_labels = []

        def plot_vehicle_bar(x_position: float, row: pd.Series) -> None:
            bottom = 0.0
            for metric_col, _, color in stack_config:
                value = row[metric_col]
                ax.bar(
                    x_position,
                    value,
                    width=bar_width,
                    bottom=bottom,
                    color=color,
                    edgecolor="white",
                )
                if (metric_col != "num_d2d_trucks_thousand" and value > 0
                        and _bar_segment_label_fits(value, max(max_vehicle_count, 1) * 1.18)):
                    label_y = bottom + value / 2
                    number_label = ax.text(
                        x_position,
                        label_y,
                        _format_thousands(value, decimals=1),
                        ha="center",
                        va="center",
                        fontsize=8.5,
                        color=_bar_label_text_color(color),
                        zorder=10,
                    )
                    bar_labels.append((number_label, [bottom + value * fraction
                                                      for fraction in (0.5, 0.35, 0.65, 0.25, 0.75)]))
                bottom += value
            if row["num_available_h2h_trucks"] > 0:
                if row["num_h2h_trucks"] > row["num_available_h2h_trucks"]:
                    raise ValueError("Peak H2H use exceeds available fleet.")
                peak = row["num_h2h_trucks"] / 1000
                ax.hlines(peak, x_position - bar_width * 0.45, x_position + bar_width * 0.45,
                          color="white", linewidth=2.5, zorder=6)
                ax.hlines(peak, x_position - bar_width * 0.45, x_position + bar_width * 0.45,
                          color="black", linestyle="--", linewidth=1, zorder=7)
                h2h_points.append((x_position - 0.15, row["h2h_vehicle_utilization"]))

            if pd.notna(row["fleet_operational_utilization_pct"]):
                fleet_points.append((x_position + 0.15, row["fleet_operational_utilization_pct"]))

        for x_position, (_, row) in zip(group_positions, l4_df.iterrows()):
            plot_vehicle_bar(float(x_position), row)

        for points, color, marker in [
            (h2h_points, self.light_color_scheme["orange"], "o"),
            (fleet_points, self.color_scheme["orange"], "D"),
        ]:
            if points:
                x, y = zip(*sorted(points))
                ax_utilization.plot(x, y, color=color, marker=marker, linestyle="-",
                                    linewidth=1.3, markersize=5, zorder=5)

        ax.set_xlabel("Fleet optimization factor ", fontsize=AXIS_LABEL_FONT_SIZE, labelpad=6)
        ax.set_ylabel("Number of vehicles", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.yaxis.set_major_formatter(_axis_multiplier(3))
        utilization_color = self.color_scheme["orange"]
        ax_utilization.set_ylabel("Vehicle utilization in %", fontsize=AXIS_LABEL_FONT_SIZE, color=utilization_color)
        ax.set_xticks(group_positions)
        ax.set_xticklabels(x_labels, fontsize=TICK_LABEL_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax_utilization.tick_params(axis="y", labelsize=TICK_LABEL_FONT_SIZE, colors=utilization_color)
        ax.set_ylim(bottom=0, top=vehicle_axis_top)
        ax_utilization.set_ylim(bottom=0, top=100)
        ax.grid(True, axis="y", color="#D9D9D9", linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax_utilization.spines["top"].set_visible(False)
        ax_utilization.spines["right"].set_color(utilization_color)

        ax.legend(handles=[*legend_handles, *utilization_handles], frameon=False,
                  ncol=2, fontsize=LEGEND_FONT_SIZE, loc="upper center", bbox_to_anchor=(0.5, -0.18))
        if len(d2d_counts) == 1:
            middle_x = len(l4_df) // 2
            middle_row = l4_df.iloc[middle_x]
            d2d_center = (middle_row["num_available_h2h_trucks_thousand"]
                          + middle_row["num_d2h_trucks_thousand"]
                          + middle_row["num_d2d_trucks_thousand"] / 2)
            ax_utilization.annotate(
                f"D2D vehicles: {d2d_counts[0]:,.0f}\nConstant across L4 scenarios",
                xy=(middle_x + bar_width * 0.36, d2d_center), xycoords=ax.transData,
                xytext=(0.35, 0.91), textcoords="axes fraction",
                ha="center", va="center", fontsize=8.5,
                bbox=dict(boxstyle="square,pad=0.4", facecolor="white", edgecolor="#999999",
                          linewidth=0.6, alpha=0.85),
                arrowprops=dict(arrowstyle="-", color="#999999", linewidth=0.8, alpha=0.85,
                                linestyle=":", connectionstyle="arc3,rad=0"),
                zorder=10,
            )
        fig.tight_layout()
        fig.subplots_adjust(bottom=0.32)

        # Check the full text bounds against the curves and leave room for their markers.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        curves = [
            (line.get_transform().transform_path(line.get_path()),
             renderer.points_to_pixels(line.get_markersize() / 2 + line.get_linewidth()))
            for line in ax_utilization.lines
        ]
        for label, heights in bar_labels:
            for height in heights:
                label.set_y(height)
                bounds = label.get_window_extent(renderer)
                if bounds.y1 <= ax.bbox.y1 and not any(
                    curve.intersects_bbox(bounds.padded(padding), filled=False) for curve, padding in curves
                ):
                    break
            else:
                label.set_y(heights[0])

        output_base = self.param_calibration_plots_dir / "vehicle_count_and_utilization_by_opt_vehicles"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def _plot_average_total_delay_by_optimization_factor(self) -> None:
        scenario_df = self._optimization_factor_calibration_scenarios(self.evaluation_df)
        scenario_df = scenario_df[scenario_df["opt_scenario"]].copy()

        vehicle_curve = (
            scenario_df[
                scenario_df["automation_mode"].eq("L4")
                & self._matches_scenario_charger_default(scenario_df)
            ][["opt_vehicles", "avg_delay"]]
            .dropna()
            .sort_values("opt_vehicles")
        )
        duplicate_vehicle_values = vehicle_curve.loc[
            vehicle_curve.duplicated(subset="opt_vehicles", keep=False), "opt_vehicles"
        ].dropna().unique()
        if len(duplicate_vehicle_values) > 0:
            raise ValueError(
                "average_total_delay_by_optimization_factor has multiple vehicle-factor scenarios: "
                + ", ".join(f"{value:g}" for value in sorted(duplicate_vehicle_values))
            )
        charger_curves = (
            scenario_df[
                self._matches_scenario_stats_default(scenario_df["opt_vehicles"], "opt_vehicles")
            ][["opt_chargers", "automation_mode", "avg_delay"]]
            .dropna()
            .sort_values(["automation_mode", "opt_chargers"])
        )
        duplicate_charger_values = charger_curves.loc[
            charger_curves.duplicated(subset=["opt_chargers", "automation_mode"], keep=False),
            ["opt_chargers", "automation_mode"],
        ].drop_duplicates()
        if not duplicate_charger_values.empty:
            duplicate_labels = [
                f"({row['opt_chargers']:g}, {row['automation_mode']})"
                for _, row in duplicate_charger_values.sort_values(["opt_chargers", "automation_mode"]).iterrows()
            ]
            raise ValueError(
                "average_total_delay_by_optimization_factor has multiple charger-factor scenarios: "
                + ", ".join(duplicate_labels)
            )

        fig, ax = plt.subplots(figsize=SINGLE_COLUMN_FIGURE_SIZE)
        ax.plot(
            vehicle_curve["opt_vehicles"],
            vehicle_curve["avg_delay"],
            color=self.color_scheme["orange"],
            linestyle="dashed",
            marker="o",
            linewidth=2,
            label="Vehicle factor, L4",
        )
        vehicle_handles, vehicle_labels = ax.get_legend_handles_labels()
        charger_line_config = [
            ("L0", self.color_scheme["blue_light"], "o"),
            ("L4", self.color_scheme["blue_mid"], "o"),
            ("L5", self.color_scheme["blue_dark"], "o"),
        ]
        charger_handles = []
        charger_labels = []
        for automation_mode, color, marker in charger_line_config:
            line_df = charger_curves[charger_curves["automation_mode"] == automation_mode]
            line, = ax.plot(
                line_df["opt_chargers"],
                line_df["avg_delay"],
                color=color,
                marker=marker,
                linewidth=2,
                label=f"Charger factor, {automation_mode}",
            )
            charger_handles.append(line)
            charger_labels.append(f"Charger factor, {automation_mode}")

        opt_values = sorted({
            *vehicle_curve["opt_vehicles"].dropna().tolist(),
            *charger_curves["opt_chargers"].dropna().tolist(),
        })
        ax.set_xlabel("Optimization factor", fontsize=AXIS_LABEL_FONT_SIZE, labelpad=6)
        ax.set_ylabel("Average total\ndelay in h", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_xticks(opt_values)
        ax.set_xticklabels([f"{value:g}" for value in opt_values], fontsize=TICK_LABEL_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax.set_ylim(bottom=0)
        ax.grid(True, color="#D9D9D9", linewidth=0.8)
        fig.legend(
            charger_handles + vehicle_handles,
            charger_labels + vehicle_labels,
            frameon=False, ncol=2, fontsize=LEGEND_FONT_SIZE,
            loc="lower center", bbox_to_anchor=(0.5, 0.015),
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.subplots_adjust(left=0.21, right=0.97, top=0.96, bottom=0.37)

        output_base = self.param_calibration_plots_dir / "average_total_delay_by_optimization_factor"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def _plot_average_unconnected_storage_by_optimization_factor(self) -> None:
        scenario_df = self._optimization_factor_calibration_scenarios(self.evaluation_df)
        scenario_df = scenario_df[
            scenario_df["opt_scenario"] & (scenario_df["automation_mode"] == "L4")
        ].copy()
        scenario_df["unconnected_storage_gwh"] = (
            scenario_df["avg_theoretical_storage_capacity_kwh"]
            - scenario_df["avg_connected_storage_capacity_kwh"]
        ).clip(lower=0) / 1_000_000

        vehicle_curve = (
            scenario_df[
                self._matches_scenario_charger_default(scenario_df)
            ][["opt_vehicles", "unconnected_storage_gwh"]]
            .dropna()
            .sort_values("opt_vehicles")
        )
        duplicate_vehicle_values = vehicle_curve.loc[
            vehicle_curve.duplicated(subset="opt_vehicles", keep=False), "opt_vehicles"
        ].dropna().unique()
        if len(duplicate_vehicle_values) > 0:
            raise ValueError(
                "average_unconnected_storage_by_optimization_factor has multiple vehicle-factor scenarios: "
                + ", ".join(f"{value:g}" for value in sorted(duplicate_vehicle_values))
            )
        charger_curve = (
            scenario_df[
                self._matches_scenario_stats_default(scenario_df["opt_vehicles"], "opt_vehicles")
            ][["opt_chargers", "unconnected_storage_gwh"]]
            .dropna()
            .sort_values("opt_chargers")
        )
        duplicate_charger_values = charger_curve.loc[
            charger_curve.duplicated(subset="opt_chargers", keep=False), "opt_chargers"
        ].dropna().unique()
        if len(duplicate_charger_values) > 0:
            raise ValueError(
                "average_unconnected_storage_by_optimization_factor has multiple charger-factor scenarios: "
                + ", ".join(f"{value:g}" for value in sorted(duplicate_charger_values))
            )

        fig, ax = plt.subplots(figsize=SINGLE_COLUMN_FIGURE_SIZE)
        ax.plot(
            vehicle_curve["opt_vehicles"],
            vehicle_curve["unconnected_storage_gwh"],
            color=self.color_scheme["orange"],
            linestyle="dashed",
            marker="o",
            linewidth=2,
            label="Vehicle factor",
        )
        ax.plot(
            charger_curve["opt_chargers"],
            charger_curve["unconnected_storage_gwh"],
            color=self.color_scheme["blue_mid"],
            marker="o",
            linewidth=2,
            label="Charger factor",
        )

        opt_values = sorted({
            *vehicle_curve["opt_vehicles"].dropna().tolist(),
            *charger_curve["opt_chargers"].dropna().tolist(),
        })
        ax.set_xlabel("Optimization factor", fontsize=AXIS_LABEL_FONT_SIZE, labelpad=6)
        ax.set_ylabel("Mean unconnected\nstorage in GWh", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_xticks(opt_values)
        ax.set_xticklabels([f"{value:g}" for value in opt_values], fontsize=TICK_LABEL_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax.set_ylim(bottom=0)
        ax.grid(True, color="#D9D9D9", linewidth=0.8)
        fig.legend(*ax.get_legend_handles_labels(), frameon=False, ncol=1, fontsize=LEGEND_FONT_SIZE,
                   loc="lower center", bbox_to_anchor=(0.5, 0.015))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.subplots_adjust(left=0.235, right=0.97, top=0.96, bottom=0.34)

        output_base = self.param_calibration_plots_dir / "average_unconnected_storage_by_optimization_factor"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def _plot_average_delay_and_storage_by_min_soc(self) -> None:
        scenario_df = self._min_soc_calibration_scenarios()
        plot_df = (
            scenario_df
            .groupby("min_soc", as_index=False)[
                [
                    "avg_delay",
                    "avg_connected_storage_capacity_kwh",
                    "avg_theoretical_storage_capacity_kwh",
                ]
            ]
            .mean()
            .sort_values("min_soc")
        )
        plot_df["connected_storage_gwh"] = plot_df["avg_connected_storage_capacity_kwh"] / 1_000_000
        plot_df["unconnected_storage_gwh"] = (
            plot_df["avg_theoretical_storage_capacity_kwh"]
            - plot_df["avg_connected_storage_capacity_kwh"]
        ).clip(lower=0) / 1_000_000

        x_positions = np.arange(len(plot_df))
        fig, ax_delay = plt.subplots(figsize=self.infrastructure_figure_size)
        ax_storage = ax_delay.twinx()
        ax_delay.set_axisbelow(True)

        ax_storage.bar(
            x_positions,
            plot_df["connected_storage_gwh"],
            width=0.42,
            color=self.color_scheme["blue_dark"],
            edgecolor="white",
            label="Connected storage",
        )
        ax_storage.bar(
            x_positions,
            plot_df["unconnected_storage_gwh"],
            width=0.42,
            bottom=plot_df["connected_storage_gwh"],
            color=self.color_scheme["blue_light"],
            edgecolor="white",
            label="Unconnected storage",
        )
        ax_delay.plot(
            x_positions,
            plot_df["avg_delay"],
            color=self.color_scheme["orange"],
            marker="o",
            linewidth=2,
            zorder=5,
            label="Average total delay",
        )

        max_total_storage = (
            plot_df["connected_storage_gwh"] + plot_df["unconnected_storage_gwh"]
        ).max()

        ax_delay.set_xlabel("Minimum SoC", fontsize=AXIS_LABEL_FONT_SIZE, labelpad=6)
        ax_delay.set_ylabel("Average total delay in h", fontsize=AXIS_LABEL_FONT_SIZE)
        ax_storage.set_ylabel("Average available storage capacity in GWh", fontsize=AXIS_LABEL_FONT_SIZE)
        ax_delay.set_xticks(x_positions)
        ax_delay.set_xticklabels([f"{value:g}" for value in plot_df["min_soc"]], fontsize=TICK_LABEL_FONT_SIZE)
        ax_delay.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax_storage.tick_params(axis="y", labelsize=TICK_LABEL_FONT_SIZE)
        ax_delay.set_ylim(bottom=0)
        ax_storage.set_ylim(bottom=0, top=max_total_storage * 1.15 if max_total_storage > 0 else 1)
        _align_secondary_yaxis_ticks(ax_delay, ax_storage)
        ax_delay.grid(True, axis="y", color="#D9D9D9", linewidth=0.8)
        ax_delay.spines["top"].set_visible(False)
        ax_storage.spines["top"].set_visible(False)

        delay_handles, delay_labels = ax_delay.get_legend_handles_labels()
        storage_handles, storage_labels = ax_storage.get_legend_handles_labels()
        ax_delay.legend(
            delay_handles + storage_handles,
            delay_labels + storage_labels,
            frameon=False,
            ncol=3,
            fontsize=LEGEND_FONT_SIZE,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
        )
        fig.tight_layout()
        fig.subplots_adjust(bottom=0.18)

        output_base = self.param_calibration_plots_dir / "average_delay_and_storage_by_min_soc"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def _plot_average_delay_and_vehicle_utilization_by_min_soc(self) -> None:
        scenario_df = self._min_soc_calibration_scenarios()
        plot_df = (
            scenario_df
            .groupby("min_soc", as_index=False)[
                ["avg_delay", "share_operation_time_h2h", "share_operation_time_d2d"]
            ]
            .mean()
            .sort_values("min_soc")
        )
        plot_df["h2h_vehicle_utilization"] = plot_df["share_operation_time_h2h"] * 100
        plot_df["d2d_vehicle_utilization"] = plot_df["share_operation_time_d2d"] * 100

        x_positions = np.arange(len(plot_df))
        fig, ax_delay = plt.subplots(figsize=self.infrastructure_figure_size)
        ax_utilization = ax_delay.twinx()
        ax_delay.set_axisbelow(True)

        ax_delay.plot(
            x_positions,
            plot_df["avg_delay"],
            color=self.color_scheme["orange"],
            marker="o",
            linewidth=2,
            label="Average total delay",
        )
        ax_utilization.plot(
            x_positions,
            plot_df["h2h_vehicle_utilization"],
            color=self.color_scheme["blue_dark"],
            marker="o",
            linewidth=2,
            label="H2H vehicle utilization",
        )
        ax_utilization.plot(
            x_positions,
            plot_df["d2d_vehicle_utilization"],
            color=self.color_scheme["blue_light"],
            marker="o",
            linewidth=2,
            label="D2D vehicle utilization",
        )

        ax_delay.set_xlabel("Minimum SoC", fontsize=AXIS_LABEL_FONT_SIZE, labelpad=6)
        ax_delay.set_ylabel("Average total delay in h", fontsize=AXIS_LABEL_FONT_SIZE)
        ax_utilization.set_ylabel("Operational vehicle utilization in %", fontsize=AXIS_LABEL_FONT_SIZE)
        ax_delay.set_xticks(x_positions)
        ax_delay.set_xticklabels([f"{value:g}" for value in plot_df["min_soc"]], fontsize=TICK_LABEL_FONT_SIZE)
        ax_delay.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax_utilization.tick_params(axis="y", labelsize=TICK_LABEL_FONT_SIZE)
        ax_delay.set_ylim(bottom=0)
        ax_utilization.set_ylim(bottom=0, top=100)
        _align_secondary_yaxis_ticks(ax_delay, ax_utilization)
        ax_delay.grid(True, color="#D9D9D9", linewidth=0.8)
        ax_delay.spines["top"].set_visible(False)
        ax_utilization.spines["top"].set_visible(False)

        delay_handles, delay_labels = ax_delay.get_legend_handles_labels()
        utilization_handles, utilization_labels = ax_utilization.get_legend_handles_labels()
        delay_legend = ax_delay.legend(
            delay_handles,
            delay_labels,
            frameon=False,
            ncol=1,
            fontsize=LEGEND_FONT_SIZE,
            loc="upper center",
            bbox_to_anchor=(0.34, -0.12),
        )
        ax_delay.add_artist(delay_legend)
        ax_delay.legend(
            utilization_handles,
            utilization_labels,
            frameon=False,
            ncol=1,
            fontsize=LEGEND_FONT_SIZE,
            loc="upper center",
            bbox_to_anchor=(0.68, -0.12),
        )
        fig.tight_layout()
        fig.subplots_adjust(bottom=0.20)

        output_base = self.param_calibration_plots_dir / "average_delay_and_vehicle_utilization_by_min_soc"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def _min_soc_calibration_scenarios(self) -> pd.DataFrame:
        scenario_df = self._parameter_sweep_calibration_scenarios(self.evaluation_df)
        return scenario_df[
            scenario_df["opt_scenario"]
            & (scenario_df["automation_mode"] == "L4")
        ].copy()

    def _min_soc_cost_calibration_scenarios(self, results_df: pd.DataFrame) -> pd.DataFrame:
        return self._parameter_sweep_calibration_scenarios(results_df)

    def _empty_distance_reference_scenarios(self, sweep: pd.DataFrame) -> pd.DataFrame:
        """Match fixed sweep settings, allowing automation-specific settings to differ."""
        fixed_columns = [
            "network_id", "reference_year", "include_transit_traffic",
            "truck_battery_capacity", "charging_power_kw", "min_soc",
            "timestep_size", "start_date", "end_date",
        ]
        self._require_scenario_stats_columns(fixed_columns)
        sweep_settings = self._with_scenario_stats_columns(sweep, fixed_columns)
        candidates = self._with_scenario_stats_columns(
            self.evaluation_df, [*fixed_columns, "opt_vehicles", "opt_chargers"],
        )
        candidates = candidates[
            candidates["opt_scenario"]
            & candidates["automation_mode"].isin(["L0", "L5"])
            & self._matches_scenario_stats_default(candidates["opt_vehicles"], "opt_vehicles")
            & self._matches_scenario_charger_default(candidates)
        ].copy()
        for column in fixed_columns:
            values = sweep_settings[column].drop_duplicates()
            if len(values) != 1 or pd.isna(values.iloc[0]):
                raise ValueError(f"empty_distance_by_opt_vehicles has ambiguous fixed setting: {column}")
            value = values.iloc[0]
            if pd.api.types.is_numeric_dtype(sweep_settings[column]):
                matches = np.isclose(pd.to_numeric(candidates[column], errors="coerce"), value)
            else:
                matches = candidates[column].eq(value)
            candidates = candidates[matches]
        for mode in ("L0", "L5"):
            references = candidates[candidates["automation_mode"].eq(mode)]
            if len(references) > 1:
                raise ValueError(f"empty_distance_by_opt_vehicles has multiple matching {mode} references.")
            if references.empty:
                print(f"empty_distance_by_opt_vehicles: missing matching {mode} reference.")
        return candidates

    def _plot_empty_distance_by_opt_vehicles(self) -> None:
        """Plot L4 empty distances with comparable L0/L5 references."""
        scenario_df = self._optimization_factor_calibration_scenarios(self.evaluation_df)
        scenario_df = scenario_df[
            scenario_df["automation_mode"].eq("L4")
            & self._matches_scenario_charger_default(scenario_df)
        ].copy()
        components = [
            ("h2h_empty_relocation_distance_km", "Autonomous hub relocation", "blue_dark"),
            ("regional_empty_balancing_distance_km", "Regional empty balancing", "orange"),
        ]
        numeric_columns = ["opt_vehicles", *[column for column, _, _ in components]]
        scenario_df[numeric_columns] = scenario_df[numeric_columns].apply(pd.to_numeric, errors="coerce")
        scenario_df = scenario_df[
            np.isfinite(scenario_df[numeric_columns]).all(axis=1)
        ].sort_values("opt_vehicles")
        if scenario_df.empty:
            print("Skipping empty_distance_by_opt_vehicles: no finite scenario results available.")
            return
        if scenario_df.duplicated("opt_vehicles").any():
            raise ValueError("empty_distance_by_opt_vehicles has multiple L4 scenarios for a vehicle factor.")
        reference_df = self._empty_distance_reference_scenarios(scenario_df)

        fig, ax = plt.subplots(figsize=self.operational_figure_size)
        for column, label, color_key in components:
            color = self.color_scheme[color_key]
            ax.plot(
                scenario_df["opt_vehicles"], scenario_df[column] / 1_000_000_000,
                color=color, marker="o", linewidth=2, label=f"L4: {label}",
            )
        for mode, color, linestyle, linewidth in (
            ("L0", "#555555", "--", 2.5),
            ("L5", "black", ":", 1.5),
        ):
            reference = reference_df[reference_df["automation_mode"].eq(mode)]
            if reference.empty:
                continue
            values = pd.to_numeric(reference.iloc[0][[
                "simulated_unloaded_order_distance_km", "postprocessed_unloaded_order_distance_km",
            ]], errors="coerce")
            if not np.isfinite(values).all():
                raise ValueError(f"empty_distance_by_opt_vehicles has nonfinite {mode} reference distances.")
            ax.axhline(values.sum() / 1_000_000_000, color=color, linestyle=linestyle,
                       linewidth=linewidth, label=f"{mode}: unloaded orders", zorder=4)
        ax.set_xlabel("Fleet optimization factor", fontsize=AXIS_LABEL_FONT_SIZE, labelpad=6)
        ax.set_ylabel("Empty distance in km/a", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.yaxis.set_major_formatter(_axis_multiplier(9))
        x_values = scenario_df["opt_vehicles"].tolist()
        ax.set_xticks(x_values)
        ax.set_xticklabels([f"{value:g}" for value in x_values], fontsize=TICK_LABEL_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax.set_ylim(bottom=0)
        ax.set_axisbelow(True)
        ax.grid(True, color="#D9D9D9", linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=LEGEND_FONT_SIZE, loc="upper center", bbox_to_anchor=(0.5, -0.16))
        fig.tight_layout()
        fig.subplots_adjust(bottom=0.32)
        self._save_publication_figure(
            fig, self.param_calibration_plots_dir / "empty_distance_by_opt_vehicles",
        )
        plt.close(fig)

    def _optimization_factor_calibration_scenarios(self, results_df: pd.DataFrame) -> pd.DataFrame:
        scenario_df = self._with_calibration_parameters(results_df)
        return scenario_df[
            scenario_df["opt_scenario"]
            & self._matches_scenario_stats_default(scenario_df["min_soc"], "min_soc")
        ].copy()

    def _parameter_sweep_calibration_scenarios(self, results_df: pd.DataFrame) -> pd.DataFrame:
        scenario_df = self._with_calibration_parameters(results_df)
        return scenario_df[
            scenario_df["opt_scenario"]
            & self._matches_scenario_stats_default(scenario_df["opt_vehicles"], "opt_vehicles")
            & self._matches_scenario_charger_default(scenario_df)
        ].copy()

    # Transition plots

    def plot_transition_perspective(self):
        """Export break-even and surplus figures for automation transitions."""
        self.plot_automation_network_comparison_map()
        self.plot_automation_grid_voltage_requirement_map()
        self._plot_break_even_by_automation_share(self.costs_df, self.evaluation_df, None)
        self._plot_automation_surplus_by_break_even_time(self.costs_df, self.evaluation_df, None)
        self._plot_break_even_by_battery_capacity(self.costs_df, None)
        return

    def _load_automation_network_comparison_data(self, *, peak_load=False):
        """Load prepared evaluation artifacts and align them with the map geometry."""
        modes = ["L0", "L4", "L5"]
        opt_runs = self.evaluation_df.loc[self.evaluation_df.opt_scenario]
        scenarios = pd.concat([_transition_scenarios(opt_runs, mode) for mode in modes])[
            ["scenario_id", "automation_mode"]
        ].drop_duplicates()
        if scenarios.scenario_id.duplicated().any():
            raise ValueError("Each scenario must have exactly one automation mode.")
        stats = self.scenario_stats_df.loc[scenarios.scenario_id.map(_base_scenario_id)]
        networks = stats.network_id.astype(str).unique()
        if len(networks) != 1:
            raise ValueError("The comparison requires one shared hub network.")
        paths = _network_paths(networks[0])
        graph = nx.read_graphml(paths["hub_network"])
        node_records = [{"hub_id": str(data["hub_id"]), "x": float(data["x"]), "y": float(data["y"])}
                        for _, data in graph.nodes(data=True)]
        hubs = gpd.GeoDataFrame(node_records, geometry=gpd.points_from_xy(
            [node["x"] for node in node_records], [node["y"] for node in node_records],
        ), crs="EPSG:4326").to_crs("EPSG:3035")
        if peak_load:
            planned = pd.Series({str(data["hub_id"]): float(data["grid_connection_power"])
                                 for _, data in graph.nodes(data=True)}) / 1000
            if not np.isfinite(planned).all() or planned.lt(0).any():
                raise ValueError("Planned grid capacities must be finite and nonnegative.")
            hubs["planned_capacity_mw"] = hubs.hub_id.map(planned)
            related = {str(data["hub_id"]): data.get("related_hub")
                       for _, data in graph.nodes(data=True)}
            hubs["related_hub"] = hubs.hub_id.map(related)
        if hubs.hub_id.duplicated().any():
            raise ValueError("Hub IDs must be unique in the network.")
        regions = gpd.read_file(paths["nuts_regions"]).to_crs("EPSG:3035")
        if regions.nuts_code.duplicated().any():
            raise ValueError("NUTS region IDs must be unique.")
        edges, outline = self._get_hub_edge_geometries_and_outline(networks[0])
        hub_metric = "connection_peak_load_mw" if peak_load else "installed_chargers"
        tables = read_network_comparison_results(
            Path(FLEET_SIMULATION_OUTPUT_DATA_DIR, "results"), scenarios.scenario_id.astype(str).tolist(),
            hub_metric=hub_metric,
        )
        tables["edges"]["edge_key"] = [tuple(sorted((str(a), str(b))))
                                     for a, b in zip(tables["edges"].from_osm_id, tables["edges"].to_osm_id)]
        summaries = {}
        for mode in modes:
            ids = sorted(scenarios.loc[scenarios.automation_mode.eq(mode), "scenario_id"].astype(str))
            summaries[mode] = tuple(
                zero_inclusive_mean([
                    frame.loc[frame.scenario_id.eq(scenario_id)].set_index(key)[value]
                    for scenario_id in ids
                ], valid_ids)
                for frame, key, value, valid_ids in [
                    (tables["regions"], "nuts_code", "orders_per_year", regions.nuts_code),
                    (tables["hubs"], "hub_id", hub_metric, hubs.hub_id),
                    (tables["edges"], "edge_key", "daily_traversals", edges.edge_key),
                ]
            )

        return hubs, regions, edges, outline, summaries

    def plot_automation_grid_voltage_requirement_map(self) -> None:
        """Illustrative voltage bands based on mean observed peak load per connection."""
        hubs, _, edges, outline, summaries = self._load_automation_network_comparison_data(
            peak_load=True,
        )
        hubs, summaries = _pool_related_grid_capacities(hubs, summaries)
        # Source: VDE FNN, "Ermittlung Netzanschlusspunkt fuer Anlagen nach
        # EEG/KWKG", version 1.0, July 2021, Table 2, p. 11 (BibTeX key:
        # vdefnn2021netzanschlusspunkt). Example equipment transfer capacities
        # of 170 kVA, 22 MVA and 130 MVA are approximated as MW assuming
        # power factor cos(phi) ~ 1. These bands are illustrative references,
        # not universal voltage-level connection thresholds; the source notes
        # that equipment and local network conditions require individual assessment.
        # In particular, >130 MW does not automatically require extra-high voltage.
        # https://www.vde.com/resource/blob/2243824/d6839169827fe6e93527a9a7188bfc14/
        # fnn-hinweis-ermittlung-netzanschlusspunkte-fuer-anlangen-nach-eeg-kwkg-data.pdf
        thresholds = np.array([0.17, 22., 130.])
        colors = ["#FDD0A2", "#3182BD", "#F08040", "#A63603"]
        planned_colors = ["#FEE8D0", "#BDD7E7", "#F4AA86", "#D39B81"]
        labels = ["Low voltage", "Medium voltage",
                  "High voltage", "Extra-high voltage"]
        bounds = outline.total_bounds
        width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
        max_capacity = max(max(float(value[1].max()) for value in summaries.values()), 1.)
        max_radius = width * .036
        # Preserve the previous panel dimensions in mm, removing the unused
        # height of the equal-aspect map slots rather than scaling their content.
        figure_width_mm = DOUBLE_COLUMN_WIDTH_IN * 25.4
        panel_width_mm = figure_width_mm * .92 / 3.2
        map_height_mm = panel_width_mm * height / width
        chart_height_mm = 180 * .75 / 1.06 / 5.8
        chart_bottom_mm = 15.
        map_bottom_mm = chart_bottom_mm + chart_height_mm + 3.
        split_bottom_mm = map_bottom_mm + map_height_mm + 1.5
        split_height_mm = 4.5
        figure_height_mm = split_bottom_mm + split_height_mm + 14.  # room for two-line panel headers
        fig = plt.figure(figsize=(DOUBLE_COLUMN_WIDTH_IN, figure_height_mm / 25.4))

        def panel_position(index, bottom_mm, height_mm):
            return [.065 + index * panel_width_mm * 1.1 / figure_width_mm,
                    bottom_mm / figure_height_mm, panel_width_mm / figure_width_mm,
                    height_mm / figure_height_mm]

        axes = [fig.add_axes(panel_position(index, map_bottom_mm, map_height_mm)) for index in range(3)]
        chart_axes = [fig.add_axes(panel_position(index, chart_bottom_mm, chart_height_mm)) for index in range(3)]
        # 100 % public/private bar between header and map, centred under the header.
        split_axes = []
        for index in range(3):
            left, bottom, panel_width, bar_height = panel_position(index, split_bottom_mm, split_height_mm)
            split_axes.append(fig.add_axes([left + .15 * panel_width, bottom, .7 * panel_width, bar_height]))
        split_colors = {"Public": "#6E6E6E", "Private": "#C8C8C8"}
        differences = {mode: hubs.hub_id.map(value[1]).to_numpy() - hubs.planned_capacity_mw.to_numpy()
                       for mode, value in summaries.items()}
        delta_limit = max(max(float(np.abs(values).max()) for values in differences.values()), 1.) * 1.08
        try:
            for ax, chart, split_ax, mode in zip(axes, chart_axes, split_axes, ["L0", "L4", "L5"]):
                capacity = hubs.hub_id.map(summaries[mode][1]).to_numpy()
                outline.plot(ax=ax, color="#FAFAFA", edgecolor="#555555", linewidth=.5, zorder=0)
                edges.plot(ax=ax, color="#B9BEC4", linewidth=.12, alpha=.45, zorder=1)
                scenario = _transition_scenarios(self.evaluation_df, mode).iloc[0]
                public = scenario["publicly_charged_energy_kwh"]
                shares = {"Public": public / (public + scenario["privately_charged_energy_kwh"])}
                shares["Private"] = 1 - shares["Public"]
                left = 0.
                for name in ("Public", "Private"):
                    split_ax.barh(0, shares[name], left=left, height=1., color=split_colors[name], linewidth=0)
                    split_ax.text(left + shares[name] / 2, 0, f"{shares[name] * 100:.0f}%",
                                  ha="center", va="center", fontsize=TICK_LABEL_FONT_SIZE,
                                  color="white" if name == "Public" else "black")
                    left += shares[name]
                split_ax.set_xlim(0, 1)
                split_ax.set_ylim(-.5, .5)
                split_ax.set_axis_off()
                # Draw large pies first so smaller hubs remain visible.
                for index in np.argsort(-capacity):
                    required = capacity[index]
                    if required <= 0:
                        continue
                    hub = hubs.iloc[index]
                    category = np.searchsorted(thresholds, required, side="right")
                    color = colors[category]
                    radius = max_radius * np.sqrt(required / max_capacity)
                    planned_fraction = min(hub.planned_capacity_mw / required, 1.)
                    center = (hub.geometry.x, hub.geometry.y)
                    split_angle = 90 + 360 * planned_fraction
                    if planned_fraction < 1:
                        ax.add_patch(Wedge(center, radius, split_angle, 450, facecolor=color,
                                           edgecolor="none", zorder=3))
                    if planned_fraction > 0:
                        ax.add_patch(Wedge(center, radius, 90, 90 + 360 * planned_fraction,
                                           facecolor=planned_colors[category], edgecolor="none", zorder=3))
                ax.set_xlim(bounds[0] - width * .04, bounds[2] + width * .04)
                ax.set_ylim(bounds[1] - height * .04, bounds[3] + height * .04)
                ax.set_aspect("equal")
                ax.set_axis_off()
                panel_left, _, panel_width, _ = panel_position(["L0", "L4", "L5"].index(mode), 0, 1)
                fig.text(panel_left + panel_width / 2, (split_bottom_mm + split_height_mm + 1.5) / figure_height_mm,
                         _transition_title(mode), ha="center", va="bottom", fontsize=12, multialignment="center")
                order = np.argsort(-differences[mode], kind="stable")
                delta = differences[mode][order]
                categories = np.searchsorted(thresholds, capacity[order], side="right")
                bar_colors = [colors[category] if value >= 0 else planned_colors[category]
                              for category, value in zip(categories, delta)]
                chart.bar(np.arange(len(delta)), delta, width=1., color=bar_colors, linewidth=0)
                chart.axhline(0, color="#555555", linewidth=.5)
                chart.set_xlim(-.5, len(delta) - .5)
                chart.set_ylim(-delta_limit, delta_limit)
                chart.set_xticks([])
                chart.tick_params(axis="y", labelsize=TICK_LABEL_FONT_SIZE, length=2)
                chart.spines[["top", "right", "bottom"]].set_visible(False)
                chart.text(.025, .98, "Simulated capacity overhead",
                           transform=chart.transAxes, ha="left", va="top", fontsize=LEGEND_FONT_SIZE,
                           bbox={"facecolor": "white", "edgecolor": "none", "pad": .4})
                chart.text(.025, .02, "Planned capacity overhead",
                           transform=chart.transAxes, ha="left", va="bottom", fontsize=LEGEND_FONT_SIZE,
                           bbox={"facecolor": "white", "edgecolor": "none", "pad": .4})
                if chart is chart_axes[0]:
                    chart.set_ylabel("in MW", rotation=0, ha="right", va="bottom", fontsize=TICK_LABEL_FONT_SIZE)
                    chart.yaxis.set_label_coords(-.025, 1.02)
                else:
                    chart.tick_params(labelleft=False)
            capacities = np.concatenate([value[1].to_numpy() for value in summaries.values()])
            present_categories = np.unique(np.searchsorted(thresholds, capacities[capacities > 0], side="right"))
            # Low-voltage hubs stay on the map but are not listed in the legend.
            handles = [Line2D([], [], linestyle="none", marker="o", markersize=9,
                              fillstyle="full", markerfacecolor=colors[category],
                              markeredgecolor="none", markeredgewidth=0, label=labels[category])
                       for category in present_categories if category > 0]
            legend_bottom = 3. / figure_height_mm
            type_legend = fig.legend(
                handles=handles, loc="lower left", bbox_to_anchor=(0, legend_bottom),
                ncol=len(handles), frameon=False, fontsize=LEGEND_FONT_SIZE,
                title="Grid type", title_fontsize=LEGEND_FONT_SIZE,
                labelspacing=.5, columnspacing=.65, handlelength=.75, handletextpad=.35,
                borderaxespad=0, borderpad=0,
            )
            # Convert map radii to points so the size key matches the plotted pies.
            axes[0].apply_aspect()
            origin, endpoint = axes[0].transData.transform([(0, 0), (max_radius, 0)])
            max_diameter_pt = 2 * (endpoint[0] - origin[0]) * 72 / fig.dpi
            references = _round_up_axis_step(max_capacity) * np.array([.25, .5, 1.])
            size_handles = [Line2D([], [], linestyle="none", marker="o", markerfacecolor="none",
                                  markeredgecolor="#777777", markeredgewidth=.5,
                                  markersize=max_diameter_pt * np.sqrt(value / max_capacity),
                                  label=f"{value:g} MW") for value in references]
            size_legend = fig.legend(
                handles=size_handles, loc="lower left", bbox_to_anchor=(0, legend_bottom),
                ncol=3, frameon=False, fontsize=LEGEND_FONT_SIZE,
                title="Grid connection size", title_fontsize=LEGEND_FONT_SIZE,
                labelspacing=.35, columnspacing=.65, handlelength=.75, handletextpad=.35,
                borderaxespad=0, borderpad=0,
            )
            split_legend = fig.legend(
                handles=[Patch(facecolor=color, edgecolor="none", label=name) for name, color in split_colors.items()],
                loc="lower left", bbox_to_anchor=(0, legend_bottom), ncol=2, frameon=False,
                fontsize=LEGEND_FONT_SIZE, title="Charged energy", title_fontsize=LEGEND_FONT_SIZE,
                columnspacing=.65, handlelength=.75, handletextpad=.35, borderaxespad=0, borderpad=0,
            )
            fig.canvas.draw()
            # Centre the legends below the panels with a clear gap between the categories.
            legends = [type_legend, size_legend, split_legend]
            widths = [legend.get_window_extent().width / fig.bbox.width for legend in legends]
            gap = 40 / (72 * fig.get_figwidth())
            panels_centre = (panel_position(0, 0, 1)[0] + sum(panel_position(2, 0, 1)[::2])) / 2
            lefts = [panels_centre - (sum(widths) + gap * (len(widths) - 1)) / 2]
            for legend_width in widths[:-1]:
                lefts.append(lefts[-1] + legend_width + gap)
            for legend, legend_left in zip(legends, lefts):
                legend.set_bbox_to_anchor((legend_left, legend_bottom))
            self._save_publication_figure(
                fig, self.transition_plots_dir / "automation_grid_voltage_requirement_map",
            )
        finally:
            plt.close(fig)

    def plot_automation_network_comparison_map(self) -> None:
        """Compare planned regional demand, installed chargers and network traffic."""
        from matplotlib.colors import ListedColormap
        from matplotlib.lines import Line2D
        from matplotlib.text import Text

        hubs, regions, edges, outline, summaries = self._load_automation_network_comparison_data()
        # Stored traffic is daily; annualize only this map's presentation data.
        summaries = {mode: (regional, chargers, traffic * 365)
                     for mode, (regional, chargers, traffic) in summaries.items()}
        modes = ["L0", "L4", "L5"]
        max_orders = max(max(float(value[0].max()) for value in summaries.values()), 1.)
        max_chargers = max(max(float(value[1].max()) for value in summaries.values()), 1.)
        max_traffic = max(max(float(value[2].max()) for value in summaries.values()), 1.)
        norm = plt.Normalize(0, max_orders)
        cmap = ListedColormap(plt.cm.Blues(np.linspace(.03, .70, 256)))
        max_area, max_width = 64., 3.5
        bounds = outline.total_bounds
        width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
        fig, axes = plt.subplots(1, 3, figsize=DOUBLE_COLUMN_PAIRED_MAP_FIGURE_SIZE)
        fig.subplots_adjust(left=.02, right=.98, top=.92, bottom=.22, wspace=.025)
        try:
            for ax, mode in zip(axes, modes):
                regional, chargers, traffic = summaries[mode]
                polygons = regions.assign(order_endpoints=regions.nuts_code.map(regional))
                nodes = hubs.assign(chargers=hubs.hub_id.map(chargers))
                links = edges.assign(traffic=edges.edge_key.map(traffic))
                polygons.plot(ax=ax, column="order_endpoints", cmap=cmap, norm=norm,
                              edgecolor="#D5D5D5", linewidth=.15, zorder=0)
                outline.boundary.plot(ax=ax, color="#555555", linewidth=.5, zorder=1)
                links.plot(ax=ax, color="#B9BEC4", linewidth=.12, alpha=.45, zorder=2)
                used = links[links.traffic.gt(0)]
                if not used.empty:
                    used.plot(ax=ax, color="#4D4D4D", linewidth=max_width * used.traffic / max_traffic,
                              alpha=.65, zorder=3)
                zero = nodes[nodes.chargers.eq(0)]
                if not zero.empty:
                    ax.scatter(zero.geometry.x, zero.geometry.y, s=3, facecolors="none",
                               edgecolors="#777777", linewidths=.25, zorder=4)
                positive = nodes[nodes.chargers.gt(0)].sort_values("chargers", ascending=False)
                ax.scatter(positive.geometry.x, positive.geometry.y, s=max_area * positive.chargers / max_chargers,
                           color=self.color_scheme["orange"], edgecolors="#4D4D4D", linewidths=.25, zorder=5)
                ax.set_xlim(bounds[0] - width * .04, bounds[2] + width * .04)
                ax.set_ylim(bounds[1] - height * .04, bounds[3] + height * .04)
                ax.set_aspect("equal")
                ax.set_axis_off()
                ax.set_title(_transition_title(mode), fontsize=AXIS_LABEL_FONT_SIZE, pad=8)
            bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                               cax=fig.add_axes([.045, .115, .28, .016]), orientation="horizontal",
                               format=FuncFormatter(lambda value, _: f"{value / 1e6:g}"))
            # Exceptionally state the x10^6 scale in the label instead of as an axis offset.
            bar.set_label("Arriving and departing orders\nin $10^6$ orders/a", fontsize=AXIS_LABEL_FONT_SIZE,
                          labelpad=8, loc="center")
            bar.ax.xaxis.set_label_position("top")
            bar.ax.xaxis.label.set_multialignment("center")
            bar.ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE)
            charger_refs = _round_up_axis_step(max_chargers) * np.array([.25, .5, 1.])
            node_handles = [Line2D([], [], linestyle="none", marker="o", markerfacecolor=self.color_scheme["orange"],
                                   markeredgecolor="#4D4D4D", markeredgewidth=.25,
                                   markersize=np.sqrt(max_area * value / max_chargers), label=f"{value:g}")
                            for value in charger_refs]
            node_legend = fig.legend(handles=node_handles, title="Installed charging points",
                       title_fontsize=LEGEND_FONT_SIZE, fontsize=LEGEND_FONT_SIZE,
                       loc="lower center", bbox_to_anchor=(.50, .085), frameon=False, ncol=3,
                       columnspacing=.8, handletextpad=.35)
            traffic_magnitude = 10 ** np.floor(np.log10(max_traffic))
            traffic_candidates = traffic_magnitude * np.array([.1, .2, .5, 1., 2., 5.])
            traffic_refs = traffic_candidates[traffic_candidates <= max_traffic][-3:]
            edge_legend = fig.legend(handles=[Line2D([], [], color="#4D4D4D", linewidth=max_width * value / max_traffic,
                                       label=f"{value / 1e6:g}") for value in traffic_refs],
                       title="Mean usage\nin million traversals/a", title_fontsize=LEGEND_FONT_SIZE,
                       fontsize=LEGEND_FONT_SIZE, loc="lower center", bbox_to_anchor=(.82, .085),
                       frameon=False, ncol=3, columnspacing=.8, handlelength=1.4, handletextpad=.35)
            # Keep this map uniform without changing typography in other figures.
            for text in fig.findobj(match=Text):
                text.set_fontproperties({"family": "cmr10", "size": 10, "weight": "normal"})
            for legend in (node_legend, edge_legend):
                legend.set_alignment("center")
                legend.get_title().set_multialignment("center")
                legend.get_title().set_horizontalalignment("center")
            for ax in axes:
                ax.title.set_fontproperties({"family": "cmr10", "size": 12, "weight": "normal"})
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            map_bounds = matplotlib_bbox.union([ax.get_tightbbox(renderer) for ax in axes])
            legend_bounds = matplotlib_bbox.union([
                bar.ax.get_tightbbox(renderer),
                node_legend.get_window_extent(renderer),
                edge_legend.get_window_extent(renderer),
            ])
            old_height = fig.bbox.height
            padding = 3 * fig.dpi / MM_PER_INCH
            legend_shift = padding - legend_bounds.y0
            map_shift = legend_bounds.y1 + legend_shift + padding - map_bounds.y0
            new_height = map_bounds.y1 + map_shift + padding
            positions = [ax.get_position().frozen() for ax in (*axes, bar.ax)]
            fig.set_size_inches(fig.get_figwidth(), new_height / fig.dpi)
            for ax, position, shift in zip((*axes, bar.ax), positions, [map_shift] * len(axes) + [legend_shift]):
                ax.set_position([position.x0, (position.y0 * old_height + shift) / new_height,
                                 position.width, position.height * old_height / new_height])
            legend_y = (.085 * old_height + legend_shift) / new_height
            node_legend.set_bbox_to_anchor((.50, legend_y))
            edge_legend.set_bbox_to_anchor((.82, legend_y))
            self._save_publication_figure(fig, self.transition_plots_dir / "automation_network_comparison_map")
        finally:
            plt.close(fig)

    def _get_transition_scenarios(
            self,
            costs_df: pd.DataFrame,
            evaluation_df: pd.DataFrame,
    ) -> tuple[pd.Series | None, dict[str, pd.Series]]:
        scenario_df = costs_df[costs_df["opt_scenario"]].merge(
            evaluation_df[["scenario_id", "automated_distance_share"]],
            on="scenario_id",
            how="left",
        )
        baseline = _transition_scenarios(scenario_df, "L0").iloc[0]
        transition_scenarios = {mode: _transition_scenarios(scenario_df, mode).iloc[0] for mode in ["L4", "L5"]}

        selected_scenarios = {"L0": baseline["scenario_id"]}
        selected_scenarios.update({
            automation_mode: scenario["scenario_id"]
            for automation_mode, scenario in transition_scenarios.items()
        })
        print(f"Selected transition scenarios by automation mode: {selected_scenarios}")
        return baseline, transition_scenarios

    def _plot_break_even_by_automation_share(
            self,
            costs_df: pd.DataFrame,
            evaluation_df: pd.DataFrame,
            min_soc_val: float,
    ) -> None:
        baseline, transition_scenarios = self._get_transition_scenarios(costs_df, evaluation_df)
        investment_costs_eur = get_cost_params(reference_year=int(baseline["reference_year"]))[
            "automation_investment"
        ][1]
        investment_costs_bn = investment_costs_eur / 1_000_000_000

        baseline_opex = baseline["total_opex"]
        line_config = [
            ("L4", self.color_scheme["blue_mid"]),
            ("L5", self.color_scheme["blue_dark"]),
        ]

        fig, ax = plt.subplots(figsize=DOUBLE_COLUMN_FIGURE_SIZE)
        specs = []
        max_break_even_years = 0
        for automation_mode, color in line_config:
            if automation_mode not in transition_scenarios:
                continue

            scenario = transition_scenarios[automation_mode]
            max_share = float(scenario["automated_distance_share"])
            max_savings = baseline_opex - scenario["total_opex"]
            if max_share <= 0 or max_savings <= 0:
                continue

            automated_shares = np.linspace(max_share * 0.05, max_share, 80)
            annual_savings = max_savings * automated_shares / max_share
            break_even_years = investment_costs_eur / annual_savings
            max_break_even_years = max(max_break_even_years, float(np.nanmax(break_even_years)))

            ax.plot(
                break_even_years,
                automated_shares * 100,
                color=color,
                linewidth=1.5,
                marker="o",
                markersize=4,
                markevery=12,
                label=automation_mode,
            )
            ax.scatter(
                [investment_costs_eur / max_savings],
                [max_share * 100],
                color=color,
                edgecolor=self.color_scheme["black"],
                linewidth=0.6,
                s=28,
                zorder=3,
            )
            specs.append(
                f"{automation_mode}: {scenario['truck_battery_capacity_kwh']:.0f} kWh, "
                f"{scenario['charging_power']:.0f} kW"
            )

        if not specs:
            plt.close(fig)
            return

        ax.set_xlabel("Break-even time in a", fontsize=AXIS_LABEL_FONT_SIZE, labelpad=6)
        ax.set_ylabel("Share of automated\norders in %", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax.set_xlim(left=0)
        if max_break_even_years > 0:
            ax.set_xlim(right=max_break_even_years * 1.05)
        ax.set_ylim(bottom=0, top=105)
        ax.grid(True, color="#D9D9D9", linewidth=0.8)
        fig.legend(*ax.get_legend_handles_labels(), frameon=False, ncol=2, fontsize=LEGEND_FONT_SIZE,
                   loc="lower center", bbox_to_anchor=(0.80, 0.07))
        fig.text(
            0.12,
            0.055,
            "\n".join(specs) + f"\nInvestment: {investment_costs_bn:g} billion EUR",
            transform=fig.transFigure,
            ha="left",
            va="bottom",
            fontsize=LEGEND_FONT_SIZE,
            bbox={"facecolor": "white", "edgecolor": "#D9D9D9", "alpha": 0.9, "pad": 4},
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.subplots_adjust(left=0.12, right=0.97, top=0.96, bottom=0.28)

        output_base = self.transition_plots_dir / "break_even_by_automation_share"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def _plot_break_even_by_battery_capacity(self, costs_df, min_soc_val=None) -> None:
        """Investment payback range across charging powers for each battery capacity."""
        investment_eur = 100e9
        scenarios = costs_df.loc[costs_df["opt_scenario"]].sort_values(
            ["total_opex", "scenario_id"], kind="stable",
        )
        baseline = _transition_scenarios(scenarios, "L0").iloc[0]
        bands = []
        for mode, color in [("L4", self.color_scheme["blue_dark"]),
                            ("L5", self.color_scheme["blue_mid"])]:
            rows = scenarios.loc[scenarios["automation_mode"].eq(mode)].copy()
            if rows.empty:
                continue
            savings = baseline["total_opex"] - rows["total_opex"]
            rows["break_even_years"] = investment_eur / savings.where(savings > 0)
            records = []
            for capacity, group in rows.groupby("truck_battery_capacity_kwh", sort=True):
                finite = group.loc[np.isfinite(group["break_even_years"])].sort_values(
                    ["break_even_years", "scenario_id"], kind="stable",
                )
                if finite.empty:
                    records.append((capacity, np.nan, np.nan, np.nan, np.nan))
                    continue
                shortest = finite.iloc[0]
                longest = finite.loc[finite["break_even_years"].eq(finite["break_even_years"].max())].iloc[0]
                all_finite = len(finite) == len(group)
                records.append((capacity, shortest["break_even_years"],
                                longest["break_even_years"] if all_finite else np.nan,
                                shortest["charging_power"], longest["charging_power"] if all_finite else np.nan))
            band = pd.DataFrame(records, columns=["capacity", "shortest", "longest", "shortest_power", "longest_power"])
            if np.isfinite(band[["shortest", "longest"]].to_numpy()).any():
                bands.append((mode, color, band))
        if not bands:
            print("Skipping break_even_by_battery_capacity: no finite break-even times.")
            return

        fig, ax = plt.subplots(figsize=DOUBLE_COLUMN_FIGURE_SIZE)
        highest = max(float(band[["shortest", "longest"]].max().max()) for _, _, band in bands)
        for mode, color, band in bands:
            x = band["capacity"].to_numpy()
            lower, upper = band["shortest"].to_numpy(), band["longest"].to_numpy()
            ax.plot(x, lower, color=color, linewidth=1.5)
            ax.plot(x, upper, color=color, linewidth=1.5)
            ax.fill_between(x, lower, upper, color=color, alpha=0.18, linewidth=0)
            finite_middle = np.flatnonzero(np.isfinite(lower) & np.isfinite(upper))
            if len(finite_middle):
                index = finite_middle[len(finite_middle) // 2]
                ax.text(x[index], (lower[index] + upper[index]) / 2, mode,
                        fontsize=14, fontweight="bold", fontfamily="DejaVu Serif",
                        ha="center", va="center", color="black", zorder=4,
                        bbox=dict(facecolor="white", edgecolor="none", pad=2))
            targets = (400, 600) if mode == "L4" else (600, 800)
            for bound, target, offset in [
                ("shortest", targets[0], (30, -30)),
                ("longest", targets[1], (-30, 30)),
            ]:
                finite = band.loc[np.isfinite(band[bound])]
                if finite.empty:
                    continue
                anchor = finite.iloc[(finite["capacity"] - target).abs().to_numpy().argmin()]
                ax.annotate(
                    f"{anchor[bound + '_power']:.0f} kW", xy=(anchor["capacity"], anchor[bound]),
                    xytext=offset, textcoords="offset points", ha="center", va="center",
                    fontsize=LEGEND_FONT_SIZE, color="black",
                    bbox=dict(facecolor="white", edgecolor="none", pad=2),
                    arrowprops=dict(arrowstyle="-", color="black", linewidth=0.65,
                                    connectionstyle="arc3,rad=0", shrinkA=3, shrinkB=0),
                )
        capacities = sorted(set().union(*(band["capacity"] for _, _, band in bands)))
        ax.set_xticks(capacities)
        ax.set_xlabel("Battery capacity in kWh", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_ylabel("Break-even time in a", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE)
        ax.set_ylim(0, highest * 1.18)
        ax.margins(x=0.04)
        ax.set_axisbelow(True)
        ax.grid(True, color="#D9D9D9", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        fig.text(0.12, 0.115,
                 "Infrastructure investment: 100 billion EUR\n"
                 f"Baseline: L0 with {baseline['truck_battery_capacity_kwh']:.0f} kWh, "
                 f"{baseline['charging_power']:.0f} kW\n"
                 f"Annual OpEx: {baseline['total_opex'] / 1e9:.2f} billion EUR/a",
                 ha="left", va="center", fontsize=LEGEND_FONT_SIZE,
                 bbox=dict(facecolor="white", edgecolor="#D9D9D9", pad=4))
        fig.text(0.65, 0.115, "Bands: range across\ncharging powers", ha="left", va="center",
                 fontsize=LEGEND_FONT_SIZE)
        fig.subplots_adjust(left=0.12, right=0.97, top=0.96, bottom=0.28)
        self._save_publication_figure(fig, self.transition_plots_dir / "break_even_by_battery_capacity")
        plt.close(fig)

    def _plot_automation_surplus_by_break_even_time(
            self,
            costs_df: pd.DataFrame,
            evaluation_df: pd.DataFrame,
            min_soc_val: float,
    ) -> None:
        """Infrastructure budget recovered within five years for several automation rates, by automation cost per km."""
        scenario_df = costs_df.loc[costs_df["opt_scenario"]].merge(
            evaluation_df[["scenario_id", "total_distance_km", "automated_distance_share"]],
            on="scenario_id", how="left", validate="one_to_one",
        )
        baseline = _transition_scenarios(scenario_df, "L0").iloc[0]
        # Current driver costs per km of the L0 baseline centre the automation cost axis.
        driver_cost_per_km = baseline["driver_costs"] / baseline["total_distance_km"]
        automation_cost_per_km = np.linspace(0, 2 * driver_cost_per_km, 101)
        payback_years = 5
        # Higher automation rates use darker tones of the automation level colour; the remaining fleet stays manual.
        automation_rates = [(1., 1.), (.75, .8), (.5, .6), (.25, .4)]

        fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_WIDTH_IN, 106 / MM_PER_INCH), sharex=True, sharey=True)
        # Automation level colours as in the system analysis plots.
        for ax, (mode, color_key) in zip(axes, [("L4", "orange"), ("L5", "green")]):
            scenario = _transition_scenarios(scenario_df, mode).iloc[0]
            automated_km = scenario["automated_distance_share"] * scenario["total_distance_km"]
            annual_savings = baseline["total_opex"] - scenario["total_opex"] - automation_cost_per_km * automated_km
            for rate, tone in automation_rates:
                budget = rate * annual_savings * payback_years / 1e9
                color = tuple(1 - (1 - channel) * tone for channel in to_rgb(self.color_scheme[color_key]))
                ax.plot(automation_cost_per_km, budget, color=color, linewidth=1.5)
                ax.annotate(f"{rate:.0%}", xy=(automation_cost_per_km[-1], budget[-1]), xytext=(4, 0),
                            textcoords="offset points", ha="left", va="center", fontsize=LEGEND_FONT_SIZE)
                if mode == "L5" and rate == automation_rates[-1][0]:
                    ax.annotate("Automation\nrate", xy=(automation_cost_per_km[-1], budget[-1]), xytext=(4, 9),
                                textcoords="offset points", ha="left", va="bottom", fontsize=LEGEND_FONT_SIZE)
            ax.axhline(0, color="#555555", linewidth=.7)
            ax.axvline(driver_cost_per_km, color="black", linewidth=1.2, linestyle=":")
            if mode == "L4":
                ax.annotate(f"Current driver costs\n{driver_cost_per_km:.2f} EUR/km",
                            xy=(driver_cost_per_km, .8), xycoords=("data", "axes fraction"), xytext=(5, 0),
                            textcoords="offset points", ha="left", va="center", fontsize=LEGEND_FONT_SIZE,
                            bbox=dict(facecolor="white", edgecolor="none", pad=2))
            ax.set_title(_transition_title(mode), fontsize=AXIS_LABEL_FONT_SIZE)
            ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
            ax.set_axisbelow(True)
            ax.grid(True, color="#D9D9D9", linewidth=0.8)
            ax.spines[["top", "right"]].set_visible(False)
        fig.supxlabel("Automation costs in EUR/km", fontsize=AXIS_LABEL_FONT_SIZE, y=.025)
        axes[0].set_ylabel("Investment budget in EUR", fontsize=AXIS_LABEL_FONT_SIZE)
        # Math text renders the minus sign, which cmr10 lacks.
        axes[0].yaxis.set_major_formatter(_axis_multiplier(9, lambda value, _: f"${value:g}$"))
        axes[1].yaxis.get_offset_text().set_visible(False)
        axes[0].set_xlim(0, automation_cost_per_km[-1])
        fig.tight_layout(pad=.65)
        fig.subplots_adjust(right=.88, wspace=.3)
        output_base = self.transition_plots_dir / "infrastructure_budget_by_break_even_time"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)


# Scenario event and map calculations





def _export_publication_figure(fig, output_base, export_format, dpi):
    """
    Save a figure in the requested publication formats.

    :param fig: Matplotlib figure to export.
    :param output_base: Base path whose suffix is replaced with the export format.
    :param export_format: png, pdf, or both.
    :param dpi: Resolution in dots per inch for the PNG export.
    """
    output_base.parent.mkdir(parents=True, exist_ok=True)
    if export_format in {"png", "both"}:
        fig.savefig(output_base.with_suffix(".png"), dpi=dpi)
    if export_format in {"pdf", "both"}:
        fig.savefig(output_base.with_suffix(".pdf"))


def _transition_scenarios(scenarios, mode):
    """Rows of one automation level at its fixed transition battery capacity and charging power."""
    settings = TRANSITION_SETTINGS[mode]
    return scenarios.loc[
        scenarios["automation_mode"].eq(mode)
        & scenarios["truck_battery_capacity_kwh"].eq(settings["truck_battery_capacity"])
        & scenarios["charging_power"].eq(settings["charging_power_kw"])
    ]


def _transition_title(mode):
    """Automation level header with its fixed battery capacity and charging power."""
    settings = TRANSITION_SETTINGS[mode]
    return (f"{mode}\n$\\mathit{{{settings['truck_battery_capacity']}\\ kWh,\\ "
            f"{settings['charging_power_kw']}\\ kW}}$")


def _extend_marginal_curve(midpoints, values, limits=(200, 1000)):
    midpoints = np.asarray(midpoints, dtype=float)
    values = np.asarray(values, dtype=float)
    if len(midpoints) == 1:
        return np.r_[limits[0], midpoints, limits[1]], np.repeat(values, 3)
    slopes = np.diff(values) / np.diff(midpoints)
    left = values[0] + slopes[0] * (limits[0] - midpoints[0])
    right = values[-1] + slopes[-1] * (limits[1] - midpoints[-1])
    return np.r_[limits[0], midpoints, limits[1]], np.r_[left, values, right]


def _marginal_battery_figure(operating, battery_capacity, boundaries, groups, fleet_midpoints, **layout):
    """Render both battery comparisons using the publication layout and supplied curve coordinates."""
    fig, ax = plt.subplots(figsize=DOUBLE_COLUMN_TALL_FIGURE_SIZE)
    handles, labels = _draw_marginal_battery(ax, operating, battery_capacity, boundaries, groups, fleet_midpoints,
                                             **layout)
    ax.legend(handles=handles, labels=labels, frameon=False,
              fontsize=LEGEND_FONT_SIZE, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.14))
    fig.subplots_adjust(left=.15, right=.95, bottom=.30, top=.94)
    return fig


# (mode, arrow capacity, text capacity, text alignment, text above the band)
MARGINAL_BATTERY_PRICE_CALLOUTS = [("L0", 300, 215, "left", True), ("L4", 560, 560, "center", False)]


def _draw_marginal_battery(ax, operating, battery_capacity, boundaries, groups, fleet_midpoints, *,
                           price_callouts=MARGINAL_BATTERY_PRICE_CALLOUTS, delay_callout=True,
                           label_fractions=(.48, .66, .9)):
    """Draw savings and battery cost curves on one axis and return the legend entries."""
    battery_cost_eur_per_kwh = BATTERY_COST_EUR_PER_KWH
    sensitivity_cost_eur_per_kwh = BATTERY_COST_SENSITIVITY_EUR_PER_KWH
    capacity_limits = (200, 1000)
    operating_lines = []
    for mode, color in [("L0", "blue_light"), ("L4", "blue_mid"), ("L5", "blue_dark")]:
        operating_lines.extend(ax.plot(*operating[mode], color=COLORS[color], linewidth=1.6,
                                       label=f"{mode} marginal OpEx savings", zorder=3))
    no_system_delay_line, = ax.plot(*operating["L0 without system delay"], color=COLORS["blue_light"],
                                    linewidth=1.6, linestyle="--", zorder=3)
    # Each battery cost range spans the current (solid) to the lower future (dotted) pack price.
    band_handles = []
    for name, shade in groups.items():
        high = boundaries[name, battery_cost_eur_per_kwh]
        low = boundaries[name, sensitivity_cost_eur_per_kwh]
        ax.plot(battery_capacity, high, color=shade, linewidth=1.4, zorder=1.5)
        ax.plot(battery_capacity, low, color=shade, linewidth=1.4, linestyle=":", zorder=1.5)
        fill_color = (*to_rgb(shade), .14)
        ax.fill_between(battery_capacity, low, high, facecolor=fill_color, linewidth=0, zorder=.8)
        band_handles.append(Patch(facecolor=fill_color, edgecolor=shade, linewidth=.8))
    ax.axhline(0, color="#B0B0B0", linewidth=.7)
    ax.set_xlabel("Initial battery capacity in kWh", fontsize=AXIS_LABEL_FONT_SIZE)
    ax.set_ylabel("Marginal OpEx savings and battery\ncosts in EUR/($\\mathrm{a}\\cdot\\mathrm{kWh}$)",
                  fontsize=AXIS_LABEL_FONT_SIZE)
    ax.yaxis.set_major_formatter(_axis_multiplier(6))
    ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
    ax.set_xticks(np.arange(200, 1001, 200))
    ax.set_xlim(*capacity_limits)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D9D9D9", linewidth=.7)
    ax.spines[["top", "right"]].set_visible(False)
    legend = (band_handles + [Patch(visible=False)] + operating_lines,
              [f"{name} marginal battery costs" for name in groups]
              + [""] + [line.get_label() for line in operating_lines])
    y_min, y_max = 0, 20
    y_ticks = np.arange(y_min, y_max + 1, 5)
    ax.set_yticks(y_ticks)
    ax.set_ylim(y_min, y_max)
    # Explain each range once: an arrow from the current to the future price, labelled beside the band.
    for name, x, text_x, ha, above in price_callouts:
        high = np.interp(x, battery_capacity, boundaries[name, battery_cost_eur_per_kwh])
        low = np.interp(x, battery_capacity, boundaries[name, sensitivity_cost_eur_per_kwh])
        ax.annotate("", xy=(x, low), xytext=(x, high), zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=groups[name], linewidth=.8,
                                    mutation_scale=8, shrinkA=0, shrinkB=0))
        ax.text(text_x, high + .4 if above else low - .4, f"{name} battery cost\nchange until 2030",
                ha=ha, va="bottom" if above else "top", multialignment="center", fontsize=9, zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    if delay_callout:
        # Anchor where the dashed curve reaches 12, leaving free space to its left in every variant.
        dashed_capacity, dashed_savings = no_system_delay_line.get_data()
        dashed_x = np.interp(12, dashed_savings[::-1], dashed_capacity[::-1])
        ax.annotate("L0 without\nsystem delay",
                    xy=(dashed_x, np.interp(dashed_x, *no_system_delay_line.get_data())),
                    xytext=(-25, 0), textcoords="offset points", ha="right", va="center", multialignment="center",
                    fontsize=LEGEND_FONT_SIZE, color="black", zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=2),
                    arrowprops=dict(arrowstyle="-", color="black", linewidth=0.65,
                                    connectionstyle="arc3,rad=0", shrinkA=3, shrinkB=0))
    for mode, line, fraction in zip(
        ["L0", "L4", "L5"], operating_lines, label_fractions,
    ):
        label_x = fleet_midpoints[0] + fraction * (fleet_midpoints[-1] - fleet_midpoints[0])
        label_y = np.interp(label_x, line.get_xdata(), line.get_ydata())
        text_y = label_y + .65
        if mode == "L5" and label_y > 3:
            # Keep the L5 label below its curve when the line runs through the battery cost bands.
            text_y = label_y - 1.6
        if mode == "L0":
            # Centre the label between the L0 curves with and without system delay.
            text_y = (label_y + np.interp(label_x, *no_system_delay_line.get_data())) / 2
        ax.annotate(mode, xy=(label_x, label_y),
                    xytext=(.03, .03) if mode == "L4" else (label_x, text_y),
                    textcoords="axes fraction" if mode == "L4" else "data",
                    ha="left" if mode == "L4" else "center", va="center" if mode == "L0" else "bottom",
                    color=line.get_color(), fontsize=10,
                    fontweight="bold", fontfamily="DejaVu Serif", usetex=False, zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))
    return legend


def _interval_cost_savings(points, value_columns, parameter_column="truck_battery_capacity_kwh"):
    """Signed cost reduction per parameter unit, indexed by interval midpoint."""
    points = points.sort_values(parameter_column)
    parameters = points[parameter_column].to_numpy(dtype=float)
    values = points[value_columns].to_numpy(dtype=float)
    if len(parameters) < 2:
        raise ValueError("Interval savings need at least two parameter values.")
    widths = np.diff(parameters)
    if not np.isfinite(parameters).all() or not np.isfinite(values).all() or np.any(widths <= 0):
        raise ValueError("Interval savings require finite values and distinct parameter values.")
    midpoints = parameters[:-1] + widths / 2
    savings = -np.diff(values, axis=0) / widths[:, None]
    return pd.DataFrame(savings,
                        index=pd.Index(midpoints, name=f"midpoint_{parameter_column}"), columns=value_columns)









class ScenarioPlotter:
    # Initialization, export, and shared readers

    """Produce diagnostic figures for a single scenario."""
    def __init__(self, scenario_id: str, export_format: str = "png") -> None:
        _configure_plot_style()
        export_format = export_format.lower()
        if export_format not in {"png", "pdf", "both"}:
            raise ValueError("export_format must be one of: 'png', 'pdf', 'both'.")
        self.export_format = export_format
        self.scenario_id = scenario_id
        self.base_scenario_id = _base_scenario_id(self.scenario_id)
        self.scenario_output_dir = Path(FLEET_SIMULATION_OUTPUT_DATA_DIR, self.scenario_id)
        self.scenario_output_dir.mkdir(parents=True, exist_ok=True)
        self.scenario_plots_dir = self.scenario_output_dir / "plots"
        self.scenario_plots_dir.mkdir(parents=True, exist_ok=True)
        self.scenario_energy_plots_dir = self.scenario_plots_dir
        self.scenario_operational_plots_dir = self.scenario_plots_dir
        self.scenario_infrastructure_plots_dir = self.scenario_plots_dir
        eval_results = pd.read_parquet(Path(FLEET_SIMULATION_OUTPUT_DATA_DIR, 'results', 'evaluation_results.parquet'))
        scenario_stats = pd.read_parquet(Path(FLEET_SIMULATION_OUTPUT_DATA_DIR, "results", "scenario_stats.parquet"))
        scenario_stats["scenario_id"] = scenario_stats["scenario_id"].astype(str)
        scenario_stats = scenario_stats.drop_duplicates(subset="scenario_id", keep="last").set_index("scenario_id")
        self.scenario_stats_row = scenario_stats.loc[self.base_scenario_id].copy()
        self.scenario_results = eval_results[eval_results["scenario_id"].astype(str) == str(self.scenario_id)].copy()
        self.scenario_data = _build_plot_scenario_data(self.scenario_id, scenario_stats, eval_results)
        self.color_scheme = COLORS

    def _save_publication_figure(self, fig: plt.Figure, output_base: Path) -> None:
        if self.export_format in {"png", "both"}:
            fig.savefig(output_base.with_suffix(".png"), dpi=PUBLICATION_DPI)
        if self.export_format in {"pdf", "both"}:
            fig.savefig(output_base.with_suffix(".pdf"))

    def _read_scenario_output_table(self, stem: str) -> pd.DataFrame:
        return pd.read_parquet(self.scenario_output_dir / f"{stem}.parquet")

    def _get_hub_locations_and_outline(self) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
        return _load_hub_locations_and_outline(self.scenario_data.network_data.paths)

    def _get_hub_edge_geometries_and_outline(self) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
        return _load_hub_edge_geometries_and_outline(self.scenario_data.network_data.paths)

    # Operational and infrastructure maps

    def plot_edge_usage_map(self) -> None:
        edge_gdf, germany_outline = self._get_hub_edge_geometries_and_outline()
        edge_usage = self._read_scenario_output_table("edge_usage")
        edge_usage["edge_key"] = edge_usage.apply(
            lambda row: tuple(sorted((str(row["from_osm_id"]), str(row["to_osm_id"])))),
            axis=1,
        )
        undirected_usage = (
            edge_usage
            .groupby("edge_key", as_index=False)["usage_count"]
            .sum()
        )
        edge_gdf = edge_gdf.merge(undirected_usage, on="edge_key", how="left")
        edge_gdf["usage_count"] = edge_gdf["usage_count"].fillna(0)
        used_edges = edge_gdf[edge_gdf["usage_count"] > 0].copy()

        bounds = germany_outline.total_bounds
        map_width = bounds[2] - bounds[0]
        map_height = bounds[3] - bounds[1]

        fig, ax = plt.subplots(figsize=DOUBLE_COLUMN_PORTRAIT_FIGURE_SIZE)
        germany_outline.plot(ax=ax, color="#F2F2F2", edgecolor="none", zorder=0)
        germany_outline.boundary.plot(ax=ax, color="#555555", linewidth=0.7, zorder=1)
        edge_gdf.plot(ax=ax, color="#D7DDE5", linewidth=0.25, alpha=0.65, zorder=2)

        if not used_edges.empty:
            max_usage = max(float(used_edges["usage_count"].max()), 1.0)
            used_edges["line_width"] = 0.6 + 4.0 * np.sqrt(used_edges["usage_count"] / max_usage)
            used_edges.plot(
                ax=ax,
                column="usage_count",
                cmap="Blues",
                linewidth=used_edges["line_width"],
                alpha=0.95,
                zorder=3,
                legend=False,
            )
            norm = plt.Normalize(vmin=used_edges["usage_count"].min(), vmax=max_usage)
            scalar_mappable = plt.cm.ScalarMappable(norm=norm, cmap="Blues")
            scalar_mappable.set_array([])
            colorbar = fig.colorbar(scalar_mappable, ax=ax, fraction=0.028, pad=0.02)
            colorbar.set_label("Edge usage in traversals", fontsize=AXIS_LABEL_FONT_SIZE)
            colorbar.ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE)

        margin_x = map_width * 0.04
        margin_y = map_height * 0.04
        ax.set_xlim(bounds[0] - margin_x, bounds[2] + margin_x)
        ax.set_ylim(bounds[1] - margin_y, bounds[3] + margin_y)
        ax.set_aspect("equal")
        ax.set_axis_off()
        fig.tight_layout()

        output_base = self.scenario_operational_plots_dir / "edge_usage_map"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def plot_assigned_chargers_map(self) -> None:
        hub_locations, germany_outline = self._get_hub_locations_and_outline()
        hub_stats = self._read_scenario_output_table("hub_stats")
        hub_chargers = (
            hub_locations.drop(columns="geometry")
            .merge(hub_stats[["hub_id", "available_chargers"]], on="hub_id", how="left")
            .fillna({"available_chargers": 0})
        )
        hub_gdf = gpd.GeoDataFrame(
            hub_chargers,
            geometry=gpd.points_from_xy(hub_chargers["x"], hub_chargers["y"]),
            crs="EPSG:4326",
        ).to_crs("EPSG:3035")

        bounds = germany_outline.total_bounds
        map_width = bounds[2] - bounds[0]
        map_height = bounds[3] - bounds[1]
        max_radius = min(map_width, map_height) * 0.035
        max_chargers = max(float(hub_gdf["available_chargers"].max()), 1.0)

        fig, ax = plt.subplots(figsize=DOUBLE_COLUMN_PORTRAIT_FIGURE_SIZE)
        germany_outline.plot(ax=ax, color="#F2F2F2", edgecolor="none", zorder=0)
        germany_outline.boundary.plot(ax=ax, color="#555555", linewidth=0.7, zorder=1)
        ax.set_aspect("equal")
        ax.set_axis_off()

        active_hubs = hub_gdf[hub_gdf["available_chargers"] > 0].copy()
        for _, row in active_hubs.iterrows():
            radius = max_radius * np.sqrt(float(row["available_chargers"]) / max_chargers)
            ax.scatter(
                row.geometry.x,
                row.geometry.y,
                s=(radius / 1000) ** 2,
                color=self.color_scheme["blue_dark"],
                alpha=0.72,
                edgecolors="white",
                linewidths=0.25,
                zorder=3,
            )

        margin_x = map_width * 0.04
        margin_y = map_height * 0.04
        ax.set_xlim(bounds[0] - margin_x, bounds[2] + margin_x)
        ax.set_ylim(bounds[1] - margin_y, bounds[3] + margin_y)

        legend_values = [max_chargers * factor for factor in [0.25, 0.5, 1.0]]
        legend_handles = [
            ax.scatter(
                [],
                [],
                s=((max_radius * np.sqrt(value / max_chargers)) / 1000) ** 2,
                color=self.color_scheme["blue_dark"],
                alpha=0.72,
                edgecolors="white",
                linewidths=0.25,
                label=f"{value:.0f}",
            )
            for value in legend_values
        ]
        ax.legend(
            handles=legend_handles,
            title="Chargers",
            title_fontsize=LEGEND_FONT_SIZE,
            frameon=False,
            fontsize=LEGEND_FONT_SIZE,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.08),
            ncol=3,
        )
        fig.tight_layout()
        fig.subplots_adjust(bottom=0.13)

        output_base = self.scenario_infrastructure_plots_dir / "assigned_chargers_map"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def plot_energy_bubble_map(self) -> None:
        hub_locations, germany_outline = self._get_hub_locations_and_outline()
        hub_stats = self._read_scenario_output_table("hub_stats")
        energy_provision = self._read_scenario_output_table("energy_provision")
        energy_by_hub = (
            energy_provision
            .groupby("hub_id", as_index=False)
            .agg(
                energy_demand_mwh=("energy_charged_kwh", lambda values: values.sum() / 1000),
                peak_load_mw=("power_kw", lambda values: values.max() / 1000),
            )
        )
        hub_energy = (
            hub_locations.drop(columns="geometry")
            .merge(hub_stats[["hub_id", "available_chargers"]], on="hub_id", how="left")
            .merge(energy_by_hub, on="hub_id", how="left")
            .fillna({"available_chargers": 0, "energy_demand_mwh": 0, "peak_load_mw": 0})
        )
        hub_energy["installed_power_mw"] = hub_energy["available_chargers"] * self.scenario_data.charging_power / 1000

        hub_gdf = gpd.GeoDataFrame(
            hub_energy,
            geometry=gpd.points_from_xy(hub_energy["x"], hub_energy["y"]),
            crs="EPSG:4326",
        ).to_crs("EPSG:3035")

        metric_config = [
            ("installed_power_mw", "Installed power", self.color_scheme["blue_light"], 90, 210, "MW"),
            ("energy_demand_mwh", "Energy demand", self.color_scheme["orange"], 210, 330, "MWh"),
            ("peak_load_mw", "Peak load", self.color_scheme["blue_dark"], 330, 450, "MW"),
        ]
        max_values = {
            metric_col: max(float(hub_gdf[metric_col].max()), 1.0)
            for metric_col, _, _, _, _, _ in metric_config
        }
        power_scale_max = max(max_values["installed_power_mw"], max_values["peak_load_mw"])
        max_values["installed_power_mw"] = power_scale_max
        max_values["peak_load_mw"] = power_scale_max

        bounds = germany_outline.total_bounds
        map_width = bounds[2] - bounds[0]
        map_height = bounds[3] - bounds[1]
        max_radius = min(map_width, map_height) * 0.04

        fig, ax = plt.subplots(figsize=DOUBLE_COLUMN_PORTRAIT_FIGURE_SIZE)
        germany_outline.plot(ax=ax, color="#F2F2F2", edgecolor="none", zorder=0)
        germany_outline.boundary.plot(ax=ax, color="#555555", linewidth=0.7, zorder=1)
        ax.set_aspect("equal")
        ax.set_axis_off()

        for _, row in hub_gdf.iterrows():
            center = (row.geometry.x, row.geometry.y)
            for metric_col, _, color, theta1, theta2, _ in metric_config:
                value = float(row[metric_col])
                if value <= 0:
                    continue
                radius = max_radius * np.sqrt(value / max_values[metric_col])
                wedge = Wedge(
                    center,
                    radius,
                    theta1,
                    theta2,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=0.15,
                    alpha=0.78,
                    zorder=3,
                )
                ax.add_patch(wedge)

        margin_x = map_width * 0.04
        margin_y = map_height * 0.04
        ax.set_xlim(bounds[0] - margin_x, bounds[2] + margin_x)
        ax.set_ylim(bounds[1] - margin_y, bounds[3] + margin_y)

        legend_handles = [
            Patch(
                facecolor=color,
                edgecolor="white",
                label=f"{label} (max {max_values[metric_col]:.0f} {unit})",
                alpha=0.78,
            )
            for metric_col, label, color, _, _, unit in metric_config
        ]
        ax.legend(
            handles=legend_handles,
            frameon=False,
            fontsize=LEGEND_FONT_SIZE,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.08),
            ncol=1,
        )
        fig.tight_layout()
        fig.subplots_adjust(bottom=0.13)

        output_base = self.scenario_energy_plots_dir / "energy_bubble_map"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    # Market and energy plots

    def _query_smard_timeseries(
            self,
            filter_id: str,
            start_ts: pd.Timestamp,
            end_ts: pd.Timestamp,
            region: str = "DE",
            resolution: str = "hour",
    ) -> pd.Series:
        index_url = f"https://www.smard.de/app/chart_data/{filter_id}/{region}/index_{resolution}.json"
        try:
            index_response = requests.get(index_url, timeout=30)
            index_response.raise_for_status()
        except requests.RequestException:
            return pd.Series(dtype=float)
        timestamps = sorted(index_response.json().get("timestamps", []))
        if not timestamps:
            return pd.Series(dtype=float)

        start_ms = int(start_ts.timestamp() * 1000)
        end_ms = int(end_ts.timestamp() * 1000)
        candidate_timestamps = [
            timestamp for timestamp in timestamps
            if start_ms - 14 * 24 * 60 * 60 * 1000 <= timestamp <= end_ms
        ]
        previous_timestamps = [timestamp for timestamp in timestamps if timestamp <= start_ms]
        if previous_timestamps:
            candidate_timestamps.append(previous_timestamps[-1])
        candidate_timestamps = sorted(set(candidate_timestamps))

        frames = []
        for timestamp in candidate_timestamps:
            data_url = (
                f"https://www.smard.de/app/chart_data/{filter_id}/{region}/"
                f"{filter_id}_{region}_{resolution}_{timestamp}.json"
            )
            try:
                data_response = requests.get(data_url, timeout=30)
                if data_response.status_code == 404:
                    continue
                data_response.raise_for_status()
            except requests.RequestException:
                continue
            values = data_response.json().get("series", [])
            if not values:
                continue
            series_df = pd.DataFrame(values, columns=["timestamp_ms", "value"])
            frames.append(series_df)

        if not frames:
            return pd.Series(dtype=float)

        data = pd.concat(frames, ignore_index=True).drop_duplicates("timestamp_ms")
        data["timestamp"] = pd.to_datetime(data["timestamp_ms"], unit="ms", utc=True).dt.tz_convert("Europe/Berlin")
        data["value"] = pd.to_numeric(data["value"], errors="coerce")
        data = data[(data["timestamp"] >= start_ts) & (data["timestamp"] <= end_ts)]
        data = data.dropna(subset=["value"]).sort_values("timestamp")
        return data.set_index("timestamp")["value"]

    def _query_smard_germany_market_data(
            self,
            start_ts: pd.Timestamp,
            end_ts: pd.Timestamp,
    ) -> pd.DataFrame:
        # SMARD chart-data filter assumptions, based on the documented market-data API:
        # region DE is Germany; resolution hour is hourly data; values are plotted as MW.
        # Renewable generation is approximated as the sum of biomass, wind offshore, wind onshore,
        # photovoltaic, hydro power, and other renewables. Pumped storage is excluded because it is
        # storage/generation from previously stored energy, not primary renewable generation.
        renewable_filters = {
            "biomass": "4066",
            "wind_offshore": "1225",
            "wind_onshore": "4067",
            "photovoltaic": "4068",
            "hydro": "1226",
            "other_renewables": "1228",
        }
        optional_filters = {
            "germany_grid_load_mw": "410",
        }
        # I did not find public SMARD chart-data filters for stationary battery storage charging
        # or renewable curtailment in the documented filter list. The query structure below keeps
        # the plot extensible if such filter IDs become available later.
        unavailable_filters: dict[str, str] = {}

        data = pd.DataFrame(index=pd.date_range(start_ts, end_ts, freq="h", inclusive="left"))
        renewable_components = []
        for column, filter_id in renewable_filters.items():
            series = self._query_smard_timeseries(filter_id, start_ts, end_ts)
            if not series.empty:
                data[f"{column}_mw"] = series
                renewable_components.append(f"{column}_mw")
        if renewable_components:
            data["renewables_generation_mw"] = data[renewable_components].sum(axis=1, min_count=1)

        for column, filter_id in {**optional_filters, **unavailable_filters}.items():
            series = self._query_smard_timeseries(filter_id, start_ts, end_ts)
            if not series.empty:
                data[column] = series

        return data

    def plot_market_energy_timeseries(self) -> None:
        energy_provision = self._read_scenario_output_table("energy_provision")
        energy_storage = self._read_scenario_output_table("energy_storage")
        energy_provision["timestamp"] = pd.to_datetime(energy_provision["timestamp"])
        energy_storage["timestamp"] = pd.to_datetime(energy_storage["timestamp"])

        timezone = "Europe/Berlin"
        start_raw = pd.Timestamp(self.scenario_data.start_date)
        end_raw = pd.Timestamp(self.scenario_data.end_date)
        start_ts = start_raw.tz_localize(timezone) if start_raw.tzinfo is None else start_raw.tz_convert(timezone)
        end_ts = end_raw.tz_localize(timezone) if end_raw.tzinfo is None else end_raw.tz_convert(timezone)
        market_data = self._query_smard_germany_market_data(start_ts, end_ts)
        hourly_index = pd.date_range(start_ts, end_ts, freq="h", inclusive="left")

        system_demand = (
            energy_provision
            .groupby("timestamp")["power_kw"]
            .sum()
            .resample("h")
            .mean()
            / 1000
        )
        system_demand.index = system_demand.index.tz_localize(timezone)
        system_demand = system_demand.reindex(hourly_index, fill_value=0)
        storage_capacity = (
            energy_storage
            .groupby("timestamp")["storage_capacity_all_vehicles"]
            .sum()
            .resample("h")
            .mean()
            / 1000
        )
        storage_capacity.index = storage_capacity.index.tz_localize(timezone)
        storage_capacity = storage_capacity.reindex(hourly_index, fill_value=0)

        plot_df = pd.DataFrame(index=hourly_index)
        plot_df["renewables_generation_mw"] = market_data.get("renewables_generation_mw")
        plot_df["germany_consumption_mw"] = market_data.get("germany_grid_load_mw")
        plot_df["fleet_demand_mw"] = system_demand
        plot_df["available_storage_mwh"] = storage_capacity
        plot_df = plot_df.sort_index()

        fig, axes = plt.subplots(2, 1, figsize=DOUBLE_COLUMN_STACKED_FIGURE_SIZE, sharex=True, height_ratios=[2.0, 1.0])
        demand_ax, storage_ax = axes
        renewables = plot_df["renewables_generation_mw"]
        germany_consumption = plot_df["germany_consumption_mw"]
        fleet_demand = plot_df["fleet_demand_mw"]
        if germany_consumption.notna().any():
            germany_stack = germany_consumption.fillna(0)
            fleet_stack = fleet_demand.fillna(0)
            demand_ax.stackplot(
                plot_df.index,
                germany_stack,
                fleet_stack,
                colors=["#D7DDE5", self.color_scheme["blue_light"]],
                alpha=0.72,
                labels=["German consumption", "Fleet demand"],
            )
            demand_ax.plot(
                plot_df.index,
                germany_consumption,
                color=self.color_scheme["blue_mid"],
                linewidth=1.2,
                label="German consumption",
            )
            demand_ax.plot(
                plot_df.index,
                fleet_demand,
                color=self.color_scheme["blue_dark"],
                linewidth=1.4,
                label="Fleet demand",
            )
            demand_ax.plot(
                plot_df.index,
                germany_stack + fleet_stack,
                color=self.color_scheme["black"],
                linewidth=1.0,
                linestyle="--",
                label="German consumption + fleet demand",
            )
        else:
            demand_ax.plot(
                plot_df.index,
                fleet_demand,
                color=self.color_scheme["blue_dark"],
                linewidth=1.6,
                label="Fleet demand",
            )
            demand_ax.text(
                0.5,
                0.5,
                "SMARD German consumption data unavailable",
                transform=demand_ax.transAxes,
                ha="center",
                va="center",
                fontsize=9,
                color=self.color_scheme["black"],
            )

        if renewables.notna().any():
            demand_ax.plot(
                plot_df.index,
                renewables,
                color=self.color_scheme["green"],
                linewidth=1.8,
                label="Renewable generation",
            )
        else:
            demand_ax.text(
                0.5,
                0.36,
                "SMARD renewables data unavailable",
                transform=demand_ax.transAxes,
                ha="center",
                va="center",
                fontsize=9,
                color=self.color_scheme["black"],
            )
        demand_ax.set_ylabel("Power\nin MW", fontsize=AXIS_LABEL_FONT_SIZE)
        handles, labels = demand_ax.get_legend_handles_labels()
        legend = dict(zip(labels, handles))
        demand_ax.legend(
            legend.values(),
            legend.keys(),
            frameon=False,
            ncol=3,
            fontsize=LEGEND_FONT_SIZE,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.12),
        )

        storage_ax.plot(
            plot_df.index,
            plot_df["available_storage_mwh"],
            color=self.color_scheme["orange"],
            linewidth=1.6,
        )
        storage_ax.set_ylabel("Storage\nin MWh", fontsize=AXIS_LABEL_FONT_SIZE)
        storage_ax.set_xlabel("Simulation date", fontsize=AXIS_LABEL_FONT_SIZE, labelpad=6)

        for plot_ax in axes:
            plot_ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
            plot_ax.set_ylim(bottom=0)
            plot_ax.grid(True, color="#D9D9D9", linewidth=0.8)
            plot_ax.spines["top"].set_visible(False)
            plot_ax.spines["right"].set_visible(False)

        fig.autofmt_xdate(rotation=30, ha="right")
        fig.tight_layout()
        fig.subplots_adjust(left=0.10, right=0.98, bottom=0.14, top=0.95, hspace=0.42)

        output_base = self.scenario_energy_plots_dir / "market_energy_timeseries"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def plot_storage_bubble_map(self) -> None:
        hub_locations, germany_outline = self._get_hub_locations_and_outline()
        energy_storage = self._read_scenario_output_table("energy_storage")
        energy_storage["timestamp"] = pd.to_datetime(energy_storage["timestamp"])
        energy_storage = energy_storage.sort_values(["hub_id", "timestamp"]).copy()
        energy_storage["next_ts"] = (
            energy_storage.groupby("hub_id")["timestamp"].shift(-1).fillna(self.scenario_data.end_date)
        )
        energy_storage["duration_s"] = (
            energy_storage["next_ts"] - energy_storage["timestamp"]
        ).dt.total_seconds().clip(lower=0)
        energy_storage["storage_capacity_unconnected_vehicles"] = (
            energy_storage["storage_capacity_all_vehicles"]
            - energy_storage["storage_capacity_connected_vehicles"]
        ).clip(lower=0)

        storage_cols = [
            "storage_capacity_connected_vehicles",
            "storage_capacity_unconnected_vehicles",
        ]
        weighted_storage = energy_storage[storage_cols].multiply(energy_storage["duration_s"], axis=0)
        average_storage = (
            weighted_storage
            .groupby(energy_storage["hub_id"])
            .sum()
            .div(energy_storage.groupby("hub_id")["duration_s"].sum(), axis=0)
            .reset_index()
            .rename(
                columns={
                    "storage_capacity_connected_vehicles": "connected_storage_mwh",
                    "storage_capacity_unconnected_vehicles": "unconnected_storage_mwh",
                }
            )
        )
        average_storage[["connected_storage_mwh", "unconnected_storage_mwh"]] /= 1000
        hub_storage = (
            hub_locations.drop(columns="geometry")
            .merge(average_storage, on="hub_id", how="left")
            .fillna({"connected_storage_mwh": 0, "unconnected_storage_mwh": 0})
        )
        hub_gdf = gpd.GeoDataFrame(
            hub_storage,
            geometry=gpd.points_from_xy(hub_storage["x"], hub_storage["y"]),
            crs="EPSG:4326",
        ).to_crs("EPSG:3035")

        metric_config = [
            ("connected_storage_mwh", "Connected storage", self.color_scheme["blue_dark"], 90, 270),
            ("unconnected_storage_mwh", "Unconnected storage", self.color_scheme["blue_light"], 270, 450),
        ]
        max_storage_mwh = max(
            float(hub_gdf[["connected_storage_mwh", "unconnected_storage_mwh"]].max().max()),
            1.0,
        )
        bounds = germany_outline.total_bounds
        map_width = bounds[2] - bounds[0]
        map_height = bounds[3] - bounds[1]
        max_radius = min(map_width, map_height) * 0.025

        fig, ax = plt.subplots(figsize=DOUBLE_COLUMN_PORTRAIT_FIGURE_SIZE)
        germany_outline.plot(ax=ax, color="#F2F2F2", edgecolor="none", zorder=0)
        germany_outline.boundary.plot(ax=ax, color="#555555", linewidth=0.7, zorder=1)
        ax.set_aspect("equal")
        ax.set_axis_off()

        for _, row in hub_gdf.iterrows():
            center = (row.geometry.x, row.geometry.y)
            for metric_col, _, color, theta1, theta2 in metric_config:
                value = float(row[metric_col])
                if value <= 0:
                    continue
                radius = max_radius * np.sqrt(value / max_storage_mwh)
                wedge = Wedge(
                    center,
                    radius,
                    theta1,
                    theta2,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=0.15,
                    alpha=0.78,
                    zorder=3,
                )
                ax.add_patch(wedge)

        margin_x = map_width * 0.04
        margin_y = map_height * 0.04
        ax.set_xlim(bounds[0] - margin_x, bounds[2] + margin_x)
        ax.set_ylim(bounds[1] - margin_y, bounds[3] + margin_y)

        legend_handles = [
            Patch(
                facecolor=color,
                edgecolor="white",
                label=f"{label} (max {max_storage_mwh:.0f} MWh)",
                alpha=0.78,
            )
            for _, label, color, _, _ in metric_config
        ]
        ax.legend(
            handles=legend_handles,
            frameon=False,
            fontsize=LEGEND_FONT_SIZE,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.08),
            ncol=1,
        )
        fig.tight_layout()
        fig.subplots_adjust(bottom=0.13)

        output_base = self.scenario_energy_plots_dir / "storage_bubble_map"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    def plot_charge_point_utilization_map(self) -> None:
        hub_locations, germany_outline = self._get_hub_locations_and_outline()
        hub_stats = self._read_scenario_output_table("hub_stats")
        hub_stats["charge_point_utilization"] = np.divide(
            hub_stats["avg_chargers_in_use"],
            hub_stats["available_chargers"],
            out=np.zeros(len(hub_stats), dtype=float),
            where=hub_stats["available_chargers"].to_numpy() > 0,
        ).clip(0, 1)
        hub_utilization = (
            hub_locations.drop(columns="geometry")
            .merge(hub_stats[["hub_id", "charge_point_utilization"]], on="hub_id", how="inner")
        )
        hub_gdf = gpd.GeoDataFrame(
            hub_utilization,
            geometry=gpd.points_from_xy(hub_utilization["x"], hub_utilization["y"]),
            crs="EPSG:4326",
        ).to_crs("EPSG:3035")

        bounds = germany_outline.total_bounds
        map_width = bounds[2] - bounds[0]
        map_height = bounds[3] - bounds[1]
        radius = min(map_width, map_height) * 0.02

        fig, ax = plt.subplots(figsize=DOUBLE_COLUMN_PORTRAIT_FIGURE_SIZE)
        germany_outline.plot(ax=ax, color="#F2F2F2", edgecolor="none", zorder=0)
        germany_outline.boundary.plot(ax=ax, color="#555555", linewidth=0.7, zorder=1)
        ax.set_aspect("equal")
        ax.set_axis_off()

        for _, row in hub_gdf.iterrows():
            center = (row.geometry.x, row.geometry.y)
            utilization = float(row["charge_point_utilization"])
            base_circle = Wedge(
                center,
                radius,
                0,
                360,
                facecolor="#E6E6E6",
                edgecolor="white",
                linewidth=0.25,
                alpha=0.9,
                zorder=3,
            )
            ax.add_patch(base_circle)
            if utilization > 0:
                filled_sector = Wedge(
                    center,
                    radius,
                    90,
                    90 + utilization * 360,
                    facecolor=self.color_scheme["blue_dark"],
                    edgecolor="white",
                    linewidth=0.15,
                    alpha=0.9,
                    zorder=4,
                )
                ax.add_patch(filled_sector)

        margin_x = map_width * 0.04
        margin_y = map_height * 0.04
        ax.set_xlim(bounds[0] - margin_x, bounds[2] + margin_x)
        ax.set_ylim(bounds[1] - margin_y, bounds[3] + margin_y)

        mean_utilization = hub_stats["charge_point_utilization"].mean() * 100
        legend_handles = [
            Patch(facecolor=self.color_scheme["blue_dark"], edgecolor="white", label="Utilized share"),
            Patch(facecolor="#E6E6E6", edgecolor="white", label="Unused share"),
        ]
        ax.legend(
            handles=legend_handles,
            title=f"Mean utilization: {mean_utilization:.1f}%",
            title_fontsize=LEGEND_FONT_SIZE,
            frameon=False,
            fontsize=LEGEND_FONT_SIZE,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.08),
            ncol=2,
        )
        fig.tight_layout()
        fig.subplots_adjust(bottom=0.13)

        output_base = self.scenario_energy_plots_dir / "charge_point_utilization_map"
        self._save_publication_figure(fig, output_base)
        plt.close(fig)

    # Vehicle usage

    def plot_vehicle_usage(self):
        if self.scenario_data.scenario_type != "hub":
            pass
        else:
            share_cols = [col for col in self.scenario_results.columns if col.startswith("share_") and col.endswith("_time_h2h")]
            if not share_cols:
                raise ValueError("No 'share_*_time_h2h' columns found in evaluation results.")

            row = self.scenario_results.iloc[0]
            values = pd.to_numeric(row[share_cols], errors="coerce").fillna(0.0)

            labels = [
                col.replace("share_", "").replace("_time_h2h", "").replace("_", " ").title()
                for col in share_cols
            ]

            usage_color_map = {
                "idle": self.color_scheme["orange"],
                "charging": self.color_scheme["green"],
                "operation": self.color_scheme["blue_dark"],
                "relocation": self.color_scheme["blue_mid"],
            }
            colors = []
            for col in share_cols:
                usage_key = col.replace("share_", "").replace("_time_h2h", "")
                colors.append(usage_color_map.get(usage_key, self.color_scheme["blue_light"]))

            fig, ax = plt.subplots(figsize=DOUBLE_COLUMN_STACKED_FIGURE_SIZE)
            wedges, _ = ax.pie(
                values,
                labels=None,
                colors=colors,
                startangle=90,
                counterclock=False,
                wedgeprops={"linewidth": 1, "edgecolor": "white"},
            )

            total = float(values.sum())
            right_points = []
            left_points = []
            for wedge, value in zip(wedges, values):
                if total <= 0:
                    continue
                pct = 100.0 * float(value) / total
                if pct <= 0:
                    continue

                ang = (wedge.theta2 + wedge.theta1) / 2.0
                x = np.cos(np.deg2rad(ang))
                y = np.sin(np.deg2rad(ang))
                point = {"x": x, "y": y, "pct": pct}
                if x >= 0:
                    right_points.append(point)
                else:
                    left_points.append(point)

            def _spread(points: list[dict], min_gap: float = 0.12, y_min: float = -1.1, y_max: float = 0.92) -> list[dict]:
                if not points:
                    return points
                points = sorted(points, key=lambda p: p["y"])
                points[0]["y_text"] = max(points[0]["y"], y_min)
                for idx in range(1, len(points)):
                    points[idx]["y_text"] = max(points[idx]["y"], points[idx - 1]["y_text"] + min_gap)
                overflow = points[-1]["y_text"] - y_max
                if overflow > 0:
                    for p in points:
                        p["y_text"] -= overflow
                for idx in range(len(points) - 2, -1, -1):
                    points[idx]["y_text"] = min(points[idx]["y_text"], points[idx + 1]["y_text"] - min_gap)
                return points

            right_points = _spread(right_points)
            left_points = _spread(left_points)

            for point in right_points + left_points:
                x = point["x"]
                y = point["y"]
                pct = point["pct"]
                y_text = point["y_text"]
                side = 1 if x >= 0 else -1
                x_elbow = 1.12 * side
                x_line_end = 1.34 * side
                text_gap = 0.06
                x_text = x_line_end + (text_gap * side)

                # Leader line: diagonal from wedge to elbow, then fixed-length horizontal segment.
                ax.plot([x, x_elbow], [y, y_text], color="black", lw=1)
                ax.plot([x_elbow, x_line_end], [y_text, y_text], color="black", lw=1)
                ax.text(
                    x_text,
                    y_text,
                    f"{pct:.1f}%",
                    ha="left" if side > 0 else "right",
                    va="center",
                    fontsize=14,
                )

            legend = ax.legend(
                wedges,
                labels,
                title="Usage Type",
                loc="lower left",
                bbox_to_anchor=(-0.02, -0.2),
                frameon=False,
                fontsize=LEGEND_FONT_SIZE,
                title_fontsize=LEGEND_FONT_SIZE,
            )
            legend.get_title().set_fontweight("bold")
            legend.get_title().set_ha("left")
            legend._legend_box.align = "left"
            ax.axis("equal")
            fig.subplots_adjust(bottom=0.22, top=0.86)
            fig.tight_layout()

            output_base = self.scenario_operational_plots_dir / "vehicle_usage_h2h_pie_chart"
            self._save_publication_figure(fig, output_base)
            plt.close(fig)
        return
