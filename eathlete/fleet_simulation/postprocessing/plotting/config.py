# Shared rendering defaults.
"""Colors, typography, and figure dimensions for simulation plots."""

PLOT_FONT_FAMILY = "cmr10"
PUBLICATION_DPI = 500

# Manual publication adjustments applied after automatic grid-utilization labeling.
GRID_UTILIZATION_LABEL_POSITIONS = {
    "L5: 1000 kWh": {"x": 1.3},
    "L5: 600 kWh": {"dx": -0.3},
    "L5: 400 kWh": {"at_network_capacity": True},
    "L0: 400 kWh battery\n200 kW charging": {"dy": -3.0},
}

# Standard description size for axes, shared figure axes, and colorbars.
AXIS_LABEL_FONT_SIZE = 12
TICK_LABEL_FONT_SIZE = 10
LEGEND_FONT_SIZE = 10

# Elsevier artwork target widths at final publication size:
# https://www.elsevier.com/about/policies-and-standards/author/artwork-and-media-instructions/artwork-sizing
# eTransportation's author guide was inaccessible when checked (2026-11-15);
# journal-specific exceptions have not been verified. Heights below are project
# layout defaults, not publisher requirements; Elsevier specifies no fixed ratio.
MM_PER_INCH = 25.4
SINGLE_COLUMN_WIDTH_MM = 90
DOUBLE_COLUMN_WIDTH_MM = 190
SINGLE_COLUMN_WIDTH_IN = SINGLE_COLUMN_WIDTH_MM / MM_PER_INCH
DOUBLE_COLUMN_WIDTH_IN = DOUBLE_COLUMN_WIDTH_MM / MM_PER_INCH

SINGLE_COLUMN_FIGURE_SIZE = (SINGLE_COLUMN_WIDTH_IN, 75 / MM_PER_INCH)
SINGLE_COLUMN_TALL_FIGURE_SIZE = (SINGLE_COLUMN_WIDTH_IN, 95 / MM_PER_INCH)
DOUBLE_COLUMN_FIGURE_SIZE = (DOUBLE_COLUMN_WIDTH_IN, 122 / MM_PER_INCH)
DOUBLE_COLUMN_TALL_FIGURE_SIZE = (DOUBLE_COLUMN_WIDTH_IN, 132 / MM_PER_INCH)
DOUBLE_COLUMN_COMPACT_FIGURE_SIZE = (DOUBLE_COLUMN_WIDTH_IN, 81 / MM_PER_INCH)
DOUBLE_COLUMN_STACKED_FIGURE_SIZE = (DOUBLE_COLUMN_WIDTH_IN, 173 / MM_PER_INCH)
DOUBLE_COLUMN_PORTRAIT_FIGURE_SIZE = (DOUBLE_COLUMN_WIDTH_IN, 208 / MM_PER_INCH)
DOUBLE_COLUMN_TALL_MAP_FIGURE_SIZE = (DOUBLE_COLUMN_WIDTH_IN, 229 / MM_PER_INCH)
DOUBLE_COLUMN_PAIRED_MAP_FIGURE_SIZE = (DOUBLE_COLUMN_WIDTH_IN, 139 / MM_PER_INCH)

# TUM-like palette from the provided scheme.
COLORS = {
    "blue_primary": "#0065BD",
    "blue_dark": "#005293",
    "blue_light": "#98C6EA",
    "blue_mid": "#64A0C8",
    "orange": "#E37222",
    "green": "#A2AD00",
    "gray_dark": "#4D4D4D",
    "black": "#000000",
}

# Battery investment for the marginal battery cost curves: price per kWh of pack
# capacity, annualized linearly over the lifetime (no interest, no residual value).
BATTERY_COST_EUR_PER_KWH = 126.0
BATTERY_COST_SENSITIVITY_EUR_PER_KWH = 90.5
BATTERY_LIFETIME_YEARS = 6

# Supplementary system-analysis plots, matching the publication output layout.
ADDITIONAL_SYSTEM_ANALYSIS_PLOTS = frozenset({
    "available_storage_capacity_by_battery_capacity",
    "available_storage_capacity_by_charging_power",
    "distance_types_by_route_length",
    "h2h_usage_time_by_battery_capacity",
    "h2h_usage_time_by_charging_power",
    "hours_by_battery_capacity",
    "hub_arrivals",
    "l4_avg_h2h_mileage_heatmap",
    "order_shortest_route_length_distribution",
    "parking_trailers_by_battery_capacity",
    "parking_trailers_by_charging_power",
    "relocation_matching_map",
})
