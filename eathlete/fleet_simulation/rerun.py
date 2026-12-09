"""Normalize fleet simulation rerun modes and determine their scope."""

SCENARIO_RERUN_MODES = {"scenarios", "all"}
NETWORK_RERUN_MODES = {"all"}
ORDER_RERUN_MODES = {"orders", "traffic_flow"}
EVALUATION_RERUN_MODES = {"evaluation"}
PLOTTING_RERUN_MODES = {"plotting"}
RERUN_MODES = SCENARIO_RERUN_MODES | NETWORK_RERUN_MODES | ORDER_RERUN_MODES | EVALUATION_RERUN_MODES | PLOTTING_RERUN_MODES


def normalize_rerun(rerun: str | None) -> str | None:
    if rerun is None:
        return None

    normalized = rerun.strip().lower()
    if normalized in {"", "none"}:
        return None
    if normalized in RERUN_MODES:
        return normalized
    raise ValueError(
        "Invalid rerun value. Supported values: None, orders, traffic_flow, scenarios, all, evaluation, plotting."
    )


def is_scenario_rerun(rerun: str | None) -> bool:
    """Whether this starting point rebuilds scenario DB data and input files."""
    return normalize_rerun(rerun) in SCENARIO_RERUN_MODES | ORDER_RERUN_MODES


def is_order_rerun(rerun: str | None) -> bool:
    """Refresh shared demand and downstream data, without forcing a graph rerun."""
    return normalize_rerun(rerun) in ORDER_RERUN_MODES


def is_network_rerun(rerun: str | None) -> bool:
    return normalize_rerun(rerun) in NETWORK_RERUN_MODES


def is_evaluation_rerun(rerun: str | None) -> bool:
    return normalize_rerun(rerun) in EVALUATION_RERUN_MODES


def is_plotting_rerun(rerun: str | None) -> bool:
    return normalize_rerun(rerun) in PLOTTING_RERUN_MODES


def scenario_rerun_after_general_preprocessing(rerun: str | None) -> str | None:
    """Map the pipeline's starting-point rerun value to what downstream stages should use
    once graph generation has already run. "all" starts at graph generation, so everything
    after it (truncation, traffic flow, orders) is still in scope, i.e. the same scope as
    starting at "orders"."""
    rerun = normalize_rerun(rerun)
    if rerun == "all":
        return "orders"
    return rerun


def base_scenario_id(scenario_id: str) -> str:
    """Strip the optimization suffix from a scenario ID."""
    return scenario_id.removesuffix("_opt")
