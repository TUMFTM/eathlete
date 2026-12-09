"""Resolve fleet scenario selections for the GitLab pipeline."""

import os
import re
from dataclasses import dataclass

from ..params import SCENARIO_MODES


@dataclass(frozen=True)
class RunSelection:
    """Resolved simulation mode, scenario IDs, and per-scenario plotting flag."""
    mode: str
    scenario_ids: list[str]
    single_scenario: bool


def get_scenario_list(raw_value: str | None) -> list[str]:
    """
    Parse a list of scenario IDs and remove duplicates.

    :param raw_value: Optional string with IDs separated by whitespace, commas, or semicolons.
    :return: Unique IDs in first-seen order.
    """
    if not raw_value:
        return []
    tokens = [token.strip() for token in re.split(r"[\s,;]+", raw_value) if token.strip()]
    return list(dict.fromkeys(tokens))


def get_run_selection(raw_selection: str | None = None) -> RunSelection:
    """
    Resolve a simulation mode or a single scenario against the database.

    :param raw_selection: Mode or scenario ID. An empty value falls back to SCENARIO_SELECTION.
    :return: RunSelection with the mode, selected IDs, and single-scenario flag.
    """
    from eathlete.utils.sql import query_df_from_db

    selection = (raw_selection or os.environ["SCENARIO_SELECTION"]).strip()
    scenario_df = query_df_from_db("query_scenario_ids", cache_result=False)
    if selection in SCENARIO_MODES:
        return RunSelection(
            mode=selection,
            scenario_ids=scenario_df.loc[
                scenario_df["mode"] == selection, "scenario_id"
            ].astype(str).tolist(),
            single_scenario=False,
        )
    scenario_row = scenario_df.loc[scenario_df["scenario_id"] == selection].iloc[0]
    return RunSelection(
        mode=scenario_row["mode"],
        scenario_ids=[selection],
        single_scenario=True,
    )
