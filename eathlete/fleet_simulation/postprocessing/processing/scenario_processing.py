"""Process MATSim events and persist statistics for one scenario."""

import gzip
import os
import shutil
import sys
import time
import webbrowser
from pathlib import Path

from eathlete.utils.access import stream_xml_events
from eathlete.utils.store import clear_directory_contents, save_scenario_stats

from ..models import RawScenarioStats
from .event_processor import EventProcessor
from .stats_processing import process_stats


def postprocess_scenario(scenario_data, *, debug: bool) -> None:
    """Process the simulation event file and save scenario results."""
    gz_file_path = Path(scenario_data.paths["output"], "ITERS", "it.0", "0.events.xml.gz")
    xml_file_path = Path(scenario_data.paths["output"], f"{scenario_data.scenario_id}_events.xml")

    if debug:
        # Debug runs retain the decompressed XML for manual inspection.
        unzip_gz(gz_file_path, xml_file_path)
        cleanup_scenario_directory(scenario_data.paths["output"], xml_file_path)
        print(f"Processing xml file: {xml_file_path}")
        process_xml(scenario_data, xml_file_path)
        open_in_browser(xml_file_path)
        return

    # Normal runs avoid writing and rereading the much larger decompressed XML.
    root_gz_file_path = Path(
        scenario_data.paths["output"],
        f"{scenario_data.scenario_id}_events.xml.gz",
    )
    shutil.move(gz_file_path, root_gz_file_path)
    cleanup_scenario_directory(scenario_data.paths["output"], root_gz_file_path)
    print(f"Processing compressed xml file: {root_gz_file_path}")
    process_xml(scenario_data, root_gz_file_path)
    os.remove(root_gz_file_path)


def process_xml(scenario_data, event_file_path: Path):
    """Stream events into scenario statistics and save the output tables."""
    raw_stats = RawScenarioStats(scenario_data)

    process_scenario(scenario_data.scenario_id, raw_stats, event_file_path)
    final_stats = process_stats(raw_stats, scenario_data)
    save_scenario_stats(scenario_data.scenario_id, final_stats, output_root=scenario_data.paths["output"].parent)


def process_scenario(
        scenario_id: str,
        stats: RawScenarioStats,
        event_file_path: Path | None = None,
) -> None:
    """
    Read MATSim events for one scenario and update its tracking records.

    :param scenario_id: Scenario whose output is being processed.
    :param stats: Mutable raw statistics updated in place by the event processor.
    :param event_file_path: Optional path overriding the default scenario events file.
    """
    event_count = 0
    event_stream = stream_xml_events(scenario_id, event_file_path)
    processing_start = time.perf_counter()

    event_processor = EventProcessor(stats)

    for event_element in event_stream:
        event_processor.process_event(event_element)
        event_count += 1

        if event_count % 1000000 == 0:
            print(f"Processed {event_count} events...")

    if event_count == 0:
        print(f"No events were processed for scenario {scenario_id}. Check for earlier errors.", file=sys.stderr)
    else:
        elapsed_seconds = time.perf_counter() - processing_start
        print(
            f"Processed {event_count} events in {elapsed_seconds:.1f} s "
            f"({event_count / elapsed_seconds:,.0f} events/s)."
        )


def cleanup_scenario_directory(directory, keep_file):
    """Clear generated MATSim files while retaining the event file."""
    clear_directory_contents(Path(directory), keep=Path(keep_file))

    print(f"Cleaned directory — kept only: {keep_file}")


def unzip_gz(source_path, dest_path):
    with gzip.open(source_path, 'rb') as f_in:
        with open(dest_path, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)
    print(f"Unzipped to: {dest_path}")


def open_in_browser(file_path):
    abs_path = os.path.abspath(file_path)
    url = f"file:///{abs_path.replace(os.sep, '/')}"
    webbrowser.open(url)
    print(f"Opened in browser: {url}")
