"""Fleet simulation CI package exports.

Load simulation and transport dependencies only when running a stage.
"""

from .pipeline_builder import build_child_pipeline


def run_scenario_job(*args, **kwargs):
    from .runner import run_scenario_job as _run_scenario_job

    return _run_scenario_job(*args, **kwargs)


def run_graph_generation_job(*args, **kwargs):
    from .runner import run_graph_generation_job as _run_graph_generation_job

    return _run_graph_generation_job(*args, **kwargs)


def run_order_processing_job(*args, **kwargs):
    from .runner import run_order_processing_job as _run_order_processing_job

    return _run_order_processing_job(*args, **kwargs)


def run_evaluate_job(*args, **kwargs):
    from .runner import run_evaluate_job as _run_evaluate_job

    return _run_evaluate_job(*args, **kwargs)


def run_plot_job(*args, **kwargs):
    from .runner import run_plot_job as _run_plot_job

    return _run_plot_job(*args, **kwargs)


__all__ = [
    "build_child_pipeline",
    "run_scenario_job",
    "run_graph_generation_job",
    "run_order_processing_job",
    "run_evaluate_job",
    "run_plot_job",
]
