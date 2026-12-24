"""Training dynamics capture and Leader-only diagnostic analysis tools."""

from __future__ import annotations

from .analyzer import (
    analyze_curve,
    analyze_signal,
    analyze_sources,
    analyze_token_pos,
    analyze_trace,
    inspect_samples,
)
from .recorder import (
    DynamicsRecorderHook,
    InRunDynamicsRecorder,
    build_differential_dynamics,
    collect_llamafactory_dynamics,
    collect_verl_dynamics,
)
from .schema import (
    DYNAMICS_DIRNAME,
    DynamicsBundle,
    DynamicsMeta,
    PlasticitySummary,
    ProbeRecord,
    SampleRecord,
    StepPoint,
    load_bundle_from_dir,
    resolve_bundle,
    save_bundle,
)

__all__ = [
    "DYNAMICS_DIRNAME",
    "DynamicsBundle",
    "DynamicsMeta",
    "DynamicsRecorderHook",
    "InRunDynamicsRecorder",
    "PlasticitySummary",
    "ProbeRecord",
    "SampleRecord",
    "StepPoint",
    "analyze_curve",
    "analyze_signal",
    "analyze_sources",
    "analyze_token_pos",
    "analyze_trace",
    "build_differential_dynamics",
    "collect_llamafactory_dynamics",
    "collect_verl_dynamics",
    "inspect_samples",
    "load_bundle_from_dir",
    "resolve_bundle",
    "save_bundle",
]
