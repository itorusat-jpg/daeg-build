"""
DAEG Studio — telemetry, alerts, dashboards and continual-learning
benchmarks for training runs. Companion product to the daeg optimizer
package; the telemetry layer works with any torch optimizer.

Tiers (usage complexity, low to high):
    free       — bring your own optimizer, no studio features
    pro        — TelemetryRecorder, alerts, render/write_dashboard
    enterprise — pro + continual-learning benchmark suite

Copyright (c) 2026 Pavlov Kirill Leonidovich <itorusat@gmail.com>
All rights reserved. Proprietary and confidential.
"""
from daeg.studio.tiers import TierError, resolve_tier
from daeg.studio.telemetry import TelemetryRecorder
from daeg.studio.alerts import Alert, run_all as run_all_alerts
from daeg.studio.dashboard import render_dashboard, write_dashboard
from daeg.studio.continual import run_benchmark, compare

__version__ = "0.1.0"

__all__ = [
    "TierError", "resolve_tier",
    "TelemetryRecorder",
    "Alert", "run_all_alerts",
    "render_dashboard", "write_dashboard",
    "run_benchmark", "compare",
]
