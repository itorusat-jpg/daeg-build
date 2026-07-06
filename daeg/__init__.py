"""
DAEG — φ-harmonic optimizer ecosystem.

Copyright (c) 2026 Pavlov Kirill Leonidovich <itorusat@gmail.com>
All rights reserved. Proprietary and confidential.
Unauthorized use, copying or distribution is strictly prohibited.
See LICENSE file for details.

Three levels, one codebase:
    Mechanics — DAEGOptimizer, AdamWithDAEGModulation (+ optional MetaAutoTuner)
    Context   — ResonantDAEG
    Cognition — PsycheHypernetwork
"""

from daeg._license import check_license_or_exit as _check_license_or_exit
_license_info = _check_license_or_exit()

from daeg.core     import DAEGOptimizer
from daeg.hybrid   import AdamWithDAEGModulation, HybridLRScheduler
from daeg.resonant import ResonantDAEG
from daeg.resonant_pure import ResonantDAEGPure
from daeg.psyche   import PsycheHypernetwork, PsycheConfig, PsycheCallback

from daeg.meta_tuner import MetaAutoTuner
from daeg.memory      import DAEGMemory
from daeg.configs     import CONFIG_DEFAULT, CONFIG_MASTER
from daeg._constants  import PHI, PHI_INV, PHI_SQ

__version__ = "2.2.0"
__author__  = "Pavlov Kirill Leonidovich"
__email__   = "itorusat@gmail.com"

__all__ = [
    "DAEGOptimizer",
    "AdamWithDAEGModulation",
    "HybridLRScheduler",
    "ResonantDAEG",
    "ResonantDAEGPure",
    "PsycheHypernetwork",
    "PsycheConfig",
    "PsycheCallback",
    "MetaAutoTuner",
    "DAEGMemory",
    "CONFIG_DEFAULT",
    "CONFIG_MASTER",
    "PHI", "PHI_INV", "PHI_SQ",
]
