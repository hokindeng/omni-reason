from __future__ import annotations

import os
from pathlib import Path

from . import contract

DATASET_RELEASE = contract.DATASET_RELEASE
DATASET_REVISION = contract.DATASET_REVISION
PIPELINE_VERSION = contract.PIPELINE_VERSION
TASK_ID = contract.TASK_ID
TASK_NAME = contract.TASK_NAME

TASK_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
DEFAULT_SOURCE_ROOT = Path(os.environ.get("TASK474_SOURCE_ROOT", TASK_ROOT / "raw"))
DEFAULT_OUTPUT_ROOT = Path(os.environ.get("TASK474_OUTPUT_ROOT", TASK_ROOT / "outputs"))
DEFAULT_SELECTION = TASK_ROOT / "manifests" / "full_source_roster_v2.json"
DEFAULT_GATE_B_SELECTION = TASK_ROOT / "manifests" / "gate_b_selection_v2.json"
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_474_stereo_pair_temporal_desynchronization_correction_data-pipeline/"
    "StereoGenBench-v1.2.0"
)
