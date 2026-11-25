"""Task 135 inventory, quality-audit, and generation entry points."""

from .config import GenerationConfig
from .generation_source import sha256_file

from .inventory import (
    Inventory,
    SequenceRecord,
    build_inventory,
    discover_did_zip,
    discover_sdsd_archives,
    discover_sdsd_member_names,
    discover_sdsd_root,
    load_official_did_splits,
)
from .pipeline import TaskPipeline

__all__ = [
    "Inventory",
    "GenerationConfig",
    "SequenceRecord",
    "TaskPipeline",
    "build_inventory",
    "discover_did_zip",
    "discover_sdsd_archives",
    "discover_sdsd_member_names",
    "discover_sdsd_root",
    "load_official_did_splits",
    "sha256_file",
]
