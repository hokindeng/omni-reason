"""Frozen Task 241 RV2V contract and CLRS-30 probe schemas."""

from __future__ import annotations

TASK_ID = "Task_241"
TASK_NAME = "classical_algorithm_execution_trace_visualization"
PIPELINE_NAME = "task241-clrs30-execution-trace"
PIPELINE_VERSION = "0.4.0"
SOURCE_DATASET = "CLRS-30"
SOURCE_REVISION = "CLRS30_v1.0.0"
SOURCE_ARCHIVE_SHA256 = "7743b2f14459c34eb25f1eb6a70047924634bfd00f2ddf5872456b75f73c93b3"
SOURCE_URI = "generator://clrs-30/CLRS30_v1.0.0"

WIDTH = 960
HEIGHT = 540
FPS = 12
INPUT_FRAME_COUNT = 48
TARGET_FRAME_COUNT = 48
REFERENCE_FRAME_COUNT = 96
INPUT_CLEAN_FRAMES = 6
TARGET_BOUNDARY_FRAMES = 6
TARGET_OUTPUT_FRAMES = 12
REFERENCE_CLEAN_FRAMES = 6
REFERENCE_OUTPUT_FRAMES = 12
ANCHORS_PER_ALGORITHM = 8
CUT_RATIOS_PERCENT = (35, 50, 65)
MINIMUM_TRAJECTORY_LENGTH = 4
PUBLISHER_RECORDS_PER_ALGORITHM = 1000
EXPECTED_FULL_UNITS = 29_582
FULL_SELECTION_SCHEMA = "rv2v-task241-full-selection/1"
FULL_GENERATION_SCHEMA = "rv2v-task241-full-generation/1"
FULL_PUBLICATION_RECEIPT_SCHEMA = "rv2v-task241-full-publication-receipt/1"
FULL_VERSION_INVENTORY_SCHEMA = "rv2v-task241-version-inventory/1"
FULL_AUDIT_SCHEMA = "rv2v-task241-full-audit/1"
FINAL_URI = (
    "s3://__OMNI_RV2V_BUCKET__/final/taxonomy/"
    "Task_241_classical_algorithm_execution_trace_visualization/"
)

# This order is frozen from dm-clrs==2.0.3 clrs._src.specs.CLRS_30_ALGS.
# Full uses algorithm-major order followed by publisher record index.
CLRS_30_ALGORITHMS = (
    "articulation_points",
    "activity_selector",
    "bellman_ford",
    "bfs",
    "binary_search",
    "bridges",
    "bubble_sort",
    "dag_shortest_paths",
    "dfs",
    "dijkstra",
    "find_maximum_subarray_kadane",
    "floyd_warshall",
    "graham_scan",
    "heapsort",
    "insertion_sort",
    "jarvis_march",
    "kmp_matcher",
    "lcs_length",
    "matrix_chain_order",
    "minimum",
    "mst_kruskal",
    "mst_prim",
    "naive_string_matcher",
    "optimal_bst",
    "quickselect",
    "quicksort",
    "segments_intersect",
    "strongly_connected_components",
    "task_scheduling",
    "topological_sort",
)

# Frozen publisher probe names. The runtime source loader verifies the complete
# name and stage partition against dm-clrs==2.0.3 before rendering any record.
PROBE_SCHEMAS = {
    "articulation_points": (("pos", "A", "adj"), ("is_cut_h", "pi_h", "color", "d", "f", "low", "child_cnt", "s_prev", "s", "u", "v", "s_last", "time"), ("is_cut",)),
    "activity_selector": (("pos", "s", "f"), ("pred_h", "selected_h", "m", "k"), ("selected",)),
    "bellman_ford": (("pos", "s", "A", "adj"), ("pi_h", "d", "msk"), ("pi",)),
    "bfs": (("pos", "s", "A", "adj"), ("reach_h", "pi_h"), ("pi",)),
    "binary_search": (("pos", "key", "target"), ("pred_h", "low", "high", "mid"), ("return",)),
    "bridges": (("pos", "A", "adj"), ("is_bridge_h", "pi_h", "color", "d", "f", "low", "s_prev", "s", "u", "v", "s_last", "time"), ("is_bridge",)),
    "bubble_sort": (("pos", "key"), ("pred_h", "i", "j"), ("pred",)),
    "dag_shortest_paths": (("pos", "s", "A", "adj"), ("pi_h", "d", "mark", "topo_h", "topo_head_h", "color", "s_prev", "u", "v", "s_last", "phase"), ("pi",)),
    "dfs": (("pos", "A", "adj"), ("pi_h", "color", "d", "f", "s_prev", "s", "u", "v", "s_last", "time"), ("pi",)),
    "dijkstra": (("pos", "s", "A", "adj"), ("pi_h", "d", "mark", "in_queue", "u"), ("pi",)),
    "find_maximum_subarray_kadane": (("pos", "key"), ("pred_h", "best_low", "best_high", "best_sum", "i", "j", "sum"), ("start", "end")),
    "floyd_warshall": (("pos", "A", "adj"), ("Pi_h", "D", "msk", "k"), ("Pi",)),
    "graham_scan": (("pos", "x", "y"), ("best", "atans", "in_hull_h", "stack_prev", "last_stack", "i", "phase"), ("in_hull",)),
    "heapsort": (("pos", "key"), ("pred_h", "parent", "i", "j", "largest", "heap_size", "phase"), ("pred",)),
    "insertion_sort": (("pos", "key"), ("pred_h", "i", "j"), ("pred",)),
    "jarvis_march": (("pos", "x", "y"), ("pred_h", "in_hull_h", "best", "last_point", "endpoint", "i", "phase"), ("in_hull",)),
    "kmp_matcher": (("string", "pos", "key"), ("pred_h", "pi", "is_reset", "k", "k_reset", "q", "q_reset", "s", "i", "phase"), ("match",)),
    "lcs_length": (("string", "pos", "key"), ("pred_h", "b_h", "c"), ("b",)),
    "matrix_chain_order": (("pos", "p"), ("pred_h", "m", "s_h", "msk"), ("s",)),
    "minimum": (("pos", "key"), ("pred_h", "min_h", "i"), ("min",)),
    "mst_kruskal": (("pos", "A", "adj"), ("in_mst_h", "pi", "u", "v", "root_u", "root_v", "mask_u", "mask_v", "phase"), ("in_mst",)),
    "mst_prim": (("pos", "s", "A", "adj"), ("pi_h", "key", "mark", "in_queue", "u"), ("pi",)),
    "naive_string_matcher": (("string", "pos", "key"), ("pred_h", "s", "i", "j"), ("match",)),
    "optimal_bst": (("pos", "p", "q"), ("pred_h", "root_h", "e", "w", "msk"), ("root",)),
    "quickselect": (("pos", "key"), ("pred_h", "p", "r", "i", "j", "i_rank", "target"), ("median",)),
    "quicksort": (("pos", "key"), ("pred_h", "p", "r", "i", "j"), ("pred",)),
    "segments_intersect": (("pos", "x", "y"), ("i", "j", "k", "dir", "on_seg"), ("intersect",)),
    "strongly_connected_components": (("pos", "A", "adj"), ("scc_id_h", "A_t", "color", "d", "f", "s_prev", "s", "u", "v", "s_last", "time", "phase"), ("scc_id",)),
    "task_scheduling": (("pos", "d", "w"), ("pred_h", "selected_h", "i", "t"), ("selected",)),
    "topological_sort": (("pos", "A", "adj"), ("topo_h", "topo_head_h", "color", "s_prev", "s", "u", "v", "s_last"), ("topo", "topo_head")),
}

DETAILED_RENDERERS = frozenset({
    "insertion_sort", "binary_search", "bfs", "dijkstra", "kmp_matcher"
})


COLOR_LEGEND = {
    "gold": "current primary probe or source",
    "cyan": "active secondary probe or frontier",
    "green": "settled state, pointer, permutation, or official output",
    "magenta": "scalar, distance, parent change, or reset event",
    "blue": "active interval or alignment",
}


def candidate_ordinal(algorithm: str, record_index: int) -> int:
    if algorithm not in CLRS_30_ALGORITHMS:
        raise ValueError("algorithm is outside the frozen CLRS-30 order")
    if not 0 <= record_index < PUBLISHER_RECORDS_PER_ALGORITHM:
        raise ValueError("record index is outside the frozen publisher split")
    return CLRS_30_ALGORITHMS.index(algorithm) * PUBLISHER_RECORDS_PER_ALGORITHM + record_index


def sample_id_for(algorithm: str, record_index: int) -> str:
    return f"{TASK_ID}_{TASK_NAME}_{candidate_ordinal(algorithm, record_index):09d}"
