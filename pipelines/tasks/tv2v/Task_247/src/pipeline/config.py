"""Frozen Task 247 source, sample, and rendering configuration."""

TASK = {"id": "Task_247", "name": "chip_power_map_to_ir_drop_visualization", "modality": "v2v"}
PIPELINE_NAME = "Task_247_chip_power_map_to_ir_drop_visualization_data-pipeline"
PIPELINE_VERSION = "0.3.0"
DATASET = "UMN BeGAN-benchmarks sky130hd"
SOURCE_REPOSITORY = "UMN-EDA/BeGAN-benchmarks"
SOURCE_REVISION = "f7ce3d1d832c9833bb911ae8b460bd68b31651bd"
SOURCE_LICENSE = "BSD-3-Clause"
SAMPLE_KEYS = ("001", "002", "004", "005", "006", "008", "009", "010")
WIDTH = 640
HEIGHT = 640
FPS = 12
NUM_FRAMES = 24
PROMPT = (
    "Predict and visualize the regular-PDN IR-drop voltage map from the Input chip current-distribution map "
    "for the same BeGAN sky130hd circuit ID and aligned spatial grid. The Input color scale represents current "
    "magnitude; the Target color scale represents IR-drop voltage magnitude, with hotter colors indicating "
    "larger values on each displayed numeric color bar. The Target is not a copy of the Input colors: it is the "
    "voltage-drop response computed for the same current load and regular power-delivery network. The video is a "
    "synchronized spatial scan, not a physical time simulation: at every frame, Input and Target show the same "
    "moving viewport coordinates. Preserve spatial orientation and exact Input/Target viewport timing."
)


def source_url(sample_key: str, role: str) -> str:
    if sample_key not in SAMPLE_KEYS:
        raise ValueError(f"unknown sample key: {sample_key}")
    suffix = {"input": "current_map.csv.gz", "target": "voltage_map_regular.csv.gz"}.get(role)
    if suffix is None:
        raise ValueError(f"unknown role: {role}")
    path = f"BeGAN-circuit-benchmarks/sky130hd/data/BeGAN_{sample_key}_{suffix}"
    return f"https://raw.githubusercontent.com/{SOURCE_REPOSITORY}/{SOURCE_REVISION}/{path}"
