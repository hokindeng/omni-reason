"""Frozen Task 619 constants and source identities."""

TASK_ID = "Task_619"
TASK_NAME = "cad_primitive_type_visualization"
PIPELINE_NAME = "task619_cad_primitive_type_visualization"
PIPELINE_VERSION = "0.1.1"
DATASET = "SketchGraphs filtered construction sequences"
SOURCE_REPOSITORY = "https://github.com/PrincetonLIPS/SketchGraphs"
SOURCE_COMMIT = "1f27f5f9459926d38318007c71b72697083b2f3c"
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_619_cad_primitive_type_visualization_data-pipeline/source/sequence/"
)
REGION = "us-east-2"

PROMPT = (
    "Color each CAD primitive by type throughout the construction animation: "
    "points magenta, lines blue, circles orange, and arcs green. Preserve the "
    "drawing order, geometry, timing, and white background."
)

WIDTH = 512
HEIGHT = 512
FPS = 8
FRAMES_PER_STEP = 4
FINAL_HOLD_FRAMES = 8
SUPERSAMPLE = 3
MARGIN_PIXELS = 44

PRIMITIVE_COLORS = {
    "Point": "#D81B60",
    "Line": "#1E5AA8",
    "Circle": "#F28E2B",
    "Arc": "#2E8B57",
}
INPUT_COLOR = "#202124"
BACKGROUND_COLOR = "#FFFFFF"

SPLITS = ("train", "validation", "test")
SOURCE_OBJECTS = {
    "train": {
        "filename": "sg_t16_train.npy",
        "count": 9179789,
        "size_bytes": 6151102626,
        "sha256": "76998edfe0653785b970ba224a5f98855ab9bf04c729387749ac2b6fc84b8706",
        "version_id": "9z7LUQnMjBhLulqgZh4XHUcLTH.zpdCY",
        "etag": "dcddd23139354f82a4f4c9179f1a95bd-734",
    },
    "validation": {
        "filename": "sg_t16_validation.npy",
        "count": 315228,
        "size_bytes": 211121676,
        "sha256": "aae9af66188db28b7cc5d24e2c2a2241458c9b07a608f3debd1933d385d65ad2",
        "version_id": "wzE.gRTfnqZ8_DzOSeMSu5z_PlgOV7Jz",
        "etag": "24657dbc9cad9bdd189f61dc10533a0c-26",
    },
    "test": {
        "filename": "sg_t16_test.npy",
        "count": 313271,
        "size_bytes": 209307405,
        "sha256": "aa7326664dd591191128972b471313ce4b33ba090bed9a2ec1cd6a9b736b2c61",
        "version_id": "1TieraTzE7UyXbWplUObexRqU7kJfm2O",
        "etag": "878b7ce8f6064b291665ec22838c5c73-25",
    },
}
EXPECTED_SAMPLES = sum(item["count"] for item in SOURCE_OBJECTS.values())
