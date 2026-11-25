TASK_ID = "Task_410"
TASK_NAME = "yeast_budding_state_visualization"
PIPELINE_NAME = "task410_detecdiv_state_visualization"
PIPELINE_VERSION = "1.2.0"
SOURCE_DATASET = "DetecDiv"
RAW_URI = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_410_yeast_budding_state_visualization_data-pipeline/DetecDiv/lifespanAnnotation.zip"
RAW_VERSION_ID = "VU7Jn_OSshg0976hBXCGpxxkj4keskcH"
RAW_SHA256 = "842c48e7683ec854881584996674ec3c1fb2cc660f57d9166d72dd918987e2ab"
FROZEN_MANIFEST_SHA256 = "1c4159e80fc66c956f1a70d3f816684da6356d3e02b730cc7d760b78cdedd907"
FROZEN_METADATA_SHA256 = "d781b70873ddf9608d3ecbca434a1946f485a3e79e355bba697953dba31994cd"
REFERENCE_PATH = "reference/official_state_exemplars.png"
PROMPT = "Analyze the tracked yeast mother cell across all three synchronized focal planes and use the reference examples to recognize its official state and state transitions over time. For each frame, visualize the corresponding official label as unbudded, small bud, large bud, dead, empty, or clog, while preserving the microscopy views."
LABELS = {1: "unbudded", 2: "small_bud", 3: "large_bud", 4: "dead", 5: "empty", 6: "clog"}
EXEMPLAR_SOURCES = {
    1: ("Pos0_1_115", "trainingdataset/timeseries/lstm_labeled_Pos0_1_115.mat"),
    2: ("Pos0_1_121", "trainingdataset/timeseries/lstm_labeled_Pos0_1_121.mat"),
    3: ("Pos0_1_124", "trainingdataset/timeseries/lstm_labeled_Pos0_1_124.mat"),
    4: ("Pos0_1_146", "trainingdataset/timeseries/lstm_labeled_Pos0_1_146.mat"),
    5: ("Pos0_1_163", "trainingdataset/timeseries/lstm_labeled_Pos0_1_163.mat"),
    6: ("Pos0_1_160", "trainingdataset/timeseries/lstm_labeled_Pos0_1_160.mat"),
}
EXEMPLAR_FRAME_1BASED = {
    2: 89,
    3: 415,
}
VALIDATION_PREFIX_TEMPLATE = "s3://__OMNI_RV2V_BUCKET__/validation/Task_410_yeast_budding_state_visualization/runs/{generation_run_id}/gate-b/"
FINAL_PREFIX = "s3://__OMNI_RV2V_BUCKET__/final/taxonomy/Task_410_yeast_budding_state_visualization/"
