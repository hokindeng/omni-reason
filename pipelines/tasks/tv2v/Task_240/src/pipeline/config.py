TASK_ID = "Task_240"
TASK_NAME = "scientific_plot_reasoning_visualization"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.4.0"

SOURCE_DATASET = "PlotQA v2"
SOURCE_REPOSITORY_COMMIT = "e0f5c34acbe92753f70798aafda99184e3e0cd8c"
PUBLISHER_PLOT_COUNT = 224_377
SOURCE_REVISION = (
    "official train/validation/test downloads documented at PlotQA repository commit "
    f"{SOURCE_REPOSITORY_COMMIT}"
)
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_240_scientific_plot_reasoning_visualization_data-pipeline"
)

FPS = 12
FRAME_COUNT = 96
SUPPORTED_QIDS = ("A8", "A6", "A5", "A7", "C5", "CD7", "M4", "M5")
GATE_B_PAIRS = (
    (151, 3581),
    (5757, 134288),
    (7094, 171481),
    (13715, 2124999),
    (11939, 306884),
    (230, 5447),
    (2896, 70000),
    (101, 2411),
)

PROMPT_TEMPLATE = (
    "Question: {question}\n"
    "Create a reasoning visualization using a readability-enhanced rendering of the source "
    "chart. Enlarge its title, axis titles, tick labels, legend text, and numbers while preserving "
    "every plotted value, data mark, and quantitative relationship. Begin with a clean view of "
    "the enhanced chart. Start each evidence trace at the relevant legend swatch, then highlight "
    "the relevant axis label and exact plotted operand(s). Add restrained guide lines and source-"
    "derived numeric callouts. Finish with one concise arithmetic expression and the answer. "
    "Do not add facts that are not present in the chart, and do not show free-form chain-of-thought."
)
