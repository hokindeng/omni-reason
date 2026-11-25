"""Frozen task semantics; source artifact pins are supplied in source_lock.json."""
TASK_ID = 'Task_493'
TASK_NAME = 'hmi_vector_magnetic_field_to_aia_171_euv_translation'
PIPELINE_VERSION = '1.0.0'
FRAME_COUNT = 81
FPS = 10
SIZE = 512
CHANNELS = ('Bx', 'By', 'Bz', '171A')
MAX_JOIN_US = 60_000_000
MAX_GAP_US = 3_600_000_000
HMI_ASINH_SCALE_G = 100.0
HMI_CLIP_G = 2000.0
AIA_LOG_CLIP_DN_S = 5000.0
RAW_PREFIX = ('raw/taxonomy/Task_493_'
              'hmi_vector_magnetic_field_to_aia_171_euv_translation_data-pipeline/')
VALIDATION_PREFIX = f'validation/{TASK_ID}_{TASK_NAME}/runs/'
FINAL_PREFIX = f'final/taxonomy/{TASK_ID}_{TASK_NAME}/'
PROMPT = (
    'Translate this HMI Bx/By/Bz magnetic-field video into the corresponding '
    'AIA 171Å EUV coronal video at the nearest real observation within 60 seconds '
    'of each HMI observation, using the fixed task normalization. Each frame '
    'represents a real observation; intervals may be irregular and are at most '
    'one hour within the same annual source sequence. Preserve the paired '
    'observation order. Do not forecast, interpolate, repeat frames, cross an '
    'annual source sequence, or synthesize solar activity.\n'
)


def split_for_year(year):
    if 2010 <= year <= 2016:
        return 'train'
    if 2017 <= year <= 2018:
        return 'validation'
    if 2019 <= year <= 2020:
        return 'test'
    raise ValueError('year is outside the frozen publisher scope')
