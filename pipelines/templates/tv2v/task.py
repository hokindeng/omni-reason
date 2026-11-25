"""Runnable TV2V scaffold. Replace definition, transform and checks together."""
from omni_data.examples import build, semantic_check

TASK = {
    'id': 'MyTV2V',
    'name': 'replace-with-your-task',
    'modality': 'tv2v',
    'description': 'Teaching scaffold: replace with the behavior you define.',
}
PARAMETERS = {}
RECORDS = []

def configure(parameters, records):
    global PARAMETERS, RECORDS
    PARAMETERS, RECORDS = parameters, records
    if records:
        raise ValueError('Implement your input adapter before using an input manifest.')

def build_sample(index, seed):
    return build('tv2v', index, seed)

def check_semantics(sample_directory, metadata):
    return semantic_check(sample_directory, metadata)
