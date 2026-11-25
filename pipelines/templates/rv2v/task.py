"""Runnable RV2V scaffold. Replace definition, transform and checks together."""
from omni_data.examples import build, semantic_check

TASK = {
    'id': 'MyRV2V',
    'name': 'replace-with-your-task',
    'modality': 'rv2v',
    'description': 'Teaching scaffold: replace with the behavior you define.',
    'reference_role': 'The silhouette selects the object to recolor.',
}
PARAMETERS = {}
RECORDS = []

def configure(parameters, records):
    global PARAMETERS, RECORDS
    PARAMETERS, RECORDS = parameters, records
    if records:
        raise ValueError('Implement your input adapter before using an input manifest.')

def build_sample(index, seed):
    return build('rv2v', index, seed)

def check_semantics(sample_directory, metadata):
    return semantic_check(sample_directory, metadata)
