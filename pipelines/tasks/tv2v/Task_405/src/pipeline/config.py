"""Immutable Task 405 task and source constants."""

from __future__ import annotations

TASK_ID = "Task_405"
TASK_NAME = "temporally_consistent_rain_restoration"
PIPELINE_VERSION = "0.2.0"
PROMPT = (
    "Remove the temporally consistent rain from the video and restore the clean "
    "scene while preserving all objects, motion, framing, and lighting."
)

FRAME_COUNT = 81
FPS = 24
WIDTH = 1920
HEIGHT = 1080
SAMPLE_COUNT = 20

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_405_temporally_consistent_rain_restoration_data-pipeline/"
)

CLEAN_PATTERN = (
    r"^spring/test/(?P<sequence>\d{4})/frame_left/"
    r"frame_left_(?P<frame>\d{4})\.png$"
)
RAIN_PATTERN = (
    r"^rain/test/(?P<sequence>\d{4})/frame_left/"
    r"frame_left_(?P<frame>\d{4})\.png$"
)

EXPECTED_CLEAN_ARCHIVE_BYTES = 2_995_538_894
EXPECTED_CLEAN_MD5 = "f0c52a7e2d5ba440eb31338b46fbc4b4"
EXPECTED_CLEAN_SHA256 = (
    "5e66d81d3d3627e90f2129a31c1878629b2082423a20fd1c7498258a25e4292b"
)
EXPECTED_CLEAN_DOI = "https://doi.org/10.18419/DARUS-3376"
EXPECTED_CLEAN_DATAFILE_ID = 199013
EXPECTED_CLEAN_PUBLISHER_ETAG = "e0184ff314d8a438b73f083f8262d7a7-572"
EXPECTED_RAIN_ARCHIVE_BYTES = 6_923_981_274
EXPECTED_RAIN_MD5 = "e8bd5420a5f015fd462677d3913fd070"
EXPECTED_RAIN_SHA256 = (
    "31251b190bdf758795ede49d6ba2da971fed1604f1c8bf9fcecd10a9a5fb7279"
)
EXPECTED_RAIN_DOI = "https://doi.org/10.18419/DARUS-5047"
EXPECTED_RAIN_DATAFILE_ID = 382160
EXPECTED_RAIN_PUBLISHER_ETAG = "ebc08b58c972431212e6fe5a89a44da1-1321"

EXPECTED_SEQUENCE_LENGTHS = {
    "0003": 131,
    "0019": 111,
    "0028": 39,
    "0029": 135,
    "0031": 73,
    "0034": 47,
    "0035": 120,
    "0040": 111,
    "0042": 116,
    "0046": 117,
}
