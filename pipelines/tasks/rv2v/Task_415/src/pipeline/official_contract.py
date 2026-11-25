"""Digest-pinned publisher toolkit split, defect, and slicer facts."""

from __future__ import annotations

from .contract import EVENT_WINDOW_US, seconds_text_to_microseconds


TOOLKIT_REPOSITORY = "https://github.com/ChengmingF/EventKitchen_toolkit"
TOOLKIT_COMMIT = "1b3c9e47bd052e9f8ba0c3c40eeb983e8939f7f1"
TOOLKIT_FILE_SHA256 = {
    "dataset_split.csv": "bb62e842228a09b9bfba20addaca3c7b5ffb75657b7355ccef70f915436b072b",
    "defect_data_stats.csv": "315fba0f619e3afd8066faa66ce435b8d89d23e1a5084c54870ce1dd0a1d52e4",
    "event_reader/eventslicer.py": "fd541758f68e5a6ce656ff2e3837e18063e1cb7d8139c39a0bba54350c8156de",
    "test_depth_map.csv": "7ae2235b005418eae29c76725cc7ea0e82a51b44dc6bc3f7347f623878e2a2f4",
    "train_depth_map.csv": "e08c015556eacac121ba57fd18551b44f49eacb73d378019556974282e4a3816",
}

TRAIN_SESSIONS = frozenset(
    {"Session_01", "Session_02", "Session_05", "Session_06", "Session_07", "Session_08", "Session_09", "Session_11", "Session_12", "Session_13"}
)
TEST_SESSIONS = frozenset({"Session_03", "Session_04", "Session_10", "Session_14"})

DEPTH_ROSTER = {
    "Session_01": ("vege_salad", "cereal_bowl"),
    "Session_02": ("cereal_bowl", "cut_bread"),
    "Session_03": ("cut_bread", "tea_2", "coffee"),
    "Session_04": ("coffee", "vege_salad"),
    "Session_05": ("fry_bacon", "fry_egg"),
    "Session_06": ("sandwich", "tea_1", "cut_bread"),
    "Session_07": ("fry_egg", "cut_cake"),
    "Session_08": ("lemon_water", "coffee"),
    "Session_09": ("sandwich", "wash_dish", "tea"),
    "Session_10": ("fry_pepper", "fry_egg"),
    "Session_11": ("cut_bread", "sandwich"),
    "Session_12": ("fry_pepper", "fry_bacon"),
    "Session_13": ("fruit_salad", "vege_salad"),
    "Session_14": ("wash_dish", "cereal_bowl", "cut_bread"),
}

# The digest-pinned publisher toolkit names the Session_03 depth-map activity
# ``tea_2`` while the official v2 Session_03.zip central directory and its
# annotations use the member root ``tea_1``.  This is the only admitted label
# translation.  Keep the toolkit label canonical for split/roster semantics and
# bind the archive spelling independently so Metadata never hides the mismatch.
TOOLKIT_TO_ARCHIVE_ACTIVITY = {
    ("Session_03", "tea_2"): "tea_1",
}
ARCHIVE_TO_TOOLKIT_ACTIVITY = {
    (session, archive_activity): toolkit_activity
    for (session, toolkit_activity), archive_activity in TOOLKIT_TO_ARCHIVE_ACTIVITY.items()
}


def _defect(session: str, activity: str, start: str, end: str) -> tuple[str, str, int, int]:
    return (
        session,
        activity,
        seconds_text_to_microseconds(start),
        seconds_text_to_microseconds(end),
    )


DEFECT_INTERVALS = (
    _defect("Session_02", "wash_dish", "1704640592.80688", "1704640630.466604"),
    _defect("Session_04", "bread", "1710875856.995437", "1710875875.392492"),
    _defect("Session_04", "fruit_salad", "1710875453.801213", "1710875461.676645"),
    _defect("Session_04", "vege_salad", "1710876435.615414", "1710876460.019405"),
    _defect("Session_05", "cut_cake", "1705855727.243433", "1705855753.211726"),
    _defect("Session_05", "coffee", "1705856680.427651", "1705856698.287686"),
    _defect("Session_06", "fry_egg", "1706045601.317641", "1706045631.116888"),
    _defect("Session_06", "wash_dish", "1706046859.051993", "1706046865.521509"),
    _defect("Session_08", "vege_salad", "1717347730.912404", "1717347761.670192"),
    _defect("Session_09", "cut_bread", "1717614363.383285", "1717614378.589473"),
    _defect("Session_14", "fruit_salad", "1738509786.681087", "1738509845.724295"),
    _defect("Session_14", "vege_salad", "1738512794.627057", "1738512814.710002"),
)


def official_split(session: str) -> str:
    if session in TRAIN_SESSIONS:
        return "train"
    if session in TEST_SESSIONS:
        return "test"
    raise ValueError(f"session is absent from the publisher split: {session}")


def validate_depth_roster_member(session: str, activity: str) -> None:
    if activity not in DEPTH_ROSTER.get(session, ()):
        raise ValueError(f"sequence is absent from publisher depth roster: {session}/{activity}")


def archive_activity_for_toolkit(session: str, activity: str) -> str:
    """Return the exact official ZIP member spelling for one toolkit label."""
    validate_depth_roster_member(session, activity)
    return TOOLKIT_TO_ARCHIVE_ACTIVITY.get((session, activity), activity)


def toolkit_activity_for_archive(session: str, archive_activity: str) -> str:
    """Return the canonical toolkit label for one official ZIP member root."""
    activity = ARCHIVE_TO_TOOLKIT_ACTIVITY.get((session, archive_activity), archive_activity)
    validate_depth_roster_member(session, activity)
    return activity


def defect_intervals_us(session: str, activity: str) -> tuple[tuple[int, int], ...]:
    return tuple(
        (start_us, end_us)
        for defect_session, defect_activity, start_us, end_us in DEFECT_INTERVALS
        if defect_session == session and defect_activity == activity
    )


def assert_window_is_not_defective(
    session: str,
    activity: str,
    *,
    first_target_us: int,
    last_target_us: int,
) -> None:
    window_start_us = first_target_us - EVENT_WINDOW_US
    window_end_us_exclusive = last_target_us + 1
    for defect_start_us, defect_end_us in defect_intervals_us(session, activity):
        if window_start_us <= defect_end_us and defect_start_us < window_end_us_exclusive:
            raise ValueError(
                f"81-frame window overlaps publisher defect interval: {session}/{activity}"
            )


def toolkit_identity() -> dict[str, object]:
    return {
        "repository": TOOLKIT_REPOSITORY,
        "commit": TOOLKIT_COMMIT,
        "file_sha256": dict(sorted(TOOLKIT_FILE_SHA256.items())),
        "event_interval": "[start_us,end_us)",
        "toolkit_to_archive_activity": {
            f"{session}/{activity}": f"{session}/{archive_activity}"
            for (session, activity), archive_activity in sorted(
                TOOLKIT_TO_ARCHIVE_ACTIVITY.items()
            )
        },
    }
