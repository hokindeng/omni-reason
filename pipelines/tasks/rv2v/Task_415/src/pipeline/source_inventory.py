"""Official EventKitchen v2 archive identities and sequence member contract."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

from .contract import DOI
from .official_contract import (
    archive_activity_for_toolkit,
    official_split,
    toolkit_activity_for_archive,
    validate_depth_roster_member,
)
from .remote_zip import RemoteZipError, RemoteZipIndex, ZipMember


DATASET_UUID = "583f8a2f-5448-4a9f-84c7-caaca92b1835"
PUBLISHER_FILE_URL = f"https://data.4tu.nl/file/{DATASET_UUID}"


@dataclass(frozen=True)
class ArchiveIdentity:
    session: str
    file_uuid: str
    bytes: int
    publisher_md5: str
    split: str

    @property
    def filename(self) -> str:
        return f"{self.session}.zip"

    @property
    def url(self) -> str:
        return f"{PUBLISHER_FILE_URL}/{self.file_uuid}"

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result.update({"filename": self.filename, "url": self.url, "doi": DOI})
        return result


_TRAIN = {1, 2, 5, 6, 7, 8, 9, 11, 12, 13}


def _archive(
    number: int,
    file_uuid: str,
    byte_count: int,
    publisher_md5: str,
) -> ArchiveIdentity:
    return ArchiveIdentity(
        session=f"Session_{number:02d}",
        file_uuid=file_uuid,
        bytes=byte_count,
        publisher_md5=publisher_md5,
        split=official_split(f"Session_{number:02d}"),
    )


ARCHIVES = (
    _archive(1, "3cd41bed-fc9a-4eb2-bd22-da521ead6803", 99_202_629_616, "778333a3ff0d8df7e419edbed74dd551"),
    _archive(2, "3ca522d0-6e86-4ba1-b2d5-d724d6691f17", 129_092_548_950, "107f30a34e904d71af39b28dd3d37d46"),
    _archive(3, "0a3ec009-17ee-4bdf-98bc-ddf3c179b8bb", 44_820_109_760, "3c493416b92368a0e85c56b82b033926"),
    _archive(4, "8fa7cfae-efec-4716-ae93-5753228473d1", 26_222_546_076, "9af5f6da4096b4e9596d5b3085be3244"),
    _archive(5, "b69dae0b-1152-4d4a-b623-07599705ca94", 41_727_565_424, "8725bce8680c9e809e5fc63ada83b893"),
    _archive(6, "3f5c4bec-90fc-46ea-b827-b72bfca95f7d", 53_040_621_745, "ffce8e1ae27973edd301d22c3734fd44"),
    _archive(7, "fd75af5b-1b3a-40fb-8c41-e3ffc8fe5a54", 92_773_825_012, "6ef874639b316b94aabbd205a817a7ce"),
    _archive(8, "f8997533-6674-42ec-9fd6-4afab1d54b35", 63_120_951_857, "d7730f59ec28c9ead081247f4f7d4f69"),
    _archive(9, "347bc7ac-16a0-4b4d-bb98-13d65082b9ad", 21_792_476_655, "98390d8e1a15e03eec8d7e9f2eb61c98"),
    _archive(10, "91a0ffcd-4e11-4875-a95b-3ae81eccb9c4", 47_988_621_292, "9d65ca325374737fc86ee8dcc595af15"),
    _archive(11, "2e09d75f-4461-4054-a012-bbbc42c2a354", 44_289_382_254, "89703dbe479c672b09c87f737629ec8d"),
    _archive(12, "0f76c524-d259-40de-836b-509e9c30c82e", 105_102_880_144, "f972298c9cec1f71dd3e29d69f8483f0"),
    _archive(13, "b9420f04-f6fd-4b67-bb25-91cba3a2e706", 79_511_468_423, "59bb11a448d6c57725dfe7d8bb525fa2"),
    _archive(14, "0b5a018b-1671-4287-b5e2-7ec18f2b101f", 51_647_250_004, "f72a2c7d5c69d084f20c1c9753e90739"),
)

ARCHIVE_BY_SESSION = {item.session: item for item in ARCHIVES}

REQUIRED_MEMBER_SUFFIXES = (
    "dataset/DEPTH/DEPTH.avi",
    "dataset/DEPTH/DEPTH_timestamp.csv",
    "dataset/DRGB/DRGB_timestamp.csv",
    "dataset/LeftEvent/LeftEvent.hdf5",
)
DRGB_VIDEO_SUFFIXES = (
    "dataset/DRGB/DRGB_h264.mp4",
    "dataset/DRGB/DRGB.mp4",
    "dataset/DRGB/DRGB.avi",
)


@dataclass(frozen=True)
class SequenceMembers:
    session: str
    activity: str
    archive_activity: str
    members: tuple[ZipMember, ...]

    @property
    def sequence_key(self) -> str:
        return f"{self.session}/{self.activity}"


def required_member_names(
    session: str,
    activity: str,
    *,
    drgb_video_suffix: str = DRGB_VIDEO_SUFFIXES[0],
) -> tuple[str, ...]:
    if session not in ARCHIVE_BY_SESSION:
        raise ValueError(f"unknown EventKitchen v2 session: {session}")
    if not activity or "/" in activity or activity in {".", ".."}:
        raise ValueError(f"unsafe activity name: {activity!r}")
    if drgb_video_suffix not in DRGB_VIDEO_SUFFIXES:
        raise ValueError(f"unsupported publisher DRGB member: {drgb_video_suffix}")
    archive_activity = archive_activity_for_toolkit(session, activity)
    root = f"{session}/{archive_activity}"
    suffixes = (*REQUIRED_MEMBER_SUFFIXES, drgb_video_suffix)
    return tuple(f"{root}/{suffix}" for suffix in suffixes)


def discover_sequences(index: RemoteZipIndex, session: str) -> list[SequenceMembers]:
    """Return only activity roots containing the exact five formal source members."""
    prefix = f"{session}/"
    suffix = "/dataset/DEPTH/DEPTH_timestamp.csv"
    archive_activities = sorted(
        {
            name[len(prefix) : -len(suffix)]
            for name in index.members
            if name.startswith(prefix) and name.endswith(suffix)
        }
    )
    result: list[SequenceMembers] = []
    for archive_activity in archive_activities:
        if "/" in archive_activity:
            continue
        try:
            activity = toolkit_activity_for_archive(session, archive_activity)
            validate_depth_roster_member(session, activity)
        except ValueError:
            continue
        root = f"{session}/{archive_activity}"
        rgb_names = [
            f"{root}/{suffix}"
            for suffix in DRGB_VIDEO_SUFFIXES
            if f"{root}/{suffix}" in index.members
        ]
        if len(rgb_names) != 1:
            continue
        names = required_member_names(
            session,
            activity,
            drgb_video_suffix=rgb_names[0][len(root) + 1 :],
        )
        try:
            members = tuple(index.require(name) for name in names)
        except RemoteZipError:
            continue
        result.append(
            SequenceMembers(
                session=session,
                activity=activity,
                archive_activity=archive_activity,
                members=members,
            )
        )
    sequence_keys = [item.sequence_key for item in result]
    if len(sequence_keys) != len(set(sequence_keys)):
        raise ValueError(
            f"official archive has multiple Raw roots for one canonical sequence: {session}"
        )
    return result


def inventory_payload(
    session_sequences: Iterable[tuple[ArchiveIdentity, SequenceMembers]],
) -> dict[str, object]:
    entries = []
    for archive, sequence in session_sequences:
        if archive.session != sequence.session:
            raise ValueError("archive/sequence session mismatch")
        entries.append(
            {
                "archive": archive.to_dict(),
                "sequence": sequence.sequence_key,
                "activity": sequence.activity,
                "archive_activity": sequence.archive_activity,
                "members": [
                    {
                        "path": member.name,
                        "central_directory_crc32": member.crc32_hex,
                        "compressed_bytes": member.compressed_size,
                        "uncompressed_bytes": member.uncompressed_size,
                        "compression_method": member.compression_method,
                    }
                    for member in sequence.members
                ],
            }
        )
    return {
        "schema": "eventkitchen-source-inventory/1",
        "dataset": "EventKitchen",
        "doi": DOI,
        "revision": 2,
        "entries": entries,
    }
