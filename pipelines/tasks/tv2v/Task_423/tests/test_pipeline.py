from __future__ import annotations

from pathlib import Path
import io
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import config  # noqa: E402
from src.pipeline.asf_amc import forward_kinematics, parse_amc, parse_asf  # noqa: E402
from src.pipeline.pipeline import _projection, contact_signals, select_gate_b, window_bounds  # noqa: E402
from src.pipeline.s3_zip import reader_for_uri  # noqa: E402


def test_window_bounds_keep_only_valid_tail() -> None:
    assert window_bounds(719) == [(0, 600)]
    assert window_bounds(720) == [(0, 600), (600, 720)]
    assert window_bounds(1801) == [(0, 600), (600, 1200), (1200, 1800)]


def test_contact_and_slip_are_deterministic() -> None:
    names = ["root", "ltoes", "rtoes"]
    positions = np.zeros((5, 3, 3), dtype=np.float64)
    positions[:, 0, 1] = 100
    positions[:, 1, 1] = 0
    positions[:, 2, 1] = 0
    positions[:, 1, 0] = [0, 0.2, 0.3, 0.4, 0.5]
    positions[:, 2, 0] = [0, 2, 4, 6, 8]
    observed = contact_signals(names, positions)
    assert observed["contact"].all()
    assert not observed["slip"][:, 0].any()
    assert observed["slip"][1:, 1].all()


def test_projection_exposes_a_visible_estimated_ground_line() -> None:
    positions = np.zeros((3, 2, 3), dtype=np.float64)
    positions[:, :, 1] = [[0, 100], [0, 110], [0, 120]]
    points, _, floor_y = _projection(positions, floor=0.0)
    assert points.shape == (3, 2, 2)
    assert 96 <= floor_y <= 478


def test_prompt_defines_every_non_textual_overlay_symbol() -> None:
    for phrase in ("ground", "cyan", "orange", "hollow ring", "yellow", "magenta", "red trailing"):
        assert phrase in config.PROMPT.lower()


def test_gate_b_selection_covers_motion_and_tail_strata() -> None:
    candidates = [
        {"ordinal": i, "subject": str(i), "is_tail": i >= 8}
        for i in range(16)
    ]
    selected = select_gate_b(candidates)
    assert len(selected) == 8
    assert sum(row["is_tail"] for row in selected) == 4


def test_asf_amc_parser_and_fk() -> None:
    skeleton = parse_asf("""
:root
order TX TY TZ RX RY RZ
axis XYZ
position 0 0 0
orientation 0 0 0
:bonedata
begin
name lfoot
direction 1 0 0
length 1
axis 0 0 0 XYZ
dof rx ry rz
end
begin
name ltoes
direction 1 0 0
length 1
axis 0 0 0 XYZ
end
begin
name rfoot
direction -1 0 0
length 1
axis 0 0 0 XYZ
end
begin
name rtoes
direction -1 0 0
length 1
axis 0 0 0 XYZ
end
:hierarchy
begin
root lfoot rfoot
lfoot ltoes
rfoot rtoes
end
""")
    motion = parse_amc("""
:FULLY-SPECIFIED
:DEGREES
1
root 0 0 0 0 0 0
lfoot 0 0 0
2
root 1 0 0 0 0 0
lfoot 0 0 0
""")
    names, edges, positions = forward_kinematics(skeleton, motion, 0, 2)
    assert names == ["root", "lfoot", "rfoot", "ltoes", "rtoes"]
    assert len(edges) == 4
    np.testing.assert_allclose(positions[:, names.index("ltoes"), 0], [2, 3])


def test_s3_reader_binds_every_request_to_exact_version() -> None:
    payload = b"0123456789"

    class Client:
        def __init__(self) -> None:
            self.requests = []

        def head_object(self, **request):
            self.requests.append(request)
            return {"ContentLength": len(payload)}

        def get_object(self, **request):
            self.requests.append(request)
            first, last = (int(value) for value in request["Range"][6:].split("-"))
            return {"Body": io.BytesIO(payload[first:last + 1])}

    client = Client()
    reader = reader_for_uri(
        client,
        "s3://bucket/key.zip",
        version_id="immutable-version",
    )
    reader.seek(3)
    assert reader.read(5) == b"34567"
    assert all(request["VersionId"] == "immutable-version" for request in client.requests)


def test_s3_reader_retries_a_short_range_response(monkeypatch) -> None:
    payload = b"0123456789"

    class Client:
        def __init__(self) -> None:
            self.range_requests = 0

        def head_object(self, **request):
            return {"ContentLength": len(payload)}

        def get_object(self, **request):
            self.range_requests += 1
            first, last = (int(value) for value in request["Range"][6:].split("-"))
            result = payload[first:last + 1]
            if self.range_requests == 1:
                result = result[:-1]
            return {"Body": io.BytesIO(result)}

    monkeypatch.setattr("src.pipeline.s3_zip.time.sleep", lambda _: None)
    client = Client()
    reader = reader_for_uri(client, "s3://bucket/key.zip", version_id="version")
    assert reader.read() == payload
    assert client.range_requests == 2
