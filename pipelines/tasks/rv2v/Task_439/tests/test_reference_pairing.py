from __future__ import annotations

import unittest

from src.pipeline.pipeline import select_reference_candidate
from src.pipeline.sources import Candidate


def candidate(ordinal: int, receiver: int, member_hash: str) -> Candidate:
    prefix = f"p{ordinal}"
    return Candidate(
        ordinal=ordinal,
        cup_id=1,
        container_id=receiver,
        trial_number=ordinal + 1,
        member_hash=member_hash,
        pair_hash=prefix,
        video_member=f"{prefix}.avi",
        psframe_member=f"{prefix}-frame.csv",
        force_member=f"{prefix}-force.csv",
        initial_member=f"{prefix}-initial.csv",
        final_member=f"{prefix}-final.csv",
        pose_member=f"{prefix}-pose.csv",
        empty_member=f"{prefix}-empty.txt",
    )


class ReferencePairingTest(unittest.TestCase):
    def test_same_receiver_fullest_different_trial(self) -> None:
        query = candidate(0, 4, "query")
        fullest = candidate(1, 4, "fullest")
        other_receiver = candidate(2, 5, "other")
        lower = candidate(3, 4, "lower")
        candidates = [query, fullest, other_receiver, lower]
        summaries = {
            0: {"maximum_receiver_fill_fraction": 1.2},
            1: {"maximum_receiver_fill_fraction": 0.9},
            2: {"maximum_receiver_fill_fraction": 2.0},
            3: {"maximum_receiver_fill_fraction": 0.8},
        }
        self.assertEqual(
            select_reference_candidate(query, candidates, summaries), fullest
        )

    def test_query_is_never_its_own_reference_and_ties_use_ordinal(self) -> None:
        query = candidate(0, 4, "query")
        later = candidate(8, 4, "later")
        earlier = candidate(3, 4, "earlier")
        summaries = {
            0: {"maximum_receiver_fill_fraction": 1.5},
            8: {"maximum_receiver_fill_fraction": 0.9},
            3: {"maximum_receiver_fill_fraction": 0.9},
        }
        self.assertEqual(
            select_reference_candidate(query, [query, later, earlier], summaries),
            earlier,
        )


if __name__ == "__main__":
    unittest.main()
