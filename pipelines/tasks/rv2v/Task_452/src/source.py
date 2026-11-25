"""Lichess Raw parsing, legal replay, split assignment, and pair formation."""

from __future__ import annotations

import csv
import hashlib
import io
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator
from urllib.parse import urlparse

import chess
import zstandard

from .config import (
    CONCRETE_MOTIFS,
    FULL_PAIR_CAP,
    MAX_RATING_GAP,
    MAX_SOLUTION_PLY_GAP,
    MIN_PLAYS,
)


@dataclass(frozen=True)
class Puzzle:
    puzzle_id: str
    fen: str
    presented_fen: str
    moves: tuple[str, ...]
    rating: int
    rating_deviation: int
    popularity: int
    plays: int
    motif: str
    game_url: str
    game_id: str
    solution_plies: int
    orientation: str
    split: str

    def json(self) -> dict[str, object]:
        value = asdict(self)
        value["moves"] = list(self.moves)
        return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _split(puzzle_id: str) -> str:
    value = int.from_bytes(hashlib.sha256(puzzle_id.encode("ascii")).digest()[:4], "big")
    bucket = value % 100
    return "train" if bucket < 90 else ("validation" if bucket < 95 else "test")


def _game_id(url: str) -> str:
    path = urlparse(url).path.strip("/")
    return path.split("/")[0] if path else url


def iter_rows(path: Path) -> Iterator[list[str]]:
    with path.open("rb") as compressed:
        reader = zstandard.ZstdDecompressor().stream_reader(compressed)
        with io.TextIOWrapper(reader, encoding="utf-8", newline="") as text:
            yield from csv.reader(text)


def parse_puzzle(row: list[str], rejection: Counter[str]) -> Puzzle | None:
    if len(row) < 10:
        rejection["malformed_columns"] += 1
        return None
    puzzle_id, fen, moves_text, rating_text, deviation_text = row[:5]
    popularity_text, plays_text, themes_text, game_url = row[5:9]
    try:
        rating = int(rating_text)
        deviation = int(deviation_text)
        popularity = int(popularity_text)
        plays = int(plays_text)
    except ValueError:
        rejection["malformed_numeric"] += 1
        return None
    if popularity < 0:
        rejection["negative_popularity"] += 1
        return None
    if plays < MIN_PLAYS:
        rejection["too_few_plays"] += 1
        return None
    themes = set(themes_text.split())
    if "mateIn1" in themes:
        rejection["mate_in_one"] += 1
        return None
    concrete = sorted(themes.intersection(CONCRETE_MOTIFS))
    if len(concrete) != 1:
        rejection["not_exactly_one_concrete_motif"] += 1
        return None
    moves = tuple(moves_text.split())
    if len(moves) < 2:
        rejection["missing_solution"] += 1
        return None
    try:
        board = chess.Board(fen)
        presented_fen = ""
        orientation = ""
        for index, uci in enumerate(moves):
            move = chess.Move.from_uci(uci)
            if move not in board.legal_moves:
                raise ValueError("illegal UCI move")
            board.push(move)
            if index == 0:
                presented_fen = board.fen(en_passant="fen")
                orientation = "white" if board.turn == chess.WHITE else "black"
    except (ValueError, chess.InvalidMoveError):
        rejection["illegal_replay"] += 1
        return None
    return Puzzle(
        puzzle_id=puzzle_id,
        fen=fen,
        presented_fen=presented_fen,
        moves=moves,
        rating=rating,
        rating_deviation=deviation,
        popularity=popularity,
        plays=plays,
        motif=concrete[0],
        game_url=game_url,
        game_id=_game_id(game_url),
        solution_plies=len(moves) - 1,
        orientation=orientation,
        split=_split(puzzle_id),
    )


def _pending_key(puzzle: Puzzle) -> tuple[str, str, int, int]:
    return (puzzle.split, puzzle.motif, puzzle.rating // 25, puzzle.solution_plies)


def _pop_match(
    pending: dict[tuple[str, str, int, int], list[Puzzle]],
    reference: Puzzle,
) -> Puzzle | None:
    choices: list[tuple[tuple[int, int, str], tuple[str, str, int, int], int, Puzzle]] = []
    center = reference.rating // 25
    for ply in range(max(1, reference.solution_plies - MAX_SOLUTION_PLY_GAP), reference.solution_plies + MAX_SOLUTION_PLY_GAP + 1):
        for bucket in range(max(0, center - 4), center + 5):
            key = (reference.split, reference.motif, bucket, ply)
            for index, candidate in enumerate(pending.get(key, ())):
                if abs(candidate.rating - reference.rating) > MAX_RATING_GAP:
                    continue
                if candidate.presented_fen == reference.presented_fen:
                    continue
                if candidate.game_id == reference.game_id:
                    continue
                score = (
                    abs(candidate.rating - reference.rating),
                    abs(candidate.solution_plies - reference.solution_plies),
                    candidate.puzzle_id,
                )
                choices.append((score, key, index, candidate))
    if not choices:
        return None
    _, key, index, candidate = min(choices, key=lambda item: item[0])
    values = pending[key]
    values.pop(index)
    if not values:
        del pending[key]
    return candidate


def pair_record(ordinal: int, target: Puzzle, reference: Puzzle) -> dict[str, object]:
    return {
        "ordinal": ordinal,
        "split": target.split,
        "motif": target.motif,
        "rating_gap": abs(target.rating - reference.rating),
        "solution_ply_gap": abs(target.solution_plies - reference.solution_plies),
        "target": target.json(),
        "reference": reference.json(),
    }


def build_bounded_full(path: Path, cap: int = FULL_PAIR_CAP) -> tuple[dict[str, object], list[dict[str, object]]]:
    rejection: Counter[str] = Counter()
    accepted: Counter[str] = Counter()
    split_pairs: Counter[str] = Counter()
    motif_pairs: Counter[str] = Counter()
    pending: dict[tuple[str, str, int, int], list[Puzzle]] = defaultdict(list)
    pair_digest = hashlib.sha256()
    validation_candidates: list[dict[str, object]] = []
    rows_examined = 0
    eligible = 0
    pair_count = 0
    for row in iter_rows(path):
        rows_examined += 1
        puzzle = parse_puzzle(row, rejection)
        if puzzle is None:
            continue
        eligible += 1
        accepted[puzzle.motif] += 1
        target = _pop_match(pending, puzzle)
        if target is None:
            pending[_pending_key(puzzle)].append(puzzle)
            continue
        pair_count += 1
        record = pair_record(pair_count, target, puzzle)
        canonical = __import__("json").dumps(record, sort_keys=True, separators=(",", ":"))
        pair_digest.update(canonical.encode("utf-8") + b"\n")
        split_pairs[target.split] += 1
        motif_pairs[target.motif] += 1
        if target.split == "validation" and len(validation_candidates) < 256:
            validation_candidates.append(record)
        if pair_count == cap:
            break
    census = {
        "schema_version": "task452-bounded-full-census/1",
        "pair_cap": cap,
        "rows_examined_to_reach_cap": rows_examined,
        "eligible_puzzles_examined": eligible,
        "accepted_pair_count": pair_count,
        "full_pair_digest": pair_digest.hexdigest(),
        "pair_distribution_by_split": dict(sorted(split_pairs.items())),
        "pair_distribution_by_motif": dict(sorted(motif_pairs.items())),
        "eligible_distribution_by_motif": dict(sorted(accepted.items())),
        "rejection_counts": dict(sorted(rejection.items())),
        "pending_unpaired_at_stop": sum(len(values) for values in pending.values()),
        "stopped_only_after_cap_reached": pair_count == cap,
    }
    return census, validation_candidates


def replay_states(puzzle: dict[str, object]) -> tuple[chess.Board, list[tuple[chess.Board, chess.Move | None]]]:
    moves = [chess.Move.from_uci(value) for value in puzzle["moves"]]
    board = chess.Board(str(puzzle["fen"]))
    board.push(moves[0])
    presented = board.copy(stack=False)
    states: list[tuple[chess.Board, chess.Move | None]] = [(presented.copy(stack=False), None)]
    for move in moves[1:]:
        if move not in board.legal_moves:
            raise ValueError(f"selection contains illegal move {move.uci()}")
        board.push(move)
        states.append((board.copy(stack=False), move))
    return presented, states
