"""
    Torch-implemented Dataset for music practice examples.

    Data is pre-loaded and tokenized (via passed in tokenizer)

    Structure of each example: [goal] [ref] [notes...] [perf] [notes...]

    Each batch will have the same token length, and give padding information for each example. 
"""
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol, TypedDict

import torch
from miditok import TokSequence
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

DEFAULT_MANIFEST = Path(__file__).resolve().parent / "data/prototype/manifest.json"


class MidiTokenizer(Protocol):
    def tokenize_midi(self, midi_path: str | Path) -> list[TokSequence]: ...


class PracticeExample(TypedDict):
    # Each row is one note. Each column holds a token ID for one Octuple field.
    reference_ids: Tensor
    performance_ids: Tensor
    goal_id: int
    # One boolean per reference note, true when it has the selected error.
    targets: Tensor


class PracticeBatch(TypedDict):
    # MIDI tensors have shape [batch_size, padded_note_count, fields].
    reference_ids: Tensor
    performance_ids: Tensor
    # One goal ID per example, ready for a learned goal embedding.
    goal_ids: Tensor
    # Targets and the reference mask have shape [batch_size, padded_reference_count].
    targets: Tensor
    reference_padding_mask: Tensor
    # One boolean per encoder position. True means the position is padding.
    encoder_padding_mask: Tensor


class PracticeDataset(Dataset[PracticeExample]):
    """Load one example per MIDI pair and goal, using all manifest goals by default."""

    def __init__(
        self,
        manifest_path: str | Path = DEFAULT_MANIFEST,
        *,
        split: str,
        tokenizer: MidiTokenizer,
        goal: str | None = None,
    ):
        #gets all performances for the split
        manifest_path = Path(manifest_path)
        manifest = self._load_manifest(manifest_path)
        performances = self._get_performances_for_split(manifest, split)

        # Assign goal IDs from the full manifest so every split uses the same mapping.
        # structure: {"missed_pitch": 0, "late_onset": 1, ...}
        self.goal_to_id = {
            name: index
            for index, name in enumerate(manifest["metadata"]["error_categories"])
        }
        if goal is not None and goal not in self.goal_to_id:
            raise ValueError(f"Unknown practice goal {goal!r}")
        goals = self.goal_to_id if goal is None else (goal,)
        
        self.tokenizer = tokenizer

        # Several takes can share a reference. Cache by path during initialization
        # so each MIDI is tokenized once within this dataset.
        midi_cache: dict[Path, Tensor] = {}
        self.examples: list[PracticeExample] = []
        for performance in performances:
            reference_path = manifest_path.parent / performance["reference_midi"]
            performance_path = manifest_path.parent / performance["performance_midi"]
            reference_ids = self._tokenize_midi_with_cache(reference_path, midi_cache)
            performance_ids = self._tokenize_midi_with_cache(performance_path, midi_cache)

            self.examples.extend(
                PracticeExample(
                    reference_ids=reference_ids,
                    performance_ids=performance_ids,
                    goal_id=self.goal_to_id[practice_goal],
                    targets=self._build_targets(
                        performance["errors"], practice_goal, len(reference_ids), reference_path
                    ),
                )
                for practice_goal in goals
            )

    def _load_manifest(self, path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))

    def _get_performances_for_split(
        self, manifest: dict[str, Any], split: str
    ) -> list[dict[str, Any]]:
        performances = [
            performance
            for performance in manifest["performances"]
            if performance["split"] == split
        ]
        if not performances:
            raise ValueError(f"No performances found for split {split!r}")
        return performances

    def _tokenize_midi_with_cache(self, path: Path, cache: dict[Path, Tensor]) -> Tensor:
        if path not in cache:
            sequences = self.tokenizer.tokenize_midi(path)
            if len(sequences) != 1 or not sequences[0].ids:
                raise ValueError(f"Expected one nonempty token sequence in {path}")
            cache[path] = torch.tensor(sequences[0].ids, dtype=torch.long)
        return cache[path]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> PracticeExample:
        return self.examples[index]

    def _build_targets(
        self,
        errors: Iterable[tuple[int, str]],
        goal: str,
        note_count: int,
        reference_path: Path,
    ) -> Tensor:
        targets = torch.zeros(note_count, dtype=torch.bool)
        for note_index, error_type in errors:
            if not 0 <= note_index < note_count:
                raise ValueError(f"Invalid reference note index {note_index} in {reference_path}")
            if error_type == goal:
                targets[note_index] = True
        return targets


def _pad_notes(sequences: list[Tensor]) -> tuple[Tensor, Tensor]:
    """Pad one MIDI segment and mark the positions added by padding."""
    padded = pad_sequence(sequences, batch_first=True)
    lengths = torch.tensor([len(notes) for notes in sequences])
    positions = torch.arange(padded.size(1))
    return padded, positions >= lengths[:, None]


def collate_practice_batch(examples: list[PracticeExample]) -> PracticeBatch:
    """Pad both segments and build the mask for [GOAL] [REF] ref [PERF] perf."""
    reference_ids, reference_padding = _pad_notes(
        [example["reference_ids"] for example in examples]
    )
    performance_ids, performance_padding = _pad_notes(
        [example["performance_ids"] for example in examples]
    )
    # The goal and both segment markers are real positions in every example.
    markers = torch.zeros((len(examples), 3), dtype=torch.bool)

    return PracticeBatch(
        reference_ids=reference_ids,
        performance_ids=performance_ids,
        goal_ids=torch.tensor([example["goal_id"] for example in examples]),
        # Target padding is also False. Use the reference mask to exclude those
        # positions from the loss and keep genuine False targets in training.
        targets=pad_sequence([example["targets"] for example in examples], batch_first=True),
        reference_padding_mask=reference_padding,
        encoder_padding_mask=torch.cat(
            # Match the encoder layout, including padding before the PERF marker.
            (markers[:, :2], reference_padding, markers[:, 2:], performance_padding),
            dim=1,
        ),
    )
