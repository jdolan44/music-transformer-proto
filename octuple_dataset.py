import json
from collections.abc import Iterable
from pathlib import Path
from typing import TypedDict

import torch
from miditok import Octuple
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

DEFAULT_MANIFEST = Path(__file__).resolve().parent / "data/prototype/manifest.json"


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
    """Load one example per MIDI pair for a specific practice goal."""

    def __init__(
        self,
        manifest_path: str | Path = DEFAULT_MANIFEST,
        *,
        split: str,
        tokenizer: Octuple, # tech debt note: tokenizer should be generalized
        goal: str,
    ):
        # load json
        manifest_path = Path(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        # load all performances
        rows = [row for row in manifest["performances"] if row["split"] == split]
        if not rows:
            raise ValueError(f"No performances found for split {split!r}")

        # Assign IDs from the full manifest so every split uses the same mapping.
        self.goal_to_id = {
            name: index
            for index, name in enumerate(manifest["metadata"]["error_categories"])
        }
        if goal not in self.goal_to_id:
            raise ValueError(f"Unknown practice goal {goal!r}")
        self.tokenizer = tokenizer

        # Several takes can share a reference. Cache by path during initialization
        # so each MIDI is tokenized once within this dataset.
        midi_ids: dict[Path, Tensor] = {}
        self.examples: list[PracticeExample] = []
        for row in rows:
            reference_path = manifest_path.parent / row["reference_midi"]
            performance_path = manifest_path.parent / row["performance_midi"]
            reference_ids = self._tokenize_midi(reference_path, midi_ids)
            performance_ids = self._tokenize_midi(performance_path, midi_ids)

            self.examples.append(
                PracticeExample(
                    reference_ids=reference_ids,
                    performance_ids=performance_ids,
                    goal_id=self.goal_to_id[goal],
                    targets=_build_targets(
                        row["errors"], goal, len(reference_ids), reference_path
                    ),
                )
            )

    def _tokenize_midi(self, path: Path, cache: dict[Path, Tensor]) -> Tensor:
        if path not in cache:
            sequences = self.tokenizer(path)
            if len(sequences) != 1 or not sequences[0].ids:
                raise ValueError(f"Expected one nonempty Octuple sequence in {path}")
            cache[path] = torch.tensor(sequences[0].ids, dtype=torch.long)
        return cache[path]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> PracticeExample:
        return self.examples[index]


def _build_targets(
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
