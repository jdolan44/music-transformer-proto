"""Predict a goal-specific error logit for each reference note."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn

from octuple_dataset import PracticeBatch
from octuple_embedding import OctupleEmbedding


class PracticeInputEmbedding(nn.Module):
    """Build the encoder sequence from the goal and both Octuple note streams."""

    def __init__(self, vocab_sizes: Sequence[int], num_goals: int, embedding_dim: int):
        super().__init__()
        self.notes = OctupleEmbedding(vocab_sizes, embedding_dim)
        self.goals = nn.Embedding(num_goals, embedding_dim)
        self.markers = nn.Parameter(torch.empty(2, embedding_dim))
        nn.init.normal_(self.markers)

    def forward(
        self, reference_ids: Tensor, performance_ids: Tensor, goal_ids: Tensor
    ) -> Tensor:
        goal = self.goals(goal_ids).unsqueeze(1)
        markers = self.markers.unsqueeze(0).expand(goal.size(0), -1, -1)
        sequence = torch.cat(
            (
                goal,
                markers[:, :1],
                self.notes(reference_ids),
                markers[:, 1:],
                self.notes(performance_ids),
            ),
            dim=1,
        )

        # Number each note stream from zero so padding in one stream does not
        # shift the positions in the other stream.
        device = sequence.device
        positions = torch.cat(
            (
                torch.zeros(2, device=device),
                torch.arange(reference_ids.size(1), device=device),
                torch.zeros(1, device=device),
                torch.arange(performance_ids.size(1), device=device),
            )
        )
        width = sequence.size(-1)
        frequencies = torch.exp(
            torch.arange(0, width, 2, device=device) * (-math.log(10_000) / width)
        )
        angles = positions[:, None] * frequencies
        position_vectors = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
        return sequence + position_vectors[:, :width].to(sequence.dtype)


class MusicTransformer(nn.Module):
    """Run bidirectional attention over a collated practice batch."""

    def __init__(
        self,
        vocab_sizes: Sequence[int],
        num_goals: int,
        *,
        embedding_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.inputs = PracticeInputEmbedding(vocab_sizes, num_goals, embedding_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=4 * embedding_dim,
            dropout=dropout,
            batch_first=True,
        )
        # Reference padding can occur before real performance positions.
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.error_head = nn.Linear(embedding_dim, 1)

    def forward(self, batch: PracticeBatch) -> Tensor:
        """Return logits shaped like targets. Mask reference padding in the loss."""
        reference_ids = batch["reference_ids"]
        sequence = self.inputs(reference_ids, batch["performance_ids"], batch["goal_ids"])
        encoded = self.encoder(sequence, src_key_padding_mask=batch["encoder_padding_mask"])
        reference_notes = encoded[:, 2 : 2 + reference_ids.size(1)]
        return self.error_head(reference_notes).squeeze(-1)
