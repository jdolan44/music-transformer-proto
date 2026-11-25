from collections.abc import Sequence

import torch
from torch import Tensor, nn


class NoteEmbedding(nn.Module):
    """Embed each note as one vector by summing its field embeddings."""

    def __init__(self, vocab_sizes: Sequence[int], embedding_dim: int = 64):
        """Accept one vocabulary size per field in token column order."""
        super().__init__()
        self.field_embeddings = nn.ModuleList(
            nn.Embedding(size, embedding_dim) for size in vocab_sizes
        )

    def forward(self, token_ids: Tensor) -> Tensor:
        """Map (..., notes, fields) token IDs to (..., notes, embedding_dim)."""
        if token_ids.ndim < 2 or token_ids.shape[-1] != len(self.field_embeddings):
            raise ValueError("Expected one token ID per field for each note")

        field_vectors = [
            embedding(token_ids[..., field])
            for field, embedding in enumerate(self.field_embeddings)
        ]
        return torch.stack(field_vectors, dim=0).sum(dim=0)


def main():
    from pathlib import Path

    from octuple_tokenizer import OctupleTokenizer

    # find path of one midi file
    midi_path = Path(__file__).resolve().parent / "data/prototype/reference/g_major_scale.mid"

    # tokenize the midi
    tokenizer = OctupleTokenizer()
    sequence = tokenizer.tokenize_midi(midi_path)[0]

    #convert tokens into a tensor
    token_ids = torch.tensor(sequence.ids, dtype=torch.long)

    #embed
    embedding = NoteEmbedding([len(vocab) for vocab in tokenizer.vocab])
    note_vectors = embedding(token_ids)
    
    print(f"{midi_path.name}: {tuple(token_ids.shape)} token IDs -> {tuple(note_vectors.shape)} note embeddings")


if __name__ == "__main__":
    main()
