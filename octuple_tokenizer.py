from pathlib import Path

from miditok import Octuple, TokenizerConfig, TokSequence


class OctupleTokenizer:
    """MidiTok's Octuple tokenizer with the project's token settings."""

    def __init__(self) -> None:
        self._tokenizer = Octuple(
            TokenizerConfig(
                beat_res={(0, 16): 16}, #resolution of a beat
                use_velocities=False,
                use_time_signatures=False,
            )
        )

    @property
    def vocab(self) -> list[dict[str, int]]:
        return self._tokenizer.vocab

    def tokenize_midi(self, midi_path: str | Path) -> list[TokSequence]:
        """Return the Octuple token sequences for a MIDI file."""
        return self._tokenizer.encode(Path(midi_path))


def main():
    midi_path = (
        Path(__file__).resolve().parent
        / "data"
        / "prototype"
        / "reference"
        / "g_major_scale.mid"
    )
    sequences = OctupleTokenizer().tokenize_midi(midi_path)

    print(f"Octuple tokens for {midi_path.name}")
    for sequence in sequences:
        for note_tokens in sequence.tokens:
            print(note_tokens)


if __name__ == "__main__":
    main()
