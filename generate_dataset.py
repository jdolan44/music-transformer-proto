"""Generate the paired practice MIDI dataset and its error labels."""

import json
import random
from pathlib import Path

import pretty_midi

ROOT = Path(__file__).resolve().parent / "data" / "prototype"
TEMPO_BPM = 120
TICKS_PER_BEAT = 480
NOTE_SPACING_TICKS = TICKS_PER_BEAT
NOTE_DURATION_TICKS = TICKS_PER_BEAT // 2
SECONDS_PER_TICK = 60 / (TEMPO_BPM * TICKS_PER_BEAT)
SHORT_DELAYS_TICKS = (60, 120, 180)
LATE_THRESHOLD_TICKS = 60
BASE_VARIANTS = ("clean", "pitch", "late_short", "late_long", "mixed")
TRAIN_VARIANTS = ("clean", "near_miss", "pitch", "timing", "mixed")
EXTRA_TAKES_PER_VARIANT = 4
VELOCITY = 80
PITCH_CLASSES = "C C-sharp D E-flat E F F-sharp G A-flat A B-flat B".split()
MAJOR = (0, 2, 4, 5, 7, 9, 11, 12)
MINOR = (0, 2, 3, 5, 7, 8, 10, 12)
EXERCISES = {
    "major_scale": MAJOR + MAJOR[-2::-1],
    "natural_minor_scale": MINOR + MINOR[-2::-1],
    "arpeggio": (0, 4, 7, 12, 16, 19, 24, 19, 16, 12, 7, 4, 0),
}
KEY_SPLITS = {
    "train": (0, 1, 2, 4, 5, 7, 9, 10),
    "validation": (3, 6),
    "test": (8, 11),
}


def write_midi(relative_path, pitches, onset_ticks, durations=None):
    """Write one piano track, converting manifest ticks to seconds for pretty_midi."""
    midi = pretty_midi.PrettyMIDI(initial_tempo=TEMPO_BPM, resolution=TICKS_PER_BEAT)
    piano = pretty_midi.Instrument(program=0)
    if durations is None:
        durations = [NOTE_DURATION_TICKS] * len(pitches)
    for pitch, onset, duration in zip(pitches, onset_ticks, durations, strict=True):
        piano.notes.append(pretty_midi.Note(
            velocity=VELOCITY,
            pitch=pitch,
            start=onset * SECONDS_PER_TICK,
            end=(onset + duration) * SECONDS_PER_TICK,
        ))
    midi.instruments.append(piano)
    midi.write(str(ROOT / relative_path))


def performance_errors(variant, note_count, rng):
    """Return per-note pitch changes, onset delays, and their manifest labels."""
    pitch_changes = [0] * note_count
    delays = [0] * note_count
    pitch_error_indices = []

    if variant == "pitch":
        pitch_error_indices = rng.sample(range(note_count), 2)
    elif variant == "late_short":
        note_index = rng.randrange(note_count - 1)
        delays[note_index] = rng.choice(SHORT_DELAYS_TICKS)
    elif variant == "late_long":
        # A multi-beat shift needs to move the following notes to preserve their order.
        first_late_note = note_count - rng.randint(3, 6)
        delay = rng.randint(2, 4) * TICKS_PER_BEAT + TICKS_PER_BEAT // 4
        for note_index in range(first_late_note, note_count):
            delays[note_index] = delay
    elif variant == "mixed":
        # Leave at least one on-time note between the two delayed notes.
        first_late_note = rng.randrange(note_count - 3)
        second_late_note = rng.randrange(first_late_note + 2, note_count - 1)
        delays[first_late_note] = rng.choice(SHORT_DELAYS_TICKS)
        delays[second_late_note] = rng.choice(SHORT_DELAYS_TICKS)
        on_time_notes = [index for index, delay in enumerate(delays) if delay == 0]
        pitch_error_indices = [rng.choice(on_time_notes), rng.choice((first_late_note, second_late_note))]

    for note_index in pitch_error_indices:
        pitch_changes[note_index] = rng.choice((-2, -1, 1, 2))

    return pitch_changes, delays, error_labels(pitch_changes, delays)


def error_labels(pitch_changes, delays):
    errors = []
    for note_index, (pitch_change, delay) in enumerate(zip(pitch_changes, delays, strict=True)):
        if pitch_change:
            errors.append([note_index, "wrong_pitch"])
        if delay >= LATE_THRESHOLD_TICKS:
            errors.append([note_index, "late_onset"])
    return errors


def training_take(variant, take_index, note_count, rng):
    """Add variation while keeping exactly one performance note per reference note."""
    note_indices = range(note_count)
    pitch_changes = [0] * note_count
    delays = [0] * note_count
    durations = rng.choices((120, 150, 180, 210, 240), k=note_count)

    if variant == "near_miss":
        # One tokenizer position late, below the two-position error threshold.
        for index in rng.sample(note_indices, rng.randint(1, 5)):
            delays[index] = 30
    elif variant in ("timing", "mixed"):
        count = rng.randint(1, 5)
        if take_index % 2:
            # A local timing drift that recovers before the end of the exercise.
            start = rng.randrange(1, note_count - count)
            for offset in range(count):
                delays[start + offset] = 60 + 30 * offset
        else:
            for index in rng.sample(note_indices, count):
                delays[index] = rng.choice((60, 90, 120, 150, 180, 210))

    if variant in ("pitch", "mixed"):
        count = rng.randint(1, 5)
        for index in rng.sample(note_indices, count):
            pitch_changes[index] = rng.choice((-5, -3, -2, -1, 1, 2, 3, 5))

    return pitch_changes, delays, durations


def generate():
    rng = random.Random(20261207)
    training_rng = random.Random(20261208)
    (ROOT / "reference").mkdir(parents=True, exist_ok=True)
    (ROOT / "performance").mkdir(exist_ok=True)
    rows = []
    for split, keys in KEY_SPLITS.items():
        for key in keys:
            for family, intervals in EXERCISES.items():
                exercise_id = f"{PITCH_CLASSES[key].lower()}_{family}"
                reference = f"reference/{exercise_id}.mid"
                pitches = [60 + key + interval for interval in intervals]
                onsets = [index * NOTE_SPACING_TICKS for index in range(len(pitches))]
                write_midi(reference, pitches, onsets)

                takes = [(variant, None) for variant in BASE_VARIANTS]
                if split == "train":
                    takes.extend(
                        (variant, take_index)
                        for variant in TRAIN_VARIANTS
                        for take_index in range(1, EXTRA_TAKES_PER_VARIANT + 1)
                    )

                for variant, take_index in takes:
                    if take_index is None:
                        pitch_changes, delays, errors = performance_errors(variant, len(pitches), rng)
                        durations = None
                        filename = f"{exercise_id}_{variant}.mid"
                    else:
                        pitch_changes, delays, durations = training_take(
                            variant, take_index, len(pitches), training_rng
                        )
                        errors = error_labels(pitch_changes, delays)
                        filename = f"{exercise_id}_train_{variant}_{take_index:02d}.mid"
                    performance = f"performance/{filename}"
                    performance_pitches = [
                        pitch + change for pitch, change in zip(pitches, pitch_changes, strict=True)
                    ]
                    performance_onsets = [
                        onset + delay for onset, delay in zip(onsets, delays, strict=True)
                    ]
                    write_midi(performance, performance_pitches, performance_onsets, durations)
                    row = {
                        "exercise_id": exercise_id,
                        "split": split,
                        "family": family,
                        "tonic": PITCH_CLASSES[key],
                        "variant": variant,
                        "reference_midi": reference,
                        "performance_midi": performance,
                        "errors": errors,
                        "pitch_delta_semitones": pitch_changes,
                        "onset_delay_ticks": delays,
                    }
                    rows.append(row)

    manifest = {
        "metadata": {
            "exercise_categories": list(EXERCISES),
            "error_categories": sorted({error_type for row in rows for _, error_type in row["errors"]}),
        },
        "performances": rows,
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generate()
