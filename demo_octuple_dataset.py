import torch
from torch.utils.data import DataLoader, Subset

from octuple_dataset import PracticeDataset, collate_practice_batch
from octuple_embedding import OctupleEmbedding
from octuple_tokenizer import create_octuple_tokenizer


def main():
    tokenizer = create_octuple_tokenizer()
    dataset = PracticeDataset(split="train", tokenizer=tokenizer, goal="late_onset")

    # Pick a take with a timing error and a different-length take to show padding.
    first_index = next(i for i, example in enumerate(dataset) if example["targets"].any())
    first = dataset[first_index]
    second_index = next(
        i
        for i, example in enumerate(dataset)
        if len(example["reference_ids"]) != len(first["reference_ids"])
    )
    examples = Subset(dataset, [first_index, second_index])
    loader = DataLoader(examples, batch_size=2, collate_fn=collate_practice_batch)
    batch = next(iter(loader))

    print(f"Practice goal: late_onset (ID {first['goal_id']})")
    print("\nFirst example, before padding")
    print("Note  Reference token IDs  Performance token IDs  Timing target")
    # This generated dataset has one played note per expected note, in order.
    for index, (reference, performance, target) in enumerate(
        zip(first["reference_ids"], first["performance_ids"], first["targets"], strict=True),
        start=1,
    ):
        label = "late" if target else "on time"
        print(f"{index:>4}  {str(reference.tolist()):<19}  {str(performance.tolist()):<21}  {label}")

    print("\nBatch shapes")
    for name, tensor in batch.items():
        print(f"  {name:<24} {tuple(tensor.shape)}")

    print("\nReference padding mask (1 = ignore this note in the loss)")
    print(batch["reference_padding_mask"].int())
    print("\nEncoder padding mask (1 = ignore this position in attention)")
    print("[GOAL] [REF] reference notes [PERF] performance notes")
    for row in batch["encoder_padding_mask"].int().tolist():
        reference_end = 2 + batch["reference_ids"].size(1)
        segments = (row[:1], row[1:2], row[2:reference_end], row[reference_end:reference_end + 1], row[reference_end + 1:])
        print(" | ".join(" ".join(map(str, segment)) for segment in segments))

    embedding = OctupleEmbedding([len(vocab) for vocab in tokenizer.vocab])
    with torch.no_grad():
        reference_vectors = embedding(batch["reference_ids"])
        performance_vectors = embedding(batch["performance_ids"])
    print("\nAfter OctupleEmbedding (batch, padded notes, embedding width)")
    print(f"  reference   {tuple(reference_vectors.shape)}")
    print(f"  performance {tuple(performance_vectors.shape)}")


if __name__ == "__main__":
    main()
