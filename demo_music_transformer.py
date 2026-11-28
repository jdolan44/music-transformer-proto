from argparse import ArgumentParser

import torch
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader

from music_transformer import MusicTransformer
from octuple_tokenizer import OctupleTokenizer
from practice_dataset import PracticeDataset, collate_practice_batch


EXAMPLE_NUMBERS = {"late_onset": (9, 10, 24, 25), "wrong_pitch": (2, 10, 22, 25)}


def main():
    parser = ArgumentParser(description="Train one model on both practice goals.")
    parser.add_argument("--epochs", type=int, default=200)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = OctupleTokenizer()
    train_sets = {
        goal: PracticeDataset(split="train", tokenizer=tokenizer, goal=goal)
        for goal in EXAMPLE_NUMBERS
    }
    train_loader = DataLoader(
        ConcatDataset(list(train_sets.values())),
        batch_size=16,
        shuffle=True,
        collate_fn=collate_practice_batch,
    )

    goal_to_id = train_sets["late_onset"].goal_to_id
    vocab_sizes = [len(vocab) for vocab in tokenizer.vocab]
    model = MusicTransformer(vocab_sizes, len(goal_to_id), num_layers=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    positive_weights = torch.ones(len(goal_to_id), device=device)
    for goal, dataset in train_sets.items():
        errors = sum(example["targets"].sum().item() for example in dataset)
        notes = sum(example["targets"].numel() for example in dataset)
        weight = (notes - errors) / errors if 0 < errors < notes else 1.0
        positive_weights[goal_to_id[goal]] = weight
        print(f"Training {goal}: {errors}/{notes} error notes, positive weight {weight:.2f}")

    model.train()
    for epoch in range(1, args.epochs + 1):
        loss_sum = note_count = 0
        for batch in train_loader:
            batch = move_batch(batch, device)
            valid = ~batch["reference_padding_mask"]
            targets = batch["targets"][valid]
            example_weights = positive_weights[batch["goal_ids"]]
            note_weights = example_weights[:, None].expand_as(valid)[valid]
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(
                model(batch)[valid], targets.float(), pos_weight=note_weights
            )
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * targets.numel()
            note_count += targets.numel()

        if epoch % 10 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch} train loss {loss_sum / note_count:.4f}")

    for goal, example_numbers in EXAMPLE_NUMBERS.items():
        validation = PracticeDataset(split="validation", tokenizer=tokenizer, goal=goal)
        validation_logits, validation_targets = collect_predictions(model, validation)
        cutoff = best_f1_cutoff(validation_logits, validation_targets)
        print_metrics(f"Validation {goal}", validation_logits, validation_targets, cutoff)

        test = PracticeDataset(split="test", tokenizer=tokenizer, goal=goal)
        test_logits, test_targets = collect_predictions(model, test)
        print_metrics(f"Test {goal}", test_logits, test_targets, cutoff)
        for example_number in example_numbers:
            if example_number <= len(test):
                evaluate_case(model, test, example_number=example_number, goal=goal, cutoff=cutoff)


def move_batch(batch, device):
    return {name: tensor.to(device) for name, tensor in batch.items()}


@torch.inference_mode()
def collect_predictions(model, dataset):
    loader = DataLoader(dataset, batch_size=16, collate_fn=collate_practice_batch)
    model.eval()
    device = next(model.parameters()).device
    logits, targets = [], []
    for batch in loader:
        batch = move_batch(batch, device)
        valid = ~batch["reference_padding_mask"]
        logits.append(model(batch)[valid].cpu())
        targets.append(batch["targets"][valid].cpu())
    return torch.cat(logits), torch.cat(targets)


def best_f1_cutoff(logits, targets):
    if not targets.any():
        return float("inf")

    scores, order = logits.sort(descending=True)
    # A cutoff includes every note tied at that score.
    last_at_score = torch.ones_like(scores, dtype=torch.bool)
    last_at_score[:-1] = scores[:-1] != scores[1:]
    flagged = torch.arange(1, scores.numel() + 1, device=scores.device)
    f1 = 2 * targets[order].cumsum(0) / (flagged + targets.sum())
    return scores[last_at_score][f1[last_at_score].argmax()].item()


def print_metrics(label, logits, targets, cutoff):
    predictions = logits >= cutoff
    true_positive = (predictions & targets).sum().item()
    flagged = predictions.sum().item()
    errors = targets.sum().item()
    precision = true_positive / max(1, flagged)
    recall = true_positive / max(1, errors)
    f1 = 2 * true_positive / max(1, flagged + errors)
    loss = F.binary_cross_entropy_with_logits(logits, targets.float()).item()
    accuracy = (predictions == targets).float().mean().item()
    print(f"{label}: logit cutoff {cutoff:.4f}, loss {loss:.4f}, accuracy {accuracy:.1%}")
    print(
        f"Precision {precision:.1%}, recall {recall:.1%}, error F1 {f1:.3f}, "
        f"TP {true_positive}, FP {flagged - true_positive}, FN {errors - true_positive}"
    )


@torch.inference_mode()
def evaluate_case(model, test, *, example_number, goal, cutoff):
    model.eval()
    example = test[example_number - 1]
    device = next(model.parameters()).device
    batch = move_batch(collate_practice_batch([example]), device)
    logits = model(batch)[0]
    scores = logits.sigmoid()
    predictions = logits >= cutoff

    error_label, correct_label = (
        ("late", "on time") if goal == "late_onset" else ("wrong pitch", "correct pitch")
    )
    print(f"\nTest example {example_number} ({goal})")
    print(f"{'Note':>4}  {'Actual':<13}  {'Predicted':<13}  {'Error score':>11}")
    notes = zip(example["targets"].tolist(), predictions.tolist(), scores.tolist(), strict=True)
    for note, (target, prediction, score) in enumerate(notes, start=1):
        actual = error_label if target else correct_label
        predicted = error_label if prediction else correct_label
        print(f"{note:>4}  {actual:<13}  {predicted:<13}  {score:>11.3f}")


if __name__ == "__main__":
    main()
