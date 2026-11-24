from argparse import ArgumentParser

import torch
from torch import nn
from torch.utils.data import DataLoader

from music_transformer import MusicTransformer
from octuple_dataset import PracticeDataset, collate_practice_batch
from octuple_tokenizer import create_octuple_tokenizer


def main():
    parser = ArgumentParser(description="Train and test one practice goal.")
    parser.add_argument("--goal", choices=("late_onset", "wrong_pitch"), default="late_onset")
    goal = parser.parse_args().goal

    torch.manual_seed(0)
    device = torch.device("cuda")
    tokenizer = create_octuple_tokenizer()
    train = PracticeDataset(split="train", tokenizer=tokenizer, goal=goal)
    test = PracticeDataset(split="test", tokenizer=tokenizer, goal=goal)
    train_loader = DataLoader(train, batch_size=16, shuffle=True, collate_fn=collate_practice_batch)

    vocab_sizes = [len(vocab) for vocab in tokenizer.vocab]
    model = MusicTransformer(vocab_sizes, len(train.goal_to_id)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    error_notes = sum(example["targets"].sum().item() for example in train)
    total_notes = sum(example["targets"].numel() for example in train)
    positive_weight = (total_notes - error_notes) / max(1, error_notes)
    train_loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(positive_weight, device=device)
    )
    print(f"Training {goal}: {error_notes}/{total_notes} error notes, positive weight {positive_weight:.2f}")
    loss_fn = nn.BCEWithLogitsLoss()

    model.train()
    num_epochs = 1000
    for epoch in range(1, num_epochs):
        loss_sum = note_count = 0
        for batch in train_loader:
            batch = move_batch(batch, device)
            valid = ~batch["reference_padding_mask"]
            targets = batch["targets"][valid]
            optimizer.zero_grad()
            loss = train_loss_fn(model(batch)[valid], targets.float())
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * targets.numel()
            note_count += targets.numel()
        if epoch % 10 == 0:
            print(f"Epoch {epoch} train loss {loss_sum / note_count:.4f}")

    evaluate_overall(model, test, loss_fn)
    example_numbers = (9, 10, 24, 25) if goal == "late_onset" else (2, 10, 22, 25)
    for example_number in example_numbers:
        evaluate_case(model, test, example_number=example_number, goal=goal)


def move_batch(batch, device):
    return {name: tensor.to(device) for name, tensor in batch.items()}


@torch.inference_mode()
def evaluate_overall(model, test, loss_fn):
    test_loader = DataLoader(test, batch_size=16, collate_fn=collate_practice_batch)
    model.eval()
    device = next(model.parameters()).device
    loss_sum = note_count = correct = true_positive = predicted_positive = actual_positive = 0
    for batch in test_loader:
        batch = move_batch(batch, device)
        valid = ~batch["reference_padding_mask"]
        logits = model(batch)[valid]
        targets = batch["targets"][valid]
        predictions = logits >= 0
        loss_sum += loss_fn(logits, targets.float()).item() * targets.numel()
        note_count += targets.numel()
        correct += (predictions == targets).sum().item()
        true_positive += (predictions & targets).sum().item()
        predicted_positive += predictions.sum().item()
        actual_positive += targets.sum().item()

    f1 = 2 * true_positive / max(1, predicted_positive + actual_positive)
    print(f"Test loss {loss_sum / note_count:.4f}, accuracy {correct / note_count:.1%}, error F1 {f1:.3f}")
    print(f"Error notes detected {true_positive}/{actual_positive}, flagged {predicted_positive}")


@torch.inference_mode()
def evaluate_case(model, test, *, example_number, goal="late_onset"):
    model.eval()
    example = test[example_number - 1]
    device = next(model.parameters()).device
    batch = move_batch(collate_practice_batch([example]), device)
    scores = model(batch)[0].sigmoid()

    error_label, correct_label = ("late", "on time") if goal == "late_onset" else ("wrong pitch", "correct pitch")
    print(f"\nTest example {example_number} ({goal})")
    print(f"{'Note':>4}  {'Actual':<13}  {'Predicted':<13}  {'Error score':>11}")
    for note, (target, score) in enumerate(
        zip(example["targets"].tolist(), scores.tolist(), strict=True), start=1
    ):
        actual = error_label if target else correct_label
        predicted = error_label if score >= 0.5 else correct_label
        print(f"{note:>4}  {actual:<13}  {predicted:<13}  {score:>11.3f}")


if __name__ == "__main__":
    main()
