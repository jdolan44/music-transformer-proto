import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from music_transformer import MusicTransformer
from octuple_tokenizer import OctupleTokenizer
from practice_dataset import PracticeDataset, collate_practice_batch

"""
personal notes on this training loop:
- it's doing a lot for me to pinpoint the exact issues. 
- Figure out what's too fancy (ex. f1 cutoff based on validation set)
- be one with the data! better data is a better starting place
- is the model better to integrate each note with its reference? or place them next to each other?
"""

CONFIG = dict(
    batch_size=16,
    epochs=200,
    learning_rate=1e-3,
    num_layers=2,
    num_heads=4,
    seed=0,
    embed_dim=64,
)

EXAMPLE_NUMBERS = {"late_onset": (9, 10, 24, 25), "wrong_pitch": (2, 10, 22, 25)}


def main():
    """Train the model, report validation metrics, and inspect selected test examples."""

    #do some magic with the config
    training_config = CONFIG.copy()
    batch_size = training_config.pop("batch_size")

    #declare tokenizer
    tokenizer = OctupleTokenizer()

    #train
    train_loader = load_data("train", batch_size=batch_size, tokenizer=tokenizer)
    model = train_model(train_loader, **training_config)

    #determine the best cutoff using validation data
    validation_loader = load_data("validation", batch_size=batch_size, tokenizer=tokenizer)
    cutoffs = determine_cutoffs(model, validation_loader)

    #run test cases
    test_loader = load_data("test", batch_size=batch_size, tokenizer=tokenizer)
    for goal, numbers in EXAMPLE_NUMBERS.items():
        for number in numbers:
            test_example(model, test_loader, cutoffs, number, goal=goal)


def load_data(split, *, batch_size, tokenizer):
    """Build a loader for one split, shuffling only the training split."""
    dataset = PracticeDataset(split=split, tokenizer=tokenizer)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=split == "train",
        collate_fn=collate_practice_batch,
    )


def train_model(
    train_loader, *, epochs, learning_rate, num_layers, seed, embed_dim, num_heads=4
):
    """Train from the supplied loader and return the model."""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    #building the model
    train = train_loader.dataset
    num_goals = len(train.goal_to_id)
    vocab_sizes = [len(vocab) for vocab in train.tokenizer.vocab]
    model = MusicTransformer(
        vocab_sizes,
        num_goals,
        num_layers=num_layers,
        num_heads=num_heads,
        embedding_dim=embed_dim,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    #making trainign weights for each goal. (hopefully punishes wrong notes more)
    positive_weights = compute_positive_weights(train, device)

    model.train()
    # dunno if I like this. but trains an epoch, returns the loss, and outputs it accordingly
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, positive_weights, device)
        if epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch} train loss {train_loss:.4f}")

    return model


def determine_cutoffs(model, validation_loader):
    """Select and report the best validation F1 cutoff for each practice goal."""
    validation_logits, validation_targets, validation_goals = collect_predictions(
        model, validation_loader
    )

    cutoffs = {}
    for goal, goal_id in validation_loader.dataset.goal_to_id.items():
        validation_mask = validation_goals == goal_id
        logits, targets = validation_logits[validation_mask], validation_targets[validation_mask]
        cutoff = best_f1_cutoff(logits, targets)
        cutoffs[goal] = cutoff
        print_metrics(f"Validation {goal}", logits, targets, cutoff)

    return cutoffs


@torch.inference_mode()
def test_example(model, test_loader, cutoffs, example_number, *, goal):
    """Print predictions for a one-based test example within the selected goal."""
    test = test_loader.dataset
    if goal not in test.goal_to_id:
        raise ValueError(f"Unknown practice goal {goal!r}")

    goal_id = test.goal_to_id[goal]
    examples = [example for example in test if example["goal_id"] == goal_id]
    if not 1 <= example_number <= len(examples):
        raise ValueError(f"Example number for {goal!r} must be between 1 and {len(examples)}")

    example = examples[example_number - 1]
    model.eval()
    device = next(model.parameters()).device
    batch = move_batch(collate_practice_batch([example]), device)
    logits = model(batch)[0]
    scores = logits.sigmoid()
    predictions = logits >= cutoffs[goal]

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


def train_epoch(model, train_loader, optimizer, positive_weights, device):
    """Train on every batch and return the average loss per unpadded note."""
    loss_sum = note_count = 0
    for batch in train_loader:
        batch = move_batch(batch, device)
        valid = ~batch["reference_padding_mask"]
        targets = batch["targets"][valid]
        example_weights = positive_weights[batch["goal_ids"]]
        # Give each real reference note its example's goal-specific weight.
        note_weights = example_weights[:, None].expand_as(valid)[valid]
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(
            model(batch)[valid], targets.float(), pos_weight=note_weights
        )
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * targets.numel()
        note_count += targets.numel()
    return loss_sum / note_count


def compute_positive_weights(train, device):
    """Return each goal's ratio of clean notes to error notes for training."""
    goal_to_id = train.goal_to_id
    num_goals = len(goal_to_id)
    positive_weights = torch.ones(num_goals, device=device)
    error_counts = [0] * num_goals
    note_counts = [0] * num_goals
    for example in train:
        goal_id = example["goal_id"]
        error_counts[goal_id] += example["targets"].sum().item()
        note_counts[goal_id] += example["targets"].numel()
    for goal, goal_id in goal_to_id.items():
        errors = error_counts[goal_id]
        notes = note_counts[goal_id]
        weight = (notes - errors) / errors if 0 < errors < notes else 1.0
        positive_weights[goal_id] = weight
        print(f"Training {goal}: {errors}/{notes} error notes, positive weight {weight:.2f}")
    return positive_weights


def move_batch(batch, device):
    """Move every tensor in a batch to the device where the model runs."""
    return {name: tensor.to(device) for name, tensor in batch.items()}


@torch.inference_mode()
def collect_predictions(model, loader):
    """Return aligned logits, labels, and goal IDs for every unpadded reference note."""
    model.eval()
    device = next(model.parameters()).device
    logits, targets, goal_ids = [], [], []
    for batch in loader:
        batch = move_batch(batch, device)
        valid = ~batch["reference_padding_mask"]
        logits.append(model(batch)[valid].cpu())
        targets.append(batch["targets"][valid].cpu())
        goal_ids.append(batch["goal_ids"][:, None].expand_as(valid)[valid].cpu())
    return torch.cat(logits), torch.cat(targets), torch.cat(goal_ids)


def best_f1_cutoff(logits, targets):
    """Find the logit threshold that maximizes error F1 on the supplied notes."""
    if not targets.any():
        # With no labeled errors, use a cutoff that flags no notes.
        return float("inf")

    scores, order = logits.sort(descending=True)
    # A cutoff includes every note tied at that score.
    last_at_score = torch.ones_like(scores, dtype=torch.bool)
    last_at_score[:-1] = scores[:-1] != scores[1:]
    # At each cutoff, F1 is twice the true positives divided by flagged plus actual errors.
    flagged = torch.arange(1, scores.numel() + 1, device=scores.device)
    f1 = 2 * targets[order].cumsum(0) / (flagged + targets.sum())
    return scores[last_at_score][f1[last_at_score].argmax()].item()


def print_metrics(label, logits, targets, cutoff):
    """Print loss and classification metrics using the supplied error cutoff."""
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


if __name__ == "__main__":
    main()
