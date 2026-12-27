
import os
import time
import copy

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.data_loader import create_dataloaders, CLASS_TO_IDX
from src.model import build_model


# ==========================================
# CONFIGURATION
# ==========================================

EPOCHS = 5
BATCH_SIZE = 32

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "models/centralized_resnet18_full_finetuned.pth"

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

NUM_CLASSES = len(CLASS_TO_IDX)

EARLY_STOPPING_PATIENCE = 3


# ==========================================
# TRAINING FUNCTION
# ==========================================

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    running_loss = 0.0
    all_predictions = []
    all_labels = []

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)

    accuracy = accuracy_score(all_labels, all_predictions)

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return epoch_loss, accuracy, macro_f1


# ==========================================
# VALIDATION FUNCTION
# ==========================================

def evaluate(model, loader, criterion):

    model.eval()

    running_loss = 0.0
    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)

    accuracy = accuracy_score(all_labels, all_predictions)

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return epoch_loss, accuracy, macro_f1


# ==========================================
# MAIN TRAINING
# ==========================================

def main():

    print("\nFULL RESNET-18 FINE-TUNING")
    print("=" * 50)

    print("Device:", DEVICE)

    # Load complete dataset splits
    print("\nLoading HAM10000 dataset...")

    train_loader, val_loader, test_loader, class_weights = (
        create_dataloaders(batch_size=BATCH_SIZE)
    )

    print("\nDATASET SUMMARY")
    print("-" * 40)

    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))
    print("Testing images:", len(test_loader.dataset))

    print(
        "Total images:",
        len(train_loader.dataset)
        + len(val_loader.dataset)
        + len(test_loader.dataset)
    )

    # Build pretrained ResNet-18
    print("\nLoading pretrained ResNet-18...")

    model = build_model(pretrained=True)

    model = model.to(DEVICE)

    # Unfreeze every layer
    for parameter in model.parameters():
        parameter.requires_grad = True

    print("All ResNet-18 layers are trainable.")

    # Class weights: square-root inverse frequency
    weights = class_weights.float()

    weights = torch.sqrt(weights)

    weights = weights / weights.mean()

    weights = weights.to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        weight=weights,
        label_smoothing=0.05
    )

    # Discriminative learning rates
    optimizer = optim.AdamW(
        [
            {
                "params": list(model.conv1.parameters())
                + list(model.bn1.parameters()),
                "lr": 0.00001
            },
            {
                "params": model.layer1.parameters(),
                "lr": 0.00001
            },
            {
                "params": model.layer2.parameters(),
                "lr": 0.00002
            },
            {
                "params": model.layer3.parameters(),
                "lr": 0.00005
            },
            {
                "params": model.layer4.parameters(),
                "lr": 0.0001
            },
            {
                "params": model.fc.parameters(),
                "lr": 0.0005
            }
        ],
        weight_decay=0.0001
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=1
    )

    best_val_f1 = 0.0
    best_epoch = 0
    patience_counter = 0

    best_model_weights = copy.deepcopy(model.state_dict())

    # ==========================================
    # EPOCH LOOP
    # ==========================================

    for epoch in range(EPOCHS):

        start_time = time.time()

        print("\n" + "=" * 50)
        print(f"EPOCH {epoch + 1}/{EPOCHS}")
        print("=" * 50)

        train_loss, train_acc, train_f1 = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_acc, val_f1 = evaluate(
            model,
            val_loader,
            criterion
        )

        scheduler.step(val_f1)

        elapsed = time.time() - start_time

        print("\nTRAINING RESULTS")
        print(f"Loss:     {train_loss:.4f}")
        print(f"Accuracy: {train_acc:.4f}")
        print(f"Macro F1: {train_f1:.4f}")

        print("\nVALIDATION RESULTS")
        print(f"Loss:     {val_loss:.4f}")
        print(f"Accuracy: {val_acc:.4f}")
        print(f"Macro F1: {val_f1:.4f}")

        print(f"\nTime taken: {elapsed / 60:.2f} minutes")

        # Save best checkpoint using validation macro F1
        if val_f1 > best_val_f1:

            best_val_f1 = val_f1
            best_epoch = epoch + 1

            best_model_weights = copy.deepcopy(
                model.state_dict()
            )

            torch.save(
                {
                    "epoch": best_epoch,
                    "model_state_dict": best_model_weights,
                    "validation_accuracy": val_acc,
                    "validation_macro_f1": val_f1,
                    "class_to_idx": CLASS_TO_IDX
                },
                MODEL_PATH
            )

            print("\nBest model checkpoint saved!")

            patience_counter = 0

        else:

            patience_counter += 1

            print(
                f"\nNo validation improvement: "
                f"{patience_counter}/{EARLY_STOPPING_PATIENCE}"
            )

        # Early stopping
        if patience_counter >= EARLY_STOPPING_PATIENCE:

            print("\nEarly stopping activated.")
            break

    # ==========================================
    # FINAL TEST EVALUATION
    # ==========================================

    print("\n" + "=" * 50)
    print("FINAL TEST EVALUATION")
    print("=" * 50)

    model.load_state_dict(best_model_weights)

    test_loss, test_acc, test_f1 = evaluate(
        model,
        test_loader,
        criterion
    )

    print(f"\nBest epoch: {best_epoch}")

    print(f"Best validation Macro F1: {best_val_f1:.4f}")

    print(f"Test Loss:     {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc * 100:.2f}%")
    print(f"Test Macro F1: {test_f1:.4f}")

    # Detailed classification report
    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)

            outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.numpy())

    class_names = [
        name for name, index in
        sorted(CLASS_TO_IDX.items(), key=lambda item: item[1])
    ]

    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
        target_names=class_names,
        zero_division=0
    )

    print("\nCLASSIFICATION REPORT")
    print("-" * 50)
    print(report)

    with open(
        "results/full_finetuning_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write("FULL RESNET-18 FINE-TUNING RESULTS\n\n")
        file.write(f"Best epoch: {best_epoch}\n")
        file.write(f"Test accuracy: {test_acc * 100:.2f}%\n")
        file.write(f"Test macro F1: {test_f1:.4f}\n\n")
        file.write(report)

    print("\nModel saved at:", MODEL_PATH)
    print("Report saved at: results/full_finetuning_report.txt")


if __name__ == "__main__":
    main()
