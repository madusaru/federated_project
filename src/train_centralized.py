
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

from torch.utils.data import DataLoader

from src.data_loader import (
    create_dataloaders,
    CLASS_TO_IDX,
    NUM_CLASSES
)

from src.model import build_model


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

EPOCHS = 5
BATCH_SIZE = 32

LAYER4_LR = 0.0001
FC_LR = 0.0005

WEIGHT_DECAY = 0.0001
PATIENCE = 3
RANDOM_STATE = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = Path(
    "models/centralized_resnet18_full.pth"
)

MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)

torch.set_num_threads(4)


# --------------------------------------------------
# 2. CLASS WEIGHTS
# --------------------------------------------------

def calculate_class_weights(train_dataset):

    labels = train_dataset.dataframe["label"].to_numpy()

    counts = np.bincount(
        labels,
        minlength=NUM_CLASSES
    )

    if np.any(counts == 0):
        raise ValueError(
            "One or more classes are missing from training data."
        )

    # Square-root inverse-frequency weighting
    weights = np.sqrt(
        len(labels) / (NUM_CLASSES * counts)
    )

    # Normalize weights to have a mean of 1
    weights = weights / weights.mean()

    class_weights = torch.tensor(
        weights,
        dtype=torch.float32
    )

    print("\nTRAINING CLASS DISTRIBUTION")
    print("------------------------------")

    for class_name, class_index in CLASS_TO_IDX.items():

        print(
            f"{class_name}: {counts[class_index]}"
        )

    print("\nClass weights:")
    print(class_weights)

    return class_weights


# --------------------------------------------------
# 3. EVALUATION
# --------------------------------------------------

def evaluate_model(model, data_loader, criterion):

    model.eval()

    total_loss = 0.0
    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in data_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item()

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            all_labels.extend(
                labels.cpu().tolist()
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

    avg_loss = total_loss / max(len(data_loader), 1)

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return (
        avg_loss,
        accuracy,
        macro_f1,
        all_labels,
        all_predictions
    )


# --------------------------------------------------
# 4. PREPARE FULL DATASET
# --------------------------------------------------

def prepare_data():

    print("\nLoading complete HAM10000 dataset...")

    train_loader, val_loader, test_loader, _ = (
        create_dataloaders(
            batch_size=BATCH_SIZE
        )
    )

    train_dataset = train_loader.dataset

    class_weights = calculate_class_weights(
        train_dataset
    )

    # Recreate loaders with explicit settings
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=False
    )

    val_loader = DataLoader(
        val_loader.dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_loader.dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("\nFULL DATASET EXPERIMENT")
    print("==============================")

    print(
        "Training images:",
        len(train_loader.dataset)
    )

    print(
        "Validation images:",
        len(val_loader.dataset)
    )

    print(
        "Testing images:",
        len(test_loader.dataset)
    )

    print(
        "Total images:",
        len(train_loader.dataset)
        + len(val_loader.dataset)
        + len(test_loader.dataset)
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        class_weights
    )


# --------------------------------------------------
# 5. TRAINING
# --------------------------------------------------

def train():

    print("\nCENTRALIZED RESNET-18 FULL-DATASET TRAINING")
    print("==========================================")

    print("Device:", DEVICE)
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)

    (
        train_loader,
        val_loader,
        test_loader,
        class_weights
    ) = prepare_data()

    print("\nBuilding pretrained ResNet-18...")

    model = build_model(pretrained=True)

    # Freeze the entire pretrained model
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Fine-tune the final ResNet block
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True

    # Train the classification layer
    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(DEVICE)
    )

    optimizer = optim.AdamW(
        [
            {
                "params": model.layer4.parameters(),
                "lr": LAYER4_LR
            },
            {
                "params": model.fc.parameters(),
                "lr": FC_LR
            }
        ],
        weight_decay=WEIGHT_DECAY
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=1
    )

    best_f1 = -1.0
    epochs_without_improvement = 0

    # --------------------------------------------------
    # EPOCH LOOP
    # --------------------------------------------------

    for epoch in range(EPOCHS):

        start_time = time.time()

        model.train()

        # Keep frozen backbone BatchNorm statistics unchanged
        model.bn1.eval()
        model.layer1.eval()
        model.layer2.eval()
        model.layer3.eval()

        running_loss = 0.0
        correct = 0
        total = 0

        print(
            f"\nStarting Epoch {epoch + 1}/{EPOCHS}"
        )

        for batch_index, (images, labels) in enumerate(
            train_loader
        ):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            total += labels.size(0)

            correct += (
                predictions == labels
            ).sum().item()

            if (
                (batch_index + 1) % 20 == 0
                or (batch_index + 1) == len(train_loader)
            ):

                print(
                    f"Epoch {epoch + 1} | "
                    f"Batch {batch_index + 1}/"
                    f"{len(train_loader)} | "
                    f"Loss: {loss.item():.4f}"
                )

        train_loss = (
            running_loss / len(train_loader)
        )

        train_accuracy = correct / total

        (
            val_loss,
            val_accuracy,
            val_f1,
            _,
            _
        ) = evaluate_model(
            model,
            val_loader,
            criterion
        )

        scheduler.step(val_f1)

        elapsed_time = time.time() - start_time

        print("\nEPOCH RESULTS")
        print("------------------------------")

        print(f"Training Loss: {train_loss:.4f}")
        print(f"Training Accuracy: {train_accuracy:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_accuracy:.4f}")
        print(f"Validation Macro F1: {val_f1:.4f}")

        print(
            "Layer4 Learning Rate:",
            optimizer.param_groups[0]["lr"]
        )

        print(
            "FC Learning Rate:",
            optimizer.param_groups[1]["lr"]
        )

        print(
            f"Epoch Time: {elapsed_time:.2f} seconds"
        )

        # Save the best model using validation macro F1
        if val_f1 > best_f1:

            best_f1 = val_f1
            epochs_without_improvement = 0

            torch.save(
                model.state_dict(),
                MODEL_PATH
            )

            print("Best model checkpoint saved!")

        else:

            epochs_without_improvement += 1

            print(
                "No validation improvement:",
                epochs_without_improvement
            )

        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping triggered.")

            break

    # --------------------------------------------------
    # 6. FINAL TEST EVALUATION
    # --------------------------------------------------

    print("\nTRAINING COMPLETED!")

    print("\nLoading best validation checkpoint...")

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    )

    (
        test_loss,
        test_accuracy,
        test_f1,
        labels,
        predictions
    ) = evaluate_model(
        model,
        test_loader,
        criterion
    )

    class_names = [
        name
        for name, index in sorted(
            CLASS_TO_IDX.items(),
            key=lambda item: item[1]
        )
    ]

    print("\nFINAL TEST RESULTS")
    print("==============================")

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test Macro F1: {test_f1:.4f}")

    print("\nCLASSIFICATION REPORT")
    print("==============================")

    print(
        classification_report(
            labels,
            predictions,
            labels=list(range(NUM_CLASSES)),
            target_names=class_names,
            zero_division=0
        )
    )

    print("\nBest Validation Macro F1:", round(best_f1, 4))

    print("\nModel saved at:")
    print(MODEL_PATH.resolve())

    print("\nFULL-DATASET CENTRALIZED EXPERIMENT COMPLETED!")


# --------------------------------------------------
# 7. MAIN
# --------------------------------------------------

if __name__ == "__main__":

    train()
