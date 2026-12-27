
from pathlib import Path

import torch
import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from src.data_loader import create_dataloaders, CLASS_TO_IDX
from src.model import build_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CENTRAL_MODEL_PATH = (
    PROJECT_ROOT / "models" / "centralized_resnet18_full_finetuned.pth"
)

FEDERATED_MODEL_PATH = (
    PROJECT_ROOT / "models" / "federated_global_model_alpha5.pth"
)

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")

CLASS_NAMES = list(CLASS_TO_IDX.keys())


def load_model(model_path):
    model = build_model(pretrained=False).to(DEVICE)

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model


def get_predictions(model, test_loader):
    y_true = []
    y_pred = []

    model.eval()

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)

            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)

            y_true.extend(labels.numpy())
            y_pred.extend(predictions.cpu().numpy())

    return np.array(y_true), np.array(y_pred)


def evaluate_model(name, model, test_loader):
    print(f"\nEvaluating {name} model...")

    y_true, y_pred = get_predictions(model, test_loader)

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_f1 = f1_score(
        y_true, y_pred, average="weighted", zero_division=0
    )

    print(f"{name} Accuracy: {accuracy:.4f}")
    print(f"{name} Macro F1: {macro_f1:.4f}")
    print(f"{name} Weighted F1: {weighted_f1:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(CLASS_NAMES))),
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    return {
        "name": name,
        "y_true": y_true,
        "y_pred": y_pred,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1
    }


def plot_confusion_matrix(result):
    cm = confusion_matrix(
        result["y_true"],
        result["y_pred"],
        labels=list(range(len(CLASS_NAMES))),
        normalize="true"
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASS_NAMES
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format=".2f",
        xticks_rotation=45,
        colorbar=False
    )

    ax.set_title(
        f'{result["name"]} Model - Normalized Confusion Matrix'
    )

    plt.tight_layout()

    filename = (
        f'{result["name"].lower()}_confusion_matrix.png'
    )

    plt.savefig(RESULTS_DIR / filename, dpi=300)
    plt.close()

    print(f"Saved: results/{filename}")


def plot_model_comparison(central, federated):
    metrics = ["Accuracy", "Macro F1", "Weighted F1"]

    central_values = [
        central["accuracy"],
        central["macro_f1"],
        central["weighted_f1"]
    ]

    federated_values = [
        federated["accuracy"],
        federated["macro_f1"],
        federated["weighted_f1"]
    ]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(x - width / 2, central_values, width, label="Centralized")
    ax.bar(x + width / 2, federated_values, width, label="Federated")

    ax.set_ylabel("Score")
    ax.set_title("Centralized vs Federated Model Performance")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1)
    ax.legend()

    for i, value in enumerate(central_values):
        ax.text(i - width / 2, value + 0.015, f"{value:.3f}",
                ha="center")

    for i, value in enumerate(federated_values):
        ax.text(i + width / 2, value + 0.015, f"{value:.3f}",
                ha="center")

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "model_comparison.png", dpi=300)
    plt.close()

    print("Saved: results/model_comparison.png")


def plot_classwise_f1(central, federated):
    central_scores = f1_score(
        central["y_true"],
        central["y_pred"],
        labels=list(range(len(CLASS_NAMES))),
        average=None,
        zero_division=0
    )

    federated_scores = f1_score(
        federated["y_true"],
        federated["y_pred"],
        labels=list(range(len(CLASS_NAMES))),
        average=None,
        zero_division=0
    )

    x = np.arange(len(CLASS_NAMES))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(x - width / 2, central_scores, width, label="Centralized")
    ax.bar(x + width / 2, federated_scores, width, label="Federated")

    ax.set_ylabel("F1 Score")
    ax.set_xlabel("Skin Lesion Classes")
    ax.set_title("Class-wise F1 Score Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_ylim(0, 1)
    ax.legend()

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "classwise_f1_comparison.png", dpi=300)
    plt.close()

    print("Saved: results/classwise_f1_comparison.png")


def main():
    print("\nCENTRALIZED VS FEDERATED MODEL COMPARISON")
    print("=" * 55)

    if not CENTRAL_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Centralized model not found: {CENTRAL_MODEL_PATH}"
        )

    if not FEDERATED_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Federated model not found: {FEDERATED_MODEL_PATH}"
        )

    print("\nLoading test dataset...")

    _, _, test_loader, _ = create_dataloaders()

    print("Loading centralized model...")
    central_model = load_model(CENTRAL_MODEL_PATH)

    print("Loading federated model...")
    federated_model = load_model(FEDERATED_MODEL_PATH)

    central = evaluate_model(
        "Centralized", central_model, test_loader
    )

    federated = evaluate_model(
        "Federated", federated_model, test_loader
    )

    print("\nGenerating visualizations...")

    plot_confusion_matrix(central)
    plot_confusion_matrix(federated)
    plot_model_comparison(central, federated)
    plot_classwise_f1(central, federated)

    print("\nALL VISUALIZATIONS GENERATED!")
    print(f"Check this folder: {RESULTS_DIR}")


if __name__ == "__main__":
    main()

