
import argparse
from pathlib import Path

import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    recall_score
)

from src.data_loader import create_dataloaders, CLASS_TO_IDX
from src.model import build_model


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEVICE = torch.device("cpu")

EXPERIMENT_PATHS = {
    "original": (
        "federated_global_model.pth",
        "federated_original"
    ),
    "alpha1": (
        "federated_global_model_alpha1.pth",
        "federated_alpha1"
    ),
    "alpha5": (
        "federated_global_model_alpha5.pth",
        "federated_alpha5"
    )
}


# --------------------------------------------------
# 2. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_federated_model(experiment="original", split="val"):

    if experiment not in EXPERIMENT_PATHS:
        raise ValueError(f"Unknown experiment: {experiment}")

    if split not in ["val", "test"]:
        raise ValueError("Split must be 'val' or 'test'.")

    model_filename, report_prefix = EXPERIMENT_PATHS[experiment]

    model_path = PROJECT_ROOT / "models" / model_filename

    report_path = (
        PROJECT_ROOT
        / "results"
        / f"{report_prefix}_{split}_report.txt"
    )

    print("\nFEDERATED GLOBAL MODEL EVALUATION")
    print("=" * 60)

    print("Experiment:", experiment)
    print("Dataset split:", split)
    print("Model:", model_filename)

    if not model_path.exists():
        raise FileNotFoundError(
            f"\nModel checkpoint not found:\n{model_path}"
        )

    # --------------------------------------------------
    # 3. LOAD DATASET
    # --------------------------------------------------

    print("\nLoading dataset...")

    _, val_loader, test_loader, _ = create_dataloaders()

    if split == "val":
        data_loader = val_loader
    else:
        data_loader = test_loader

    print("Images:", len(data_loader.dataset))

    # --------------------------------------------------
    # 4. LOAD FEDERATED MODEL
    # --------------------------------------------------

    print("\nLoading federated model...")

    model = build_model(pretrained=False)

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.to(DEVICE)
    model.eval()

    print("Model loaded successfully.")

    # --------------------------------------------------
    # 5. EVALUATE MODEL
    # --------------------------------------------------

    all_predictions = []
    all_labels = []

    total_loss = 0.0

    criterion = torch.nn.CrossEntropyLoss()

    print("\nEvaluating images...")

    with torch.no_grad():

        for images, labels in data_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            # Correct PyTorch image format: NCHW
            outputs = model(images)

            loss = criterion(outputs, labels)

            predictions = torch.argmax(outputs, dim=1)

            total_loss += loss.item() * labels.size(0)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    # --------------------------------------------------
    # 6. CALCULATE METRICS
    # --------------------------------------------------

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

    weighted_f1 = f1_score(
        all_labels,
        all_predictions,
        average="weighted",
        zero_division=0
    )

    average_loss = total_loss / len(all_labels)

    class_names = [
        name
        for name, index in sorted(
            CLASS_TO_IDX.items(),
            key=lambda item: item[1]
        )
    ]

    melanoma_index = CLASS_TO_IDX["mel"]

    melanoma_recall = recall_score(
        all_labels,
        all_predictions,
        labels=[melanoma_index],
        average=None,
        zero_division=0
    )[0]

    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0
    )

    # --------------------------------------------------
    # 7. DISPLAY RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("FEDERATED MODEL RESULTS")
    print("=" * 60)

    print("Experiment         :", experiment)
    print("Dataset split      :", split)
    print("Number of images   :", len(all_labels))
    print(f"Average loss       : {average_loss:.4f}")
    print(f"Accuracy           : {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Macro F1           : {macro_f1:.4f}")
    print(f"Weighted F1        : {weighted_f1:.4f}")
    print(f"Melanoma recall    : {melanoma_recall:.4f}")

    print("\nCLASSIFICATION REPORT")
    print("-" * 60)
    print(report)

    # --------------------------------------------------
    # 8. SAVE REPORT
    # --------------------------------------------------

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(report_path, "w", encoding="utf-8") as file:

        file.write("FEDERATED GLOBAL MODEL EVALUATION\n")
        file.write("=" * 60 + "\n\n")

        file.write(f"Experiment: {experiment}\n")
        file.write(f"Dataset split: {split}\n")
        file.write(f"Model: {model_filename}\n")
        file.write(f"Number of images: {len(all_labels)}\n")
        file.write(f"Average loss: {average_loss:.4f}\n")
        file.write(f"Accuracy: {accuracy:.4f}\n")
        file.write(f"Macro F1: {macro_f1:.4f}\n")
        file.write(f"Weighted F1: {weighted_f1:.4f}\n")
        file.write(f"Melanoma recall: {melanoma_recall:.4f}\n\n")

        file.write("CLASSIFICATION REPORT\n")
        file.write("-" * 60 + "\n")
        file.write(report)

    print("\nReport saved:")
    print(report_path)

    print("\nEVALUATION COMPLETED!")


# --------------------------------------------------
# 9. COMMAND LINE ARGUMENTS
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Evaluate federated skin cancer classification models."
    )

    parser.add_argument(
        "--experiment",
        choices=["original", "alpha1", "alpha5"],
        default="original"
    )

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val"
    )

    args = parser.parse_args()

    evaluate_federated_model(
        experiment=args.experiment,
        split=args.split
    )
