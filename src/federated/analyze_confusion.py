
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix

from src.data_loader import create_dataloaders, CLASS_TO_IDX
from src.model import build_model


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "federated_global_model_alpha5.pth"
)

RESULTS_DIR = PROJECT_ROOT / "results"

DEVICE = torch.device("cpu")


# --------------------------------------------------
# 2. LOAD VALIDATION DATA
# --------------------------------------------------

def analyze_confusion_matrix():

    print("\nALPHA5 MELANOMA ERROR ANALYSIS")
    print("=" * 60)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    _, val_loader, _, _ = create_dataloaders()

    print("Validation images:", len(val_loader.dataset))

    # --------------------------------------------------
    # 3. LOAD MODEL
    # --------------------------------------------------

    model = build_model(pretrained=False)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.to(DEVICE)
    model.eval()

    print("Alpha5 model loaded successfully.")

    # --------------------------------------------------
    # 4. GENERATE PREDICTIONS
    # --------------------------------------------------

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)

            outputs = model(images)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.numpy()
            )

    # --------------------------------------------------
    # 5. CONFUSION MATRIX
    # --------------------------------------------------

    class_names = [
        name
        for name, index in sorted(
            CLASS_TO_IDX.items(),
            key=lambda item: item[1]
        )
    ]

    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names)))
    )

    print("\nCONFUSION MATRIX")
    print("Rows = Actual classes")
    print("Columns = Predicted classes\n")

    print("Classes:", class_names)
    print(cm)

    # --------------------------------------------------
    # 6. MELANOMA ERROR ANALYSIS
    # --------------------------------------------------

    melanoma_index = CLASS_TO_IDX["mel"]

    melanoma_total = int(cm[melanoma_index].sum())

    melanoma_correct = int(
        cm[melanoma_index, melanoma_index]
    )

    melanoma_missed = melanoma_total - melanoma_correct

    print("\nMELANOMA ANALYSIS")
    print("-" * 60)

    print("Actual melanoma images:", melanoma_total)
    print("Correctly classified:", melanoma_correct)
    print("Misclassified:", melanoma_missed)

    if melanoma_total > 0:

        recall = melanoma_correct / melanoma_total

        print(f"Melanoma recall: {recall:.4f} ({recall * 100:.2f}%)")

    print("\nWhere were melanoma images classified?")

    for index, class_name in enumerate(class_names):

        if index == melanoma_index:
            continue

        count = int(cm[melanoma_index, index])

        percentage = (
            count / melanoma_total * 100
            if melanoma_total > 0
            else 0
        )

        print(
            f"Melanoma -> {class_name}: "
            f"{count} images ({percentage:.2f}%)"
        )

    # --------------------------------------------------
    # 7. SAVE CONFUSION MATRIX IMAGE
    # --------------------------------------------------

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    figure, axis = plt.subplots(figsize=(10, 8))

    image = axis.imshow(
        cm,
        interpolation="nearest",
        cmap="Blues"
    )

    figure.colorbar(image, ax=axis)

    axis.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted class",
        ylabel="Actual class",
        title="Alpha5 Federated Model - Validation Confusion Matrix"
    )

    plt.setp(
        axis.get_xticklabels(),
        rotation=45,
        ha="right"
    )

    threshold = cm.max() / 2.0

    for row in range(cm.shape[0]):

        for column in range(cm.shape[1]):

            axis.text(
                column,
                row,
                str(cm[row, column]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if cm[row, column] > threshold
                    else "black"
                )
            )

    figure.tight_layout()

    image_path = (
        RESULTS_DIR
        / "alpha5_validation_confusion_matrix.png"
    )

    figure.savefig(
        image_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(figure)

    print("\nConfusion matrix saved:")
    print(image_path)

    # --------------------------------------------------
    # 8. SAVE TEXT REPORT
    # --------------------------------------------------

    report_path = (
        RESULTS_DIR
        / "alpha5_melanoma_error_analysis.txt"
    )

    with open(report_path, "w", encoding="utf-8") as file:

        file.write("ALPHA5 MELANOMA ERROR ANALYSIS\n")
        file.write("=" * 60 + "\n\n")

        file.write("Classes: " + str(class_names) + "\n\n")

        file.write("CONFUSION MATRIX\n")
        file.write(str(cm) + "\n\n")

        file.write(f"Actual melanoma images: {melanoma_total}\n")
        file.write(f"Correctly classified: {melanoma_correct}\n")
        file.write(f"Misclassified: {melanoma_missed}\n")
        file.write(f"Melanoma recall: {recall:.4f}\n\n")

        file.write("MELANOMA MISCLASSIFICATIONS\n")

        for index, class_name in enumerate(class_names):

            if index != melanoma_index:

                file.write(
                    f"Melanoma -> {class_name}: "
                    f"{int(cm[melanoma_index, index])}\n"
                )

    print("\nAnalysis report saved:")
    print(report_path)

    print("\nANALYSIS COMPLETED!")


if __name__ == "__main__":
    analyze_confusion_matrix()
