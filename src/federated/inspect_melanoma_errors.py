
from pathlib import Path

import torch
import matplotlib.pyplot as plt
import pandas as pd

from torch.utils.data import DataLoader
from src.data_loader import (
    prepare_splits,
    HAM10000Dataset,
    eval_transform,
    CLASS_TO_IDX,
    NUM_CLASSES
)
from src.model import build_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "federated_global_model_alpha5.pth"
)

OUTPUT_DIR = PROJECT_ROOT / "results"
OUTPUT_DIR.mkdir(exist_ok=True)

CLASS_NAMES = list(CLASS_TO_IDX.keys())

BATCH_SIZE = 16
DEVICE = torch.device("cpu")


def main():

    print("\nALPHA5 MELANOMA ERROR INSPECTION")
    print("=" * 55)

    # Load the existing validation split
    _, val_df, _ = prepare_splits()

    dataset = HAM10000Dataset(
        val_df,
        transform=eval_transform
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Load Alpha5 checkpoint
    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    model = build_model(pretrained=False)
    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.to(DEVICE)
    model.eval()

    errors = []

    # Run predictions
    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            for i in range(len(labels)):

                actual = int(labels[i])
                predicted = int(predictions[i])

                # Only actual melanoma images
                # incorrectly classified by the model
                if actual == CLASS_TO_IDX["mel"] and predicted != actual:

                    errors.append({
                        "image": images[i].cpu(),
                        "actual": CLASS_NAMES[actual],
                        "predicted": CLASS_NAMES[predicted]
                    })

    print(f"\nMisclassified melanoma images: {len(errors)}")

    if not errors:
        print("No melanoma errors found.")
        return

    # Print prediction destinations
    print("\nERROR DISTRIBUTION")
    print("-" * 40)

    distribution = pd.Series(
        [item["predicted"] for item in errors]
    ).value_counts()

    print(distribution.to_string())

    # Display images in batches of 20
    images_per_page = 20

    for page_start in range(0, len(errors), images_per_page):

        page_errors = errors[
            page_start:page_start + images_per_page
        ]

        rows = 4
        cols = 5

        fig, axes = plt.subplots(
            rows,
            cols,
            figsize=(16, 13)
        )

        axes = axes.flatten()

        for ax, item in zip(axes, page_errors):

            image = item["image"]

            # Undo ImageNet normalization
            mean = torch.tensor(
                [0.485, 0.456, 0.406]
            ).view(3, 1, 1)

            std = torch.tensor(
                [0.229, 0.224, 0.225]
            ).view(3, 1, 1)

            image = image * std + mean
            image = image.clamp(0, 1)

            image = image.permute(1, 2, 0).numpy()

            ax.imshow(image)

            ax.set_title(
                f"Actual: MEL\nPredicted: {item['predicted'].upper()}",
                fontsize=9
            )

            ax.axis("off")

        # Hide unused axes
        for ax in axes[len(page_errors):]:
            ax.axis("off")

        page_number = page_start // images_per_page + 1

        fig.suptitle(
            f"Alpha5 - Misclassified Melanoma Images "
            f"(Page {page_number})",
            fontsize=15
        )

        plt.tight_layout()

        output_path = (
            OUTPUT_DIR
            / f"alpha5_melanoma_errors_page_{page_number}.png"
        )

        fig.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight"
        )

        print(f"\nSaved: {output_path}")

        plt.close(fig)

    print("\nVISUAL INSPECTION FILES CREATED!")


if __name__ == "__main__":
    main()
