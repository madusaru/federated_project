
from pathlib import Path

import pandas as pd

from src.data_loader import HAM10000Dataset


print("\nNEGATIVE TEST - INVALID IMAGE PATH")
print("=" * 45)

test_data = pd.DataFrame([
    {
        "image_path": str(
            Path("data/raw/HAM10000/missing_test_image.jpg")
        ),
        "label": 0
    }
])

dataset = HAM10000Dataset(test_data)

try:
    dataset[0]

    print("TEST FAILED: Missing image was unexpectedly loaded.")

except FileNotFoundError:
    print("TEST PASSED: Missing image correctly raised FileNotFoundError.")

print("\nNEGATIVE TEST COMPLETED!")
