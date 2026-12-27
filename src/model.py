
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

from src.data_loader import NUM_CLASSES


def build_model(num_classes=NUM_CLASSES, pretrained=True):

    """
    Build a ResNet-18 model for HAM10000
    seven-class skin-lesion classification.
    """

    if pretrained:
        weights = ResNet18_Weights.DEFAULT
    else:
        weights = None

    model = resnet18(weights=weights)

    # Replace the original 1000-class output layer
    # with an output layer for our 7 classes.
    input_features = model.fc.in_features

    model.fc = nn.Linear(
        input_features,
        num_classes
    )

    return model


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = build_model(pretrained=True)
    model = model.to(device)

    # Test using one sample image
    sample_input = torch.randn(
        1, 3, 224, 224
    ).to(device)

    with torch.no_grad():
        output = model(sample_input)

    print("RESNET-18 MODEL TEST PASSED!")
    print("Device:", device)
    print("Output shape:", output.shape)
    print("Number of classes:", NUM_CLASSES)
