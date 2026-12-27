
from pathlib import Path
from types import MethodType

import torch
import torch.nn as nn

from torchvision.models.resnet import BasicBlock

from opacus.validators import ModuleValidator

from src.model import build_model


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------
# 2. SAFE RESNET RESIDUAL CONNECTION
# --------------------------------------------------

def safe_basic_block_forward(self, x):

    identity = x

    out = self.conv1(x)
    out = self.bn1(out)
    out = self.relu(out)

    out = self.conv2(out)
    out = self.bn2(out)

    if self.downsample is not None:
        identity = self.downsample(x)

    out = out + identity
    out = self.relu(out)

    return out


# --------------------------------------------------
# 3. BUILD DIFFERENTIALLY PRIVATE MODEL
# --------------------------------------------------

def build_dp_model(checkpoint_path=None):

    print("\nBUILDING OPACUS-COMPATIBLE RESNET18")
    print("=" * 50)

    # Initialize using ImageNet weights.
    # Do not use the HAM10000-trained checkpoint.
    model = build_model(pretrained=True)

    print("ImageNet pretrained weights loaded.")

    # Optional checkpoint loading is disabled for the
    # DP experiment unless explicitly supplied.
    if checkpoint_path is not None:

        raise ValueError(
            "HAM10000-trained checkpoints must not be "
            "used to initialize this DP experiment."
        )

    # Convert BatchNorm to GroupNorm.
    model = ModuleValidator.fix(model)

    # Disable in-place ReLU.
    for module in model.modules():

        if isinstance(module, nn.ReLU):
            module.inplace = False

    # Fix residual connections.
    for module in model.modules():

        if isinstance(module, BasicBlock):

            module.forward = MethodType(
                safe_basic_block_forward,
                module
            )

    # Validate Opacus compatibility.
    errors = ModuleValidator.validate(
        model,
        strict=False
    )

    if errors:

        raise RuntimeError(
            "Opacus validation failed:\n"
            + "\n".join(str(error) for error in errors)
        )

    print("BatchNorm converted to GroupNorm.")
    print("In-place ReLU disabled.")
    print("Residual connections patched.")
    print("Opacus validation passed.")

    print(
        "Model parameter count:",
        sum(p.numel() for p in model.parameters())
    )

    print(
        "State dictionary entries:",
        len(model.state_dict())
    )

    return model


# --------------------------------------------------
# 4. MODEL TEST
# --------------------------------------------------

if __name__ == "__main__":

    model = build_dp_model()

    model.eval()

    sample = torch.randn(2, 3, 64, 64)

    with torch.no_grad():
        output = model(sample)

    print("\nDP MODEL TEST PASSED")
    print("Output shape:", output.shape)
    print("Number of classes:", output.shape[1])
    print(
        "All outputs finite:",
        torch.isfinite(output).all().item()
    )
