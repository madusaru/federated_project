
import warnings

import src.federated.dp_client

from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier


q = 1 / 143
delta = 1 / 2286
epochs = 10

RDPAccountant.DEFAULT_ALPHAS = (
    [1 + x / 10 for x in range(1, 100)]
    + list(range(12, 1025))
)

print("Calibrating noise multiplier...")

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")

    sigma = get_noise_multiplier(
        target_epsilon=8.0,
        target_delta=delta,
        sample_rate=q,
        epochs=epochs,
        accountant="rdp"
    )

print("Noise multiplier:", sigma)

steps = int(epochs / q)

for maximum in [128, 256, 512, 1024]:

    RDPAccountant.DEFAULT_ALPHAS = (
        [1 + x / 10 for x in range(1, 100)]
        + list(range(12, maximum + 1))
    )

    accountant = RDPAccountant()
    accountant.history = [(sigma, q, steps)]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        epsilon, best_alpha = accountant.get_privacy_spent(
            delta=delta
        )

    boundary_warning = any(
        "largest alpha" in str(w.message)
        for w in caught
    )

    print(
        f"Maximum order: {maximum} | "
        f"Epsilon: {epsilon:.6f} | "
        f"Best alpha: {best_alpha} | "
        f"Boundary warning: {boundary_warning}"
    )
