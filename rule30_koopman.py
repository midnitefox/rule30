"""
Rule 30 truncated Koopman approximation demo.

This script trains a least-squares Koopman matrix on all binary states of a
specified width using a simple lifted basis (bits and neighbor products).
It then compares density trajectories from the true cellular automaton to the
linear Koopman prediction.
"""
import argparse
import itertools
from typing import Iterable, Tuple

import numpy as np


def rule30_step(state: np.ndarray) -> np.ndarray:
    """Perform one Rule 30 update with periodic boundaries.

    Args:
        state: One-dimensional array of 0/1 entries.

    Returns:
        Array of the next state with the same shape.
    """
    n = len(state)
    new_state = np.zeros(n, dtype=int)
    for i in range(n):
        l = state[(i - 1) % n]
        c = state[i]
        r = state[(i + 1) % n]
        val = (l + c + r + c * r) % 2
        new_state[i] = val
    return new_state


def generate_basis(state: Iterable[int]) -> np.ndarray:
    """Lift a state into the quadratic basis used for the Koopman fit.

    The basis contains raw bits followed by neighbor-wise products. Periodic
    boundaries are used for the neighbor products.
    """
    state = np.asarray(state, dtype=float)
    n = len(state)

    basis = list(state)
    for i in range(n):
        c = state[i]
        r = state[(i + 1) % n]
        basis.append(c * r)

    return np.array(basis, dtype=float)


def learn_truncated_koopman(width: int) -> Tuple[np.ndarray, float, int]:
    """Learn a real-valued Koopman-like matrix for Rule 30.

    Enumerates every binary configuration of the given width, constructs
    lifted feature vectors for the current and next states, and solves a
    least-squares problem to approximate the Koopman operator.

    Returns:
        A tuple of (matrix, relative training error, basis dimension).
    """
    if width > 12:
        # 2**12 = 4096 states; going beyond this quickly becomes expensive for
        # an exhaustive enumeration demo.
        raise ValueError("Please use a small width (≤12) for the exhaustive Koopman fit")

    inputs = list(itertools.product([0, 1], repeat=width))

    X_rows = []
    Y_rows = []

    for state in inputs:
        state_arr = np.array(state, dtype=int)
        next_state_arr = rule30_step(state_arr)

        x_lifted = generate_basis(state_arr)
        y_lifted = generate_basis(next_state_arr)

        X_rows.append(x_lifted)
        Y_rows.append(y_lifted)

    X = np.vstack(X_rows)
    Y = np.vstack(Y_rows)

    M, residuals, rank, s = np.linalg.lstsq(X, Y, rcond=None)

    Y_pred = X @ M
    rel_error = np.linalg.norm(Y_pred - Y) / np.linalg.norm(Y)

    return M, rel_error, X.shape[1]


def true_density_trajectory(width: int, steps: int, init_state: Iterable[int] | None = None) -> np.ndarray:
    """Compute the true density evolution of Rule 30."""
    if init_state is None:
        state = np.zeros(width, dtype=int)
        state[width // 2] = 1
    else:
        state = np.array(init_state, dtype=int)

    densities = [state.mean()]
    for _ in range(steps):
        state = rule30_step(state)
        densities.append(state.mean())
    return np.array(densities)


def koopman_density_trajectory(
    width: int, steps: int, M: np.ndarray, init_state: Iterable[float] | None = None
) -> np.ndarray:
    """Predict densities using the learned Koopman matrix."""
    if init_state is None:
        state = np.zeros(width, dtype=float)
        state[width // 2] = 1.0
    else:
        state = np.array(init_state, dtype=float)

    phi = generate_basis(state)

    densities = [state.mean()]
    for _ in range(steps):
        phi = phi @ M
        pred_bits = phi[:width]
        densities.append(pred_bits.mean())

    return np.array(densities)


def main() -> None:
    parser = argparse.ArgumentParser(description="Koopman approximation for Rule 30 densities")
    parser.add_argument("--width", type=int, default=6, help="Number of cells in the automaton")
    parser.add_argument("--steps", type=int, default=12, help="Number of steps to simulate")
    parser.add_argument(
        "--random-init",
        action="store_true",
        help="Use a random binary initial condition instead of the centered single 1",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed when using --random-init")
    args = parser.parse_args()

    if args.width > 8:
        print(
            "Warning: widths above 8 grow quickly (2^width states) and are not needed for "
            "the demo. Try 5 or 6 first."
        )

    rng = np.random.default_rng(args.seed)
    init_state = None
    if args.random_init:
        init_state = rng.integers(0, 2, size=args.width, dtype=int)

    print(f"Learning truncated Koopman matrix for Rule 30, width={args.width}...")
    M, rel_err, basis_dim = learn_truncated_koopman(args.width)
    print(f"Basis dimension D = {basis_dim}")
    print(f"Training relative Frobenius error ||XM - Y|| / ||Y|| = {rel_err:.6f}")

    true_dens = true_density_trajectory(args.width, args.steps, init_state)
    pred_dens = koopman_density_trajectory(args.width, args.steps, M, init_state)

    print("\nStep\tTrueDensity\tPredDensity")
    for t in range(args.steps + 1):
        print(f"{t}\t{true_dens[t]:.3f}\t\t{pred_dens[t]:.3f}")


if __name__ == "__main__":
    main()
