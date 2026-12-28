"""Sample-based TD prediction and an exact reference for comparison."""

import numpy as np

from .corridor import Corridor


def exact_values(env: Corridor, right_probability: float, gamma: float) -> np.ndarray:
    """Solve the Bellman expectation equation for the fixed policy."""
    transitions, rewards = env.policy_model(right_probability)
    return np.linalg.solve(np.eye(env.n_states) - gamma * transitions, rewards)


def evaluate_td(
    env: Corridor,
    right_probability: float,
    gamma: float,
    alpha: float,
    checkpoints: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Train one run and return a value table at each listed episode count."""
    if not 0 < right_probability < 1:
        raise ValueError("Both actions need positive probability.")
    if not 0 <= gamma < 1 or not 0 < alpha <= 1:
        raise ValueError("Require 0 <= gamma < 1 and 0 < alpha <= 1.")
    if checkpoints.ndim != 1 or len(checkpoints) == 0:
        raise ValueError("Provide a one-dimensional array of episode counts.")
    if not np.issubdtype(checkpoints.dtype, np.integer):
        raise ValueError("Checkpoints must be integer episode counts.")
    if checkpoints[0] < 0 or np.any(np.diff(checkpoints) <= 0):
        raise ValueError("Checkpoints must be nonnegative and strictly increasing.")

    values = np.zeros(env.n_states)
    history = np.empty((len(checkpoints), env.n_states))
    episode = 0

    for index, checkpoint in enumerate(checkpoints):
        while episode < checkpoint:
            state = env.reset(rng)
            done = False
            while not done:
                direction = 1 if rng.random() < right_probability else -1
                next_state, reward, done = env.step(state, direction, rng)
                # Terminal states keep value zero, so the last target is the reward.
                target = reward + gamma * values[next_state]
                values[state] += alpha * (target - values[state])
                state = next_state
            episode += 1
        history[index] = values

    return history
