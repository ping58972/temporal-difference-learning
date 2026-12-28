"""An episodic corridor with two exits and noisy movement."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Corridor:
    """Interior states lie between a loss exit and a success exit."""

    n_states: int = 11
    slip: float = 0.2
    step_cost: float = -0.02

    def __post_init__(self):
        if self.n_states < 3:
            raise ValueError("The corridor needs at least one interior state.")
        if not 0 <= self.slip < 0.5:
            raise ValueError("Slip probability must be in [0, 0.5).")

    def reset(self, rng: np.random.Generator) -> int:
        """Sample a starting state uniformly from the interior."""
        return int(rng.integers(1, self.n_states - 1))

    def terminal(self, state: int) -> bool:
        return state == 0 or state == self.n_states - 1

    def reward(self, next_state: int) -> float:
        if next_state == 0:
            return -1.0
        if next_state == self.n_states - 1:
            return 1.0
        return self.step_cost

    def step(self, state: int, direction: int, rng: np.random.Generator):
        """Apply an intended move (-1 or +1), possibly reversing it."""
        if self.terminal(state):
            raise ValueError("Reset the environment after an episode ends.")
        if direction not in (-1, 1):
            raise ValueError("The direction must be -1 or +1.")
        actual_direction = -direction if rng.random() < self.slip else direction
        next_state = state + actual_direction
        return next_state, self.reward(next_state), self.terminal(next_state)

    def policy_model(self, right_probability: float):
        """Build the transition matrix and expected rewards for a fixed policy."""
        if not 0 < right_probability < 1:
            raise ValueError("Both actions need positive probability.")
        # An actual right move can come from either intended action.
        right = right_probability * (1 - self.slip) + (1 - right_probability) * self.slip
        transitions = np.zeros((self.n_states, self.n_states))
        transitions[0, 0] = transitions[-1, -1] = 1
        for state in range(1, self.n_states - 1):
            transitions[state, state - 1] = 1 - right
            transitions[state, state + 1] = right
        arrival_rewards = np.array([self.reward(s) for s in range(self.n_states)])
        expected_rewards = transitions @ arrival_rewards
        expected_rewards[[0, -1]] = 0
        return transitions, expected_rewards
