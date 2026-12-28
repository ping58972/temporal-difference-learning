import unittest

import numpy as np

from td_learning.corridor import Corridor
from td_learning.evaluation import evaluate_td, exact_values


class PolicyEvaluationTests(unittest.TestCase):
    def test_terminal_rewards_are_paid_on_arrival(self):
        env = Corridor(n_states=3, slip=0)
        rng = np.random.default_rng(0)
        self.assertEqual(env.step(1, -1, rng), (0, -1.0, True))
        self.assertEqual(env.step(1, 1, rng), (2, 1.0, True))

    def test_policy_model_accounts_for_slips(self):
        env = Corridor(n_states=3, slip=0.25)
        transitions, rewards = env.policy_model(right_probability=0.8)
        np.testing.assert_allclose(transitions[1], [0.35, 0, 0.65])
        np.testing.assert_allclose(rewards, [0, 0.30, 0])
        np.testing.assert_allclose(exact_values(env, 0.8, 0.95), [0, 0.30, 0])

    def test_first_td_update_and_terminal_boundary(self):
        history = evaluate_td(
            Corridor(n_states=3, slip=0), 0.6, 0.95, 0.05, np.array([0, 1]),
            np.random.default_rng(0),
        )
        np.testing.assert_array_equal(history[0], [0, 0, 0])
        self.assertAlmostEqual(abs(history[1, 1]), 0.05)
        np.testing.assert_array_equal(history[:, [0, 2]], 0)

    def test_exact_solution_satisfies_bellman_equation(self):
        env = Corridor()
        transitions, rewards = env.policy_model(0.6)
        values = exact_values(env, 0.6, 0.95)
        np.testing.assert_allclose(values, rewards + 0.95 * transitions @ values, atol=1e-12)

    def test_seeded_run_repeats_exactly(self):
        checkpoints = np.array([0, 5, 15])
        histories = [
            evaluate_td(Corridor(), 0.6, 0.95, 0.05, checkpoints, np.random.default_rng(42))
            for _ in range(2)
        ]
        np.testing.assert_array_equal(*histories)
