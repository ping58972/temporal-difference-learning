# Temporal Difference Learning

A Python project that evaluates a fixed navigation policy using **tabular TD(0)**. An agent learns the expected discounted return of each position from sampled transitions in a corridor with two exits. An exact Bellman solution provides a reference for measuring how closely the learned values match the policy's true values.

## What the experiment shows

| Movement setting | Initial value RMSE | Value RMSE after 800 episodes |
| :-- | --: | --: |
| 0% action slip | 0.4538 | 0.0390 |
| 20% action slip | 0.4479 | 0.0449 |

Each result averages the RMSE of 32 independent runs. Within a run, RMSE measures the error across the nine interior states against the exact values for that movement setting. Both settings use the same policy, a discount factor of **0.95**, and a constant learning rate of **0.05**.

![Two plots show TD value error dropping over 800 episodes and final state estimates tracking the exact Bellman values.](docs/td_benchmark.png)

The left panel shows mean per-run RMSE over training. Shaded bands span the 10th to 90th percentiles across runs. The right panel compares the mean final TD estimate at each position (dots) with the exact value for that setting (lines). With 20% slip, the policy's 60% preference for moving right becomes a 56% chance of actually moving right, which changes the value of starting near the middle of the corridor.

## How it works

1. **Simulate an episode.** Start from a uniformly sampled interior position. The fixed policy intends to move right 60% of the time. The simulator reverses the intended direction with probability `slip`. The left exit pays −1, the right exit pays +1, and any transition that stays inside the corridor costs 0.02.
2. **Learn from one transition.** After moving from state `s` to state `next_state` and receiving reward `r`, TD(0) updates the value of `s` toward `r + gamma * V[next_state]`. This uses the current estimate of the next state's value, a technique called bootstrapping. The terminal values stay at zero because their rewards are paid on arrival.
3. **Measure the error.** Solve `(I - gamma * P_pi) @ V_pi = r_pi`, where `P_pi` is the transition matrix under the fixed policy and `r_pi` is its vector of expected immediate rewards. The experiment uses this solution to measure accuracy. The TD learner trains from simulator samples.

```python
target = reward + gamma * values[next_state]
values[state] += alpha * (target - values[state])
```

## What I built

- **Reinforcement learning.** Implemented episodic MDP simulation, stochastic policy sampling, and online TD(0) updates with explicit terminal handling.
- **Numerical validation.** Computed an exact value reference with NumPy and checked the Bellman equation, reward timing, and the first TD update.
- **Experiment engineering.** Used independent seeded random streams, logged learning curves and state estimates to CSV, and visualized error across runs with Matplotlib.
- **Python tooling.** Separated the simulator, evaluator, and experiment runner into modules with a command-line entry point and reproducibility tests.

## Reproduce the benchmark

Use Python 3.10 or later. From the repository root, run the following in macOS or Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
td-corridor --runs 32 --episodes 800 --seed 42 --output results
python -m unittest discover -s tests -v
```

The command writes `learning_curve.csv`, `state_values.csv`, and `td_benchmark.png` to the output directory. On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

The [corridor simulator](td_learning/corridor.py) defines the environment and policy model. The [evaluator](td_learning/evaluation.py) implements TD(0) and the exact solver. The [experiment runner](td_learning/experiment.py) handles seeded trials, metrics, and plotting.
