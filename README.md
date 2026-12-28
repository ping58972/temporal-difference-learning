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

## Skills demonstrated

### Reinforcement learning and probability

- **Markov decision process (MDP) modeling.** Represented a finite episodic environment with discrete states and actions, a uniform initial-state distribution, transition probabilities, immediate rewards, and two absorbing exits. Modeled a cost for each move that stays inside the corridor and paid terminal rewards on arrival. [Corridor simulator](td_learning/corridor.py)
- **Stochastic policy and transition sampling.** Sampled an intended action from a fixed policy and then sampled whether the environment reverses that action. Combined both paths to a rightward move using the law of total probability. [Transition model](td_learning/corridor.py)
- **Model-free, on-policy prediction with tabular TD(0).** Collected experience under the policy being evaluated and learned one state value per position. Computed the one-step TD target and prediction error, then updated the visited state's estimate immediately using a constant step size. [TD evaluator](td_learning/evaluation.py)
- **Discounted returns, bootstrapping, and terminal states.** Used a discount factor to weight future rewards, bootstrapped from the current successor estimate, and kept terminal values at zero. [TD evaluator](td_learning/evaluation.py)

### Numerical computing and experiment design

- **Bellman expectation equation and numerical linear algebra.** Built a policy-induced transition matrix and expected reward vector. Used matrix–vector multiplication and `numpy.linalg.solve` to compute reference values, then tested that those values satisfy the Bellman equation. [Environment model](td_learning/corridor.py) · [Exact solver](td_learning/evaluation.py) · [Numerical tests](tests/test_evaluation.py)
- **Array programming and error metrics.** Stored value snapshots in a NumPy array indexed by run, episode checkpoint, and state. Used broadcasting to compute state-wise errors and reductions to compute per-run root mean square error (RMSE), means, and percentiles. [Experiment runner](td_learning/experiment.py)
- **Reproducible simulation.** Initialized each run independently, used a root seed to spawn separate NumPy random streams, and sampled value estimates at episode checkpoints. Compared two slip settings with the same policy, learning rate, discount factor, and training budget. [Experiment runner](td_learning/experiment.py)
- **Evaluation and visualization.** Benchmarked sampled estimates against a separate exact reference. Reported mean per-run RMSE, the 10th–90th percentile spread across runs, and the mean final value for each interior state. Exported the results to CSV and plotted error over training and values by state. [Experiment runner](td_learning/experiment.py) · [Benchmark figure](docs/td_benchmark.png)

### Python engineering and verification

- **Modular design.** Separated environment dynamics, learning, and experiment orchestration. Used a frozen dataclass for environment configuration, functions for learning and evaluation, and type hints for public inputs. [Simulator](td_learning/corridor.py) · [Evaluator](td_learning/evaluation.py) · [Experiment runner](td_learning/experiment.py)
- **Input validation and boundary handling.** Validated policy and slip probabilities, the discount factor, the learning rate, episode checkpoints, and CLI arguments. Stopped updates on arrival at either terminal state. [Simulator](td_learning/corridor.py) · [Evaluator](td_learning/evaluation.py) · [Experiment runner](td_learning/experiment.py)
- **Scientific software testing.** Wrote five unit tests covering terminal rewards, slip probabilities and expected rewards, the first TD update and terminal values, the Bellman equation, and exact repeatability with a fixed seed. Used NumPy array assertions and tolerance-based checks for floating-point results. [Unit tests](tests/test_evaluation.py)
- **Packaging and command-line tools.** Defined the Python version, dependencies, build backend, and installable `td-corridor` command in `pyproject.toml`. Exposed run count, episode count, seed, and output directory as CLI arguments. [Package configuration](pyproject.toml) · [CLI implementation](td_learning/experiment.py)

## Languages, libraries, and tools

| Technology | Role in the project | Evidence |
| :-- | :-- | :-- |
| **Python 3.10+** | Simulation, training, evaluation, reporting, and tests | [Package source](td_learning/) · [Python requirement](pyproject.toml) |
| **NumPy 1.24+** | Numeric arrays, random sampling with `Generator` and `SeedSequence`, matrix operations, linear systems, statistics, and array assertions | [Evaluator](td_learning/evaluation.py) · [Experiments](td_learning/experiment.py) · [Tests](tests/test_evaluation.py) |
| **Matplotlib 3.7+** | Learning curves, percentile bands, value comparison, and headless PNG export via the Agg backend | [Plot implementation](td_learning/experiment.py) · [Benchmark figure](docs/td_benchmark.png) |
| **Python standard library** | `dataclasses` for environment configuration, `argparse` for CLI parsing, `pathlib` for filesystem paths, and `csv` for result export | [Simulator](td_learning/corridor.py) · [Experiment runner](td_learning/experiment.py) |
| **unittest** | Standard-library test framework for simulator behavior, numerical checks, and reproducibility | [Test suite](tests/test_evaluation.py) |
| **setuptools, pip, and venv** | Package build configuration, editable installation, and an isolated local environment | [Package configuration](pyproject.toml) · [Setup commands](#reproduce-the-benchmark) |
| **Git, GitHub, and Markdown** | Version control, public repository, and project documentation with linked implementation evidence | [Commit history](https://github.com/ping58972/temporal-difference-learning/commits/main/) · [README](README.md) |

## Reproduce the benchmark

Use Python 3.10 or later. From the repository root, run the following in macOS or Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
td-corridor --runs 32 --episodes 800 --seed 42 --output results
python -m unittest discover -s tests -v
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

The experiment writes three files to the output directory.

- **`learning_curve.csv`** contains the mean and 10th and 90th percentile per-run RMSE at each episode checkpoint for each slip setting.
- **`state_values.csv`** contains the mean final TD estimate and exact value for every interior state in each setting.
- **`td_benchmark.png`** shows how error changes with training and how final estimates compare with exact values. [Checked-in benchmark figure](docs/td_benchmark.png)
