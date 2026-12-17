<h1 align="center">
  Task Inference Beyond Least Squares<br>
  in Behavioral Foundation Models
</h1>

<h3 align="center"><a href="https://arxiv.org/abs/2610.05350">Paper</a></h3>

<p align="center">
  <br>
  <img src="assets/teaser.png" width="94%" alt="OLS and BLS reward reconstruction and policy behavior across low- and high-reward states">
  <br><br>
</p>

🎉 **Accepted to ICLR 2027.**

## Set Up the Environment

Run these commands from the project root on Linux with an NVIDIA GPU, EGL and [uv](https://docs.astral.sh/uv/).

```bash
uv python install 3.11
uv sync --locked
export MUJOCO_GL=egl OMP_NUM_THREADS=1

# Set up JAX for the goal-conditioned reinforcement learning baseline.
uv sync --directory gcrl --locked
```

## Run the Experiments

[`bls_optimize()`](bls.py#L19) refines the task vector while keeping the pretrained policy fixed.

Follow steps 1–4 to run all experiments, or try the [single-task AntMaze example](#antmaze-example).

### 1. Prepare the datasets and pretrained checkpoints

Run all four commands once.

```bash
# Download nine OGBench state datasets and split each into episodes.
uv run python run.py prepare state

# Download the RGB versions of the same nine datasets.
uv run python run.py prepare pixels

# Replay ExORL RND actions to build buffers for four DeepMind Control domains.
uv run python run.py prepare dmc

# Download five pretrained Meta Motivo policies and buffers for HumEnv.
uv run python run.py prepare humenv
```

**For HumEnv goal reaching only**, follow the [HumEnv instructions](https://github.com/facebookresearch/humenv/tree/main/data_preparation) to generate target poses from licensed SMPL and AMASS data. Copy `goal_poses/goals.json` to `data/goals.json` before running `goal`.

### 2. Train the policies

This command trains all OGBench and DeepMind Control policies in [experiments.json](experiments.json) from scratch and saves them in `checkpoints/`.

```bash
uv run python run.py train
```

### 3. Run task inference and evaluation

Run all seven commands. The first compares BLS with ordinary least squares (OLS) using the checkpoints from step 2.

The runner reuses completed evaluations when the settings and checkpoints match. Otherwise, it replaces the previous JSON file after the new evaluation succeeds.

```bash
# Evaluate OGBench and DeepMind Control, including the HILP dimension study.
uv run python run.py evaluate

# Compare BLS with ReLA, LoLA and ZOL on OGBench state tasks.
uv run python run.py baselines

# Train GCIVL policies for comparison with HILP on OGBench.
uv run python run.py gcrl

# Compare OLS and weighted regression initializations for BLS
# on 45 HumEnv reward tasks.
uv run python run.py reward

# Evaluate how closely each HumEnv policy matches 50 target poses.
uv run python run.py goal

# Vary HILP regularization on OGBench and DeepMind Control.
uv run python run.py lambda

# Vary the share of high-reward samples used as goals
# for TD-JEPA on DeepMind Control.
uv run python run.py threshold
```

### 4. Summarize the results

Once all evaluations finish, generate CSV summaries in `results/`.

```bash
uv run python report.py
cat results/ogbench.csv
cat results/dmc.csv
```

### Run individual benchmarks

Skip `train` if you already have the required checkpoints.

```bash
# Run both state and pixel evaluations to generate the OGBench report.
uv run python run.py prepare state
uv run python run.py train state
uv run python run.py evaluate state
uv run python run.py prepare pixels
uv run python run.py train pixels
uv run python run.py evaluate pixels
uv run python report.py ogbench
```

```bash
# Compare episode returns on DeepMind Control.
uv run python run.py prepare dmc
uv run python run.py train dmc
uv run python run.py evaluate dmc
uv run python report.py dmc
```

```bash
# Run both HumEnv experiments after preparing data/goals.json in step 1.
uv run python run.py prepare humenv
uv run python run.py reward
uv run python run.py goal
uv run python report.py reward goal
```

```bash
# Run the HILP dimension study after the OGBench state evaluation.
uv run python run.py train dimensions
uv run python run.py evaluate dimensions
uv run python report.py dimensions
```

<a id="antmaze-example"></a>

### Run BLS on a single AntMaze task

Train a HILP policy on state observations from the medium AntMaze navigation dataset, then evaluate the first navigation task.

```bash
uv run python run.py prepare state/hilp/antmaze-mn
uv run python run.py train state/hilp/antmaze-mn

uv run python -m scripts.ogbench_eval \
  --checkpoint checkpoints/state/hilp/antmaze-mn \
  --agent hilp --domain antmaze-medium-navigate-v0 --task-idx 0 \
  --mode lambda_grid --taus 0.05 --lams 0.3 --result-json results/example.json
cat results/example.json
```

The `ls` and `bls` fields in `results/example.json` give the success rates for OLS and BLS.

## Citation

```bibtex
@misc{tu2026taskinferencesquaresbehavioral,
  title={Task Inference Beyond Least Squares in Behavioral Foundation Models},
  author={Kuan-Hsun Tu and Chien-Sheng Chiang and Hsin-Wei Chen
          and Ping-Chun Hsieh and Tsung-Wei Ke},
  year={2026},
  eprint={2610.05350},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2610.05350},
}
```
