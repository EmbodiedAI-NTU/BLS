import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
RUNS = json.loads(Path("experiments.json").read_text())["runs"]


def prepare(suite, domain):
    root = Path("data")
    if suite == "humenv":
        from huggingface_hub import hf_hub_download

        for i in range(1, 6):
            name = f"metamotivo-S-{i}"
            for file in ("config.json", "model.safetensors", "data/buffer_inference_500000.hdf5"):
                hf_hub_download(f"facebook/{name}", file, local_dir=root / "metamotivo" / name)
        return
    if suite == "dmc":
        directory = root / domain
        directory.mkdir(parents=True, exist_ok=True)
        source = "point_mass_maze" if domain == "pointmass" else domain
        archive = directory / "rnd.zip"
        if not archive.exists():
            urlretrieve(f"https://dl.fbaipublicfiles.com/exorl/{source}/rnd.zip", archive)
        from metamotivo.envs.dmc_tasks.dmc import _make_dmc

        task = {"walker": "stand", "cheetah": "run", "quadruped": "run", "pointmass": "reach_top_left"}[domain]
        env = _make_dmc(domain, task, seed=0)
        buffer = directory / "rnd/buffer"
        buffer.mkdir(parents=True, exist_ok=True)
        with ZipFile(archive) as data:
            for file in sorted(data.namelist()):
                if not file.startswith("buffer/") or not file.endswith(".npz"):
                    continue
                with data.open(file) as source, np.load(source) as episode:
                    actions = episode["action"]
                    env.reset()
                    with env.physics.reset_context():
                        env.physics.set_state(episode["physics"][0])
                    obs = [np.hstack(list(env.task.get_observation(env.physics).values()))]
                    physics = [env.physics.get_state()]
                    reward = [episode["reward"].flat[0]]
                    discount = [episode["discount"].flat[0]]
                    for action in actions[1:]:
                        step = env.step(action)
                        obs.append(step.observation["observations"])
                        physics.append(env.physics.get_state())
                        reward.append(step.reward)
                        discount.append(step.discount)
                np.savez(
                    buffer / Path(file).name,
                    observation=np.asarray(obs, dtype=np.float32),
                    physics=np.asarray(physics, dtype=np.float64),
                    action=actions.astype(np.float32),
                    reward=np.asarray(reward, dtype=np.float32)[:, None],
                    discount=np.asarray(discount, dtype=np.float32)[:, None],
                )
        return

    from ogbench.utils import DEFAULT_DATASET_DIR, download_datasets

    name = "visual-" + domain if suite == "pixels" else domain
    download_datasets([name])
    directory = root / name / "buffer"
    directory.mkdir(parents=True, exist_ok=True)
    with np.load(Path(DEFAULT_DATASET_DIR).expanduser() / f"{name}.npz") as dataset:
        ends = np.flatnonzero(dataset["terminals"])
        observations = dataset["observations"]
        actions = dataset["actions"]
        physics = dataset["qpos"]
        if "button_states" in dataset:
            physics = np.concatenate([physics, dataset["button_states"]], axis=-1)
    start = 0
    for index, end in enumerate(ends):
        obs = observations[start : end + 1]
        zeros = np.zeros((len(obs), 1), dtype=np.float32)
        action = np.zeros_like(actions[start : end + 1])
        action[1:] = actions[start:end]
        np.savez_compressed(
            directory / f"episode_{index:06d}_{end - start}.npz",
            observation=zeros if suite == "pixels" else obs,
            pixels=np.moveaxis(obs, -1, 1) if suite == "pixels" else zeros,
            action=action,
            physics=physics[start : end + 1],
            reward=zeros,
            discount=np.ones_like(zeros),
        )
        start = end + 1


def evaluate(module, output, *options):
    path = Path("results") / f"{output}.json"
    command = [f"scripts.{module}", *map(str, options)]
    checkpoint = Path(command[command.index("--checkpoint") + 1])
    inputs = [Path(f"scripts/{module}.py"), Path("bls.py")]
    if module.startswith("humenv_"):
        inputs.append(checkpoint / "data/buffer_inference_500000.hdf5")
        if module == "humenv_goal":
            inputs.extend([Path("scripts/humenv_reward.py"), Path("data/goals.json")])
    else:
        inputs.extend([Path("task_features.py"), Path("scripts/evaluation.py")])
        if module == "zol_eval":
            inputs.append(Path("scripts/ogbench_eval.py"))
    inputs.extend(checkpoint.glob("**/*.safetensors"))
    inputs.extend(checkpoint.glob("**/config.json"))
    versions = {str(p): p.stat().st_mtime_ns for p in inputs if p.exists()}
    if path.exists():
        saved = json.loads(path.read_text())
        if isinstance(saved, dict) and saved.get("command") == command and saved.get("inputs") == versions:
            print(f"Reusing {path}")
            return
    temporary = path.with_suffix(".tmp")
    subprocess.run([sys.executable, "-m", *command, "--result-json", temporary], check=True)
    saved = json.loads(temporary.read_text())
    if isinstance(saved, list):
        saved = {"results": saved}
    saved["command"] = command
    saved["inputs"] = versions
    if "args" in saved:
        saved["args"]["result_json"] = str(path)
    temporary.write_text(json.dumps(saved, indent=2))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["prepare", "train", "evaluate", "baselines", "lambda", "threshold", "reward", "goal", "gcrl"]
    )
    parser.add_argument(
        "selection", nargs="?", default="", help="Suite, suite/agent or full run name from experiments.json."
    )
    args = parser.parse_args()
    action = args.action
    if action == "prepare" and args.selection == "humenv":
        prepare("humenv", None)
        return
    if action in ("goal", "reward"):
        if args.selection:
            parser.error(f"{action} runs all HumEnv checkpoints and takes no selection.")
        for i in range(1, 6):
            checkpoint = f"data/metamotivo/metamotivo-S-{i}"
            if action == "reward":
                for anchor in ("ls", "wr"):
                    evaluate("humenv_reward", f"reward/{anchor}/{i}", "--checkpoint", checkpoint, "--anchor", anchor)
            else:
                evaluate(
                    "humenv_goal",
                    f"goal/{i}",
                    "--checkpoint",
                    checkpoint,
                    "--mode",
                    "lambda_grid",
                    "--taus",
                    0.05,
                    "--lams",
                    2.0,
                    20.0,
                )
        return

    selected = [k for k in RUNS if not args.selection or k == args.selection or k.startswith(args.selection + "/")]
    if action == "baselines":
        selected = [k for k in selected if k.startswith("state/")]
    elif action == "gcrl":
        selected = [k for k in selected if k.startswith("state/hilp/")]
    elif action == "lambda":
        selected = [
            k
            for k in selected
            if k in ("state/hilp/antmaze-mn", "state/hilp/scene", "dmc/hilp/walker", "dmc/hilp/quadruped")
        ]
    elif action == "threshold":
        selected = [k for k in selected if k.startswith("dmc/tdjepa/")]
    if not selected:
        parser.error(f"No runs for {action} with selection '{args.selection}'. See experiments.json.")
    if action == "prepare":
        for suite, domain in dict.fromkeys((k.split("/")[0], RUNS[k]["domain"]) for k in selected):
            prepare(suite, domain)
        return

    for name in selected:
        suite, agent, task = name.split("/")
        if action == "gcrl":
            for seed in range(3):
                subprocess.run(
                    [
                        "uv",
                        "run",
                        "--directory",
                        "gcrl",
                        "--locked",
                        "python",
                        "main.py",
                        f"--env_name={RUNS[name]['domain']}",
                        f"--seed={seed}",
                        f"--save_dir=../results/gcrl/{task}/{seed}",
                        f"--agent.rep_expectile={0.9 if task.startswith('antmaze') else 0.7}",
                    ],
                    check=True,
                )
            continue
        if action == "train":
            subprocess.run([sys.executable, "train.py", name], check=True)
            continue
        run = RUNS[name]
        common = [
            "--checkpoint",
            f"checkpoints/{name}",
            "--domain",
            run["domain"],
            "--buffer-type",
            run["buffer_type"],
            "--load-n-episodes",
            run["episodes"],
        ]
        if action == "lambda":
            for seed in range(2):
                evaluate(
                    "ablation_lambda",
                    f"lambda/{task}/{seed}",
                    *common,
                    "--seed",
                    seed,
                    "--agent",
                    "hilp_base" if suite == "dmc" else "hilp",
                    "--env-type",
                    "dmc" if suite == "dmc" else "ogbench",
                )
            continue
        if action == "threshold":
            for q in (0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
                if q == 0.1:
                    evaluate("dmc_eval", f"{name}/0", *common, "--seed", 0, "--agent-type", "tdjepa_base")
                else:
                    evaluate(
                        "dmc_eval",
                        f"threshold/{task}/{q}",
                        *common,
                        "--agent-type",
                        "tdjepa_base",
                        "--goal-quantile",
                        q,
                    )
            continue
        for seed in range(3):
            options = [*common, "--seed", seed]
            if action == "evaluate":
                if suite == "dmc":
                    evaluate("dmc_eval", f"{name}/{seed}", *options, "--agent-type", f"{agent}_base")
                else:
                    if suite == "pixels":
                        options.extend(["--obs-type", "pixels", "--frame-stack", 3])
                    evaluate("ogbench_eval", f"{name}/{seed}", *options, "--agent", agent)
            elif action == "baselines":
                for method in ("rela", "lola"):
                    evaluate(
                        "rela_lola", f"{method}/{agent}/{task}/{seed}", *options, "--agent", agent, "--methods", method
                    )
                if agent == "fb":
                    for method in ("zol", "bls_zol"):
                        evaluate(
                            "zol_eval",
                            f"{method}/fb/{task}/{seed}",
                            *options,
                            "--num-inference-samples",
                            10000,
                            "--eval-episodes",
                            50,
                            *(["--bls-on-zol"] if method == "bls_zol" else []),
                        )


if __name__ == "__main__":
    main()
