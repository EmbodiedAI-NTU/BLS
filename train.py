import json
import os
import sys
from pathlib import Path

os.environ["MUJOCO_GL"] = "egl"
os.environ["OMP_NUM_THREADS"] = "1"

import torch

from metamotivo.evaluations.dmc import DMCRewardEvalConfig
from metamotivo.evaluations.ogbench import OGBenchRewardEvalConfig
from metamotivo.utils import set_seed_everywhere
from scripts import evaluation

torch.set_float32_matmul_precision("high")
torch._inductor.config.autotune_local_cache = False


def train(name):
    configs = json.loads(Path("experiments.json").read_text())
    run = configs["runs"][name]
    suite, method, _ = name.split("/")
    domain = run["domain"]
    env_type = "dmc" if suite == "dmc" else "ogbench"
    obs_type = "pixels" if suite == "pixels" else "state"
    stack = 3 if suite == "pixels" else 1
    path = Path("checkpoints") / name
    status = path / "train_status.json"
    agent_config = configs["agents"][run["agent"]]
    settings = {**run, "agent": agent_config, "seed": 3917}
    saved = json.loads(status.read_text()) if status.exists() else {}
    step = saved["time"] if saved.get("settings") == settings else 0
    if step == run["steps"]:
        print(f"Reusing {path}")
        return

    tasks = evaluation.all_tasks(domain, env_type)
    env_cfg = evaluation.env_config(domain, tasks[0], env_type=env_type, obs_type=obs_type, frame_stack=stack)
    env, _ = env_cfg.build()
    cls = evaluation.AGENTS[method + "_base" if suite == "dmc" else method]
    cfg = cls.config_class(**agent_config)
    set_seed_everywhere(settings["seed"])
    if step:
        agent = cls.load(path, device=cfg.model.device)
    else:
        agent = cfg.build(obs_space=env.observation_space, action_dim=env.action_space.shape[0])
    env.close()
    agent._model.train()
    replay = evaluation.build_buffer(
        domain,
        "data",
        env_type=env_type,
        obs_type=obs_type,
        buffer_type=run["buffer_type"],
        load_n_episodes=run["episodes"],
        batch_size=cfg.train.batch_size,
        frame_stack=stack,
        buffer_device=agent.device,
    )
    if suite == "dmc":
        training_eval = DMCRewardEvalConfig(
            env=env_cfg, tasks=tasks, num_episodes=10, num_inference_samples=10000
        ).build()
    elif suite != "dimensions":
        training_eval = OGBenchRewardEvalConfig(
            env=env_cfg, tasks=tasks, num_episodes=10, num_inference_samples=10000, shift_reward=1.0
        ).build()

    for t in range(step, run["steps"] + 1):
        if t != step and t % 250000 == 0:
            agent.save(str(path))
            status.write_text(json.dumps({"time": t, "settings": settings}))
        if suite != "dimensions" and t % 250000 == 0 and (t == 0 or t != step):
            agent._model.eval()
            training_eval.run(timestep=t, agent_or_model=agent, replay_buffer=replay, logger=None)
            agent._model.train()
        metrics = agent.update(replay, t)
        if t % 10000 == 0:
            print(name, t, {key: value.detach().mean().item() for key, value in metrics.items()}, flush=True)


if __name__ == "__main__":
    train(sys.argv[1])
