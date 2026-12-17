import csv
import os
import random
import time
from collections import defaultdict

import jax
import numpy as np
import tqdm
from absl import app, flags
from gcivl import GCIVLAgent
from ml_collections import config_flags
from utils.datasets import Dataset, GCDataset
from utils.env_utils import make_env_and_datasets
from utils.evaluation import evaluate
from utils.flax_utils import save_agent

FLAGS = flags.FLAGS

flags.DEFINE_integer("seed", 0, "Random seed.")
flags.DEFINE_string("env_name", "antmaze-large-navigate-v0", "Environment (dataset) name.")
flags.DEFINE_string("save_dir", "exp/", "Save directory.")

flags.DEFINE_integer("train_steps", 1000000, "Number of training steps.")
flags.DEFINE_integer("log_interval", 5000, "Logging interval.")
flags.DEFINE_integer("eval_interval", 250000, "Evaluation interval.")
flags.DEFINE_integer("save_interval", 1000000, "Saving interval.")

flags.DEFINE_integer("eval_tasks", None, "Number of tasks to evaluate (None for all).")
flags.DEFINE_integer("eval_episodes", 50, "Number of episodes for each task.")
flags.DEFINE_float("eval_temperature", 0.0, "Actor temperature for evaluation.")
flags.DEFINE_float("eval_gaussian", None, "Action Gaussian noise for evaluation.")
flags.DEFINE_float("eval_goal_gaussian", None, "Goal Gaussian noise for evaluation.")
flags.DEFINE_integer("video_episodes", 0, "Number of video episodes for each task.")
flags.DEFINE_integer("video_frame_skip", 3, "Frame skip for videos.")
flags.DEFINE_integer("eval_on_cpu", 1, "Whether to evaluate on CPU.")

config_flags.DEFINE_config_file("agent", "gcivl.py", lock_config=False)


class CsvLogger:
    def __init__(self, path):
        self.file = open(path, "w", newline="")
        self.writer = None

    def log(self, row, step):
        if self.writer is None:
            self.writer = csv.DictWriter(self.file, fieldnames=[*row, "step"])
            self.writer.writeheader()
        self.writer.writerow(dict(row, step=step))
        self.file.flush()

    def close(self):
        self.file.close()


def main(_):
    os.makedirs(FLAGS.save_dir, exist_ok=True)

    config = FLAGS.agent
    env, train_dataset, val_dataset = make_env_and_datasets(FLAGS.env_name, frame_stack=config["frame_stack"])
    if "oraclerep" in FLAGS.env_name and config["oraclerep"] == False:
        raise ValueError("Must enable oracle representation in config dictionary to use this environment!")

    train_dataset = GCDataset(Dataset.create(norm=config["norm"], **train_dataset), config)
    if val_dataset is not None:
        val_dataset = GCDataset(Dataset.create(norm=config["norm"], **val_dataset), config)

    diff = train_dataset.get_diff()

    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    example_batch = train_dataset.sample(1)
    agent = GCIVLAgent.create(FLAGS.seed, example_batch["observations"], example_batch["actions"], config)

    train_logger = CsvLogger(os.path.join(FLAGS.save_dir, "train.csv"))
    eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, "eval.csv"))
    first_time = time.time()
    last_time = time.time()
    for i in tqdm.tqdm(range(1, FLAGS.train_steps + 1), smoothing=0.1, dynamic_ncols=True):
        batch = train_dataset.sample(config["batch_size"])
        agent, update_info = agent.update(batch)

        if i % FLAGS.log_interval == 0:
            train_metrics = {f"training/{k}": v for k, v in update_info.items()}
            if val_dataset is not None:
                val_batch = val_dataset.sample(config["batch_size"])
                _, val_info = agent.total_loss(val_batch, grad_params=None)
                train_metrics.update({f"validation/{k}": v for k, v in val_info.items()})
            train_metrics["time/epoch_time"] = (time.time() - last_time) / FLAGS.log_interval
            train_metrics["time/total_time"] = time.time() - first_time
            last_time = time.time()
            train_logger.log(train_metrics, step=i)

        if i == 1 or i % FLAGS.eval_interval == 0:
            if FLAGS.eval_on_cpu:
                eval_agent = jax.device_put(agent, device=jax.devices("cpu")[0])
            else:
                eval_agent = agent
            renders = []
            eval_metrics = {}
            overall_metrics = defaultdict(list)
            task_infos = env.unwrapped.task_infos if hasattr(env.unwrapped, "task_infos") else env.task_infos
            num_tasks = FLAGS.eval_tasks if FLAGS.eval_tasks is not None else len(task_infos)
            for task_id in tqdm.trange(1, num_tasks + 1):
                task_name = task_infos[task_id - 1]["task_name"]
                eval_info, trajs, cur_renders = evaluate(
                    agent=eval_agent,
                    env=env,
                    task_id=task_id,
                    config=config,
                    num_eval_episodes=FLAGS.eval_episodes,
                    num_video_episodes=FLAGS.video_episodes,
                    video_frame_skip=FLAGS.video_frame_skip,
                    eval_temperature=FLAGS.eval_temperature,
                    eval_gaussian=FLAGS.eval_gaussian,
                    eval_goal_gaussian=FLAGS.eval_goal_gaussian,
                    diff=diff,
                )
                renders.extend(cur_renders)
                metric_names = ["success"]
                eval_metrics.update(
                    {f"evaluation/{task_name}_{k}": v for k, v in eval_info.items() if k in metric_names}
                )
                for k, v in eval_info.items():
                    if k in metric_names:
                        overall_metrics[k].append(v)
            for k, v in overall_metrics.items():
                eval_metrics[f"evaluation/overall_{k}"] = np.mean(v)

            eval_logger.log(eval_metrics, step=i)

        if i % FLAGS.save_interval == 0:
            save_agent(agent, FLAGS.save_dir, i)

    train_logger.close()
    eval_logger.close()


if __name__ == "__main__":
    app.run(main)
