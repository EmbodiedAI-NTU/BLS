# Copyright (c) Meta Platforms, Inc. and affiliates.
# This source code is licensed under the CC BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

from collections import defaultdict

import torch


def distance_smpl(next_obs, goal):
    return torch.norm(next_obs[..., :214] - goal[..., :214], dim=-1)


def get_episode_goal_stats(episodes: dict, device="cpu", bound: float = 2.0, margin: float = 2.0) -> torch.tensor:
    stats = defaultdict(list)
    for ep in episodes:
        done_mask = torch.tensor(ep["terminated"] | ep["truncated"], device=device)
        next_obs = torch.tensor(ep["observation"][1:], device=device)
        assert "goal" in ep.keys(), "the goal state must be added to the rollouts' tensordict"
        goal = torch.tensor(ep["goal"], device=device)
        dist = distance_smpl(next_obs, goal)

        in_bounds_mask = dist <= bound
        out_bounds_mask = dist > bound + margin

        success = torch.cumsum(in_bounds_mask, axis=0)
        proximity = torch.cumsum(
            in_bounds_mask + ((bound + margin - dist) / margin) * (~in_bounds_mask) * (~out_bounds_mask), axis=0
        )
        distance = torch.cumsum(dist, axis=0)

        succ_i = success[done_mask.squeeze()]
        succ_i[1:] = succ_i[1:] - succ_i[:-1]
        succ_i = succ_i >= 1
        stats["success"] += succ_i.cpu().detach().numpy().tolist()
        lengths = torch.cat([-torch.ones(1), torch.argwhere(done_mask.squeeze()).reshape(1)], dim=0)
        lengths = lengths[1:] - lengths[:-1]

        for k, v in zip(["proximity", "distance"], [proximity, distance]):
            stat_i = v[done_mask.squeeze()]
            stat_i[1:] = stat_i[1:] - stat_i[:-1]
            stat_i = stat_i / lengths
            stats[k] += stat_i.cpu().detach().numpy().tolist()

        if "id" in ep.keys():
            for el in ep["id"][done_mask.squeeze()]:
                stats["id"].append(el)

    return stats
