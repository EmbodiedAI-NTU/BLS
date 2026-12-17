# Copyright (c) Meta Platforms, Inc. and affiliates.
# This source code is licensed under the CC BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import absolute_import, division, print_function

import collections
import os
import typing as tp
from typing import Any, Tuple

from dm_control import mujoco
from dm_control.rl import control
from dm_control.suite import base, common
from dm_control.suite.utils import randomizers
from dm_control.utils import containers, rewards
from dm_control.utils import io as resources

_CONTROL_TIMESTEP: float
_DEFAULT_TIME_LIMIT: int
_RUN_SPEED: int
_STAND_HEIGHT: float

_DEFAULT_TIME_LIMIT = 25
_CONTROL_TIMESTEP = 0.025

_STAND_HEIGHT = 1.2

_RUN_SPEED = 8

_SPEED_THRESHOLD = 0.5

_CRAWL_HEIGHT = 0.4

_FEET_HEIGHT = 0.2

_CRAWL_FEET_HEIGHT = 0.6

_CRAWL_LIE_BACK = 0.9

_SPIN_SPEED = 5

SUITE = containers.TaggedTasks()


def make(task, task_kwargs=None, environment_kwargs=None, visualize_reward: bool = False):
    task_kwargs = task_kwargs or {}

    if environment_kwargs is not None:
        task_kwargs = task_kwargs.copy()
        task_kwargs["environment_kwargs"] = environment_kwargs
    if task in SUITE:
        env = SUITE[task](**task_kwargs)
    elif task.startswith("run") or task.startswith("spin") or task.startswith("flip") or task.startswith("crawl"):
        env = create_locomotion(task, **task_kwargs)
    else:
        raise ValueError(f"Walker task {task} not found")
    env.task.visualize_reward = visualize_reward
    return env


def get_model_and_assets() -> Tuple[Any, Any]:
    root_dir = os.path.dirname(os.path.dirname(__file__))
    xml = resources.GetResource(os.path.join(root_dir, "dmc_tasks", "walker.xml"))
    return xml, common.ASSETS


def create_locomotion(task: str, time_limit: int = _DEFAULT_TIME_LIMIT, random=None, environment_kwargs=None):
    physics = Physics.from_xml_string(*get_model_and_assets())
    params = WalkerLocomotion.get_params(task)
    task = WalkerLocomotion(random=random, **params)
    environment_kwargs = environment_kwargs or {}
    return control.Environment(
        physics, task, time_limit=time_limit, control_timestep=_CONTROL_TIMESTEP, **environment_kwargs
    )


@SUITE.add("benchmarking")
def flip(time_limit: int = _DEFAULT_TIME_LIMIT, random=None, environment_kwargs=None):
    physics = Physics.from_xml_string(*get_model_and_assets())
    task = PlanarWalker(move_speed=_RUN_SPEED, forward=True, flip=True, random=random)
    environment_kwargs = environment_kwargs or {}
    return control.Environment(
        physics, task, time_limit=time_limit, control_timestep=_CONTROL_TIMESTEP, **environment_kwargs
    )


@SUITE.add("benchmarking")
def spin(time_limit: int = _DEFAULT_TIME_LIMIT, random=None, environment_kwargs=None):
    physics = Physics.from_xml_string(*get_model_and_assets())
    task = PlanarWalker(move_speed=_RUN_SPEED, forward=True, spin=True, random=random)
    environment_kwargs = environment_kwargs or {}
    return control.Environment(
        physics, task, time_limit=time_limit, control_timestep=_CONTROL_TIMESTEP, **environment_kwargs
    )


class Physics(mujoco.Physics):
    def torso_upright(self) -> Any:
        return self.named.data.xmat["torso", "zz"]

    def torso_height(self) -> Any:
        return self.named.data.xpos["torso", "z"]

    def horizontal_velocity(self) -> Any:
        return self.named.data.sensordata["torso_subtreelinvel"][0]

    def orientations(self) -> Any:
        return self.named.data.xmat[1:, ["xx", "xz"]].ravel()

    def angmomentum(self) -> Any:
        return self.named.data.subtree_angmom["torso"][1]

    def torso_orientation(self) -> Any:
        return self.named.data.xmat["torso", "zx"]

    def feet_height(self) -> Any:
        right_foot_height = self.named.data.xpos["right_foot", "z"]
        left_foot_height = self.named.data.xpos["left_foot", "z"]
        return right_foot_height, left_foot_height


class PlanarWalker(base.Task):
    def __init__(self, move_speed, forward=True, flip=False, spin=False, random=None) -> None:
        self._move_speed = move_speed
        self._forward = 1 if forward else -1
        self._spin = spin
        self._flip = flip
        super(PlanarWalker, self).__init__(random=random)

    def initialize_episode(self, physics) -> None:
        randomizers.randomize_limited_and_rotational_joints(physics, self.random)
        super(PlanarWalker, self).initialize_episode(physics)

    def get_observation(self, physics) -> tp.Dict[str, Any]:
        obs = collections.OrderedDict()
        obs["orientations"] = physics.orientations()
        obs["height"] = physics.torso_height()
        obs["velocity"] = physics.velocity()
        return obs

    def get_reward(self, physics) -> Any:
        standing = rewards.tolerance(
            physics.torso_height(), bounds=(_STAND_HEIGHT, float("inf")), margin=_STAND_HEIGHT / 2
        )
        upright = (1 + physics.torso_upright()) / 2
        stand_reward = (3 * standing + upright) / 4
        if self._spin:
            spin_reward = rewards.tolerance(
                self._forward * physics.angmomentum(),
                bounds=(10, float("inf")),
                margin=10,
                value_at_margin=0,
                sigmoid="linear",
            )
            return spin_reward
        if self._flip:
            move_reward = rewards.tolerance(
                self._forward * physics.angmomentum(),
                bounds=(_SPIN_SPEED, float("inf")),
                margin=_SPIN_SPEED,
                value_at_margin=0,
                sigmoid="linear",
            )
        else:
            move_reward = rewards.tolerance(
                self._forward * physics.horizontal_velocity(),
                bounds=(self._move_speed, float("inf")),
                margin=self._move_speed / 2,
                value_at_margin=0.5,
                sigmoid="linear",
            )

        return stand_reward * (5 * move_reward + 1) / 6


class WalkerTask(base.Task):
    def get_observation(self, physics) -> tp.Dict[str, Any]:
        obs = collections.OrderedDict()
        obs["orientations"] = physics.orientations()
        obs["height"] = physics.torso_height()
        obs["velocity"] = physics.velocity()
        return obs

    def initialize_episode(self, physics) -> None:
        randomizers.randomize_limited_and_rotational_joints(physics, self.random)
        super(WalkerTask, self).initialize_episode(physics)


class WalkerLocomotion(WalkerTask):
    def __init__(
        self,
        speed=0,
        forward=True,
        mode="run",
        random=None,
    ) -> None:

        self._speed = speed
        self._forward = 1 if forward else -1
        assert mode in ["run", "spin", "crawl"], "Walker locomotion mode supports only ['run', 'spin', 'crawl']"
        self._mode = mode
        super(WalkerLocomotion, self).__init__(random=random)

    @staticmethod
    def get_params(task: str):
        if task.startswith("walker_"):
            _, task = task.split("_", maxsplit=1)
        mode, dr, speed = task.split("_", maxsplit=2)
        correct = (
            mode in ["run", "spin", "crawl"] and dr in ["fw", "bw"] and speed.startswith("speed") and len(speed) > 5
        )
        assert correct, "wrong task format: must use walker_['run', 'spin', 'crawl']_['fw', 'bw']_speed[value]"
        return {"mode": mode, "speed": float(speed[5:]), "forward": dr == "fw"}

    def set_task(self, task: str):
        params = WalkerLocomotion.get_params(task)
        self._mode, self._speed, self._forward = params["mode"], params["speed"], params["forward"]
        self._forward = 1 if self._forward else -1

    def get_reward(self, physics) -> Any:
        standing = rewards.tolerance(
            physics.torso_height(), bounds=(_STAND_HEIGHT, float("inf")), margin=_STAND_HEIGHT / 2
        )
        upright = (1 + physics.torso_upright()) / 2
        stand_reward = (3 * standing + upright) / 4

        if self._speed == 0:
            return stand_reward

        if self._mode == "spin":
            spin_reward = rewards.tolerance(
                self._forward * physics.angmomentum(),
                bounds=(self._speed, self._speed + _SPEED_THRESHOLD),
                margin=self._speed,
                value_at_margin=0,
                sigmoid="linear",
            )
            return spin_reward

        assert self._mode in ["crawl", "run"]

        move_reward = rewards.tolerance(
            self._forward * physics.horizontal_velocity(),
            bounds=(self._speed, self._speed + _SPEED_THRESHOLD),
            margin=self._speed / 2,
            value_at_margin=0.5,
            sigmoid="linear",
        )

        if self._mode == "crawl":
            crawling = rewards.tolerance(physics.torso_height(), bounds=(0, _CRAWL_HEIGHT), margin=_CRAWL_HEIGHT / 2)
            lie_back = rewards.tolerance(
                (physics.torso_orientation() + 1) / 2,
                bounds=(_CRAWL_LIE_BACK, float("inf")),
                margin=_CRAWL_LIE_BACK,
                value_at_margin=0,
                sigmoid="linear",
            )
            crawl_reward = (3 * crawling + lie_back) / 4
            low_feet = sum(
                [
                    rewards.tolerance(
                        foot_height,
                        bounds=(0, _CRAWL_FEET_HEIGHT),
                        margin=1 - _CRAWL_FEET_HEIGHT,
                        value_at_margin=0,
                        sigmoid="linear",
                    )
                    for foot_height in physics.feet_height()
                ]
            )
            return crawl_reward * (5 * move_reward + low_feet + 1) / 8

        return stand_reward * (5 * move_reward + 1) / 6
