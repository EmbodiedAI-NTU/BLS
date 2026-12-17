import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
import torch.nn.functional as F

from metamotivo.agents.fb.model import FBModel
from bls import BLSConfig, bls_optimize
from task_features import task_features
from scripts import ogbench_eval


class FBDecoderTests(unittest.TestCase):
    def test_native_inference_and_reverse_mapping(self):
        features = torch.tensor([[1.0, 0.0], [0.0, 2.0], [2.0, 1.0], [-1.0, 3.0]], dtype=torch.float64)
        reward = torch.tensor([0.0, 1.0, 2.0, -1.0], dtype=torch.float64)
        model = SimpleNamespace(
            cfg=SimpleNamespace(amp=False, inference_batch_size=2),
            device="cpu",
            amp_dtype=torch.float32,
            backward_map=lambda observation: observation,
            project_z=lambda z: math.sqrt(2) * F.normalize(z, dim=-1),
        )
        native = FBModel.reward_inference(model, features, reward[:, None]).reshape(-1)
        torch.testing.assert_close(native, model.project_z(features.T @ reward))
        decoder = task_features(model, features)
        self.assertEqual(decoder.shape, features.shape)
        torch.testing.assert_close(decoder, torch.linalg.pinv(features.T))
        torch.testing.assert_close(features.T @ decoder @ native, native)
        reconstructed = decoder @ (features.T @ reward)
        self.assertGreater(float((reconstructed - reward).norm()), 0.1)
        null_reward = reward - reconstructed
        torch.testing.assert_close(features.T @ null_reward, torch.zeros(2, dtype=features.dtype))
        self.assertLessEqual(float(reconstructed.norm()), float((reconstructed + null_reward).norm()))

    def test_rank_deficient_operator(self):
        features = torch.tensor(
            [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [2.0, 1.0, 3.0], [-1.0, 2.0, 1.0]], dtype=torch.float64
        )
        model = SimpleNamespace(backward_map=lambda observation: observation)
        operator = features.T
        decoder = task_features(model, features)
        self.assertTrue(torch.isfinite(decoder).all())
        torch.testing.assert_close(operator @ decoder @ operator, operator)
        vector = operator @ torch.arange(4, dtype=features.dtype)
        torch.testing.assert_close(operator @ decoder @ vector, vector)
        unreachable = torch.tensor([-1.0, -1.0, 1.0], dtype=features.dtype)
        self.assertGreater(float((operator @ decoder @ unreachable - unreachable).norm()), 1.0)

    def test_feature_dtype(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                features = torch.tensor([[1.0, 0.0], [0.0, 2.0], [2.0, 1.0]], dtype=dtype)
                decoder = task_features(SimpleNamespace(backward_map=lambda observation: observation), features)
                self.assertEqual(decoder.dtype, dtype)
                self.assertTrue(torch.isfinite(decoder).all())

    def test_other_feature_accessors(self):
        features = torch.eye(3)
        sf = SimpleNamespace(features=lambda observation: features)
        tdjepa = SimpleNamespace(psi=lambda observation: features, backward_map=Mock(side_effect=AssertionError))
        self.assertIs(task_features(sf, features), features)
        self.assertIs(task_features(tdjepa, features), features)
        tdjepa.backward_map.assert_not_called()

    def test_extra_goals_use_the_inference_batch_coordinates(self):
        generator = torch.Generator().manual_seed(17)
        features = torch.randn(6, 3, generator=generator, dtype=torch.float64)
        extra = torch.randn(2, 3, generator=generator, dtype=torch.float64)
        rewards = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        for is_fb in (True, False):
            with self.subTest(is_fb=is_fb):
                accessor = {"backward_map" if is_fb else "features": lambda observation: observation}
                model = SimpleNamespace(
                    **accessor, reward_inference=lambda **kwargs: torch.ones(3, dtype=features.dtype)
                )
                batch = {"action": torch.zeros(6, 1), "next": {"observation": features, "physics": torch.zeros(6, 1)}}
                replay = {"train": Mock(sample=Mock(return_value=batch))}
                env_config = Mock()
                env_config.model_copy.return_value = env_config
                env_config.get_relabel_fn.return_value = lambda *args: rewards
                env_config.build.return_value = (Mock(), None)
                args = SimpleNamespace(
                    num_inference_samples=6,
                    device="cpu",
                    shift_reward=1.0,
                    min_goal_count=3,
                    mode="lambda_grid",
                    taus=(0.05,),
                    lams=(0.3,),
                    bls_steps=2,
                    bls_lr=0.03,
                    screen_episodes=2,
                    confirm_episodes=3,
                )
                with (
                    patch.object(ogbench_eval, "_collect_goal_obs", return_value=([extra], 1)),
                    patch("bls.bls_optimize", return_value=(torch.ones(3, dtype=features.dtype), {})) as optimizer,
                    patch.object(ogbench_eval.evaluation, "roll", return_value=0.5),
                ):
                    result = ogbench_eval.run_task(args, model, replay, env_config, "test-singletask-task1-v0")
                goal, negative, fit = optimizer.call_args.args[1:4]
                expected_fit = torch.linalg.pinv(features.T) if is_fb else features
                expected_extra = extra @ torch.linalg.pinv(features.T @ features) if is_fb else extra
                torch.testing.assert_close(fit, expected_fit)
                torch.testing.assert_close(negative, expected_fit[1:])
                torch.testing.assert_close(goal, torch.cat([expected_fit[:1], expected_extra]))
                self.assertEqual(result["reward_decoder"], "fb_pseudoinverse" if is_fb else "task_features")

    def test_bls_with_pseudoinverse_decoder(self):
        generator = torch.Generator().manual_seed(4)
        features = torch.randn(30, 4, generator=generator)
        model = SimpleNamespace(
            backward_map=lambda observation: observation, project_z=lambda z: 2 * F.normalize(z, dim=-1)
        )
        decoder = task_features(model, features)
        reward = torch.zeros(30)
        reward[:5] = 1.0
        anchor = model.project_z(features.T @ reward)
        goal = reward.bool()
        vector, diagnostics = bls_optimize(model, decoder[goal], decoder[~goal], decoder, anchor, BLSConfig(steps=3))
        self.assertEqual(vector.shape, anchor.shape)
        self.assertTrue(torch.isfinite(vector).all())
        torch.testing.assert_close(vector.norm(), torch.tensor(2.0))
        self.assertTrue(all(math.isfinite(value) for value in diagnostics.values()))


if __name__ == "__main__":
    unittest.main()
