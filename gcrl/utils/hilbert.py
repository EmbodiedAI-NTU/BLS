# Adapted from Dual Goal Representations (https://github.com/deepindermann/dual-goal-representations).

from typing import Sequence

import flax.linen as nn
import jax.numpy as jnp
from utils.networks import MLP, ensemblize


class GCHilbertRepresentationValue(nn.Module):
    hidden_dims: Sequence[int]
    latent_dim: int
    layer_norm: bool = True
    ensemble: bool = True

    def setup(self):
        mlp_module = MLP
        if self.ensemble:
            mlp_module = ensemblize(mlp_module, 2)

        self.phi = mlp_module((*self.hidden_dims, self.latent_dim), activate_final=False, layer_norm=self.layer_norm)

    def __call__(self, observations, goals=None):
        if goals is not None:
            state_rep = self.phi(observations)
            goal_rep = self.phi(goals)
            squared_dist = jnp.square(state_rep - goal_rep).sum(axis=-1)
            v = -jnp.sqrt(jnp.maximum(squared_dist, 1e-6))
            return v
        else:
            phi = self.phi(observations)
            return phi.mean(axis=0) if self.ensemble else phi
