"""Learned field compression and standardized latent coordinates for PDE flows."""

from __future__ import annotations

import torch
from torch import nn

from flow_bed.models.flow_matching import MLP


class FieldAutoencoder(nn.Module):
    """Encode full nodal m fields; flow coordinates have training-set mean 0/std 1."""

    def __init__(
        self, field_dim, latent_dim=64, hidden_dims=(512, 256), mean=3.0, activation="silu"
    ):
        super().__init__()
        self.field_dim, self.latent_dim = field_dim, latent_dim
        self.encoder = MLP(field_dim, list(hidden_dims), latent_dim, activation)
        self.decoder = MLP(latent_dim, list(reversed(hidden_dims)), field_dim, activation)
        self.register_buffer("field_mean", torch.tensor(float(mean)))
        self.register_buffer("latent_loc", torch.zeros(latent_dim))
        self.register_buffer("latent_scale", torch.ones(latent_dim))

    def encode(self, fields):
        return (self.encoder(fields - self.field_mean) - self.latent_loc) / self.latent_scale

    def decode(self, latent):
        # MLP accepts arbitrary leading dimensions, including (histories, draws, 64).
        return self.field_mean + self.decoder(latent * self.latent_scale + self.latent_loc)

    def forward(self, fields):
        return self.decode(self.encode(fields))


class DecodedPosteriorSampler(nn.Module):
    """Decode samples from a latent PosteriorSampler into full nodal fields.

    Densities remain densities in 64-dimensional latent coordinates. A
    deterministic decoder does not define a density in the full field space.
    """

    def __init__(self, latent_sampler, autoencoder):
        super().__init__()
        self.latent_sampler = latent_sampler
        self.autoencoder = autoencoder

    def sample(self, n_samples, history=None):
        return self.autoencoder.decode(self.latent_sampler.sample(n_samples, history))

    def sample_latent(self, n_samples, history=None, return_log_prob=False):
        return self.latent_sampler.sample(n_samples, history, return_log_prob=return_log_prob)
