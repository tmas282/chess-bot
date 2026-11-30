import math

import torch
import torch.nn.functional as F
from torch import nn


class NoisyLinear(nn.Module):
    weight_epsilon: torch.Tensor
    bias_epsilon: torch.Tensor

    def __init__(self, in_features: int, out_features: int, std_init: float = 0.5):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.std_init = std_init
        self.use_noise: bool = True

        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.register_buffer("weight_epsilon", torch.empty(out_features, in_features))

        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        self.register_buffer("bias_epsilon", torch.empty(out_features))
        self._env_weight_eps: torch.Tensor | None = None
        self._env_bias_eps: torch.Tensor | None = None

        self.reset_parameters()
        self.reset_noise()

    def reset_sigma(self, std_init: float | None = None):
        """Re-initializes learnable noise standard deviation parameters."""
        std = self.std_init if std_init is None else std_init
        self.weight_sigma.data.fill_(std / math.sqrt(self.in_features))
        self.bias_sigma.data.fill_(std / math.sqrt(self.out_features))

    def reset_parameters(self):
        mu_range = 1 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.reset_sigma()

    def reset_noise(self, num_envs: int | None = None):
        """Resamples shared noise or per-environment noise realizations."""
        if num_envs is None:
            self.weight_epsilon.normal_()
            self.bias_epsilon.normal_()
            self._env_weight_eps = None
            self._env_bias_eps = None
            return

        kw = {"device": self.weight_mu.device, "dtype": self.weight_mu.dtype}
        self._env_weight_eps = torch.randn((num_envs, self.out_features, self.in_features), **kw)
        self._env_bias_eps = torch.randn((num_envs, self.out_features), **kw)

    def forward(self, x: torch.Tensor, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        if not (self.training and self.use_noise):
            return F.linear(x, self.weight_mu, self.bias_mu)

        if env_ids is None:
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
            return F.linear(x, weight, bias)

        if self._env_weight_eps is None or self._env_bias_eps is None:
            raise RuntimeError("Call reset_noise(num_envs) before passing env_ids.")

        weight = (self.weight_mu + self.weight_sigma * self._env_weight_eps)[env_ids].to(x.dtype)
        bias = (self.bias_mu + self.bias_sigma * self._env_bias_eps)[env_ids].to(x.dtype)
        return torch.einsum("bi,boi->bo", x, weight) + bias
