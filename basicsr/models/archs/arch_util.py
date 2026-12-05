import math
import warnings

import torch
from torch import nn
from torch.autograd import Function
from torch.autograd.function import once_differentiable

class RMSNormFunction(Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        rstd = torch.rsqrt(x.square().mean(dim=1, keepdim=True) + eps)
        normalized = x * rstd
        ctx.save_for_backward(normalized, rstd, weight)
        ctx.input_dtype = x.dtype
        ctx.bias_dtype = bias.dtype
        return (normalized * weight.view(1, -1, 1, 1)
                + bias.view(1, -1, 1, 1))

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        normalized, rstd, weight = ctx.saved_tensors
        g = grad_output * weight.view(1, -1, 1, 1)
        # Unlike mean-centered LayerNorm, RMSNorm has no -mean(g) term.
        grad_x = rstd * (
            g - normalized * (g * normalized).mean(dim=1, keepdim=True)
        )
        grad_weight = (grad_output * normalized).sum(dim=(0, 2, 3))
        grad_bias = grad_output.sum(dim=(0, 2, 3))
        return (
            grad_x.to(ctx.input_dtype),
            grad_weight.to(weight.dtype),
            grad_bias.to(ctx.bias_dtype),
            None,
        )


class LayerNorm(nn.Module):
    """Normalize C at each pixel of BCHW input; first-order backward only."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        if dim <= 0 or eps <= 0:
            raise ValueError('dim and eps must be positive')
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.weight.numel():
            raise ValueError('LayerNorm expects [B, dim, H, W]')
        return RMSNormFunction.apply(x, self.weight, self.bias, self.eps)
        