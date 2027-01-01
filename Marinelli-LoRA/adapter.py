"""Small MLX LoRA for the acoustic estimator. No mutation of model files."""

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import math

RANK = 8
LAYERS = 6


class LoRA(nn.Module):
    def __init__(self, linear, rank=RANK):
        super().__init__()
        self.linear = linear
        self.linear.freeze()
        out, dim = linear.weight.shape
        self.lora_a = mx.random.normal((dim, rank)) / math.sqrt(dim)
        self.lora_b = mx.zeros((rank, out))
        self.scale = 1.0

    def __call__(self, x):
        y = self.linear(x)
        return y + (
            ((x.astype(mx.float32) @ self.lora_a) @ self.lora_b) * self.scale
        ).astype(y.dtype)


def attach(m, checkpoint=None, scale=1.0):
    net = m.feat_decoder.estimator
    net.freeze()
    for layer in net.decoder.layers[-LAYERS:]:
        attn = layer.self_attn
        for proj in ["q_proj", "v_proj"]:
            mod = LoRA(getattr(attn, proj))
            mod.scale = scale
            setattr(attn, proj, mod)
    trainable = dict(tree_flatten(net.trainable_parameters()))
    assert len(trainable) == LAYERS * 4 and all(
        k.endswith(("lora_a", "lora_b")) for k in trainable
    ), list(trainable)
    if checkpoint:
        state = mx.load(str(checkpoint))
        assert state.keys() == trainable.keys() and all(
            state[k].shape == trainable[k].shape for k in state
        )
        net.load_weights(list(state.items()), strict=False)
    return net
