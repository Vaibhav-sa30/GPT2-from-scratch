import torch
import torch.nn as nn
import torch.nn.functional as F

from TransformerBlock import TransformerBlock


class TransformerStack(nn.Module):
    def __init__(self, num_layers, d_model, num_heads, d_ff=None):
        super().__init__()

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff)
            for _ in range(num_layers)
        ])

    def forward(self, x):
        for block in self.block:
            x = block(x)

        return x
        