import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from layer_norm import LayerNorm
from embeddings import GPT2Embeddings
# from attention import CausalSelfAttention
from feed_forward import FeedForward
from multi_headed_attention import MultiHeadedAttention

class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff=None):
        super().__init__()

        self.ln1 = LayerNorm(d_model)
        self.attention = MultiHeadedAttention(d_model, num_heads)

        self.ln2 = LayerNorm(d_model)
        self.feed_forward = FeedForward(d_model, d_ff)

    def forward(self, x):

        # attention sublayer with residual connection
        attention_outputs = self.attention(self.ln1(x))
        x = x + attention_outputs

        # Feed forward sublayer with residual connection
        ff_output = self.feed_forward(self.ln2(x))
        x = x + ff_output

        return x
        