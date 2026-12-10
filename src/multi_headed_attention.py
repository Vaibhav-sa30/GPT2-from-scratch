import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadedAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()

        if d_model % num_heads !=0:
            raise ValueError("d_model must be divisible by num_heads")

        self.d_model=d_model
        self.num_heads = num_heads

        self.head_dim = d_model // num_heads

        self.qkv = nn.Linear(d_model, 3*d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        batch_size, seq_length, _ = x.shape

        # 1. Project input into Q, K, and V
        qkv = self.qkv(x)

        # 2. separate QKV and head dim
        qkv = qkv.reshape(
            batch_size,
            seq_length,
            3,
            self.num_heads,
            self.head_dim
        )

        # 3. Rearrange dimensions
        qkv = qkv.permute(2,0,3,1,4)

        # 4. Extract Q, K, and V
        q, k, v = qkv.unbind(0)

        # 5. Calculate scaled attention scores
        scores = q @ k.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)

        # 6. Apply causal mask
        mask = torch.triu(
            torch.ones(
                seq_length,
                seq_length,
                device=x.device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        scores = scores.masked_fill(mask, float("-inf"))

        # 7. Calculate attention weights
        attention_weights = F.softmax(scores, dim=-1)

        # 8. Weighted aggregation of values
        output = attention_weights @ v

        # 9. Concatenate heads
        output = output.transpose(1, 2)
        output = output.contiguous().view(
            batch_size,
            seq_length,
            self.d_model
        )

        # 10. Output projection
        output = self.out_proj(output)

        return output