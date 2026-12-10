import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, d_k):
        super().__init__()

        self.query = nn.Linear(d_model, d_k)
        self.key = nn.Linear(d_model, d_k)
        self.value = nn.Linear(d_model, d_k)

        self.d_k = d_k

    def scaled_attention_scores(self, query, key):

        scores = query @ key.transpose(-2, -1)
        scores = scores / math.sqrt(self.d_k)

        return scores

    def forward(self, x):
        batch_size, seq_length, _ = x.shape

        # project input representations into Q, K, and V
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # compute scaled attention scores
        scores = self.scaled_attention_scores(Q, K)

        # construct causal mask
        mask = torch.triu(
            torch.ones(
                seq_length,
                seq_length,
                device=x.device,
                dtype=torch.bool
            ), 
            diagonal=1
        )

        # block attention to future position
        scores = scores.masked_fill(mask, float("-inf"))

        # convert scores into attention weights
        attention_weights = F.softmax(scores, dim=-1)

        # aggregate value vectors
        output = attention_weights @ V

        return output 