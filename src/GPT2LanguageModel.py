from layer_norm import LayerNorm
from src.transformer_stack import TransformerStack
from embeddings import GPT2Embeddings
import torch
import torch.nn as nn
import math

class GPT2LanguageModel(nn.Module):
    def __init__(
        self, 
        vocab_size,
        max_seq_length,
        d_model,
        num_layers,
        num_heads,
        d_ff=None,
        dropout=0.1
    ):
        super().__init__()

        self.embeddings = GPT2Embeddings(vocab_size, max_seq_length, d_model, dropout)
        
        self.transformer = TransformerStack(num_layers, d_model, num_heads, d_ff)

        self.final_score = LayerNorm(d_model)

        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # tie output weights to token embedding weights
        self.lm_head.weight = self.embeddings.token_embedding.weight

    def forward(self, token_ids):
        x = self.embeddings(token_ids)
        x = self.transformer(x)
        x = self.final_norm(x)
        logits = self.lm_head(x)

        return logits
