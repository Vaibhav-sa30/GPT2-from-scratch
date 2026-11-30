import torch
import torch.nn as nn

class GPT2Embeddings(nn.Module):
    def __init__(self, vocab_size, max_seq_length, embedding_dim, dropout=0.1):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size, embedding_dim
        )

        self.position_embedding = nn.Embedding(
            max_seq_length, embedding_dim
        )

        self.max_seq_length=max_seq_length

        self.dropout=nn.Dropout(p=dropout)

    def forward(self, token_ids):
        batch_size, seq_length = token_ids.shape

        if seq_length > self.max_seq_length:
            raise ValueError(
                f"Sequence length ({seq_length}) exceeds maximum context length ({self.max_seq_length})"
            )

        # Generate position IDs: [0, 1, ..., seq_length - 1]
        position_ids = torch.arange(
            seq_length,
            device=token_ids.device
        )

        # Look up both types of embeddings
        token_vectors=self.token_embedding(token_ids)
        position_vectors=self.position_embedding(position_ids)

        x = token_vectors + position_vectors

        # apply droput
        x = self.dropout(x)

        return x
