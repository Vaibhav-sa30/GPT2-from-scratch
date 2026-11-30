import torch
import torch.nn as nn

class GPT2Embeddings(nn.Module):
    def __innit__(self, vocab_size, max_seq_length, embedding_dim):
        super().__innit__()

        self.token_embedding = nn.Embedding(
            vocab_size, embedding_dim
        )

        self.positon_embedding = nn.Embedding(
            max_seq_length, embedding_dim
        )

    def forward(self, token_ids):
        batch_size, seq_length = token_ids.shape

        # Generate position IDs: [0, 1, ..., seq_length - 1]
        position_ids = torch.arange(
            seq_length,
            device=token_ids.device
        )

        # Look up both types of embeddings
        token_vectors=self.token_embedding(token_ids)
        position_vectors=self.position_embedding(position_ids)

        x = token_vectors + position_vectors

        return x
