import torch
from src.embeddings import GPT2Embeddings

model = GPT2Embeddings(
    vocab_size=100,
    max_seq_length=20,
    embedding_dim=16
)

token_ids = torch.tensor([
    [10, 25, 31, 42],
    [ 7, 18, 55, 63]
])                       # token_ids.shape will give us 2,4 where 2 is the batch size and 4 is the sequence length

output = model(token_ids)

print(output.shape)