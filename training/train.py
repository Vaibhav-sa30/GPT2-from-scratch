import torch 
import torch.nn as nn

def train_step(model, input_ids, target_ids, optimizer):
    
    model.train()

    optimizer.zero_grad()

    logits = model(input_ids)

    batch_size, seq_length, vocab_size = logits.shape

    loss_fn = nn.CrossEntropyLoss()

    loss = loss_fn(
        logits.reshape(batch_size * seq_length, vocab_size),
        target_ids.reshape(-1)
    )

    loss.backward()

    optimizer.step()

    return loss.item()