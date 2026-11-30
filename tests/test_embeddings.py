import torch
from src.embeddings import GPT2Embeddings
import pytest


def test_embedding_output_shape():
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

    assert output.shape==(2,4,16)

def test_token_embedding_shape():
    model = GPT2Embeddings(
        vocab_size=100,
        max_seq_length=20,
        embedding_dim=16
    )
    token_ids = torch.tensor([[54,31,3,86]])

    token_vector = model.token_embedding(token_ids)

    assert token_vector.shape == (1,4,16)


def test_position_embedding_shape():
    model = GPT2Embeddings(
        vocab_size=100,
        max_seq_length=20,
        embedding_dim=16
    )

    position_ids = torch.tensor([[0,1,2,3]])

    position_vector = model.position_embedding(position_ids)

    assert position_vector.shape == (1,4,16)


def test_embedding_rejects_long_sequences():
    model = GPT2Embeddings(
        vocab_size=1024,
        max_seq_length=4,
        embedding_dim=786
    )

    token_ids=torch.tensor([[411,2,45,68,46]])

    with pytest.raises(ValueError, match="exceeds"):
        model(token_ids)


def test_dropout_active_during_training():
    model=GPT2Embeddings(
        vocab_size=100,
        max_seq_length=20,
        embedding_dim=16
    )

    token_ids=torch.tensor([
        [24,53,3,66]
    ])

    model.train()

    output1 = model(token_ids)
    output2 = model(token_ids)

    assert not torch.equal(output1, output2)

def test_dropout_disabled_during_eval():
    model = GPT2Embeddings(
        vocab_size=100,
        max_seq_length=20,
        embedding_dim=60,
        dropout=0.4
    )

    token_ids=torch.tensor([[13,54,65,6]])
    
    model.eval()

    output1 = model(token_ids)
    output2 = model(token_ids)

    assert torch.equal(output1, output2) # these outputs should be identical because model.eval() disables dropout. Since The embedding weights haven't changed between the two forward passes, so the outputs should be identical


def test_trainability():
    model = GPT2Embeddings(
        vocab_size=100,
        max_seq_length=20,
        embedding_dim=16
    )

    assert model.token_embedding.weight.requires_grad
    assert model.position_embedding.weight.requires_grad


def test_gradient_flow():
    model = GPT2Embeddings(
        vocab_size=100,
        max_seq_length=20,
        embedding_dim=16
    )

    token_ids = torch.tensor([
        [54,8,57,87]
    ])

    output = model(token_ids)

    loss=output.sum()

    loss.backward()

    assert model.token_embedding.weight.grad is not None
    assert model.position_embedding.weight.grad is not None

    assert torch.count_nonzero(
        model.token_embedding.weight.grad
    ) > 0
    assert torch.count_nonzero(
        model.position_embedding.weight.grad
    ) > 0

    print(model.token_embedding.weight.grad)
    print(model.position_embedding.weight.grad)


def test_token_embedding_matrix_shape():
    model=GPT2Embeddings(
        vocab_size=100,
        max_seq_length=20,
        embedding_dim=16
    )

    assert model.token_embedding.weight.shape == (100,16)

def test_position_embedding_matrix_shape():
    model=GPT2Embeddings(
        vocab_size=100,
        max_seq_length=20,
        embedding_dim=16
    )

    assert model.position_embedding.weight.shape == (20,16)