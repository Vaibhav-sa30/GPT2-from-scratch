import torch 
from src.attention import CausalSelfAttention
from src.embeddings import GPT2Embeddings
import pytest
import torch.nn.functional as F


# I can think of testing the CausalSelfAttention class on 3 faces.
# 1. structural tests to see if tensors and parameters are shaped correctly
# 2. functional tests to see if attention mathematically behave as expected
# 3. behavioral tests to see if attention satisfy the causal constraint and support gradient-based learning


@pytest.fixture
def model():
    return GPT2Embeddings(
        vocab_size=100,
        max_seq_length=20,
        embedding_dim=16
    )

@pytest.fixture
def attention():
    return CausalSelfAttention(
        d_model=16,
        d_k=4
    )

@pytest.fixture
def tensor_ids():
    return torch.tensor([
        [1,2,3,5],
        [4,6,7,8]
    ])

@pytest.fixture
def embeddings(model, tensor_ids):
    return model(tensor_ids)


# final output we get
def test_attention_output_shape(attention, embeddings):

    attention_output = attention(embeddings)

    assert attention_output.shape == (2,4,4)


def test_query_projection_shape(attention, embeddings):

    query = attention.query(embeddings)

    assert query.shape == (2,4,4)


def test_key_projection_shape(attention, embeddings):

    key = attention.key(embeddings)

    assert key.shape == (2,4,4)

def test_value_projection_shape(attention, embeddings):

    value = attention.value(embeddings)

    assert value.shape == (2,4,4)


# after dividing by d_k ** 0.5
def test_attention_scores(attention, embeddings):

    attention_scores = (attention.query(embeddings) @ attention.key(embeddings).transpose(-2,-1))/ (attention.d_k ** 0.5)

    assert attention_scores.shape == (2,4,4)

# after applying softmax
def test_attention_weights(attention, embeddings):

    attention_scores = (attention.query(embeddings) @ attention.key(embeddings).transpose(-2, -1))/ (attention.d_k ** 0.5)

    attention_weights = F.softmax(attention_scores, dim=-1)

    assert attention_weights.shape == (2,4,4)

# before projection:
def test_QKV_weight_matrix_shape(attention):

    W_Q = attention.query.weight
    W_K = attention.key.weight
    W_V = attention.value.weight

    assert W_Q.shape == W_K.shape == W_V.shape == (4,16)

def test_projection_bias_shape(attention):

    b_Q = attention.query.bias
    b_K = attention.key.bias
    b_V = attention.value.bias

    assert b_Q.shape == b_K.shape == b_V.shape == (4,)

# FUNCTIONAL TESTS

# 1. Scaling correctness	Scores are divided by sqrt{d_k}
def test_scaling_correctness(attention):

    Q = torch.tensor([
        [1.0, 1.0, 1.0, 1.0],
        [2.0, 2.0, 2.0, 2.0]
    ])

    K = torch.tensor([
        [1.0, 1.0, 1.0, 1.0],
        [2.0, 2.0, 2.0, 2.0]

    ])
    scores = attention.scaled_attention_scores(Q, K)
    expected = torch.tensor([
        [2.0, 4.0],
        [4.0, 8.0]
    ])

    assert torch.allclose(scores, expected)


# 2. Softmax normalization	Attention weights sum to 1 along the key dimension.    
def test_softmax_normalization(attention):

    scores = torch.tensor([
        [1.0, 2.0, 3.0, 4.0],
        [2.0, 3.0, 1.0, 4.0],
        [3.0, 1.0, 2.0, 4.0],
        [4.0, 2.0, 3.0, 1.0]
    ])

    normalized_weights = attention.softmax_normalized(scores)

    row_sums = normalized_weights.sum(dim=-1)

    expected = torch.ones(4)

    assert torch.allclose(row_sums, expected)


# 3. Attention weight range	Every weight lies between 0 and 1
# 4. Masked weights	Future-token attention weights are exactly zero.
# 5. First-token attention	First token attends exclusively to itself.
# 6. Value aggregation	Output equals the weighted sum of V.
# 7. No NaN values	Output contains no NaNs.
# 8. No infinite values	Output contains no infinities.



# BEHAVIORAL TESTS

# 1. First-token causal constraint	Token 0 cannot access future tokens.
# 2. Second-token causal constraint	Token 1 cannot access tokens 2 onwards.
# 3. General causal constraint	No token can attend to a future token.
# 4. Diagonal accessibility	Every token can attend to itself.
# 5. Past-token accessibility	Every token can attend to preceding tokens.
# 6. Future-token invariance	Changing a future token's input must not change earlier tokens' outputs. 

def test_future_token_invariance(attention):
    
    attention.eval()
    x1 = torch.randn(1,4, 16)
    x2 = x1.clone()

    x2[:, 3, :] = torch.randn(1, 16)

    with torch.no_grad():
        out1 = attention(x1)
        out2 = attention(x2)

    assert torch.allclose(
        out1[:, :3, :],
        out2[:, :3, :],
        atol=1e-6
    )

    # The modified future token should generally affect
    # its own output (assuming non-degenerate weights)
    assert not torch.allclose(
        out1[:, 3, :],
        out2[:, 3, :],
        atol=1e-6
    )

# GRADIENT FLOW TESTS
# 1. Query gradient	Query weights receive gradients.
# 2. Key gradient	Key weights receive gradients.
# 3. Value gradient	Value weights receive gradients.

def test_QKV_weights_receive_gradients(attention):

    x = torch.randn(2, 4, 16)

    # forward pass
    output = attention(x)

    # calculating a scalar loss
    loss = output.sum()

    # backprop
    loss.backward()

    # checking grads exist
    assert attention.query.weight.grad is not None
    assert attention.key.weight.grad is not None
    assert attention.value.weight.grad is not None

# 4. Query bias gradient	Query bias receives gradients.
# 5. Key bias gradient	Key bias receives gradients.
# 6. Value bias gradient	Value bias receives gradients.
# 7. Input gradient	Input tensor receives gradients.
# 8. Non-zero gradients	Gradients are not entirely zero.



# EDGE CASES TESTS
# 1. Single-token sequence	Attention works with sequence length 1.
# 2. Batch size 1	Attention works with a single sample.

def test_single_token_input(attention):
    x = torch.randn(1, 1, 16)

    output = attention(x)

    # verify output shape
    assert output.shape == (1, 1, 4)

    # verify all output values are finite
    assert torch.isfinite(output).all()


# 3. Sequence length 2	Attention works with two tokens.
# 4. Different sequence lengths	Output dimensions adapt appropriately.
# 5. Zero input	Output remains finite.
# 6. Negative input	Negative representations are handled correctly.
# 7. Deterministic output	Identical inputs and unchanged parameters produce identical outputs

