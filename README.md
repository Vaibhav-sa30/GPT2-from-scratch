# GPT2-from-scratch

here (as of 11th Dec, 2026) I am implementing GPT-2 from scratch using PyTorch to understand how decoder-only transformer language models work, from their individual components to training and autoregressive text generation. 

In the process, i made some rough notes in [this colab](https://colab.research.google.com/drive/1UVVLnQRHTD6CrwYbcE9Gn0DbVbxV576s?usp=sharing). Which I also used for tiny exercises, learning, and experimentation.

Eventual goal is get into mech interp. Goal with this exercise is to understand the architecture at a level where I can reason about its implementation, inspect its internal computations, and eventually use it as a foundation for experiments related to mechanistic interpretability and AI safety.

In this readme, I have been documenting the implementation process, the concepts I learn along the way, and potential experiments I would like to explore.

## Implementation Progress

### 1. Token and Positional Embeddings

I started by implementing `embeddings.py`.

I implemented separate token and positional embedding layers using `nn.Embedding`. The token embeddings provide a vector representation for each token, while positional embeddings allow the model to distinguish between token positions in a sequence.

I combined the two representations and applied dropout before passing them to the transformer.

While implementing this, I explored how embedding matrices work, why they are trainable parameters, and how GPT-2 uses learned absolute positional embeddings.

### 2. Causal Self-Attention

I then implemented `attention.py`.

I explored the query, key, and value projections and how they are used to calculate attention scores. I implemented scaled dot-product attention, followed by softmax and weighted aggregation of value vectors.

An important part of this implementation was causal masking. Since GPT-2 is autoregressive, a token must not access information from future positions. I implemented a causal mask that prevents this information flow by setting future attention scores to negative infinity before applying softmax.

This helped me understand how GPT-2 can process all sequence positions in parallel during training while still learning an autoregressive prediction task.

### 3. Multi-Head Attention

Next, I implemented `multi_headed_attention.py`.

I extended the attention mechanism to multiple heads, allowing the model to learn different attention patterns in parallel.

I explored how query, key, and value tensors are reshaped and rearranged to separate attention heads, how their outputs are concatenated, and why an output projection is required.

For the GPT-2 small configuration, this corresponds to 12 attention heads, each with a head dimension of 64.

### 4. Layer Normalization

I implemented `layer_norm.py` using PyTorch's `nn.LayerNorm`.

I explored how LayerNorm normalizes representations across the feature dimension independently at each sequence position, along with the role of its learnable scale and bias parameters.

### 5. Feed-Forward Network

I implemented `feed_forward.py` using two linear transformations with a GELU activation in between.

I explored how the network expands the hidden representation from the model dimension to a larger intermediate dimension before projecting it back.

For GPT-2, the intermediate dimension is four times the model dimension.

### 6. Transformer Block

I brought the attention, feed-forward network, and layer normalization components together in `transformer_block.py`.

I implemented the GPT-2-style pre-LayerNorm arrangement with residual connections around both the attention and feed-forward sublayers.

This was an important step because it helped me understand how the individual components interact within a transformer block.

### 7. Transformer Stack

I implemented `transformer_stack.py` to stack multiple transformer blocks using PyTorch's `nn.ModuleList`.

Each block receives the output of the preceding block, while preserving the sequence length and model dimension.

This allows me to experiment with different numbers of transformer layers without changing the underlying block implementation.

### 8. GPT-2 Language Model

I implemented `gpt2languagemodel.py` to assemble the components into a complete decoder-only language model.

The model combines token and positional embeddings, a stack of transformer blocks, a final LayerNorm, and a language modelling head that produces vocabulary-sized logits at every sequence position.

I also implemented weight tying between the token embedding matrix and the language modelling head, following GPT-2's architecture.

### 9. Training Pipeline

I started implementing the training pipeline separately from the model architecture, in the `training/` directory.

I implemented a `train_step()` function that performs a forward pass, calculates cross-entropy loss, computes gradients through backpropagation, and updates the model parameters using an optimizer.

I explored how input and target sequences are constructed by shifting token sequences by one position. This enables the model to learn next-token prediction at every sequence position.

### 10. Tokenization

I explored GPT-2's byte-level BPE tokenizer using the `tiktoken` library and its original GPT-2 encoding.

I experimented with encoding and decoding text, inspecting token IDs, and understanding how subword tokenization differs from splitting text into words.

I am currently working on converting token streams into training examples using sliding windows and PyTorch datasets.

## Current Project Structure

```text
GPT2-from-scratch/
├── experiments
│   └── tokenization.py
├── src
│   ├── __init__.py
│   ├── attention.py
│   ├── dataset.py
│   ├── embeddings.py
│   ├── feed_forward.py
│   ├── GPT2LanguageModel.py
│   ├── layer_norm.py
│   ├── multi_headed_attention.py
│   ├── transformer_stack.py
│   └── TransformerBlock.py
├── tests
│   ├── test_attention.py
│   ├── test_embeddings.py
│   ├── test_feedforward.py
│   ├── test_gpt2language_model.py
│   ├── test_layernorm.py
│   ├── test_multi_head.py
│   ├── test_transformer_block.py
│   └── test_transformer_stack.py
├── training
│   ├── __init__.py
│   └── train.py
├── experiment_ideas.md
├── README.md
└── requirements.txt
```

## What I Want to Explore Next

Once I have completed the basic implementation and training pipeline, I want to investigate several questions.

- How do attention heads develop different patterns during training?
- What happens to model behaviour when individual attention heads are ablated?
- Can activation patching help identify which internal representations are causally involved in particular predictions?
- How do representations evolve across transformer layers?
- Can I identify interpretable features or circuits in a small GPT-2 model?
- How does changing model size, context length, or training data affect the representations it learns?

These are exploratory directions rather than completed experiments. I want to use the implementation as a foundation for studying the internal mechanisms of language models, particularly questions relevant to mechanistic interpretability and AI safety.

## Learning Approach

I am building this project incrementally from first principles.  For each component, I first studied the underlying mathematical operation deeply, derive the mathematical elements by hand, visualize it, then implement it in PyTorch, and then examine its tensor dimensions and behaviour. I also intend to maintain separate tests for the individual components and the complete model.

Treating this as an upgrade of my earlier learning when I [reproduced Mculloch-Pitts Neuron paper and implement the boolean neural net from absolute scratch](https://github.com/Vaibhav-sa30/mculloh-pitts-neuron-reconstruction).
.