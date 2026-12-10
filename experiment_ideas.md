1. In multi-headed attention, gpt2 apparently uses 12 attention heads. I ask why 12 specifically?? Why not 1? 5? 10? 15? or 4? 100? 
- **experiment with varying number of attention heads and compare output.**

2. Apparently multiple heads help us capture more concepts. But they might not as well. It may so happen that single head is able to capture many concepts and multiple heads are capturing similar-ish concepts -> being redundant.
- **visualize attention weights or outputs similarities using cosine similarity**
- **experiment disabling one head at a time to see which head's absence is giving higher loss, implying importance of a particular head.**

Note:
Two heads could have almost identical attention matrices but different Value projections.Therefore, they might still produce different outputs. Similarly, two heads could have different attention patterns but contribute very similar information to the final representation.