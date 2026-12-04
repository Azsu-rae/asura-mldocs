**Sinusoidal Positional Encoding:** $$ PE_{(pos, 2i)} = sin(\frac{pos}{10000^{2i/d_{model}}}) $$ $$
PE_{(pos, 2i+1)} = cos(\frac{pos}{10000^{2i/d_{model}}})
$$
**Attention:**
$$
Attention(Q, K, V) = softmax(\frac{QK^T}{\sqrt{d_k}})V
$$

**Query ($W^Q$)**
	What am I looking for?

**Key ($W^K$)**
	What do I advertise to others

**Value($W^V$)**
	What information do I pass along

**Multi-Head Attention**

**The Encoder Stack: Alternating Communication and Computation**

`Multi-Head Attention` $\rightarrow$ `Position-Wise FFN`

$$
FFN(x) = max(0, xW_1 + b_1)W_2+b_2
$$
$$
512 \rightarrow 2048 \rightarrow 512
$$

**Decoder Block**
- Unidirectional Context via Causal Masking?

**Encoder-Decoder Bridge**
- Cross-Attention?

# 1. Eras
## 1.1. 2017
### 1.1.1. Before
- RNN $\rightarrow$ VG
- LSTM $\rightarrow$ Complex Arch
- GRN $\rightarrow$ V.G

- Auto-Encoders
### 1.1.2. After


- Self-Attention vs Recurrence
## 1.2. 2026

Sinusoidal Positional Encoding $\rightarrow$ RoPE
Post-LayerNorm $\rightarrow$ Pre-RMSNorm
Standard Multi-EAD Attention $\rightarrow$ GQA (Grouped-Query Attention)
Standard Attention Math $\rightarrow$ FlashAttention (Hardware-aware, IO-bound optimization)
2-Matrix ReLU FFN $\rightarrow$ 3-Matrix SwiGLU

Complementary Tricks

- Sliding Window Attention (SWA): Local window w
- Ring Attention: Multi-GPU KV Overlap

## 1.3. SSM
## 1.4. MAMBA Architectures

