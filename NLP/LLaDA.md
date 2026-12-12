```mermaid
flowchart TB
    subgraph TRAIN["Training: forward masking process"]
        direction LR
        X0["Clean sequence x₀<br/>(SFT: prompt kept unmasked)"] --> T["Sample t ~ U(0,1)"]
        T --> XT["x_t: each token masked<br/>independently with prob t"]
    end

    XT --> EMB["Token embedding"]
    subgraph BLK["Transformer block × L  (8B: 32 layers)"]
        direction TB
        N1["RMSNorm"] --> ATT["Multi-head self-attention + RoPE<br/>NO causal mask (fully bidirectional)"]
        ATT --> R1(("+"))
        R1 --> N2["RMSNorm"] --> FFN["SwiGLU FFN (dense)"] --> R2(("+"))
    end
    EMB --> N1
    R2 --> NF["Final RMSNorm"] --> HEAD["LM head → logits at every position"]

    HEAD --> LOSS["Loss: CE on masked positions only,<br/>weighted by 1/t"]

    subgraph INF["Inference: reverse process"]
        direction TB
        S0["Prompt + fully masked response"] --> STEP["Predict all masked tokens at once"]
        STEP --> REM["Keep high-confidence tokens,<br/>remask the rest"]
        REM -->|"repeat for K steps<br/>(optionally block by block)"| STEP
        REM --> OUT["Final text"]
    end
    HEAD -.-> STEP
	
```
