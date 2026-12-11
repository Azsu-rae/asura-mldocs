```mermaid
flowchart TB
    IN["Input: [CLS] tok1 [MASK] tok3 [SEP] ..."]
    subgraph EMB["Embeddings"]
        TE["Token emb"] --> SUM(("+"))
        SE["Segment emb"] --> SUM
        PE["Learned position emb"] --> SUM
    end
    IN --> TE
    SUM --> LN0["LayerNorm + Dropout"]

    subgraph ENC["Encoder block × N  (base: 12, large: 24)"]
        direction TB
        ATT["Multi-head self-attention<br/>bidirectional, no causal mask"] --> AN1["Add & LayerNorm (post-LN)"]
        AN1 --> FFN["FFN: Linear → GELU → Linear"] --> AN2["Add & LayerNorm"]
    end
    LN0 --> ATT

    AN2 --> H["Hidden states h₁ … hₙ"]
    H --> MLM["MLM head<br/>predict ~15% masked tokens"]
    H -->|"h_CLS"| NSP["NSP head<br/>IsNext / NotNext"]
```
