```mermaid
flowchart TB
    XT["Masked sequence x_t"] --> EMB["Token embedding"]

    subgraph BLK["Transformer block × L"]
        direction TB
        N1["RMSNorm"] --> ATT["Bidirectional self-attention + RoPE"]
        ATT --> R1(("+"))
        R1 --> N2["RMSNorm"]
        N2 --> ROUTER["Router: softmax over E experts,<br/>select top-k per token"]
        subgraph MOE["MoE FFN layer (replaces the dense SwiGLU)"]
            direction LR
            E1["Expert 1<br/>SwiGLU"]
            E2["Expert 2<br/>SwiGLU"]
            ED["…"]
            EE["Expert E<br/>SwiGLU"]
        end
        ROUTER -->|"gate g₁"| E1
        ROUTER -->|"gate g₂"| E2
        ROUTER -.->|"not selected"| ED
        ROUTER -.-> EE
        E1 --> WS["Gate-weighted sum"]
        E2 --> WS
        WS --> R2(("+"))
    end
    EMB --> N1
    R2 --> NF["Final RMSNorm"] --> HEAD["LM head"]
    HEAD --> LOSS["Masked-diffusion CE loss (1/t weighted)<br/>+ load-balancing aux loss"]
    HEAD -.-> INF["Same iterative unmask / remask sampling as LLaDA"]
```
