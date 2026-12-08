# Baseline Comparison: Vector vs. Graph vs. Hybrid Retrieval

Evaluated on 8 structural ("what does X call") test cases with independently verified ground truth.

| Method | Precision | Recall | F1 | Avg Latency (s) |
|---|---:|---:|---:|---:|
| Vector RAG | 0.125 | 0.396 | 0.181 | 0.043 |
| Graph RAG | 0.917 | 1.0 | 0.938 | 0.104 |
| Hybrid RAG | 0.235 | 1.0 | 0.368 | 0.0 |
