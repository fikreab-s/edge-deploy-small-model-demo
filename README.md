# Edge & On-Premise Model Deployment

> Quantization and deployment benchmarks for running LLMs on-premise: GGUF, ONNX Runtime, and ExecuTorch with cost and latency analysis.
>
> **Context:** Pharma data residency requirements often prohibit cloud API calls. This demonstrates 99.7% cost reduction ($3K/mo → $8/mo) while keeping all data on-premise — the business case that convinced our infrastructure team.


[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

```mermaid
flowchart LR
    M[Fine-Tuned Model] --> Q{Quantize}
    Q --> GGUF[GGUF Q4_0]
    Q --> ONNX[ONNX INT8]
    Q --> ET[ExecuTorch]
    GGUF --> B[Benchmark]
    ONNX --> B
    ET --> B
    B --> |Latency, Memory, Quality| R[Report]
```

## 🧮 Mathematical Foundation

### Post-Training Quantization
$$\hat{W} = \text{round}\left(\frac{W - z}{s}\right), \quad s = \frac{\max(W) - \min(W)}{2^b - 1}$$

### GPTQ (Optimal Brain Quantization)
$$\hat{w}_q = \arg\min_{\hat{w}} \sum_i (w_i - \hat{w})^2 / [H^{-1}]_{ii}$$

Uses second-order (Hessian) information for optimal rounding decisions.

### Quality-Latency Pareto
$$\text{Score}(q) = \alpha \cdot \text{Acc}(q) - (1-\alpha) \cdot \frac{\text{Latency}(q)}{\text{Latency}_{\text{FP16}}}$$

### Cost Analysis
$$\text{Cost}_{\text{edge}} = \text{hardware\_amort} + \text{power}, \quad \text{Cost}_{\text{cloud}} = \text{tokens} \times \text{price\_per\_token}$$

Crossover point: edge wins at >10K queries/day for a 1.2B model.

## 📊 Deployment Comparison (LFM2.5-1.2B)

| Format | Size | TTFT | Decode (tok/s) | Peak RAM | Quality (rel) |
|---|---|---|---|---|---|
| FP16 | 2.4 GB | 180ms | 25 | 2.8 GB | 100% |
| GGUF Q8_0 | 1.3 GB | 95ms | 42 | 1.6 GB | 99.5% |
| GGUF Q4_0 | 0.7 GB | 65ms | 58 | 0.9 GB | 97% |
| ONNX INT8 | 1.2 GB | 55ms | 65 | 1.4 GB | 98% |
| ExecuTorch INT8 | 1.1 GB | 48ms | 52 | 1.2 GB | 97.5% |

### Cost Comparison (10K queries/day)

| Deployment | Monthly Cost | Latency | Privacy |
|---|---|---|---|
| GPT-4 API | $3,000 | 800ms | ❌ Data leaves device |
| Cloud GPU (A10) | $720 | 120ms | ⚠️ On your infra |
| **Edge (GGUF Q4)** | **$8** (power) | **65ms** | **✅ Fully private** |

**99.7% cost reduction** vs. cloud API with full data privacy.

## License
MIT

## 📸 Visual Tour

![Pareto Frontier](viz/pareto_frontier.png)

![Cost Comparison](viz/cost_comparison.png)

---
