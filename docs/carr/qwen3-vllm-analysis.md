# Qwen3 系列模型在 vLLM 中的部署与实现差异

> **聚焦范围**：Qwen3-LLM（Qwen3ForCausalLM）、Qwen3-Embedding（Qwen3 + Embedding 适配）、Qwen3-Reranker（Qwen3ForSequenceClassification）三种模型在 vLLM 中如何部署、网络结构差异、以及代码层面的"公共部分 vs 各自独有部分"。
>
> **vLLM 仓库根目录**：`/Users/cxhui/Documents/学习文档/github_repos/vllm-carr/`
>
> **核心结论一句话**：在 vLLM 实现中，三种 Qwen3 模型 **共享同一份 Decoder 主干权重和前向计算**（`Qwen3Model`），只在 **最后一层"输出头"** 上做适配——LLM 用 `lm_head` 出 logits，Embedding 用 `Pooler+L2-Norm` 出向量，Reranker 用 `score linear` 或 `yes/no token logits` 出相关性分数。

---

## 1. 项目概览

| 模型类型 | HF 模型示例 | vLLM 注册类 | 主要任务 |
|---|---|---|---|
| Qwen3 LLM | `Qwen/Qwen3-8B`, `Qwen/Qwen3-30B-A3B` | `Qwen3ForCausalLM` / `Qwen3MoeForCausalLM` | 文本生成 |
| Qwen3 Embedding | `Qwen/Qwen3-Embedding-0.6B` | `Qwen3Model`<sup>C</sup> / `Qwen3ForCausalLM`<sup>C</sup> | 句向量提取 (`embed`) |
| Qwen3 Reranker | `Qwen/Qwen3-Reranker-0.6B`, `tomaarsen/Qwen3-Reranker-0.6B-seq-cls` | `Qwen3ForSequenceClassification` | Query-Doc 相关性打分 (`score`) |

> <sup>C</sup> 表示通过 `--convert classify/embed` 自动转换得到。

**关键技术栈**：PyTorch · vLLM v1 引擎 · HuggingFace Transformers · Mermaid（本文档）

---

## 2. Qwen3 Embedding 部署相关内容

### 2.1 启动方式（命令行）

```bash
# 离线推理模式 - Python API
from vllm import LLM
llm = LLM(
    model="Qwen/Qwen3-Embedding-0.6B",
    runner="pooling",          # 关键：runner 切换到 pooling 模式
    convert="embed",           # 自动把 ForCausalLM 转换为 ForEmbedding
)
outputs = llm.embed(["你好世界", "vllm is fast"])

# 在线 OpenAI-Compatible 服务
vllm serve Qwen/Qwen3-Embedding-0.6B \
    --runner pooling \
    --convert embed
```

> 关键点：Qwen3-Embedding 模型权重的 HF `architectures` 字段通常是 `Qwen3Model` 或 `Qwen3ForCausalLM`，并不是一个新架构；**vLLM 通过 `--convert embed` 把同一个主干 + 一个 pooling 头组合起来**。

### 2.2 部署调用链（自顶向下）

```
LLM(model=..., runner="pooling", convert="embed")
        │
        ▼
ModelConfig.convert_type = "embed"
        │
        ▼
_get_model_architecture()    [vllm/model_executor/model_loader/utils.py:167]
        │
        ▼
as_embedding_model(Qwen3ForCausalLM)   [vllm/model_executor/models/adapters.py:239]
        │
        ▼
class ModelForEmbedding(_create_pooling_model_cls(Qwen3ForCausalLM))
        │
        ├── 删除 lm_head, logits_processor       (adapters.py:182-185)
        └── self.pooler = DispatchPooler.for_embedding(pooler_config)
                                │
                                ▼
                EmbeddingPoolerHead     [pooler/seqwise/heads.py:33]
                  ├── pooling: LAST/CLS/MEAN
                  ├── ST projector  (可选, 加载 sentence-transformers Dense 层)
                  └── activation: PoolerNormalize() (L2 归一化)
```

### 2.3 推理时数据流

| 阶段 | 输入 shape | 输出 shape | 处理 |
|---|---|---|---|
| `Qwen3Model.forward` | `[total_tokens]` | `[total_tokens, hidden_size]` | 共享主干（与 LLM 完全一致） |
| `SequencePoolingMethod` (`LastPool`) | `[total_tokens, H]` | `[batch, H]` | 取每条样本最后一个 token 的隐藏态 |
| `EmbeddingPoolerHead` | `[batch, H]` | `[batch, embed_dim]` | 可选 Dense 投影 + L2 归一化 |

**关键文件锚点：**
- 适配器：`vllm/model_executor/models/adapters.py:239` (`as_embedding_model`)
- Dispatch：`vllm/model_executor/layers/pooler/special.py:24` (`DispatchPooler.for_embedding`)
- Pooler 头：`vllm/model_executor/layers/pooler/seqwise/heads.py:33` (`EmbeddingPoolerHead`)
- Pooling 方法：`vllm/model_executor/layers/pooler/seqwise/methods.py:48` (`LastPool`)
- ST 投影加载：`vllm/model_executor/models/adapters.py:38` (`_load_st_projector`)

---

## 3. 三种 Qwen3 模型的网络结构差异

### 3.1 共享主干（Backbone）

三种模型的 Transformer 主干**完全相同**，使用同一个 `Qwen3Model` / `Qwen3ForCausalLM` 实现：

```
[Token IDs]
     │
     ▼
VocabParallelEmbedding  (词嵌入)
     │
     ▼
┌──────────────────────────────────────┐
│ Qwen3DecoderLayer × N                │
│   ├── RMSNorm (input_layernorm)      │
│   ├── Qwen3Attention                 │
│   │     ├── QKVParallelLinear        │
│   │     ├── q_norm / k_norm  ★Qwen3 特有 (qk-norm)│
│   │     ├── rotary_emb (RoPE)        │
│   │     └── Attention(causal/encoder)│
│   ├── RMSNorm (post_attention_layernorm)│
│   └── Qwen2MLP  (gate/up/down + SiLU) │
└──────────────────────────────────────┘
     │
     ▼
RMSNorm (model.norm)
     │
     ▼  hidden_states  shape=[total_tokens, H]
     │
     ▼  ★ 此处开始三种模型分叉 ★
```

> **Qwen3 主干特征**：与 Qwen2 相比，Qwen3 在 Attention 中引入了 **q_norm / k_norm**（对 Q、K 做 RMSNorm，提升训练稳定性），见 `vllm/model_executor/models/qwen3.py:134`。MLP/RoPE 都沿用 Qwen2。

### 3.2 三种"输出头"对比

```mermaid
flowchart TB
    subgraph BACKBONE [共享主干 - Qwen3Model]
      A[Embedding]
      B[N × Qwen3DecoderLayer<br/>QKVParallelLinear + qk-norm + RoPE + GQA + RMSNorm + SwiGLU MLP]
      C[Final RMSNorm]
      A --> B --> C
    end
    C --> D{任务类型}

    D -->|LLM 生成| L1[lm_head: ParallelLMHead<br/>Linear vocab_size]
    L1 --> L2[LogitsProcessor]
    L2 --> L3[Sampler<br/>Top-k / Top-p / Temperature]
    L3 --> L4[next token id]

    D -->|Embedding| E1[Pooling: LAST 取最后 token]
    E1 --> E2[Optional ST Projector<br/>sentence-transformers Dense]
    E2 --> E3[L2 Normalize]
    E3 --> E4["[batch, embed_dim] 向量"]

    D -->|Reranker - 转换版| R1[Pooling: LAST 取最后 token]
    R1 --> R2[score: ReplicatedLinear<br/>hidden_size → 1]
    R2 --> R3[sigmoid 概率]
    R3 --> R4[相关性分数 0~1]

    D -->|Reranker - 原始版| O1[lm_head 仅取 yes/no 两个 token logits]
    O1 --> O2[softmax 后取 P_yes]
    O2 --> R4

    style BACKBONE fill:#1e293b,stroke:#3b82f6,color:#fff
    style L4 fill:#dc2626,color:#fff
    style E4 fill:#0891b2,color:#fff
    style R4 fill:#16a34a,color:#fff
```

### 3.3 详细差异表

| 维度 | Qwen3-LLM | Qwen3-Embedding | Qwen3-Reranker |
|---|---|---|---|
| **vLLM 类** | `Qwen3ForCausalLM` | `Qwen3Model` + `as_embedding_model()` 包装 | `Qwen3ForSequenceClassification` (= `as_seq_cls_model(Qwen3ForCausalLM)`) |
| **Decoder 主干** | 同上 | 同上 | 同上 |
| **Attention 类型** | `DECODER` (causal) | 通常 `DECODER`，但可通过 `is_causal=False` 切到 `ENCODER_ONLY` 双向 | `DECODER` |
| **是否保留 lm_head** | ✅ | ❌（被 `_create_pooling_model_cls` 删除） | ❌（转换版）/ ✅但只取2个token (原始版) |
| **额外参数** | 无 | 可选 ST Dense 投影层（从 HF repo 加载） | `score: Linear(H,1)`（转换版）；无（原始版） |
| **输出头** | `LogitsProcessor` + Sampler | `EmbeddingPoolerHead` | `ClassifierPoolerHead` |
| **Pooling 方法** | 不需要 | LAST / MEAN / CLS（默认 LAST） | LAST |
| **Activation** | softmax + sampling | `PoolerNormalize` (L2) | `sigmoid` (score) / `softmax` (classify) |
| **vLLM `runner`** | `generate` | `pooling` | `pooling` |
| **vLLM `task`** | — | `embed` | `score` |
| **KV Cache** | ✅ 启用 | ✅ 启用（prefill 后即可丢弃） | ✅ 启用 |
| **典型用法 API** | `llm.generate()` | `llm.embed()` | `llm.score(queries, documents)` |

### 3.4 Reranker 的"两种实现"特别说明

Qwen3-Reranker 在 vLLM 中有两条路径，原因是 HF 上的官方权重就是个 ForCausalLM，要在 vLLM 中跑必须先"瘦身"：

#### A. 原始官方权重（`Qwen/Qwen3-Reranker-0.6B`）

启动需要 `--hf_overrides`：
```bash
vllm serve Qwen/Qwen3-Reranker-0.6B --hf_overrides '{
  "architectures": ["Qwen3ForSequenceClassification"],
  "classifier_from_token": ["no", "yes"],
  "is_original_qwen3_reranker": true
}'
```

vLLM 加载流程（`vllm/model_executor/models/adapters.py:384` `load_weights_using_from_2_way_softmax`）：
1. 正常加载 `lm_head` 权重（vocab_size × hidden_size）
2. 取出 `lm_head` 中 `yes` token 行 - `no` token 行，得到一个 `[1, hidden_size]` 向量
3. 把这个向量塞入 `score: ReplicatedLinear(H, 1)` 的权重
4. **删除 `lm_head`**（节约显存：151,669 × 1024 ≈ 600MB）

#### B. 已转换权重（`tomaarsen/Qwen3-Reranker-0.6B-seq-cls`）

直接：
```python
LLM(model="tomaarsen/Qwen3-Reranker-0.6B-seq-cls", runner="pooling")
```
模型在 HF 上已经把 `score linear` 烤好了，无需 `--hf_overrides`，**显存更省、推理更快**（不用算 vocab logits）。

> **为什么要转换？** 原始 reranker 通过取 `yes/no` 两个 token 的 logits 来打分，这要求计算 `[batch, vocab_size]` 的 logits（151,669 维），既慢又占显存。转换后只需要 `[batch, 1]`。

---

## 4. 公共部分 vs 各自独有部分（代码层面定位）

### 4.1 公共部分（三种模型完全共享）

| 组件 | 文件路径 | 行号 | 说明 |
|---|---|---|---|
| `Qwen3Attention` | `vllm/model_executor/models/qwen3.py` | `:56` | 含 qk-norm 的注意力实现 |
| `Qwen3DecoderLayer` | `vllm/model_executor/models/qwen3.py` | `:157` | 单层 decoder（norm + attn + norm + mlp） |
| `Qwen3Model` | `vllm/model_executor/models/qwen3.py` | `:246` | 全部 N 层 + final norm |
| `Qwen2MLP` (复用) | `vllm/model_executor/models/qwen2.py` | `:77` | SwiGLU FFN |
| `RMSNorm` | `vllm/model_executor/layers/layernorm.py` | — | 所有归一化 |
| `RoPE` (`get_rope`) | `vllm/model_executor/layers/rotary_embedding/` | — | 旋转位置编码 |
| `VocabParallelEmbedding` | `vllm/model_executor/layers/vocab_parallel_embedding.py` | — | TP 切分的词嵌入 |
| `QKVParallelLinear` / `RowParallelLinear` | `vllm/model_executor/layers/linear.py` | — | TP 切分的线性层 |
| `Attention` (内核) | `vllm/attention/layer.py` | — | 调用 FlashAttention/PagedAttention |
| KV Cache 管理 | `vllm/v1/...` | — | 三者全部启用 KV Cache |
| Tensor / Pipeline Parallel | `vllm/distributed/` | — | 三者通用 |

> **结论**：Decoder 主干 + 计算内核 + 分布式 100% 共用，这是 vLLM 设计的核心收益——**新增一个 embedding/reranker 模型不需要重写 Transformer**。

### 4.2 LLM 独有部分

| 组件 | 文件路径 | 行号 |
|---|---|---|
| `lm_head` (`ParallelLMHead`) | `vllm/model_executor/models/qwen3.py` | `:282` |
| `LogitsProcessor` | `vllm/model_executor/models/qwen3.py` | `:291` |
| Sampler (top-k/top-p/温度) | `vllm/v1/sample/` | — |
| `compute_logits` | `vllm/model_executor/models/qwen3.py` | `:319` |

### 4.3 Embedding 独有部分

| 组件 | 文件路径 | 行号 |
|---|---|---|
| 包装函数 `as_embedding_model` | `vllm/model_executor/models/adapters.py` | `:239` |
| `_create_pooling_model_cls`（删 lm_head） | `vllm/model_executor/models/adapters.py` | `:159` |
| `DispatchPooler.for_embedding` | `vllm/model_executor/layers/pooler/special.py` | `:28` |
| `EmbeddingPoolerHead` | `vllm/model_executor/layers/pooler/seqwise/heads.py` | `:33` |
| `LastPool` / `MeanPool` / `CLSPool` | `vllm/model_executor/layers/pooler/seqwise/methods.py` | `:34-82` |
| `_load_st_projector` (sentence-transformers Dense) | `vllm/model_executor/models/adapters.py` | `:38` |
| `PoolerNormalize` (L2) | `vllm/model_executor/layers/pooler/activations.py` | — |
| Embedding API entrypoint | `vllm/entrypoints/pooling/embed/` | — |
| `PoolingMetadata` (维护 cursor) | `vllm/v1/pool/metadata.py` | — |

### 4.4 Reranker 独有部分

| 组件 | 文件路径 | 行号 |
|---|---|---|
| 包装函数 `as_seq_cls_model` | `vllm/model_executor/models/adapters.py` | `:269` |
| `Qwen3ForSequenceClassificationConfig` (启动校验) | `vllm/model_executor/models/config.py` | `:240` |
| `score: ReplicatedLinear(H, num_labels)` | `vllm/model_executor/models/adapters.py` | `:300` |
| `DispatchPooler.for_seq_cls` | `vllm/model_executor/layers/pooler/special.py` | `:37` |
| `ClassifierPoolerHead` | `vllm/model_executor/layers/pooler/seqwise/heads.py` | `:100` |
| **原始权重转换器** `load_weights_using_from_2_way_softmax` | `vllm/model_executor/models/adapters.py` | `:384` |
| `seq_cls_model_loader` 调度 | `vllm/model_executor/models/adapters.py` | `:516` |
| Reranker Jinja 模板 | `examples/pooling/score/template/qwen3_reranker.jinja` | — |
| Score API entrypoint | `vllm/entrypoints/pooling/` | — |

### 4.5 一图速览：代码复用关系

```mermaid
flowchart LR
    subgraph SHARED[公共代码 - 100% 复用]
      direction TB
      M[qwen3.py<br/>Qwen3Model<br/>Qwen3DecoderLayer<br/>Qwen3Attention with qk-norm]
      L[layers/<br/>RMSNorm / RoPE /<br/>QKVParallelLinear /<br/>Attention kernel]
      D[v1 engine<br/>KV Cache /<br/>Scheduler / TP / PP]
    end

    subgraph LLM[LLM 独有]
      LH[ParallelLMHead]
      LP[LogitsProcessor]
      LS[Sampler]
    end

    subgraph EMB[Embedding 独有]
      EA[as_embedding_model adapter]
      EP[DispatchPooler.for_embedding]
      EH[EmbeddingPoolerHead<br/>LastPool + L2-Norm + ST projector]
    end

    subgraph RER[Reranker 独有]
      RA[as_seq_cls_model adapter]
      RC[Qwen3ForSequenceClassificationConfig]
      RS[score Linear H to 1]
      RP[ClassifierPoolerHead<br/>LastPool + sigmoid]
      RW[load_weights_using_from_2_way_softmax<br/>原始权重转换]
    end

    SHARED --> LLM
    SHARED --> EMB
    SHARED --> RER

    style SHARED fill:#1e3a8a,color:#fff,stroke:#60a5fa
    style LLM fill:#7f1d1d,color:#fff,stroke:#fca5a5
    style EMB fill:#0e7490,color:#fff,stroke:#67e8f9
    style RER fill:#14532d,color:#fff,stroke:#86efac
```

---

## 5. 关键流程图：三种推理路径并排对比

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户
    participant E as vLLM Engine
    participant M as Qwen3Model<br/>(共享主干)
    participant H as 输出头

    rect rgba(220,38,38,0.18)
    Note over U,H: ① LLM 生成路径 (Qwen3ForCausalLM)
    U->>E: llm.generate("写诗")
    E->>M: forward(input_ids)
    M-->>E: hidden_states [T, H]
    E->>H: lm_head + LogitsProcessor + Sampler
    H-->>U: 下一个 token id (循环直到 EOS)
    end

    rect rgba(8,145,178,0.18)
    Note over U,H: ② Embedding 路径 (Qwen3-Embedding)
    U->>E: llm.embed(["你好"])
    E->>M: forward(input_ids)
    M-->>E: hidden_states [T, H]
    E->>H: LastPool + (Dense) + L2-Norm
    H-->>U: 向量 [B, embed_dim]
    end

    rect rgba(22,163,74,0.18)
    Note over U,H: ③ Reranker 路径 (Qwen3-Reranker)
    U->>E: llm.score(queries, documents)
    E->>E: 应用 jinja 模板拼接 Q+D
    E->>M: forward(input_ids)
    M-->>E: hidden_states [T, H]
    E->>H: LastPool + score Linear + sigmoid
    H-->>U: 相关性分数 [B]
    end
```

---

## 6. 阅读顺序（推荐 8 个关键文件）

| # | 文件 | 为什么读 |
|---|---|---|
| 1 | `vllm/model_executor/models/qwen3.py` | 主干实现，先理解共享部分；重点看 `Qwen3Attention` 的 qk-norm |
| 2 | `vllm/model_executor/models/qwen2.py` | qwen3 复用了 qwen2 的 `Qwen2MLP` 和 `Qwen2Model` 基类 |
| 3 | `vllm/model_executor/models/adapters.py` | **三模型差异的核心**：`as_embedding_model` / `as_seq_cls_model` / 权重转换 |
| 4 | `vllm/model_executor/layers/pooler/special.py` | `DispatchPooler` —— pooling 任务的总调度 |
| 5 | `vllm/model_executor/layers/pooler/seqwise/heads.py` | `EmbeddingPoolerHead` vs `ClassifierPoolerHead` 的差异 |
| 6 | `vllm/model_executor/layers/pooler/seqwise/methods.py` | LAST/MEAN/CLS pooling 的具体实现（很短） |
| 7 | `vllm/model_executor/models/config.py:240` | `Qwen3ForSequenceClassificationConfig` 启动时的配置校验 |
| 8 | `examples/pooling/score/qwen3_reranker_offline.py` | 原始 Reranker 部署的完整 Python 示例 + 注释 |

---

## 7. 部署速查（命令行）

| 模型 | 命令 |
|---|---|
| Qwen3-LLM (chat) | `vllm serve Qwen/Qwen3-8B` |
| Qwen3-Embedding | `vllm serve Qwen/Qwen3-Embedding-0.6B --runner pooling --convert embed` |
| Qwen3-Reranker (转换版，推荐) | `vllm serve tomaarsen/Qwen3-Reranker-0.6B-seq-cls --runner pooling` |
| Qwen3-Reranker (原始版) | `vllm serve Qwen/Qwen3-Reranker-0.6B --hf_overrides '{"architectures":["Qwen3ForSequenceClassification"],"classifier_from_token":["no","yes"],"is_original_qwen3_reranker":true}'` |
| Qwen3-VL-Reranker (原始版) | 同上，把 `Qwen3ForSequenceClassification` 改为 `Qwen3VLForSequenceClassification` |

---

## 8. 踩坑与注意事项

1. **Embedding 模型不能用 `llm.generate()`**：`lm_head` 已被 `_create_pooling_model_cls` 在初始化时显式 `delattr` 删掉（`adapters.py:182-185`），调用生成 API 会立即报错。
2. **原始 Qwen3-Reranker 必须配 jinja 模板**：模板在 `examples/pooling/score/template/qwen3_reranker.jinja`，提示词是 "Judge whether the Document meets the requirements ... answer can only be 'yes' or 'no'"，模型才会在最后一个位置吐 yes/no 的 logits。
3. **qk-norm 是 Qwen3 区别于 Qwen2 的关键改动**：见 `qwen3.py:144-150`，对 Q/K 按 head 维度做 RMSNorm 后再进 RoPE，这点 Qwen2 没有。
4. **Embedding 默认 LAST pooling 而非 CLS**：因为 Qwen3 是 decoder-only 架构，没有 `[CLS]` token；所以语义信息在最后一个 token 上汇聚（causal mask 决定）。如果用了 `is_causal=False` 的双向变体（如 `gte-Qwen3`），可以改用 MEAN。
5. **TP 切分对 Embedding 也有效**：embedding 输出是 `pooled_data`（hidden_size 通常没切分），但中间 attention/MLP 仍然按 TP 切分，所以多卡部署能加速。
6. **Reranker 的 `score linear` 是 `ReplicatedLinear`**（`adapters.py:300`，不是 `RowParallelLinear`），因为它输出维度只有 1，没必要切分。
7. **`as_embedding_model` / `as_seq_cls_model` 是装饰器函数**：通过运行时**动态生成新类**实现，不是预先定义的；这就是为什么 `registry.py` 里看不到 `Qwen3ForEmbedding` 这种类名。
8. **Qwen3-MoE 也走同样的路径**：`Qwen3MoeForCausalLM` 同样可以通过 `--convert embed/classify` 包装成 embedding/reranker，pooling 层逻辑完全复用。

---

## 附：扩展点

想给 vLLM 加一个新的 embedding 模型？只需要：
1. 实现一个 `XxxModel` 主干 + `XxxForCausalLM`（或直接复用现有的）。
2. 在 HF config 里把 `architectures` 设对。
3. 启动加 `--convert embed` —— **不需要写一行 pooling 代码**。

这就是 vLLM 在多任务模型支持上的核心抽象优势：**主干和任务头解耦**。
