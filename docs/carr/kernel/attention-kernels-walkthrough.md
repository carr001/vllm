# vLLM `attention_kernels.cu` 自顶向下完整梳理

> 适用人群：有少量 GPU 编程经验、想系统理解 vLLM PagedAttention 实现思路的同学
> 文件路径：`csrc/attention/attention_kernels.cu`（约 520 行）
> 阅读时间：建议 30–40 分钟

---

## 0. 先建立心智模型

LLM 推理 **decoding 阶段**的特点：
- 每一步只生成 **1 个新 token**，但需要把这个 token 的 Q 与 **过去所有 token 的 K、V** 做 attention。
- KV 序列会越来越长（context 可能上万），且 **每条请求的长度都不一样**。
- 显存最大瓶颈是 KV cache。如果按"最长可能长度"预分配，浪费极大（vLLM 论文测得传统方案利用率仅 20–40%）。

**PagedAttention 的核心想法**：把 KV cache 切成 **固定大小的"页"（block）**，像操作系统虚拟内存一样，靠一张 **block_table** 把"逻辑页号 → 物理页号"映射起来。这样：
- 不同请求可共享物理页池，碎片极小；
- 每条 sequence 的 K/V 在显存里 **不连续**，需要 kernel 自己按 block_table 跳着取。

`attention_kernels.cu` 解决的问题就是：**给定一条序列的 Q（1 个 token）和它分散在多个 block 里的 K、V，算出 attention 输出**。

---

## 1. 文件骨架（3 层结构）

```
┌──────────────────────────────────────────────────────────────┐
│ Layer 3: Python ABI 入口                                      │
│   void single_query_cached_kv_attention(...)                 │  ← Python 调用这里
│     根据 dtype → 分发到 CALL_KERNEL_LAUNCHER_BLOCK_SIZE       │
│       根据 block_size → 分发到 single_query_..._launcher      │
├──────────────────────────────────────────────────────────────┤
│ Layer 2: Launcher（C++）                                      │
│   single_query_cached_kv_attention_launcher<T, BLOCK_SIZE>   │  ← 计算 grid/block/smem
│     根据 head_size → LAUNCH_ATTENTION_KERNEL 模板             │
├──────────────────────────────────────────────────────────────┤
│ Layer 1: CUDA Kernel（本文重点）                               │
│   __global__ single_query_cached_kv_attention_kernel<...>    │  ← 真正干活
│   __device__ block_sum<NUM_WARPS>                            │  ← 辅助 reduction
└──────────────────────────────────────────────────────────────┘
```

**为什么搞 3 层？**
- C++ 模板（Layer 1/2）在编译期需要知道 `HEAD_SIZE`、`BLOCK_SIZE`、`NUM_THREADS` 等常量，才能展开循环、分配 shared memory。
- 但这些值在运行时才能从 tensor 读到。
- 所以 Layer 3 用 `switch + 宏` 把"运行时值"翻译成"编译期模板实例"，相当于手写了一张 dispatch table。代价是编译时间膨胀（注释里能看到 `// To reduce the compilation time, we omitted ...`，作者主动砍掉了几个不常用配置）。

---

## 2. 关键数据布局（理解 kernel 的前提）

### 2.1 输入张量形状

| 张量 | 形状 | 含义 |
|------|------|------|
| `q` | `[num_seqs, num_heads, head_size]` | 当前 step 每条序列每个头的 Query |
| `k_cache` | `[num_blocks, num_kv_heads, head_size/x, block_size, x]` | Key 池 |
| `v_cache` | `[num_blocks, num_kv_heads, head_size, block_size]` | Value 池 |
| `block_tables` | `[num_seqs, max_num_blocks_per_seq]` | 逻辑→物理 block 映射表 |
| `context_lens` | `[num_seqs]` | 每条序列实际长度 |
| `head_mapping` | `[num_heads]` | Q 头号 → KV 头号（支持 GQA/MQA） |
| `out` | `[num_seqs, num_heads, head_size]` | 输出 |

### 2.2 K cache 的"奇怪"布局：`[..., head_size/x, block_size, x]`

这是全代码最 tricky 的设计。`x = 16 / sizeof(scalar_t)`，对 fp16 来说 `x = 8`。

**为什么不是直接 `[..., block_size, head_size]`？**

GPU 加载 global memory 最高效的粒度是 **128-bit (16 字节) 一次性 load**（即 `LDG.E.128`）。如果用 naive 布局 `[block_size, head_size]`：
- 一个 warp 内 32 个线程，可能并发取 32 个不同 token 在同一维度的 K，访问步长 = `head_size * sizeof(half)` = 256 字节，**完全无法合并**（uncoalesced）。

于是作者把 `head_size` 维度切成 `head_size/x` 段，每段 `x=8` 个 fp16 = 16 字节，并把这"16 字节小段"放到最内侧。这样：
- 同一 warp 的相邻线程取相邻 token 的同一段时，地址连续 → **完美合并访问**。
- 每次 load 正好打满 16 字节。

可视化：
```
block_size = 16, head_size = 128, x = 8 → head_size/x = 16

K cache[block][head]:
┌────────────────────────────────────────────────────┐
│  16 段 × ( block_size=16 个 token × 每段 x=8 个 fp16 ) │
└────────────────────────────────────────────────────┘
       ↑
       一段 = 8 个 fp16 = 16 字节，正好 1 次 LDG.E.128
```

V cache 不需要 `x` 切分，因为后面计算 `accs += logits_vec · v_vec` 时每次取的就是"沿 block_size 方向"的连续向量，天然合并访问。

---

## 3. Grid / Block / Thread 的并行划分

```cpp
dim3 grid(num_heads, num_seqs);   // Layer 2 的 launcher 设的
dim3 block(NUM_THREADS);          // 默认 NUM_THREADS = 128
```

**含义**：每个 CUDA block（128 线程）负责 **1 条序列的 1 个 attention head**。

```
grid:
   ┌──────────────┬──────────────┬───┐
   │ seq0,head0   │ seq0,head1   │ ..│
   ├──────────────┼──────────────┼───┤
   │ seq1,head0   │ seq1,head1   │ ..│
   └──────────────┴──────────────┴───┘
                   ↓
        每个格子 = 1 个 CUDA Block (128 threads = 4 warps)
```

**为什么这么切？**
- 不同 (seq, head) 之间完全独立，零通信，最适合并行。
- 一条序列内的 head 个数通常 16–96，乘以并发请求数（几十到几百），grid 总量很容易塞满 GPU 的几十个 SM。
- block 内 128 线程是个甜点：足够多 warp 隐藏 latency，又不会用爆寄存器。

128 线程 = 4 warp，记作 `NUM_WARPS = 4`。

---

## 4. Kernel 内部的精细分组：QK Group

这部分是 kernel 最难的概念之一。直接对照代码看：

```cpp
constexpr int QK_GROUP_SIZE       = MAX(WARP_SIZE / BLOCK_SIZE, 1);  // 例：32/16 = 2
constexpr int NUM_QK_GROUPS       = NUM_THREADS / QK_GROUP_SIZE;     // 例：128/2 = 64
constexpr int NUM_TOKENS_PER_QK_GROUP = (BLOCK_SIZE + WARP_SIZE - 1) / WARP_SIZE; // 通常 1
```

**直观解释**：
- 一个 **QK Group** = 几个线程联合处理 **1 个 token 的 QK 点积**。
- `QK_GROUP_SIZE` 的设计目标：让 **一个 warp 的 32 个线程刚好同时处理 BLOCK_SIZE 个 token**。
  - 若 `BLOCK_SIZE = 16`，则需要 `32/16 = 2` 个线程一起算一个 token，组成一个 group。
  - 若 `BLOCK_SIZE = 32`，则正好 1 线程 1 token，`QK_GROUP_SIZE = 1`。
  - 若 `BLOCK_SIZE = 8`，则 4 线程 1 token，`QK_GROUP_SIZE = 4`。

**为什么这样设计？** 让一个 warp 一次性吃下一整个 block 的 K，避免 warp 内空转，且 `__shfl_xor_sync` 的 reduction 能在 warp 内完成（warp 同步 + 寄存器 shuffle，比 shared memory 快得多）。

**`VEC_SIZE` 的来历**：
```cpp
constexpr int VEC_SIZE = MAX(16 / (QK_GROUP_SIZE * sizeof(scalar_t)), 1);
```
让一个 QK group 里所有线程合起来恰好读 16 字节 = 1 次 `LDG.E.128`。这是把"线程级访问"和"硬件 load 粒度"对齐。

---

## 5. Kernel 主流程：8 个阶段

下面按代码顺序，每段都解释**作者为什么这么写**。

### Stage 1：定位本 thread 负责的 (seq, head)

```cpp
const int head_idx = blockIdx.x;
const int seq_idx  = blockIdx.y;
const int kv_head_idx = head_mapping[head_idx];  // GQA/MQA：多个 Q 头共享 1 个 KV 头
```

`head_mapping` 让 GQA/MQA 完全免改 kernel——只是在取 KV 时把 Q 头号映射成 KV 头号。

### Stage 2：把 Query 加载到 shared memory

```cpp
__shared__ Q_vec q_vecs[QK_GROUP_SIZE][NUM_HEAD_VECS_PER_THREAD];
for (int i = qk_group_idx; i < NUM_HEAD_VECS_PER_THREAD; i += NUM_QK_GROUPS) {
  const int vec_idx = qk_group_offset + i * QK_GROUP_SIZE;
  q_vecs[qk_group_offset][i] = *reinterpret_cast<const Q_vec*>(q_ptr + vec_idx * VEC_SIZE);
}
__syncthreads();
```

**为什么放 shared memory 而不是寄存器？**
- Q 在后面会被 **反复**用（对每个 K block 都要 dot product 一次）。
- 若放寄存器，每个线程要保存整个 Q 的 1/QK_GROUP_SIZE，且需在 group 内传播；放 shared memory 后，整个 block 共享一份，省寄存器、避免重复加载。

**索引技巧**：第二维 `[qk_group_offset]` 而不是 `[qk_group_idx]`——因为后续算 dot 时，**同一 group 内** offset 不同的线程需要读 Q 的不同部分；放在第二维可避免 bank conflict。

### Stage 3：规划 shared memory 布局

```cpp
extern __shared__ char shared_mem[];
float* logits = reinterpret_cast<float*>(shared_mem);  // softmax logits
__shared__ float red_smem[2 * NUM_WARPS];              // warp-level reduction 暂存
```

**为什么 `extern __shared__`？** logits 大小依赖运行时 `max_context_len`，不能在编译期确定。Layer 2 launcher 计算好后通过 `<<<grid, block, shared_mem_size>>>` 第三参数动态传入。

**为什么 logits 用 fp32？** softmax 数值稳定性。最后的输出转回原 dtype（fp16/bf16）。

**logits 内存还会被复用**——Stage 8 的跨 warp reduction 又把它当 `out_smem` 用（line 298），节省一半 shared memory。注释里的 `__syncthreads()`（line 295）就是为了保证旧用途结束后才能改用途。

### Stage 4：循环 K blocks，算 QK 点积

```cpp
for (int block_idx = warp_idx; block_idx < num_blocks; block_idx += NUM_WARPS) {
  const int physical_block_number = block_table[block_idx];   // 关键：逻辑→物理映射
  ...
  for (int i = 0; i < NUM_TOKENS_PER_QK_GROUP; i++) {
    // 取一个 token 的 K
    K_vec k_vecs[NUM_HEAD_VECS_PER_THREAD];
    for (int j = 0; j < NUM_HEAD_VECS_PER_THREAD; j++) {
      k_vecs[j] = *reinterpret_cast<const K_vec*>(k_ptr + offset1 * BLOCK_SIZE * x + offset2);
    }

    // 算 dot
    float qk = scale * Qk_dot<scalar_t, QK_GROUP_SIZE>::dot(q_vecs[qk_group_offset], k_vecs);

    // ALiBi 位置编码（如果有）
    qk += (alibi_slope != 0) ? alibi_slope * (token_idx - context_len + 1) : 0;

    // 写 logits（只 group 内 0 号线程写，避免冲突）
    if (qk_group_offset == 0) {
      const bool mask = token_idx >= context_len;   // 越界 token 屏蔽
      logits[token_idx] = mask ? 0.f : qk;
      qk_max = mask ? qk_max : fmaxf(qk_max, qk);
    }
  }
}
```

**为什么 `block_idx += NUM_WARPS`？** 这是经典的"每 warp 抢一块"工作分配。4 个 warp 轮流处理 num_blocks，自动负载均衡，无需 atomic。

**为什么取 K 用复杂的 `offset1 * BLOCK_SIZE * x + offset2`？**
对应前面 K cache 的 5 维布局 `[block, kv_head, head_size/x, block_size, x]`。
- `offset1 = (vec_idx * VEC_SIZE) / x`：当前向量在 head_size 方向上属于第几"段"
- `offset2 = (vec_idx * VEC_SIZE) % x`：段内偏移
- `* BLOCK_SIZE * x`：每段在内存里跨越 `block_size × x` 字节

`Qk_dot::dot` 内部用 `__shfl_xor_sync` 做 group 内 reduction，把 group 内多线程的部分点积合成一个完整的 qk。

**`qk_max` 的用途**：在线计算 softmax 需要的最大值，每线程局部维护一份，后面再 reduce。

### Stage 5：跨 warp 求 `qk_max`

```cpp
// warp 内 reduction：用 shuffle，一行循环搞定
for (int mask = WARP_SIZE / 2; mask >= QK_GROUP_SIZE; mask /= 2)
  qk_max = fmaxf(qk_max, __shfl_xor_sync(uint32_t(-1), qk_max, mask));

// warp 间 reduction：经 shared memory
if (lane == 0) red_smem[warp_idx] = qk_max;
__syncthreads();
qk_max = lane < NUM_WARPS ? red_smem[lane] : -FLT_MAX;
for (int mask = NUM_WARPS / 2; mask >= 1; mask /= 2)
  qk_max = fmaxf(qk_max, __shfl_xor_sync(uint32_t(-1), qk_max, mask));
qk_max = __shfl_sync(uint32_t(-1), qk_max, 0);  // 广播给整个 warp
```

**典型的两级 reduction 模板**：
1. **warp 内**：`__shfl_xor_sync` 做"蝶形"reduction，比 shared memory 快几倍（不需 sync、不走 L1/SMEM）。
2. **warp 间**：靠 shared memory 中转。

**`mask >= QK_GROUP_SIZE` 而非 `>= 1`**：因为 group 内 0 号线程才写 logits 和维护 qk_max，再往下 reduce 没意义。

### Stage 6：在线 softmax

```cpp
float exp_sum = 0.f;
for (int i = thread_idx; i < context_len; i += NUM_THREADS) {
  float val = __expf(logits[i] - qk_max);    // 减去最大值防 overflow
  logits[i] = val;
  exp_sum += val;
}
exp_sum = block_sum<NUM_WARPS>(&red_smem[NUM_WARPS], exp_sum);

const float inv_sum = __fdividef(1.f, exp_sum + 1e-6f);
for (int i = thread_idx; i < context_len; i += NUM_THREADS)
  logits[i] *= inv_sum;
__syncthreads();
```

**经典 safe softmax 套路**：减最大值 → exp → 求和 → 除归一化。
- `__expf` / `__fdividef` 是 fast intrinsic，精度略低但快得多，对 attention 影响微乎其微。
- `i += NUM_THREADS` 是经典的 grid-stride loop，处理 context_len 不固定的情况。
- `block_sum` 是文件最上方那个工具函数，做 block 级 reduction（底层和 Stage 5 一样的两级模板）。
- `+ 1e-6f` 防除零。

### Stage 7：循环 V blocks，加权累加

这一段计算 `out = Σ softmax_i × V_i`。

```cpp
constexpr int V_VEC_SIZE      = MIN(16 / sizeof(scalar_t), BLOCK_SIZE);
constexpr int NUM_V_VECS_PER_ROW = BLOCK_SIZE / V_VEC_SIZE;
constexpr int NUM_ROWS_PER_ITER  = WARP_SIZE / NUM_V_VECS_PER_ROW;
constexpr int NUM_ROWS_PER_THREAD = (HEAD_SIZE + NUM_ROWS_PER_ITER - 1) / NUM_ROWS_PER_ITER;

float accs[NUM_ROWS_PER_THREAD];  // 寄存器累加器（fp32 提升精度）
for (...) accs[i] = 0.f;

for (int block_idx = warp_idx; block_idx < num_blocks; block_idx += NUM_WARPS) {
  ...
  // 取 logits 向量
  L_vec logits_vec;
  from_float(logits_vec, *reinterpret_cast<Float_L_vec*>(logits + token_idx));

  for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) {
    const int row_idx = lane / NUM_V_VECS_PER_ROW + i * NUM_ROWS_PER_ITER;
    if (row_idx < HEAD_SIZE) {
      V_vec v_vec = *reinterpret_cast<const V_vec*>(v_ptr + offset);

      // 边界 token 处理
      if (block_idx == num_blocks - 1) {
        // 越界位置塞 0，否则可能传播 NaN（issue #641）
        for (int j = 0; j <= V_VEC_SIZE; j++)
          v_vec_ptr[j] = token_idx + j < context_len ? v_vec_ptr[j] : zero_value;
      }
      accs[i] += dot(logits_vec, v_vec);
    }
  }
}
```

**线程到 (row, col) 的映射**：把 32 线程的 warp 排成一个 `(NUM_ROWS_PER_ITER × NUM_V_VECS_PER_ROW)` 的二维网格。
- `lane / NUM_V_VECS_PER_ROW` → 行索引（在 head_size 方向）
- `lane % NUM_V_VECS_PER_ROW` → 列索引（在 block_size 方向）
- 每线程负责 `NUM_ROWS_PER_THREAD` 行 × 1 列的累加。

**为什么 acc 用 fp32 + 寄存器？**
- fp16 累加几千项必然溢出/精度爆炸。
- 寄存器最快，且每线程只需要 `NUM_ROWS_PER_THREAD` 个 float（通常 1–4 个），代价很低。

**关键修复（issue #641）**：最后一个 block 可能含越界 token，它们的 V 是垃圾值（甚至 NaN）。乘以 logits（理论上应为 0）后仍可能产生 NaN（0 × NaN = NaN）。所以要**显式归零**。

### Stage 8：跨 warp reduction & 写回

```cpp
// 8a. warp 内 reduction（沿 col 方向）
for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) {
  float acc = accs[i];
  for (int mask = NUM_V_VECS_PER_ROW / 2; mask >= 1; mask /= 2)
    acc += __shfl_xor_sync(uint32_t(-1), acc, mask);
  accs[i] = acc;
}

__syncthreads();  // 让 logits 的 shared memory 可以被复用为 out_smem

// 8b. 跨 warp 蝶形 reduction（树形归并）
float* out_smem = reinterpret_cast<float*>(shared_mem);
for (int i = NUM_WARPS; i > 1; i /= 2) {
  int mid = i / 2;
  // 上半 warp 写入 SMEM
  if (warp_idx >= mid && warp_idx < i) { ... dst[row_idx] = accs[i]; }
  __syncthreads();
  // 下半 warp 读 SMEM 累加
  if (warp_idx < mid) { ... accs[i] += src[row_idx]; }
  __syncthreads();
}

// 8c. 0 号 warp 把最终结果写回 global
if (warp_idx == 0) {
  scalar_t* out_ptr = out + seq_idx * num_heads * HEAD_SIZE + head_idx * HEAD_SIZE;
  for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) {
    if (row_idx < HEAD_SIZE && lane % NUM_V_VECS_PER_ROW == 0)
      from_float(*(out_ptr + row_idx), accs[i]);   // fp32 → 原 dtype
  }
}
```

**为什么用蝶形（butterfly）而不是 warp0 一次性收所有？**
- 蝶形每轮通信量减半，**带宽利用更均匀**，避免单 warp 成为瓶颈。
- 4 warp 时 `i: 4 → 2 → 1` 仅 2 轮，开销极小。

**最终为什么 `warp_idx == 0` 才写回？**
- 经过蝶形归并后，所有累加结果都汇聚在 warp 0 的 `accs[]` 寄存器里。
- 只让 warp 0 写，避免重复写 + 简化代码。
- `lane % NUM_V_VECS_PER_ROW == 0` 进一步确保每行只有 1 个线程负责写（warp 内多个线程持有同一行的副本，只让代表写）。

---

## 6. 工具函数 `block_sum` 解读

```cpp
template<int NUM_WARPS>
inline __device__ float block_sum(float* red_smem, float sum) {
  // 1) warp 内 reduction
  for (int mask = WARP_SIZE / 2; mask >= 1; mask /= 2)
    sum += __shfl_xor_sync(uint32_t(-1), sum, mask);
  // 2) lane 0 写 SMEM
  if (lane == 0) red_smem[warp] = sum;
  __syncthreads();
  // 3) 0 号 warp 读回，再做一次 warp 内 reduction
  if (lane < NUM_WARPS) sum = red_smem[lane];
  for (int mask = NUM_WARPS / 2; mask >= 1; mask /= 2)
    sum += __shfl_xor_sync(uint32_t(-1), sum, mask);
  // 4) 广播给所有线程
  return __shfl_sync(uint32_t(-1), sum, 0);
}
```

**通用的 block-level reduction 模板**，softmax 的求和、qk_max 求最大、acc 跨 warp 都是同一套思路。理解了它，整个 kernel 的 reduction 就都通了。

---

## 7. Layer 2 Launcher 关键决策

```cpp
constexpr int NUM_WARPS = NUM_THREADS / WARP_SIZE;                    // 4
int padded_max_context_len = ((max_context_len + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;
int logits_size  = padded_max_context_len * sizeof(float);
int outputs_size = (NUM_WARPS / 2) * head_size * sizeof(float);
int shared_mem_size = std::max(logits_size, outputs_size);            // 复用 SMEM

dim3 grid(num_heads, num_seqs);
dim3 block(NUM_THREADS);
```

**作者的 3 个权衡**：
1. **logits 与 out_smem 取 max 而非 sum**：复用同一段 SMEM，砍掉一半占用 → 减少 SM 上 SMEM 压力 → 提高 occupancy。
2. **NUM_THREADS 默认 128**：`// TODO(woosuk): Tune NUM_THREADS.` 作者也没充分调优。
3. **head_size / block_size 用 switch 分发**：编译期常量解锁循环展开 + 寄存器分配，但牺牲了灵活性 → 注释里把 32/160/192/64/128/256 等不常用的砍掉了，控制编译时间。

---

## 8. 整张图：从 Python 到 GPU 的完整数据流

```mermaid
flowchart TB
  A[Python: model.forward 调用<br/>attention.single_query_cached_kv_attention] --> B
  B[Layer 3<br/>single_query_cached_kv_attention<br/>按 dtype 分发] --> C
  C[Layer 2<br/>single_query_cached_kv_attention_launcher<br/>按 BLOCK_SIZE/HEAD_SIZE 分发<br/>计算 grid/block/SMEM] --> D
  D[Layer 1<br/>__global__ kernel<br/>grid=&#40;num_heads, num_seqs&#41;<br/>block=128 threads]

  D --> E1[Stage 1: 定位 head_idx, seq_idx, kv_head_idx]
  E1 --> E2[Stage 2: Q → SMEM]
  E2 --> E3[Stage 3: 规划 SMEM, logits/red_smem]
  E3 --> E4[Stage 4: 循环 K blocks, 算 QK]
  E4 --> E5[Stage 5: reduce qk_max]
  E5 --> E6[Stage 6: 在线 softmax]
  E6 --> E7[Stage 7: 循环 V blocks, 加权累加]
  E7 --> E8[Stage 8: 跨 warp reduce + 写回 global]
```

---

## 9. 给你的"读代码顺序"建议

1. **先看 Stage 1 + Stage 8**：明白入口和出口（一条 seq 的一个 head 的输出）。
2. **再看 Layer 3 → Layer 2**：理解外部怎么调进来、grid/block 怎么算。
3. **回头啃 Stage 4 / Stage 7**：两个核心循环，搞懂 block_table 跳转、K/V 内存布局。
4. **最后看 Stage 5 / Stage 6 + `block_sum`**：reduction 模板可以独立学。
5. **读对照实现**：`attention_kernels_simplified.cu`（同目录）是简化版，没有 `x` 维度切分、没有 GQA，适合先建立直觉。

---

## 10. 4 个最值得吸收的设计哲学

| # | 设计 | 为什么这么做 | 可迁移到哪 |
|---|------|--------------|------------|
| 1 | KV cache 的 5 维布局 (`x` 维) | 把 16 字节对齐压到最内侧，让 warp 内访问完全合并 | 任何要按 token 维度遍历 fp16/bf16 张量的 kernel |
| 2 | QK Group + Warp 1 block 对齐 | 让 warp 内 shuffle 完成 group reduction，避开 SMEM | flash-attention、custom GEMM |
| 3 | logits/out_smem SMEM 复用 + extern smem | 减小 SMEM 占用，提升 occupancy | 任何 SMEM 紧张的 kernel |
| 4 | fp32 累加 + fp16 存储 | 数值稳定 vs 显存带宽的折中 | 所有混合精度推理 kernel |

---

## 附：术语速查表

| 术语 | 含义 |
|------|------|
| **Warp** | 32 个线程的 SIMT 执行单元，硬件最小调度单位 |
| **CUDA Block** | 一组协作线程（这里 128 个 = 4 warp），共享 SMEM、可同步 |
| **Grid** | 所有 block 的集合，对应一次 kernel launch |
| **SMEM** | shared memory，每 SM 100KB 量级，~30× 快于 global |
| **`__shfl_xor_sync`** | warp 内寄存器 shuffle，0 延迟、不走 SMEM |
| **`LDG.E.128`** | global memory 一次加载 128 bit (16B)，最快粒度 |
| **Coalesced access** | 同一 warp 内 32 线程地址连续，被合并成 1 次内存事务 |
| **Bank conflict** | 同一 warp 内多线程访问同一 SMEM bank，串行化 |
| **PagedAttention** | vLLM 的 KV cache 分页管理方案 |
| **GQA / MQA** | Grouped/Multi-Query Attention，多个 Q 头共享 KV 头 |
| **ALiBi** | 一种位置编码，给 qk 加上基于距离的线性 bias |

---

_Generated by `repo-analyzer` skill · 2026-04-29_
