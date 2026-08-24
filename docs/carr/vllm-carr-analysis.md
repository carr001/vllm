# vLLM 代码项目多维度分析报告

> 分析对象：`/Users/cxhui/Documents/学习文档/github_repos/vllm-carr`
> 架构版本：**v1**（当前默认引擎）· 所有结论均带 `文件:行号`，基于真实代码溯源。
> 配套交互页面：`vllm-carr-viz.html`（七个维度的可点击可视化）

---

## 0. 七个维度及其关系

vLLM 是高吞吐 LLM 推理 / 在线服务引擎。本报告从七个维度展开，它们相互关联：**目录**装着**类**，类被组织进**进程**，进程在运行时被一条**请求调用栈**串起，各**关键特性**由**配置参数**开关、落在特定的类与代码行。

| 运行时进程(维度3) | 核心类(维度2) | 所在目录(维度1) | 承载特性(维度4) |
|---|---|---|---|
| 前端进程 API server | AsyncLLM / OpenAIServingChat / AsyncMPClient | `entrypoints/` `v1/engine/` | OpenAI API、流式 SSE |
| EngineCore 子进程（每 DP rank 一个） | EngineCoreProc / Scheduler / KVCacheManager / BlockPool | `v1/engine/core.py` `v1/core/` | 连续批处理、Chunked Prefill、Prefix Cache |
| Worker 子进程 ×N（每 TP/PP rank 一个） | GPUWorker / GPUModelRunner / Sampler / Backend | `v1/worker/` `v1/attention/` | PagedAttention、CUDA Graph、投机解码、量化 |
| DPCoordinator 进程（仅 DP>1） | DPCoordinatorProc | `v1/engine/coordinator.py` | 数据并行负载均衡 |

---

## 1. 代码目录详解

### A · 仓库顶层
- `vllm/` — 核心 Python 源码，运行逻辑几乎全在此。
- `csrc/` — C++/CUDA 高性能算子：`attention/`(PagedAttention 内核)、`cache_kernels.cu`(KV 换页)、`moe/`、`mamba/`、`quantization/`、`custom_all_reduce.cu`(TP 通信)。
- `examples/` 示例、`benchmarks/` 压测、`tests/` 测试、`docs/` 文档、`requirements/` 依赖、`docker/` 镜像。
- `CMakeLists.txt`/`setup.py`/`pyproject.toml` — 构建系统，编译 csrc 并打 wheel。

### B · `vllm/` 主包关键子目录
- `v1/` ⭐ 新一代多进程引擎（本分析主战场）。
- `entrypoints/` — 入口层：`llm.py`(离线 LLM)、`openai/api_server.py`(在线服务)、`openai/serving_chat.py`、`openai/protocol.py`、`launcher.py`。
- `config/` — 配置中心，各特性参数定义处：`model.py`/`cache.py`/`scheduler.py`/`parallel.py`/`speculative.py`/`compilation.py`。
- `model_executor/` — 模型定义(`models/`)、可复用层(`layers/`)、权重加载(`model_loader/`)。
- `attention/` 顶层注意力抽象；`distributed/` 分布式通信组；`compilation/` CUDA graph/编译；`multimodal/`、`lora/`、`platforms/` 横切支撑。
- `engine/` — 旧版 v0 引擎（兼容保留）。

### C · `vllm/v1/` 深入
- `engine/` — `async_llm.py`(前端)、`core.py`(EngineCore 后端+busy loop)、`core_client.py`(ZMQ 客户端+spawn 子进程)、`coordinator.py`(DP)、`llm_engine.py`(离线)、`input_processor.py`/`output_processor.py`(tokenize/detokenize)。
- `core/` — `sched/scheduler.py`(调度)、`kv_cache_manager.py`、`block_pool.py`(前缀缓存)、`kv_cache_coordinator.py`、`single_type_kv_cache_manager.py`、`kv_cache_utils.py`。
- `worker/` — `gpu_worker.py`、`gpu_model_runner.py`(最重)、`worker_base.py`、各平台 worker。
- `executor/` — `multiproc_executor.py`(拉起 Worker 子进程)、Ray 执行器。
- `attention/` — `backends/registry.py`(后端枚举)、`selector.py`、`backends/flash_attn.py`(PagedAttention 物理读写)。
- `sample/`(采样)、`spec_decode/`(投机解码)、`structured_output/`、`metrics/`、`kv_offload/`。

---

## 2. 类关系与职责

四层结构。核心类与行号：

**入口/前端层**
- `OpenAIServingChat` `serving_chat.py:224` — 处理 /v1/chat/completions，tokenize 后调 generate，流式 yield SSE。
- `AsyncLLM` `async_llm.py:52` — 前端异步引擎门面，`generate`(389)、后台 `output_handler`(498)。
- `AsyncMPClient` `core_client.py:812` — 前后端 ZMQ 客户端，`add_request_async`(959)，并负责 spawn EngineCore 子进程。
- `LLM`/`LLMEngine` `llm.py:93/338` — 离线同步门面，无 ZMQ。

**引擎后端/调度核心层**
- `EngineCore`/`EngineCoreProc` `core.py:79/637` — 后端，`run_busy_loop`(948)、`step`(370)。
- `Scheduler` `scheduler.py:65` — `schedule`(252)，连续批处理+Chunked Prefill+抢占，产出 `SchedulerOutput`(762)。
- `KVCacheManager` `kv_cache_manager.py:94` — `get_computed_blocks`(164)、`allocate_slots`(206)、`free`(373)。
- `BlockPool` `block_pool.py:128` — 物理块池+LRU 空闲链+前缀缓存哈希表 `cached_block_hash_to_block`(169)。
- `KVCacheCoordinator` `kv_cache_coordinator.py:28`、`SingleTypeKVCacheManager` `single_type_kv_cache_manager.py:24`、`KVCacheBlock` `kv_cache_utils.py:108`。

**执行/采样层**
- `MultiprocExecutor` `multiproc_executor.py:92` — 拉起 W 个 `WorkerProc`(473)，共享内存 MessageQueue(139) 广播。
- `GPUWorker` `gpu_worker.py:67` — 设备/分布式/显存 profiling；`determine_available_memory`(283)、`execute_model`(581)。
- `GPUModelRunner` `gpu_model_runner.py` — `execute_model`(3109)，输入准备→前向→logits→采样；CUDA graph capture(4758)。
- `Sampler` `sampler.py:67`、`RejectionSampler` `rejection_sampler.py:59`、`NgramProposer`/`EagleProposer`。

> 跨进程边界：`AsyncMPClient ↔ EngineCoreProc`(ZMQ) 与 `MultiprocExecutor ↔ WorkerProc`(共享内存)。这是维度2(类)与维度3(进程)的接缝。

---

## 3. 工程维度 · 安装/启动/进程模型

### 安装
```bash
pip install vllm                  # CUDA 预编译 wheel
cd vllm-carr && pip install -e .  # 源码安装（编译 csrc CUDA 算子）
docker run --gpus all -p 8000:8000 vllm/vllm-openai --model <model>
```

### 启动（在线服务）
```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000
python -m vllm.entrypoints.openai.api_server --model <model>   # 等价
# 4 卡张量并行 + fp8 KV：
vllm serve Qwen/Qwen2.5-72B-Instruct --tensor-parallel-size 4 \
  --max-num-batched-tokens 8192 --gpu-memory-utilization 0.92 --kv-cache-dtype fp8
```

### 启动后的进程（以 `vllm serve --tensor-parallel-size 4` 为例，共 1+1+4=6 个进程）

**① 前端进程（API server，主进程，1 个）** — `run_server` `api_server.py:1312`。不做 GPU 计算，只：HTTP 接入(uvicorn `launcher.py:27`)、tokenize(`input_processor.py:446`)、经 ZMQ 转发请求(`core_client.py:927`)、后台 `output_handler`(`async_llm.py:498`) 收 token 并 detokenize 后流式 SSE 写回。
> 例：用户发"你好"→tokenize 成 `[108386,...]` 发给 EngineCore；陆续收到 token id 后 detokenize 回"你/好/！"推给浏览器。

**② EngineCore 子进程（每 DP rank 一个）** — `CoreEngineProcManager` 用 `context.Process` spawn(`engine/utils.py:119`)，入口 `run_engine_core`(`core.py:882`)。引擎"大脑"：`run_busy_loop`(948) 循环【取请求→step→出结果】；每步 `Scheduler.schedule`(`scheduler.py:252`) 决定算什么；持 KVCacheManager/BlockPool 管 KV；经 MultiprocExecutor 把 SchedulerOutput 广播给 Worker。
> 例：队列里 A(解码)、B(长 prompt)、C(解码)。这步给 A、C 各算 1 个 decode token，给 B 算 2048 个 prompt token(Chunked Prefill 截断)，打包成一个 batch。

**③ Worker 子进程 ×4（每 TP/PP rank 一个）** — `WorkerProc.make_worker_process` 用 `context.Process` spawn(`multiproc_executor.py:593`)，名 `VllmWorker-0..3`，各绑一张 GPU。真正算矩阵乘/注意力/采样：每卡持 1/4 权重；收共享内存广播；`GPUModelRunner.execute_model`(`gpu_model_runner.py:3109`) 前向(PagedAttention 读写自己分片 KV)；每层 NCCL all-reduce 合并；末 PP rank 跑 Sampler 出 token。
> 例：4 个 Worker 各算 1/4 注意力头，all-reduce 合并，Worker3 采样得 A 下个 token"界"、C 下个 token"。"，回传 EngineCore。

**④ DPCoordinator（仅 `--data-parallel-size>1`，1 个）** — 名 `VLLM_DP_Coordinator`(`coordinator.py:80`)，做负载均衡+波次协调。

> 进程数 ≈ `1 + DP×(1 EngineCore + TP×PP Worker) + (DP>1 ? 1 : 0)`。例 DP=2,TP=4 → 1+2×(1+4)+1=12 个进程。
> 离线 `LLM().generate()`：单进程同步 step 循环，无 ZMQ、无后台 handler。

### 进程启动调用栈（从 `vllm serve` 到各进程拉起）

三道 spawn 边界（★），每帧 `文件:行号`：

**① CLI → 前端进程：** `main`(cli/main.py:64) → `ServeSubcommand.cmd`(cli/serve.py:48，单 server 走 `uvloop.run(run_server)` :60) → `run_server`/`run_server_worker`(api_server.py:1312/1322) → `build_async_engine_client_from_engine_args`(:173) → `AsyncLLM.from_vllm_config`(:214) → `serve_http`(launcher.py:27，:71 起 uvicorn，仍在本进程)。

**② 前端 → ★spawn EngineCore：** `AsyncLLM.__init__`(async_llm.py:53) → `make_async_mp_client`(core_client.py:99) → `MPClient.__init__`(:444) → `launch_core_engines`(engine/utils.py:770) → **`CoreEngineProcManager.__init__`(utils.py:86)：`context.Process(target=run_engine_core,name="EngineCore_DP{i}")`(:119) + `proc.start()`(:150)** → [子进程] `run_engine_core`(core.py:882) → `EngineCoreProc(...)`(:927) → `run_busy_loop`(:929)。就绪同步=ZMQ handshake(`wait_for_engine_startup` utils.py:921 ↔ `_perform_handshakes` core.py:663)。

**③ EngineCore → ★spawn Worker：** `EngineCore.__init__`(core.py:82) → `executor_class(vllm_config)`(:106) → `Executor.get_class`→`MultiprocExecutor`(executor/abstract.py:63) → `_init_executor`(multiproc_executor.py:99) → **`make_worker_process`(:567)：`context.Process(target=worker_main,name="VllmWorker-{rank}")`(:593) + `proc.start()`(:600)** → [子进程] `worker_main`(:674) → `WorkerProc(...)`→`init_device`(:551)+`load_model`(:560) → `ready_writer.send(READY)`(:724)。就绪同步=Pipe READY(`wait_for_ready` :628)。

**④ DPCoordinator（仅 DP>1）：** 条件 `needs_dp_coordinator and dp_rank==0`(utils.py:822) → **`DPCoordinator.__init__`(coordinator.py:58)：`context.Process(target=DPCoordinatorProc.run_coordinator,name="VLLM_DP_Coordinator")`(:80) + `proc.start()`(:92)** → [子进程] `run_coordinator`(:131)。

> 三道边界都用 `multiprocessing` 的 `context.Process(...).start()`；全部就绪后前端 `serve_http` 才开始收请求。

---

## 4. 关键特性 ↔ 配置参数（含义/默认值/约束 + 举例 + 执行链路）

| 特性 | 参数 | 默认值 | 约束/定义 |
|---|---|---|---|
| **PagedAttention** | `block_size` | 平台定 | ∈{1,8,16,32,64,128,256}，CUDA≤32 `cache.py:43` |
| | `gpu_memory_utilization` | 0.9 | gt=0,le=1 `cache.py:50` |
| | `kv_cache_dtype` | auto | fp8/fp8_e4m3/fp8_e5m2 `cache.py:60` |
| **连续批处理** | `max_num_batched_tokens` | 2048(测试默认) | ge=1 `scheduler.py:50` |
| | `max_num_seqs` | 128 | ge=1 `scheduler.py:57` |
| **Chunked Prefill** | `enable_chunked_prefill` | True | enc-dec 强制关 `scheduler.py:78` |
| | `long_prefill_token_threshold` | 0(自动) | 自动=max_model_len×0.04 `scheduler.py:74` |
| **Prefix Cache** | `enable_prefix_caching` | True | `cache.py:77` |
| | `prefix_caching_hash_algo` | sha256 | sha256/xxhash… `cache.py:79` |
| **投机解码** | `method` | None(自动) | ngram/eagle/eagle3/medusa/mtp `speculative.py:67` |
| | `num_speculative_tokens` | None | gt=0 `speculative.py:61` |
| **量化** | `quantization` | None | awq/gptq/fp8/compressed-tensors… 28种 `model.py:189` |
| **并行** | `tensor_parallel_size` | 1 | `parallel.py:101` |
| | `pipeline_parallel_size` | 1 | world=PP×TP `parallel.py:99` |
| | `data_parallel_size` | 1 | 引出 Coordinator `parallel.py:105` |
| | `enable_expert_parallel` | False | MoE `parallel.py:137` |
| **CUDA Graph** | `enforce_eager` | False | True=纯eager `model.py:196` |
| | `cudagraph_mode` | FULL_AND_PIECEWISE | `compilation.py:474` |

**执行链路示例：**
- **PagedAttention**：`determine_available_memory`(gpu_worker.py:283 算块数)→`BlockPool.__init__`(block_pool.py:160)→`allocate_slots`(kv_cache_manager.py:206 建块表)→`FlashAttentionImpl.forward`(flash_attn.py:580)→`reshape_and_cache_flash`(665 写物理块)。
- **连续批处理/Chunked Prefill**：`Scheduler.schedule`(252)→RUNNING(283)→WAITING(463)，分块在 567/574/582→`SchedulerOutput`(762)。
- **Prefix Cache**：`hash_block_tokens`(kv_cache_utils.py:525)→`get_computed_blocks`(kv_cache_manager.py:164)→`find_longest_cache_hit`(single_type:393)→`cache_full_blocks`(block_pool.py:209)。
- **投机解码**：proposer 初始化(gpu_model_runner.py:434)→`propose_draft_token_ids`(3628)→`RejectionSampler`(2747, rejection_sampler.py:59 验证)。

举例见 HTML 维度4 各特性卡片。

---

## 5. 执行调用栈（在线 /v1/chat/completions 流式）

1. `create_chat_completion` `api_server.py:490`
2. `OpenAIServingChat.create_chat_completion` `serving_chat.py:224`（套模板 313）
3. `InputProcessor.process_inputs` `input_processor.py:446`（tokenize→EngineCoreRequest）
4. `AsyncLLM.generate` `async_llm.py:389`（建队列、启 handler、while yield 443）
5. `engine_core.add_request_async` `core_client.py:959`
6. ★跨进程 `input_socket.send_multipart` `core_client.py:927`（ZMQ→子进程）
7. [子进程] `EngineCore.step` `core.py:370`（schedule 381→execute 382→update 395）
8. [子进程] `GPUModelRunner.execute_model` `gpu_model_runner.py:3109`（前向→logits→采样）
9. ★回前端 `output_handler` `async_llm.py:498`（get_output_async 502）
10. `OutputProcessor.process_outputs` `output_processor.py:489`（detokenize 544→queue.put 566）
11. 回到 `generate` yield `async_llm.py:443`
12. `chat_completion_stream_generator` `serving_chat.py:608`→SSE 1285→`[DONE]` 1347
13. `StreamingResponse` `api_server.py:516`

离线对比：`LLM.generate`(llm.py:371)→`_run_engine`(1745, while step 1763)，同进程同步，无 ZMQ。

---

## 6. 代码详细分析（核心实现）

- **EngineCore busy loop** `core.py:948` — `_process_input_queue`(958)+`_process_engine_step`(985)；`step`(370) 三步 schedule/execute/update。IO 与计算分离，ZMQ 在独立线程。
- **Scheduler.schedule** `scheduler.py:252` — v1 取消 prefill/decode 之分，统一靠 `num_computed_tokens` 追赶；RUNNING(283) 用 continue 填空、KV 不够触发抢占(353)；WAITING(463) 查前缀缓存(518)、Chunked Prefill 截断(582)。
- **块哈希与前缀命中** `kv_cache_utils.py:525` 链式哈希→`find_longest_cache_hit`(single_type:393) 沿链查、首 miss 即停(427)。
- **GPUModelRunner.execute_model** `gpu_model_runner.py:3109` — `_prepare_inputs`(3180)→`_model_forward`(3291, KV 读写在 backend)→`compute_logits`(3327)→`_sample`(3415, sampler 2736 / rejection 2747)→`ModelRunnerOutput`(3507)。

---

## 7. 支持的任务与部署形态

vLLM 用两类 runner 覆盖全部任务：

- **generate runner**（采样出 token）：文本生成 `generate`、语音转写 `transcription`（`vllm/tasks.py:5`）。
- **pooling runner**（Pooler 出向量/分数，不采样）：Embedding `embed`、打分/重排 `score`(含 rerank)、分类 `classify`、token 级 `token_embed`/`token_classify`、插件 `plugin`（`tasks.py:8`）；另有 convert 改造头 `embed/classify/reward`（`config/model.py:78`）。

**部署命令（本版本用 `--runner` + `--convert`，`--task` 已移除，`config/model.py:113`）：**
```bash
vllm serve Qwen/Qwen2.5-7B-Instruct                       # 对话/生成 → /v1/chat/completions
vllm serve Qwen/Qwen3-Embedding-0.6B                      # 向量 → /v1/embeddings
vllm serve <model> --runner pooling --convert embed       # 显式改造成嵌入
vllm serve BAAI/bge-reranker-v2-m3 --runner pooling       # 重排/打分 → /rerank /v1/score
vllm serve <model> --runner pooling --convert classify    # 分类 → /classify
vllm serve <model> --runner pooling --convert reward      # 奖励模型
vllm serve openai/whisper-large-v3                         # 语音转写 → /v1/audio/transcriptions
```
默认 `auto` 按模型架构自动判定 runner/convert（`_get_runner_type` `config/model.py:505`），多数模型无需手动指定。

**endpoint → handler：** /v1/chat→OpenAIServingChat、/v1/completions→OpenAIServingCompletion、/v1/embeddings→OpenAIServingEmbedding(`pooling/embed/serving.py:603`)、/rerank·/score→ServingScores(`pooling/score/serving.py:48`，rerank=do_rerank)、/classify→ServingClassification(`pooling/classify/serving.py:178`)、/pooling→OpenAIServingPooling、/v1/audio/transcriptions→OpenAIServingTranscription。

**执行路径分叉：** 生成类构造 `SamplingParams` → `engine_client.generate()` → Sampler 出 token；池化类构造 `PoolingParams` → `engine_client.encode()` → Pooler（CLS/MEAN/LAST，`pooler/seqwise/methods.py`）出向量/分数。两路共用同一套调度器/KV/Worker，仅在出口分叉。pooling 类 handler 均继承 `OpenAIServing`（`serving_engine.py:228`）。

---

## 8. 推荐阅读顺序 & 踩坑

**阅读顺序**：`entrypoints/llm.py` → `v1/engine/core.py:step` → `v1/core/sched/scheduler.py` → `v1/core/block_pool.py` → `v1/worker/gpu_model_runner.py` → `v1/attention/backends/flash_attn.py` → `v1/engine/async_llm.py`。

**踩坑**：
1. 认准 `v1/`，别读旧版 `engine/`。
2. EngineCore 不做 GPU 计算，计算全在 Worker。
3. PagedAttention 物理读写在 attention backend 的 forward，不在 model_runner。
4. 默认值常被 `platforms/`/`EngineArgs` 运行时覆盖。
5. 调试逻辑用离线 `LLM`(单进程) 复现，避开多进程 ZMQ。
6. `num_computed_tokens` 是调度核心状态。
