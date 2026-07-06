# vLLM 学习笔记

本文件用于记录与 vLLM 源码相关的问答和学习笔记。每次会话以日期为章节标题，问题以 `### Q. ...` 组织。

---

## 会话 2026-07-02 · serve_http / init_app 调用链与事件循环、子进程分析

围绕 [vllm/entrypoints/api_server.py](vllm/entrypoints/api_server.py) 的 `run_server` → `serve_http` → `init_app` 主线，深入分析 asyncio 事件循环、uvicorn Server、watchdog、子进程创建等。

### Q1. `serve_http` 有 loop 吗？

**有，但不是自己创建的 loop**。它使用 `asyncio.get_running_loop()` 复用外层已经在运行的事件循环。

```python
loop = asyncio.get_running_loop()
watchdog_task = loop.create_task(watchdog_loop(server, app.state.engine_client))
server_task = loop.create_task(server.serve(sockets=[sock] if sock else None))
```

关键点：

| 方法 | 行为 |
|------|------|
| `asyncio.get_running_loop()` | **获取**当前正在运行的 loop（无则报错） |
| `asyncio.new_event_loop()` | **创建**新的 loop |

loop 在 `serve_http` 里的 3 个用途：
1. `loop.create_task(...)` 启动 watchdog + uvicorn server 两个并发任务
2. `loop.add_signal_handler(SIGINT/SIGTERM, ...)` 注册优雅关闭
3. 通过 `await server_task` 挂起，等待服务器结束

真正创建 loop 的是最外层的 `asyncio.run(run_server(args))` 或 `uvloop.run(...)`。

---

### Q2. `server = uvicorn.Server(config)` 会创建 running loop 吗？

**不会。** 这一行只是构造一个 `Server` 对象，**不会创建也不会启动任何事件循环**。

`uvicorn.Server.__init__` 只做：
- 保存 `config` 引用
- 初始化状态标志（`started=False`、`should_exit=False` 等）
- 创建 `ServerState`

真正开始跑 loop 的是外层 `uvloop.run(...) / asyncio.run(...)`；真正让 Server "上路" 的是 `loop.create_task(server.serve(...))`。

一句话：**`uvicorn.Server(config)` 是"造车"，`server.serve()` 才是"上路"，loop 是外层早就铺好的马路。**

---

### Q3. 从 `main` 看调用栈，为什么没看到创建 loop？

因为它被 `asyncio.run()` 隐藏了：

```python
if __name__ == "__main__":
    asyncio.run(run_server(args))    # ← 这里！
```

`asyncio.run(main)` 等价于：

```python
loop = asyncio.new_event_loop()          # ★ 创建 loop
asyncio.set_event_loop(loop)
try:
    return loop.run_until_complete(main) # ★ 启动 loop
finally:
    ...
    loop.close()                          # ★ 关闭 loop
```

调用栈：

```
main() → asyncio.run(run_server(args))
           │  (内部创建并启动 loop)
           ▼
         run_server(args)   ← 已经在 loop 里跑
           │
           ▼
         serve_http(...)
           │  loop = asyncio.get_running_loop()  ← 复用外层 loop
```

---

### Q4. `create_task` 之后会自动插入到"可运行列表"吗？

**是的，会立刻挂到 loop 的 ready queue（就绪队列），但不会立即执行。**

CPython 里 `Task.__init__` 里有：
```python
self._loop.call_soon(self.__step, context=self._context)
```

`call_soon` 的语义是"下一次 loop 有空时马上调用"，所以 `create_task` 一返回，Task 就已经排队了。

但是 —— **asyncio 是协作式**：只有当前协程遇到 `await` 让出控制权，loop 才有机会驱动 ready queue 里的其他 Task。

对比表：

| API | 是否立刻执行 | 说明 |
|-----|-------------|------|
| `coro()` | ❌ 不执行 | 只创建 coroutine 对象 |
| `await coro()` | ✅ 立即执行 | 同步驱动 |
| **`loop.create_task(coro())`** | ⏳ 排队但不立即执行 | 塞进 ready queue，等下次调度 |
| `asyncio.ensure_future(coro())` | ⏳ 同上 | 等价于 `create_task`（在 running loop 里） |
| `loop.call_soon(fn)` | ⏳ 下个 tick 执行 | 普通 callback |
| `loop.call_later(t, fn)` | ⏳ 延迟执行 | 塞进 scheduled heap |

---

### Q5. `watchdog_loop` 做什么事？

**每 5 秒检查一次 vLLM 引擎是否 errored，若引擎已死就把 uvicorn 标记为 should_exit，触发优雅关服。**

```python
async def watchdog_loop(server: uvicorn.Server, engine: EngineClient):
    VLLM_WATCHDOG_TIME_S = 5.0
    while True:
        await asyncio.sleep(VLLM_WATCHDOG_TIME_S)
        terminate_if_errored(server, engine)

def terminate_if_errored(server, engine):
    engine_errored = engine.errored and not engine.is_running
    if not envs.VLLM_KEEP_ALIVE_ON_ENGINE_DEATH and engine_errored:
        server.should_exit = True
```

**为什么需要它？** 关键在于 `StreamingResponse` 生成器里的异常无法冒泡：

```
客户端 ──► POST /v1/chat/completions (stream=true)
       ◄── HTTP 200 OK  ← ★ 响应头已发出，之后不能再改成 500
       ◄── data: {...}
       ◄── data: {...}
                        ← 引擎在这里挂了
```

FastAPI 的 `exception_handler` 抓不到，只能靠 watchdog 定期巡逻。

vLLM 里 3 条错误检测防线：

| 场景 | 触发路径 |
|------|---------|
| 普通请求处理时抛异常 | FastAPI exception_handler → `runtime_exception_handler` → `terminate_if_errored` |
| **StreamingResponse 内部异常** | **watchdog_loop 每 5s 巡检 → `terminate_if_errored`** |
| 用户按 Ctrl+C | `signal_handler` → `server_task.cancel()` |

---

### Q6. `await server_task` 什么情况下会执行结束？结束后是不是整个进程就结束了？

#### 结束场景（4 种）

| 场景 | 触发 | 走哪个分支 |
|------|------|----------|
| **A. 正常退出** | `server.should_exit = True` → `main_loop` 跳出 → `serve()` 返回 | `try` 分支，返回 `dummy_shutdown()` |
| **B. 收到信号** | SIGINT/SIGTERM → `signal_handler()` → `server_task.cancel()` | `except CancelledError`，返回 `server.shutdown()` |
| **C. 外部 cancel** | 其它代码调用 `server_task.cancel()` | 同上 |
| **D. 内部异常** | `server.serve()` 抛未捕获异常 | 冒泡出 `serve_http`，走 `finally` 后向上抛 |

#### `await server_task` 结束 ≠ 进程结束

只是 uvicorn 主循环停了，之后还有一系列清理：

```
T=0    should_exit=True 或 signal_handler 触发
T=1    server.serve() 协程 return / 抛 CancelledError
T=1+   ★ await server_task 结束（此刻进程还在跑！）
       finally: watchdog_task.cancel()
T=2    离开 async with build_async_engine_client → __aexit__
       ├─ engine_client.close()  ← 关闭 IPC
       ├─ 终止 EngineCore 子进程
       ├─ 终止 workers（MP 模式下的子进程）
       └─ 释放 GPU 显存
T=3    await shutdown_task → uvicorn 收尾
T=4    sock.close()
T=5    run_server 返回 → uvloop.run 关闭 event loop
T=6    ★ Python 解释器退出（当且仅当没有非 daemon 线程/子进程还在跑）
```

3 个"结束"的区别：

| "结束" | 位置 | 影响 |
|--------|------|------|
| **`await server_task` 结束** | `serve_http` 内 | 只是 uvicorn 主循环停了，进程仍活 |
| **`serve_http` 返回** | `run_server` 内 | 后面还要清理 engine + shutdown_task + sock |
| **`uvloop.run(...)` 返回** | `main` | 事件循环关闭；无残留时**进程才真正退出** |

一句话：**`await server_task` 结束 = "HTTP 服务停了" ≠ "进程结束"。**

---

### Q7. `init_app` 有没有创建子进程？给出调用栈

**有！** 至少会 fork/spawn 出 1 个 `EngineCore` 后台进程；DP 场景下还会有 Coordinator；EngineCore 内部还会再拉起 model workers。

#### 完整调用栈

```
init_app (api_server.py: 105)
  └─ AsyncLLMEngine.from_engine_args(engine_args, ...)
     [注：AsyncLLMEngine = AsyncLLM，见 vllm/engine/async_llm_engine.py]
       │
       └─ AsyncLLM.from_engine_args()  (vllm/v1/engine/async_llm.py)
            │
            └─ cls(vllm_config=..., executor_class=..., ...)
                 │
                 └─ AsyncLLM.__init__()
                      │
                      └─ EngineCoreClient.make_async_mp_client(...)
                           │
                           └─ AsyncMPClient / DPAsyncMPClient / DPLBAsyncMPClient
                                │
                                └─ MPClient.__init__()  (vllm/v1/engine/core_client.py)
                                     │
                                     └─ launch_core_engines(...)
                                          │  (vllm/v1/engine/utils.py)
                                          │
                                          ├─ [DP && rank0] DPCoordinator(...)  ← ★ 子进程
                                          ├─ [Ray] CoreEngineActorManager(...) ← ★ Ray actors
                                          └─ [默认] CoreEngineProcManager(...)
                                                 │
                                                 └─ CoreEngineProcManager.__init__()
                                                      │
                                                      ├─ context = get_mp_context()
                                                      ├─ for i in range(local_engine_count):
                                                      │      context.Process(
                                                      │          target=EngineCoreProc.run_engine_core,
                                                      │          name=f"EngineCore_DP{i}",
                                                      │          kwargs={...},
                                                      │      )
                                                      │
                                                      └─ proc.start()  ← ★★★ fork/spawn 出子进程
```

#### 真正"创建子进程"的两行

在 [utils.py](vllm/v1/engine/utils.py) 的 `CoreEngineProcManager.__init__`：

```python
self.processes.append(
    context.Process(                                # ← 只是构造 Process 对象
        target=target_fn,                           # target_fn = EngineCoreProc.run_engine_core
        name=f"EngineCore_DP{global_index}",
        kwargs=common_kwargs | {...},
    )
)
...
proc.start()                                        # ← ★ 才是真正 fork/spawn
```

#### 可能创建的子进程种类

| 子进程类型 | 触发条件 | 数量 |
|-----------|---------|------|
| **EngineCore** | 默认（非 Ray）总有 | 每个本地 DP rank 一个（`local_engine_count`） |
| **DP Coordinator** | `data_parallel_size > 1` 且 `dp_rank == 0` | 1 个 |
| **Ray Actor** | `data_parallel_backend == "ray"` | 每个 DP rank 一个 |
| **Model Worker**（间接） | EngineCore 内部的 `MultiprocExecutor` 拉起 | 每个 TP/PP rank 一个 |

对于 demo 版的 `api_server.py`（单机、非 DP、非 Ray）：至少 fork 出 **1 个 EngineCore + N 个 Model Workers**（N=TP×PP 大小）。

#### 验证

```bash
ps -ef | grep -E "python|EngineCore" | grep -v grep
pstree -p <api_server_pid>
```

预期看到：

```
python api_server.py (pid=1234)
├── python EngineCore_DP0 (pid=1235)
│   ├── python worker0 (pid=1240)
│   └── python worker1 (pid=1241)
```

---

## 关键文件索引

| 文件 | 作用 |
|------|------|
| [vllm/entrypoints/api_server.py](vllm/entrypoints/api_server.py) | Demo 版 API server 入口（`run_server` / `init_app`） |
| [vllm/entrypoints/openai/api_server.py](vllm/entrypoints/openai/api_server.py) | 生产版 OpenAI 兼容 API server |
| [vllm/entrypoints/launcher.py](vllm/entrypoints/launcher.py) | `serve_http` / `watchdog_loop` / `terminate_if_errored` |
| [vllm/engine/async_llm_engine.py](vllm/engine/async_llm_engine.py) | 只有一行：`AsyncLLMEngine = AsyncLLM` |
| [vllm/v1/engine/async_llm.py](vllm/v1/engine/async_llm.py) | v1 的 `AsyncLLM` 主类 |
| [vllm/v1/engine/core_client.py](vllm/v1/engine/core_client.py) | `MPClient` / `AsyncMPClient` / `make_async_mp_client` |
| [vllm/v1/engine/utils.py](vllm/v1/engine/utils.py) | `launch_core_engines` / `CoreEngineProcManager`（真正 fork 子进程） |
| [vllm/v1/engine/core.py](vllm/v1/engine/core.py) | `EngineCoreProc.run_engine_core`（子进程 target 函数） |

