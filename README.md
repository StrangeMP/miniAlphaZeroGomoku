# MiniAlphaZeroGomoku (`trtnet`)

A C++23 parallel **Monte Carlo Tree Search (MCTS)** engine for **15×15 Renju/Gomoku** (five-in-a-row with forbidden-move rules for Black), pairing a lock-free search tree with an asynchronous, triple-buffered TensorRT inference pipeline.

> Originally built for the **2025 National Collegiate Computer Game Contest** (**National Champion**, Gomoku AI Division). The `trtnet` branch re-architects the search and inference runtime around a TensorRT C++ backend as a low-latency C++23 systems project *(the original contest version is tagged at [`contest-2025`](https://github.com/StrangeMP/miniAlphaZeroGomoku/tree/contest-2025))*.

---

## Highlights

- **Lock-free tree search:** zero mutexes during tree descent; packed 64-bit atomics verified lock-free at compile time (`is_always_lock_free`).
- **~8× smaller leaf nodes:** lazy child-slot allocation shrunk unexpanded leaves from `~10 KB → 1.16 KB`, cutting exclusive child-construction time by **9.8×** (`15.05 → 1.54 ms`, 4 threads, `B=8`).
- **Measurement-driven throughput:** **24.6×** speedup from GPU batching (`B=1 → 32`) plus **+17.6%** from dual-stream async pipelining (**28.9×** total vs. `B=1`), while profiling proved **1 worker thread** is optimal on a single RTX 4090.

---

## Architecture

CPU tree search is decoupled from GPU inference so worker threads never call CUDA APIs or stall waiting for a single board evaluation. Workers encode board features directly into pinned host staging buffers (**zero-copy on the host side** — no intermediate CPU copy before PCIe transfer), while a dedicated inference thread overlaps GPU work (`H2D → TensorRT → D2H`) for batch N+1 with synchronization and tree backups for batch N.

Here, **`B`** is `max_batch_size` (the maximum number of leaf positions evaluated per GPU batch).

```text
[Search Worker 0] ─┐
[Search Worker 1] ─┼─► Pre-descent RAII backpressure (in_flight <= 2 * B)
[Search Worker W] ─┘         │
                             ▼  Epoch-tagged CAS slot claim + direct host encode
                     [BatchBuffer[3]]  (3× cacheable pinned host buffers, cudaMallocHost)
                             │
                             ▼  Seal active buffer & swap epoch (in-process commit protocol)
                    [Inference Thread]
                      ├── Stream 0 / Context 0: H2D ─► enqueueV3 ─► D2H ─► Event 0
                      ├── Stream 1 / Context 1: H2D ─► enqueueV3 ─► D2H ─► Event 1
                      └── cudaEventSynchronize(prev) ─► Inline tree backup callbacks
```

### Core Systems & Concurrency Design

- **Lock-Free MCTS Core ([src/mcts.cpp](src/mcts.cpp))**
  - **Zero-mutex descent:** two packed 64-bit atomics stored inline per node (`BackupFactors` for expansion state + virtual-loss collisions; `Metrics` for visit count + value sum) are guarded by `static_assert(std::atomic<T>::is_always_lock_free)`. States transition `UNEXPANDED → EXPANDING → EXPANDED / END_NODE`.
  - **Lazy compact child storage:** child pointers live in a lazily allocated `ChildSlots` array (`std::array<std::atomic<Node*>, 225>`, 1.8 KB) created only when a node first expands. Threads claim an uninitialized slot by CAS-ing `nullptr` to a sentinel pointer (`reinterpret_cast<Node*>(1)`), initialize the child, then publish the real pointer. Unexpanded leaves stay **1.16 KB** (down from `~10 KB`).
  - **Minimal tree memory ordering:** `stats.metrics` (visit/value updates) and `simulations_started` use `relaxed` atomics. Stronger ordering is restricted to three publication edges:
    1. `Node::children` (`release → acquire`): publishes a newly allocated `ChildSlots` table.
    2. `ChildSlots::arr[idx]` (`release → acquire`): publishes a constructed child `Node` after the sentinel CAS.
    3. `NodeStats::backup_factors` (`release`/`acq_rel → acquire`): publishes `network_result` (`policy`/`value`) on the `EXPANDING → EXPANDED` transition and synchronizes prior collision increments (`release → acq_rel`) into the callback.
  - **Persistent worker pool & local boards:** workers maintain a thread-local `Board` during descent (no per-node board copies) and synchronize across moves via C++23 `std::barrier` and `std::jthread`.

- **Triple-Buffered Async Inference Pipeline ([src/network.cpp](src/network.cpp))**
  - **3 host buffers × 2 GPU runners:** three cacheable `cudaMallocHost` staging buffers feed two independent `TensorRTRunner`s (each with its own non-blocking CUDA stream, `cudaEventDisableTiming` event, device buffers, and TensorRT execution context). Cacheable host memory is used instead of write-combined memory because CPU workers and completion callbacks both read and write buffer fields.
  - **ABA-free epoch-tagged slot claiming:** each buffer packs `[32-bit epoch | SEALED_BIT | 31-bit claimed slot count]` into a single 64-bit atomic `state`. Finished buffers stay sealed until the inference thread reopens them for a new epoch, preventing preempted workers from mutating recycled buffers.
  - **Minimal inference-pipeline memory ordering (3 `release → acquire` edges in `network.cpp`):** separate from the tree edges above, hot-path atomics in `InferEngine` are `relaxed` except for three edges protecting published data:
    1. `active_epoch` (inference thread → workers): publishes a freshly reopened buffer.
    2. `committed` (workers → inference thread): publishes encoded inputs and node pointers after slot reservation.
    3. `in_flight` on `drain()` (inference thread → main thread): ensures all backup callbacks finish before root mutation or tree teardown.
  - **Direct host encoding & pre-filled invariants:** neural-network input channels (feature planes) that never change during a game are initialized once per buffer, shrinking per-leaf `memset` from **19.8 KB → 3.6 KB**.
  - **Pre-descent backpressure (`PermitGuard`):** workers acquire an `in_flight` permit (`≤ 2 * B`) *before* descending the tree. Blocked workers therefore wait outside the tree instead of stalling mid-descent with virtual loss applied to `EXPANDING` leaves across GPU batches.
  - **Isolated sync path:** synchronous single-position evaluation runs through a separate `SyncRunner`, keeping the async batch buffer layout plain and the completion loop branchless.

---

## Benchmarks & Profiling

Evaluated with a 28-block, 512-channel Renju network (from [KataGomo](https://github.com/hzyhhzy/KataGomo), a KataGo fork for Gomoku/Renju), built with **TensorRT 10.14.1** in FP16 with explicit FP32 pooling reductions preserved.

### 1. Throughput & Worker Scaling (RTX 4090)

**Setup:** 1× NVIDIA GeForce RTX 4090, GCC 15.3.0, `max_batch_size: 32`, `1,000` measured simulations after `100` warmup simulations.

| Mode / Threads | Wall Time (ms) | Throughput (sims/s) | Avg Batch | `EXPANDING` Collisions* | Buffer Swap Wait (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sync `B=1` baseline (`trtexec`†) | — | 191.5 | 1.00 | — | — |
| Standalone single-stream `B=32` (`trtexec`†, `OPT=32`) | — | 4,711.8 | 32.00 | — | — |
| **Async pipelined — 1 thread** | **180.48** | **5,540.9** | **31.25** | **0 (0.00%)** | **0.005** |
| Async pipelined — 2 threads | 180.10 | 5,552.3 | 31.25 | 81 (3.84%) | 0.024 |
| Async pipelined — 4 threads | 178.05 | 5,616.4 | 31.25 | 332 (13.17%) | 19.667 |
| Async pipelined — 8 threads | 177.17 | 5,644.3 | 31.25 | 755 (23.43%) | 39.209 |
| Async pipelined — 12 threads | 175.82 | 5,687.5 | 31.25 | 1,109 (28.85%) | 65.213 |

*\*`EXPANDING` collisions count how many times a thread hit a leaf already being expanded by another thread; the percentage is `collisions / total_descents` (which exceeds `1,000` under multi-threading due to retries).*
*†Measured via direct standalone `trtexec` (TensorRT's CLI benchmark tool) runs without running the MCTS search engine or C++ inference pipeline.*

**Key takeaways:**
- **Batching vs. pipelining breakdown:** going from `B=1` to standalone `B=32` accounts for **24.6×** (`191.5 → 4,711.8 sims/s`; 1 evaluated position = 1 sim). On top of that, dual-stream async pipelining adds **+17.6% (1.18×)** (`4,711.8 → 5,540.9 sims/s`, `6.79 → ~5.64 ms/batch` average) by overlapping batch dispatch, GPU execution, and inline backups — **28.9×** total over `B=1`.
- **Why 1 thread wins on a single RTX 4090:** lock-free multi-threading is built to scale when inference is cheaper (smaller networks, multi-GPU, or CPU-bound search). Here, 1 CPU worker completes `1,000` descents + encodings in **12.76 ms** (`12.8 µs/sim`), ~14× faster than GPU inference (`~180 µs/sim`). Using **1 worker** captures **97.4%** of 12-worker throughput with **0.00%** collisions and **0.005 ms** buffer-swap wait.
- **Note on batch average:** `1,000` simulations yield `31` full batches of `32` plus `1` tail batch of `8` (`1,000 / 32 = 31.25`).

### 2. CPU Hot-Path Optimization Impact

Isolated CPU-stage timings and contention metrics comparing **before** (initial async prototype: ~10 KB eager `Node`, post-descent backpressure, full 19.8 KB per-leaf input zero-fill) vs. **after** (lazy `ChildSlots` + inline stats, pre-descent `PermitGuard`, pre-initialized invariant input planes), diagnosed from Nsight Systems traces and thread-local counters (`4` threads, `1,000` simulations, `B=8`, measured on a local GTX 1660):

| Metric (1,000 sims) | Before | After | Improvement |
| --- | ---: | ---: | ---: |
| Leaf `Node` memory footprint | ~10 KB | **1.16 KB** | **~8× smaller** |
| `child construction` (exclusive) | 15.05 ms | **1.54 ms** | **9.8× faster** |
| `select_child` | 4.61 ms | **2.42 ms** | **1.9× faster** |
| `input encoding` | 3.58 ms | **1.56 ms** | **2.3× faster** |
| `EXPANDING` collisions | 113 (5.16%) | **54 (2.59%)** | **~2× fewer** |

*Note: the tables above report single `1,000`-simulation runs (`~180 ms` on RTX 4090) without multi-run variance, and the before/after table reports isolated CPU-stage timings rather than RTX 4090 end-to-end throughput.*

---

## Known Trade-off

- **Per-node heap allocation:** `Node` and `ChildSlots` use `std::make_unique` rather than a memory pool or arena allocator. A pool allocator could cut CPU allocation overhead further, but on a single GPU that cost is already masked by inference latency (`12.8 µs/sim` CPU vs. `~180 µs/sim` GPU).

---

## Repository Structure

```text
├── include/
│   ├── mcts.hpp              # MCTSAgent public interface (pointer-to-implementation)
│   ├── network.hpp           # InferEngine & NetworkAgent interfaces
│   ├── config.hpp            # Compile-time constants & YAML runtime config
│   ├── forbid.hpp            # Renju forbidden-move checker
│   ├── mcts_profiler.hpp     # Gated thread-local counters & Nsight (NVTX) scopes
│   ├── agent.hpp             # Polymorphic Agent interface (MCTS / Network / Human)
│   ├── GameManager.hpp       # Terminal arena & Renju swap-opening protocol
│   └── fkYAML/node.hpp       # Vendored header-only YAML parser (v0.5.0)
├── src/
│   ├── mcts.cpp              # Lock-free MCTS tree, ChildSlots, worker pool
│   ├── network.cpp           # Triple-buffered InferEngine, TensorRTRunner, SyncRunner
│   ├── config.cpp            # config.yaml loader & validator
│   ├── forbid.cpp            # Bitboard Renju forbidden-move rules
│   ├── GameManager.cpp       # Agent arena & ANSI console board renderer
│   ├── main.cpp              # Arena executable entry point
│   └── profile_mcts.cpp      # Warmed MCTS benchmark & Nsight capture harness
├── python/                   # KataGomo .bin → .pt → .onnx → TensorRT .trt pipeline
├── scripts/                  # Profiling runners (profile_mcts.sh / profile_mcts.ps1)
├── config.yaml               # Runtime settings (no rebuild required)
└── CMakeLists.txt            # Cross-platform C++23 / CUDA / TensorRT build
```

---

## Getting Started

### Prerequisites

- **C++23 compiler:** GCC 13+, Clang 17+, or MSVC (Visual Studio 2022/2026)
- **CMake 3.18+** (Ninja recommended)
- **CUDA Toolkit** (12.x / 13.x) & **TensorRT 10.x** (C++ SDK)

### 1. Build the TensorRT Engine

Serialized TensorRT engines (`.trt`) are tied to your GPU architecture and TensorRT version, so they are not checked into the repo. Follow [python/README.md](python/README.md) to convert the model weights (`.bin → .pt → .onnx → .trt`), then set `inference.engine_path` in [config.yaml](config.yaml).

### 2. Build the C++ Project

**Linux (GCC / Clang):**
```bash
export TENSORRT_ROOT=/path/to/TensorRT   # optional if installed system-wide
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --target main -j "$(nproc)"
```

**Windows (MSVC + Ninja, from Visual Studio Developer PowerShell):**
```powershell
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --target main
```

### 3. Configure & Run

Edit [config.yaml](config.yaml) to tune batch size, thread count, and simulation budget without rebuilding. On 1× RTX 4090, recommended settings are `max_batch_size: 32`, `batch_timeout_us: 500`, and `thread_count: 1`.

```bash
# Linux
LD_LIBRARY_PATH="${TENSORRT_ROOT}/lib:${LD_LIBRARY_PATH:-}" ./build-release/main

# Windows
.\build-release\main.exe
```

### 4. Profiling

```bash
# Linux — thread-count counter sweep / Nsight Systems trace
./scripts/profile_mcts.sh --mode Counters --sims 1000 --warmup-sims 100
./scripts/profile_mcts.sh --mode Nsys --threads 1 --sims 1000 --warmup-sims 100
```

```powershell
# Windows
.\scripts\profile_mcts.ps1 -Mode Counters -Sims 1000 -WarmupSims 100
.\scripts\profile_mcts.ps1 -Mode Nsys -Threads 1 -Sims 1000 -WarmupSims 100
```

---

## License

MIT — see [LICENSE](LICENSE).
