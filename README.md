# LLM Engine

A from-scratch LLM inference engine in C++20, with no ML libraries. It runs Llama-architecture models
(TinyLlama 1.1B, TinyStories 15M) on CPU, and its output matches the Hugging Face reference
implementation token for token.

<!-- Demo GIF goes here -->

## Results

Apple M4 Pro (8 performance + 4 efficiency cores), fp32 weights, greedy decoding.
Median of 3 runs; the timer starts after the first token, as in llama2.c.

| Engine | TinyLlama 1.1B (tok/s) | stories15M (tok/s) |
|---|---|---|
| **This engine** (12 threads) | **21.1** | **1,014** |
| llama2.c `runfast` (1 thread, fast-math) | 10.1 | 650 |
| llama2.c `runomp` (OpenMP, fast-math) | 23.3 (8 threads) | 334 (12 threads) |

- **TinyLlama:** 90% of multithreaded llama2.c, without `-ffast-math`, so results stay exact.
- **stories15M:** 3× multithreaded llama2.c, thanks to adaptive threading for small matrices.
- **18× faster than my first version** (1.17 → 21.1 tok/s on TinyLlama).

## How I made it fast

| Step | Change | TinyLlama | stories15M |
|---|---|---|---|
| 0 | Plain loops, 1 thread | 1.17 | 182.5 |
| 1 | 8 independent accumulators in `matmul`, 1 thread | 6.46 | 617.5 |
| 2 | Thread pool, one equal slice per thread (8 threads) | 21.9 | 480 |
| 3 | Dynamic chunks + small-matmul threshold (12 threads) | **21.1** | **1,014** |

*Step 0 was timed including the first token; the other steps start the timer after it.*

**1. Breaking the dependency chain (5.3×).** The first `matmul` added into a single running sum,
so every addition waited for the previous one. Turning on `-ffast-math` made it 6.4× faster
instantly, which showed the loop was waiting on that chain, not on memory or arithmetic.
Floating-point addition isn't associative, so the compiler won't reorder it unless allowed. Instead
of fast-math, I split the sum into 8 independent accumulators myself. The CPU works on all 8 in
parallel and the compiler can use NEON SIMD, while results stay exact.

**2. A thread pool (3.4× on 8 cores).** Each output row of a matmul is independent, so rows are split
across threads. Workers are created once and sleep on a condition variable; each `parallel_for`
wakes them with a generation counter. One TinyLlama token makes 155 matmul calls, so creating threads
per call wasn't an option. Scaling flattens after about 4 threads: at ~21 tok/s the engine reads
~90 GB/s of weights, so it's limited by memory bandwidth, not compute.

**3. Fast cores vs slow cores.** With equal slices, 12 threads was *slower* than 8: the 8 performance
cores finished and waited for the 4 efficiency cores. Switching to chunks claimed from an atomic counter
lets fast cores take more work. Chunk size mattered:

| Chunking | TinyLlama, 8 threads | TinyLlama, 12 threads |
|---|---|---|
| One equal slice per thread | 21.9 | 18.7 |
| 16-row chunks | 17.2 | 17.4 |
| ~4 chunks per thread | 20.4 | **21.1** |

16-row chunks balanced the cores but broke memory reads into small pieces. About 4 chunks per thread
keeps reads sequential and still balances the cores.

**4. Don't thread tiny work.** stories15M got *slower* with more threads (585 → 349 tok/s), because
waking 12 threads costs more than multiplying a 288×288 matrix. Matmuls under ~262K weights now run on
one thread; the large output layer still uses all cores. Result: 349 → 1,014 tok/s.

## Correctness

- Greedy output matches **llama2.c** word for word on stories15M, and the **Hugging Face reference**
  word for word on TinyLlama 1.1B (including grouped-query attention).
- Unit tests for every kernel, plus a test that threaded and single-threaded `matmul` agree **bit for bit**.
- **ThreadSanitizer: no data races** (built with Homebrew LLVM 23; Apple's bundled TSan crashes at startup
  on this macOS version even on an empty program).

## How it works

| File | What it does |
|---|---|
| `src/model.cpp` | Memory-maps the weights (`mmap`, no copying) and runs the transformer: RMSNorm, attention with RoPE and a KV cache, SwiGLU MLP |
| `src/kernels.cpp` | `matmul`, `rmsnorm`, `softmax`, `rope`, `silu` |
| `src/thread_pool.cpp` | Persistent worker threads, dynamic chunk scheduling |
| `src/tokenizer.cpp` | Byte-pair-encoding tokenizer (encode and decode) |
| `src/sampler.cpp` | Greedy, temperature and top-p sampling |
| `tools/export_hf.py` | Converts a Hugging Face Llama model to this engine's format |
| `tools/reference.py` | Ground-truth output from Hugging Face, for checking correctness |
| `tools/bench.sh` | Benchmark script |

## Build and run

```bash
cmake -S . -B build && cmake --build build
./build/test_kernels

mkdir -p models
curl -L -o models/stories15M.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
curl -L -o models/tokenizer.bin  https://github.com/karpathy/llama2.c/raw/master/tokenizer.bin

# usage: infer <model.bin> [prompt] [steps] [temperature] [threads]
./build/infer models/stories15M.bin "Once upon a time" 200 0.8
```

TinyLlama 1.1B (needs Python with `torch` and `transformers`):
```bash
python tools/export_hf.py TinyLlama/TinyLlama-1.1B-Chat-v1.0 models/tinyllama.bin
./build/infer models/tinyllama.bin "The capital of France is" 128 0
```

## Next steps

- **NEON intrinsics.** Hand-written SIMD instead of relying on the compiler; this would close most of
  the single-thread gap to llama2.c (6.5 vs 10.1 tok/s).
- **int8 quantisation.** Generation is memory-bound, and int8 weights are 4× smaller, so this targets the
  current limit directly.
- **Batched prompt processing.** Run all prompt tokens at once, turning matrix × vector into matrix × matrix.

## Acknowledgements

The weight format and the stories15M model come from Andrej Karpathy's
[llama2.c](https://github.com/karpathy/llama2.c), which I used as a correctness reference.