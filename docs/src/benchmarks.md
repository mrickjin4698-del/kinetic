# Benchmarks

Speed claims are only useful if you can check them on your own machine. This
page describes how Kinetic is measured against llama.cpp, how to repeat it,
and the results on our reference machines.

## Method

- **Same file, same threads.** Both engines run the same GGUF file. On the
  CPU both get the same thread count; on the GPU both run the whole model on
  the device.
- **The llama-bench tests.** `pp512` processes a 512-token prompt and
  `tg128` generates 128 tokens. `kinetic bench` runs the same two tests as
  `llama-bench`, with speculative decoding off, so every generated token
  costs one pass over the weights on both sides. Each number is the best of
  the repetitions.
- **An editing request.** Real use often repeats text: an assistant
  rewriting code, quoting a document, filling a template. The edit test sends
  one greedy chat request that renames a variable in a short Python file and
  asks for the whole file back, to `kinetic serve` and to `llama-server` with
  llama.cpp's own speculative decoding on: the script below passes
  `--spec-type ngram-mod` unless told `draft-mtp` for models with a
  prediction block, and `kinetic bench --compare` picks `draft-mtp` for
  those and `ngram-simple` for the rest. Speed is generated tokens
  over the time from the first to the last token, measured on the client the
  same way for both. Both answers are greedy, so they should be identical;
  the script reports whether they are.
- **First and repeated edits.** `kinetic bench` runs its own edit test
  twice per repetition: on a fresh engine (`edit256-first`, the first time
  a request is seen) and again on the same engine (`edit256-repeated`, as
  when a request is regenerated), where Kinetic also drafts from the answer
  it gave before. Each repetition starts a fresh engine, so a first edit
  never replays an earlier run. In `--json` they are
  `first_edit_tokens_per_second` and `edit_tokens_per_second`. llama.cpp's
  speculative decoding drafts from the request alone, so it has one edit
  number for both.
- **Exactness is checked, not assumed.** `kinetic bench` fails if the
  drafted output of either edit differs from plain decoding.
- **A quiet machine.** No other programs using the CPU or the GPU, laptops
  on mains power with the performance power plan, best of three runs.

## Reproduce it

You need a llama.cpp build with `llama-bench` and `llama-server` and a
model file. On the CPU, one script runs everything and prints a markdown
table:

```sh
python scripts/bench_vs_llamacpp.py model.gguf --llama-dir path/to/llama.cpp/bin -t 6
```

| Option | Meaning |
|---|---|
| `--llama-dir` | folder with `llama-bench` and `llama-server` |
| `--kinetic` | the `kinetic` binary [default: `kinetic` on `PATH`] |
| `-t`, `--threads` | CPU threads for both [default: half the logical CPUs] |
| `-r`, `--repetitions` | runs of each plain test [default: 3] |
| `--max-tokens` | limit for the edit answer [default: 512] |
| `--llama-spec` | `llama-server --spec-type` [default: `ngram-mod`]; use `draft-mtp` for models with an MTP block |
| `--skip-edit` | only the two plain tests |

The script hides the GPUs from llama.cpp and passes `--device cpu` to
Kinetic, starts one server at a time on 127.0.0.1 and stops it afterwards.

On the GPU, run the two tools by hand:

```sh
kinetic bench model.gguf --device cuda -r 3
llama-bench -m model.gguf -p 512 -n 128 -r 3 -ngl 99 -fa on
```

## Local Vulkan comparison

Windows, RTX 5070 Ti Laptop GPU, NVIDIA driver 610.88, and eight CPU
threads. Both engines used the same GGUF for each comparison and placed
all model layers on the Vulkan device. Each result is the best of five
measured runs after a warm-up, in tokens per second. The generation tests
run one token at a time from an empty context. The Kinetic values for
`tg128` are from the run that measured `pp512`.

| Model | Test | Kinetic `916f71a` | Optimized Kinetic | llama.cpp Vulkan `b12858` |
|---|---|---:|---:|---:|
| Qwen3.5 4B Q8_0 | pp512 | 3,452.0 | 3,803.2 | 4,787.8 |
| | pp2048 | 3,052.2 | 3,356.5 | 4,041.1 |
| | tg128 | 83.3 | 83.0 | 79.0 |
| Qwen3.5 9B Q4_K_M | pp512 | 1,570.6 | 1,827.9 | 2,662.0 |
| | pp2048 | 1,495.0 | 1,781.9 | 2,106.8 |
| | tg128 | 71.6 | 73.3 | 62.1 |

Prefill throughput improved by 10% on Q8_0 and 16–19% on Q4_K_M. The
remaining prefill gap ranges from 15% to 31% in these workloads.

Build this version of `vulkan_bench.rs` in each Kinetic checkout to use
the same warm-up and prompt lengths. The example measures prefill before
any prompt cache is applied. Use the example's device index and the
matching device name from `llama-bench --list-devices`.

```powershell
$env:RAYON_NUM_THREADS = '8'
cargo build --locked --release -p kinetic-models --features vulkan --example vulkan_bench
.\target\release\examples\vulkan_bench.exe $model 0 512 5
.\target\release\examples\vulkan_bench.exe $model 0 2048 5
llama-bench -m $model -dev Vulkan1 -ngl 99 -t 8 -b 512 -ub 512 -fa on -p 512,2048 -n 128 -r 5 -o json
```

## Results

Kinetic 0.1.0 against llama.cpp build b12001, tokens per second, higher is
better. Measured on a laptop with a Ryzen 5 6600H (6 cores, DDR5) and an RTX
3060 Laptop GPU (6 GB).

| Model | Device | Test | llama.cpp | Kinetic |
|---|---|---|---:|---:|
| Qwen3.5 4B Q4_K_M | RTX 3060 Laptop | pp512 | TBD | TBD |
| Qwen3.5 4B Q4_K_M | RTX 3060 Laptop | tg128 | TBD | TBD |
| Qwen3.5 4B Q4_K_M | RTX 3060 Laptop | edit | TBD | TBD |
| Qwen3.5 4B Q4_K_M | Ryzen 5 6600H, 6 threads | pp512 | TBD | TBD |
| Qwen3.5 4B Q4_K_M | Ryzen 5 6600H, 6 threads | tg128 | TBD | TBD |
| Qwen3.5 4B Q4_K_M | Ryzen 5 6600H, 6 threads | edit | TBD | TBD |
| LFM3 1.7B Q4_K_M | RTX 3060 Laptop | pp512 | TBD | TBD |
| LFM3 1.7B Q4_K_M | RTX 3060 Laptop | tg128 | TBD | TBD |
| LFM3 1.7B Q4_K_M | RTX 3060 Laptop | edit | TBD | TBD |
| LFM3 1.7B Q4_K_M | Ryzen 5 6600H, 6 threads | pp512 | TBD | TBD |
| LFM3 1.7B Q4_K_M | Ryzen 5 6600H, 6 threads | tg128 | TBD | TBD |
| LFM3 1.7B Q4_K_M | Ryzen 5 6600H, 6 threads | edit | TBD | TBD |
| Qwen3.5 35B-A3B UD-Q2_K_XL (12.2 GB) | RTX 3060 Laptop + system RAM | tg128 | TBD | TBD |

Prompt processing on the GPU (`pp512`) is an area where llama.cpp is ahead
today; it is on the [roadmap](roadmap.md).

## Share your numbers

Results from other hardware are welcome. Open a
[performance issue](https://github.com/Veloresearch/kinetic/issues/new?template=performance.yml)
with the script's output, or the two commands above and their output, your
CPU, GPU, RAM and driver version, and the llama.cpp build you compared with.
