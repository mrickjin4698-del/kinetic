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

### Vulkan prefill retest

The workgroup matrix path now uses 64 output rows by 128 token rows
with 64 inner elements per step on compatible devices. Kinetic also
shares KV reads across four consecutive queries, stages eight inputs at
a time for the gated delta rule, and completes the final attention
layer only for the last token when the caller requests a single top-1
score without hidden states.

These are end-to-end prefill rates in tokens per second on the same
RTX 5070 Ti Laptop GPU and driver 610.88. Both engines ran the same GGUF
for each model, with all layers on Vulkan. Each median combines two
runs of seven samples per prompt length. Each run starts with a warm-up,
and every repetition starts with a reset sequence. The engine order
changed between runs.

| Model | Test | Kinetic `0c7a8dd` | Updated Kinetic | llama.cpp Vulkan `b12858` | Updated vs. llama.cpp |
|---|---|---:|---:|---:|---:|
| Qwen3.5 9B Q4_K_M | pp512 | 1,850.3 | 2,087.0 | 2,325.6 | −10.3% |
| | pp2048 | 1,753.8 | 2,117.7 | 2,107.9 | +0.5% |
| Qwen3.5 4B Q8_0 | pp512 | 3,194.3 | 3,545.2 | 4,104.4 | −13.6% |
| | pp2048 | 3,067.1 | 3,300.8 | 3,328.5 | −0.8% |

The two pp2048 medians were within 1% of llama.cpp. The two pp512 tests
still trail llama.cpp. The real-model Vulkan tests verify bitwise
agreement across prompt cuts, the final top-1 score and draft rollback.

| GGUF file | SHA-256 |
|---|---|
| `Qwen3.5-9B.Q4_K_M.gguf` | `8fbbc7b04a7d4b052d14b7aa97c8bf2014d39ceca8c2baaa043711712ba71ccc` |
| `Qwen3.5-4B-Q8_0.gguf` | `c3fc7bcaf6f75b8f7ceeead9a769f5a7a9f86a8180af1cfb2b72958dcad8e028` |

Build the same `vulkan_bench.rs` in each Kinetic checkout. Run these
commands for each GGUF and combine both sets of seven samples to
reproduce the median. Select the matching device on each engine.

```powershell
$env:RAYON_NUM_THREADS = '8'
cargo build --locked --release -p kinetic-models --features vulkan --example vulkan_bench
.\target\release\examples\vulkan_bench.exe $model 0 '512,2048' 7 --prefill-only
llama-bench -m $model -dev Vulkan1 -ngl 99 -t 8 -b 512 -ub 512 -fa on -p '512,2048' -n 0 -r 7 -o json
```

### Vulkan prefill from e880176

The narrow cooperative matrix kernels start loading activations before
staging the quantized weights and skip output rescaling for tiles with
unit scales. The Q4_K feed-forward gate and up products share the
activation tile. The Q8_0 feed-forward packs the SwiGLU output directly
for the down projection. The NVIDIA gated delta rule unrolls its
eight-step recurrence tile.

The retest used the two GGUFs above on the same RTX 5070 Ti Laptop GPU
and driver 610.88. Each rate is the median of 22 measured repetitions
after warm-up, with 11 repetitions in each run. The second run reversed
the engine order and the order of the prompt lengths. Both engines
offloaded all layers to Vulkan.

| Model | Test | Kinetic `e880176` | Updated Kinetic | llama.cpp Vulkan `b12858` | Change vs. `e880176` |
|---|---|---:|---:|---:|---:|
| Qwen3.5 9B Q4_K_M | pp512 | 2,221.5 | 2,386.4 | 2,181.8 | +7.4% |
| | pp2048 | 2,099.3 | 2,273.3 | 2,085.4 | +8.3% |
| Qwen3.5 4B Q8_0 | pp512 | 3,698.1 | 4,010.5 | 3,753.3 | +8.4% |
| | pp2048 | 3,359.8 | 3,626.4 | 3,312.5 | +7.9% |

Rates are in tokens per second. The GPU reported a median active power
limit of 55 W in the llama.cpp runs and 81–85 W in the Kinetic runs.
Power was sampled every 250 ms. The medians above include all measured
repetitions and establish the gains over `e880176` at similar observed
power limits. The difference between the engines' power limits leaves
fixed-power parity with llama.cpp unverified.

A separate nine-repetition llama.cpp run with `--poll 0` produced
2,464.7 and 2,113.3 tokens/s for 9B and 4,187.7 and 3,276.4 tokens/s for
4B, in pp512 and pp2048 order. The median GPU power limit remained about
55 W. Compared with this reference, the Kinetic pp512 medians were 3.2%
lower for 9B and 4.2% lower for 4B.

Both original models passed the Vulkan integration test for bitwise
agreement across prompt cuts, final-token scoring, and draft rollback.
The matrix test also compares the fused FFN path bit for bit with the
original path on partial batches whose inputs and activations require
scaling to fit in FP16.

Repeat the commands in the previous section with 11 repetitions and
then repeat them with the prompt lengths in the order `2048,512`.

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

## Stored tool continuation

On Windows with an RTX 5070 Ti Laptop GPU and Qwen3.5-4B Q8_0, one CUDA slot ran 16 alternating pairs after two warm-up pairs. Each trial requested one function call and sent back the same local verification code using the returned call ID and parent response ID. The two requests in a trial shared a tool schema. The test changed the round number in the leading instructions in one arm and kept the instructions fixed in the other. RAD-1 and draft prefill were disabled for this comparison.

| Continuation | Reused tokens of 1,476 | First text P50 / P95 (ms) | Server prefill P50 (ms) | SQLite chain read P50 (ms) |
|---|---:|---:|---:|---:|
| Changing instructions | 0 | 406.3 / 440.2 | 386.2 | 0.098 |
| Stable instructions | 1,440 | 107.0 / 116.6 | 87.0 | 0.097 |

The stable arm reused the resident CUDA state. SQLite writes measured 5.7 / 432.8 ms at P50 / P95 with changing instructions and 4.3 / 75.5 ms with stable instructions. Those short-run samples include the entire synchronous insert. The paired report keeps each write separate from the history lookup and first text.

Use a new output directory for each run. The script keeps the server log, response database and paired report locally.

```sh
python scripts/bench_responses.py <kinetic-binary> <model.gguf> <new-output-directory> --timing --pairs 16
```

### Stored Responses commit latency

File-backed stores use SQLite's write-ahead log with full synchronization
when WAL is available. A stored tool response is committed before the
server sends the call and the terminal event.

The CUDA comparison against `1718837` used Qwen3.5-4B Q8_0 on the RTX
5070 Ti Laptop GPU. There were two fresh servers per build in alternating
order, reversing the order for the second pair. Each server ran 12 measured
tool rounds after two warm-up rounds. Both steps in each round were stored
locally. The instructions were stable and the disk prompt cache was disabled.

| Server phase | Rollback journal P50 / P95 (ms) | WAL P50 / P95 (ms) |
|:---|---:|---:|
| Tool response persistence | 8.04 / 10.32 | 2.90 / 3.66 |
| Follow-up response persistence | 7.82 / 9.65 | 2.62 / 3.37 |
| Tool request through terminal event | 698.1 / 748.0 | 691.7 / 736.3 |

Every measured tool round returned the expected code. The 18 stateful
Responses checks passed, including recovery after process termination.
The candidate also read an old store with a concurrent reader holding
the rollback database open. After the reader closed it, the candidate
opened the same store in WAL mode and continued the original tool call.

### Stored Responses reads during writes

A WAL store uses a read-only connection for retrieval and history, so
readers can load committed turns while another response waits to commit.
Branch expansion sorts decoded turns in memory and reads JSON directly
from SQLite rows.

The comparison against `b38215b` used the same Qwen3.5-4B Q8_0 model
and RTX 5070 Ti Laptop GPU. Each build ran two fresh servers in alternating
order. Each server measured eight continuations of an 80-turn branch with
36 tool definitions per turn and a second branch with the same messages
and empty tool lists. The tool branch contained 6.9 MB of stored response
JSON. Both branches produced the same input token counts and replies as
the equivalent full-history request.

Each server also ran a stream that waited for an external SQLite write
transaction. The driver requested a stored response and counted a
continuation's input tokens while the stream waited to commit.

| Median (ms) | Before | After |
|:---|---:|---:|
| History lookup, 80 turns with tool definitions | 21.81 | 5.34 |
| History lookup, 80 turns with empty tool lists | 0.24 | 0.24 |
| Retrieve a response during the write wait | 677.1 | 14.6 |
| Count input tokens during the write wait | 676.8 | 0.95 |

Both reads finished before the external transaction released its lock in
each candidate run. The stream then committed and its response could be
retrieved. All four databases passed SQLite's `quick_check` and
`foreign_key_check`.

### Blackwell Q8 cold prefill prototype

An experiment on `codex/q8-bulk-prefill` used bulk shared-memory loads for Q8_0 on SM120. It staged the original weight codes and retained the same scales and arithmetic. On the RTX 5070 Ti Laptop GPU, stock and experimental output fingerprints agreed for four model tensor shapes and five input batch sizes in three alternating trials. For 256 input rows, the bulk kernel took 1.70 to 3.38 times the stock kernel time across the four shapes. [Basalt reference revision](https://github.com/jesdga95/basalt/tree/41f19c6da35f9d8924dd6d23d66bae3ecf86bbe0)

The same experimental binary served cold Responses requests with its bulk path toggled. Each mode and length had eight measured requests across two launches in alternating order. All requests reused zero input tokens and returned the complete expected note.

| Input tokens | Stock prefill P50 / P95 (ms) | Bulk prefill P50 / P95 (ms) |
|---:|---:|---:|
| 618 | 306.5 / 386.2 | 377.2 / 454.4 |
| 2,304 | 1,038.5 / 1,359.1 | 1,447.1 / 1,722.1 |

The bulk path raised median model prefill time by 23% and 39%.

### Parallel slots and RAD-1

On the same model and GPU, each of six measured bursts submitted one 4,490-token prompt followed 18 ms later by three short prompts with a median of 154 input tokens. All requests streamed and stored their replies. The table reports short-request HTTP latency and the two server waits. Each mode used a fresh server and one warm-up burst.

| Parallel slots | Short first text P50 / P95 (ms) | Short engine wait P50 (ms) | Short CUDA seat wait P50 (ms) |
|---:|---:|---:|---:|
| 1 | 2,774 / 3,376 | 2,641 | <0.1 |
| 2 | 2,355 / 2,908 | 2,010 | 42.9 |
| 4 | 2,200 / 2,884 | <0.1 | 1,835 |

With four slots, the short requests acquired slots immediately and spent most of their time waiting for the GPU. The long request's first-text median was 2,468, 2,192 and 2,409 ms at one, two and four slots respectively.

In a separate one-slot copying fixture, RAD-1 produced the exact same note as ordinary decoding in all six measured trials per mode. Median decode time was 975 ms with RAD-1 off and 146 ms with it on, with 39 generated tokens in each trial. This fixture exercises copying from the prompt, where the context-based drafter can propose several correct tokens at once.

### CUDA prompt scheduling

CUDA registers each request for Convoy as soon as it asks for the device.
Warm Start submits its intermediate state updates and its final cached-head
batch to the same queue as generation. Waiting sequences can take turns at
the existing prompt batch boundaries.

The comparison against `912889e` used Qwen3.5-4B Q8_0 on the RTX 5070 Ti
Laptop GPU with two CUDA slots, the memory-only prompt cache, and RAD-1
and draft prefill disabled. The driver observed a cold 4,488-token
request in the Warm Start slot, waited 18 ms, and sent a 132-token
request. Both prompts recomputed all their tokens and returned the
expected text. Each build ran five measured bursts in each of two
fresh servers after a warm-up.

| Metric | Before P50 / P95 (ms) | After P50 / P95 (ms) |
|:---|---:|---:|
| Short request until first text | 1,132.5 / 1,168.8 | 294.2 / 374.2 |
| Short request waiting for its CUDA seat | 1,037.0 / 1,064.6 | 37.6 / 94.5 |
| Long request until first text | 1,086.6 / 1,110.3 | 1,120.7 / 1,204.2 |

The short request returned text before the long one in all 10 candidate
bursts and in zero of the baseline bursts.

The CUDA prompt-cut regression matched the logits bit for bit across
cold, restored and truncated prefills. Concurrent generation matched the
greedy and seeded runs in isolation. The 18 stateful Responses checks passed.

### Independent CUDA passes

Each CUDA dispatch completes one independent job or one shared group.
Completed results become available while other jobs are queued. A job
at the front that runs on its own can give way to a job with fewer
input rows once. Convoy combines compatible jobs up to the device row limit.

Two comparisons against `41e8bdf` used the same Qwen3.5-4B Q8_0 model,
GPU, two-slot setup and 18 ms delay as the preceding prompt scheduling
test. The 4,488-token request took the cold Warm Start path in both
comparisons. The short request was either a cold 132-token prompt or a
362-token continuation from a stored response that reused 352 tokens
from its resident state. Each comparison measured five bursts in each
of two fresh servers per build, after a warm-up.

| Workload | Request | Before first text P50 / P95 (ms) | After first text P50 / P95 (ms) |
|:---|:---|---:|---:|
| Cold short prompt | Short | 309.9 / 321.4 | 223.8 / 236.3 |
| Cold short prompt | Long | 1,220.4 / 1,281.8 | 1,217.4 / 1,273.3 |
| Stored continuation | Short | 175.6 / 186.0 | 83.5 / 98.6 |
| Stored continuation | Long | 1,181.3 / 1,219.4 | 1,179.5 / 1,205.7 |

Both builds returned the expected text in every burst. The short
request returned text first in all trials. The CUDA prompt-cut and
concurrent generation regressions passed, along with 18 stateful
Responses checks.

### CUDA Warm Start intermediate batches

Warm Start uses CUDA's state-only path for eligible intermediate prompt batches. It takes cache marks at the same boundaries and produces logits from the final batch to store with the state.

On the RTX 5070 Ti Laptop GPU with Qwen3.5-4B Q8_0, the two paths alternated within one model instance for eight paired trials at each length, after one warm-up pair. The final logits agreed bit for bit in all 16 measured pairs. Both paths reused the same device state buffers between cold prefills.

| Input tokens | Full outputs P50 / P95 (ms) | State only in intermediate batches P50 / P95 (ms) |
|---:|---:|---:|
| 4,096 | 1,005.3 / 1,136.2 | 956.2 / 1,015.3 |
| 8,192 | 2,178.0 / 2,193.3 | 2,040.7 / 2,070.0 |

The Responses comparison used one slot on the same device with Warm Start enabled and RAD-1 and draft prefill disabled. Two fresh servers per build ran four measured trials per case after each server's warm-up. The restored case replaced the resident sequence before extending a saved prefix. Both builds produced the expected text in every trial.

| Responses input | Reused tokens | Stock prefill P50 / P95 (ms) | State-only prefill P50 / P95 (ms) |
|---:|---:|---:|---:|
| 4,464 | 0 | 1,352.2 / 1,374.1 | 1,293.5 / 1,312.6 |
| 9,062 | 0 | 2,887.9 / 2,946.9 | 2,760.4 / 2,825.2 |
| 9,062 | 4,096 | 2,170.1 / 2,184.8 | 2,085.5 / 2,122.7 |

A compatibility trial loaded a 322 MB snapshot written by the stock server with `--cache-spacing 8192`. After restart, the state-only build restored its 4,096-token prefix and returned the expected reply. A separate default-spacing trial indexed a 533 MB snapshot for the same prefix and ran it cold because the estimated disk and restore cost exceeded the saved prefill time.

### CPU and Vulkan intermediate prefill

The CPU and Vulkan Warm Start runners advance intermediate batches
without vocabulary scoring. On the CPU, a batch that only needs state
runs the final mixer and skips the rest of that layer. Shared CPU passes
return hidden rows and scores to the requests that asked for them.

The comparison against `b346f7a` used Qwen3.5-4B Q8_0 on an Intel Core
Ultra 9 275HX and an RTX 5070 Ti Laptop GPU with cooperative matrices.
Each build ran four fresh servers per device in alternating order, with
RAD-1 and Zero Wait disabled. Each server ran a short warm-up, a cold
request and a replay after an unrelated request displaced its resident
sequence.

| Device | Prompt tokens | Cold prefill median before (ms) | After (ms) | Replay tokens reused |
|:---|---:|---:|---:|---:|
| CPU | 1,571 | 17,894.0 | 17,343.6 | 1,568 |
| Vulkan | 5,588 | 1,903.0 | 1,934.2 | 5,376 |

All requests returned the expected text. The Vulkan request timings
overlapped across builds. A separate probe alternated scored and
state-only batches on the same model and compared the next batch's
logits bit for bit. The paired median savings were 42.2 ms for 256 CPU
tokens, 2.76 ms for 256 Vulkan tokens, and 0.80 ms for a 1,024-token
Vulkan batch extending a 2,048-token prefix. The probe ran six CPU pairs
and eight Vulkan pairs per length after warm-up.

### Compact Warm Start snapshots

The compact format packs buffers that round-trip exactly through half precision and references the live state from an identical final checkpoint. The cache uses the file size for the disk-read estimate and the expanded size for the restore estimate.

One slot on the RTX 5070 Ti Laptop GPU ran Qwen3.5-4B Q8_0 with the default checkpoint spacing. Each build wrote a snapshot for the same prompt. Three fresh server processes per build then extended a copy of that snapshot with the same additional input. All requests returned the expected text. The stock server chose to prefill again in these trials, while the compact build restored the entire saved prefix.

| Saved prefix | Stock file (MB) | Compact file (MB) | Stock first text P50 (ms) | Compact first text P50 (ms) |
|---:|---:|---:|---:|---:|
| 4,096 | 532.9 | 346.0 | 1,709.2 | 1,301.2 |
| 8,192 | 1,012.1 | 691.0 | 3,070.9 | 2,200.2 |

The compact build also loaded the earlier format's 4,096-token prefix saved with `--cache-spacing 8192` and produced the expected reply after restart.

### Warm Start snapshot restore

Complete cache hits upload directly from the cached host state on CUDA and Vulkan. Immutable checkpoints are shared between states. A shorter hit copies the retained attention prefix and the recurrent state at that checkpoint.

One slot on the RTX 5070 Ti Laptop GPU ran Qwen3.5-4B Q8_0 against identical compact snapshots in both builds. For each snapshot length, each build ran two fresh disk restores, eight complete memory restores and two shorter memory restores. Every request returned the expected text and reused the expected prefix. `ms.warm_lookup_restore` includes the disk read on the first request after restart.

| Snapshot tokens | Restore source | Reused tokens | Before P50 (ms) | After P50 (ms) |
|---:|:---|---:|---:|---:|
| 4,096 | Disk | 4,096 | 794.8 | 462.2 |
| 4,096 | Memory | 4,096 | 281.2 | 107.9 |
| 4,096 | Shorter prefix in memory | 2,048 | 200.4 | 123.8 |
| 8,192 | Disk | 8,192 | 1,595.8 | 1,004.9 |
| 8,192 | Memory | 8,192 | 512.1 | 229.2 |
| 8,192 | Shorter prefix in memory | 5,120 | 361.8 | 318.7 |

After restart, median time to first text fell from 959.3 to 607.2 ms with the 4,096-token prefix and from 1,726.4 to 1,103.0 ms with the 8,192-token prefix.

### Warm Start disk decoding

In a profile of the 8,192-token snapshot, decoding and checksum verification took about 582 ms, and reading the file took 126 ms. The decoder now checks the encoded length against the remaining file before reserving each output buffer once. It unpacks and checksums full words in batches.

On the same model and GPU, four fresh servers per build restored each of the same compact snapshots. Every trial returned the expected text and reused the entire saved prefix.

| Saved prefix | Restore before P50 (ms) | Restore after P50 (ms) | First text before P50 (ms) | First text after P50 (ms) |
|---:|---:|---:|---:|---:|
| 4,096 | 473.4 | 372.1 | 628.5 | 520.2 |
| 8,192 | 916.4 | 729.3 | 1,008.2 | 824.2 |

The new reader also restored a version 1 snapshot. The previous reader restored a version 2 snapshot written by the new build.

### Warm Start cache selection

A disk snapshot can serve a single request even if its expanded state exceeds the memory cache budget. Selection charges for reading and decoding the complete file and restoring the live bytes of the reusable prefix. Complete restores and shorter prefix restores have separate rate estimates.

Three fresh servers per build ran each request on the same model and GPU against identical snapshots. The 12,288-token snapshot expanded to 1.49 GB, above the server's 1 GiB memory cache budget. The branch used the 7,168-token checkpoint from the 8,192-token snapshot. All requests returned the expected text.

| Request after restart | Reused tokens before | Reused tokens after | First text before P50 (ms) | First text after P50 (ms) |
|:---|---:|---:|---:|---:|
| Complete 12,288-token prefix | 0 | 12,288 | 4,934.1 | 1,297.1 |
| Branch from the 8,192-token snapshot | 0 | 7,168 | 2,462.6 | 1,387.0 |

A short-overlap control recomputed from the start, and the complete 8,192-token control restored from disk.

### Warm Start prefix decoding

When a snapshot exceeds the memory cache budget and a request reuses a shorter prefix, the reader materializes the reusable state and its checkpoints. In this version 2 comparison, the checksum covered the entire snapshot, including discarded buffers.

Four fresh servers per build restored each prefix from the same 1.04 GB file, which expands to 1.49 GB. The model and GPU matched the preceding test. All requests resumed at the expected checkpoint and returned the expected text.

| Prefix from the 12,288-token snapshot | Restore before P50 (ms) | Restore after P50 (ms) | First text before P50 (ms) | First text after P50 (ms) |
|---:|---:|---:|---:|---:|
| 9,216 | 1,102.8 | 932.0 | 1,605.3 | 1,461.4 |
| 10,240 | 1,123.5 | 1,037.2 | 1,697.4 | 1,645.6 |

Control requests restored the complete large snapshot, the shorter branch from a snapshot that fit in memory, and an earlier version 1 snapshot.

### Warm Start background writes

Requests can restore published snapshots while a writer encodes another state. Each writer processes snapshots in order and holds at most one waiting state within the memory cache budget. A larger snapshot waits until the writer can take it. Closing the cache drains the queue.

Three fresh servers per build ran each case on the same model and GPU. In both cases the next request started while a 12,288-token snapshot was still being written. The read case restored a separate 8,192-token snapshot. The write case queued a new 1,536-token snapshot.

| Concurrent request and metric | Before P50 (ms) | After P50 (ms) |
|:---|---:|---:|
| Read, cache lookup and restore | 1,577.2 | 769.3 |
| Read, time to first text | 1,673.8 | 865.9 |
| Write, time from first text to response completion | 428.1 | 64.0 |

Both snapshots in the write case were published, and a fresh server restored the 12,288-token prefix from that directory.

### Warm Start snapshot handoff

The CPU, CUDA, and Vulkan servers transfer their owned snapshot buffers to Warm Start. The memory cache and background writer share that state.

Three fresh Windows servers per build saved each cold prompt on the same model and GPU. The timing covers the interval from first text to response completion. Peak working set is the peak resident memory of the server process, read after the snapshot was published. Prefill timing varied across launches.

| Saved prefix | Response tail before P50 (ms) | Response tail after P50 (ms) | Peak memory before P50 (MB) | Peak memory after P50 (MB) |
|---:|---:|---:|---:|---:|
| 4,096 | 156.8 | 32.9 | 5,651.0 | 5,331.3 |
| 12,288 | 368.0 | 17.6 | 7,147.2 | 6,290.8 |

One pair of files for each prefix had identical SHA-256 digests after excluding the measured prefill rate and the checksum that covers it. The previous build restored the candidate's 12,288-token snapshot after restart.

### CUDA Warm Start key-value transfers

CUDA converts the half-precision key and value buffers in batches when capturing or restoring a host snapshot. On the same Qwen3.5-4B Q8_0 model and RTX 5070 Ti Laptop GPU, each build ran six measured captures and restores per length after one warm-up pair. Each restore reused the device buffers.

| Prefix | Capture before P50 (ms) | Capture after P50 (ms) | Restore before P50 (ms) | Restore after P50 (ms) |
|---:|---:|---:|---:|---:|
| 4,096 | 162.5 | 131.4 | 114.8 | 80.5 |
| 12,288 | 442.4 | 350.1 | 283.5 | 192.0 |

In three fresh Responses servers per build for each prefix, the disk lookup and restore median fell from 432.5 to 409.3 ms for 4,096 tokens and from 876.0 to 829.4 ms for 8,192 tokens. All requests reused the expected prefix and returned the expected text. A pair of 4,096-token snapshots written by the two builds had equal SHA-256 hashes after excluding the prefill rate and the enclosing checksum.

### CUDA pinned snapshot transfers

Large half-precision key and value buffers use two reusable 4 MiB page-locked blocks per device. The host converts one block while CUDA transfers the other. The regular transfer path is available as a fallback.

Each build performed six measured captures and restores per length on the same model and GPU, after one warm-up pair. Each restore reused the device allocation.

| Prefix | Capture before P50 (ms) | Capture after P50 (ms) | Restore before P50 (ms) | Restore after P50 (ms) |
|---:|---:|---:|---:|---:|
| 4,096 | 120.8 | 80.5 | 78.6 | 48.0 |
| 12,288 | 335.2 | 229.4 | 191.5 | 102.5 |

Across three fresh servers per build, the Responses disk lookup and restore median was 399.9 to 371.2 ms for 4,096 reused tokens and 816.5 to 824.6 ms for 8,192. All requests reused the expected prefix and returned the expected text. The 4,096-token snapshot pair had matching payload digests after excluding the measured prefill rate and the enclosing checksum.

### CUDA snapshot capture from a current mark

When Warm Start takes a mark at the end of the current CUDA prefix, snapshot capture copies the marked layers from that host checkpoint. Capture reads the live device buffers for layers without a proven current mark.

Each build ran twice on the same Qwen3.5-4B Q8_0 model and RTX 5070 Ti Laptop GPU. Each run measured eight capture pairs per length after one warm-up pair. A pair captured the same live state on the marked and unmarked paths.

| Prefix | Marked before P50 (ms) | Marked after P50 (ms) | Unmarked before P50 (ms) | Unmarked after P50 (ms) |
|---:|---:|---:|---:|---:|
| 4,096 | 62.4 | 51.8 | 58.5 | 59.3 |
| 12,288 | 138.8 | 128.2 | 143.6 | 142.1 |

Both builds wrote matching snapshot payloads at both lengths after excluding the measured prefill rate and the enclosing checksum. Each build restored the other's snapshot after restart and returned the expected Responses text.

### CUDA sliding-window snapshot transfers

Capture and restore transfer the live keys and values of a window in contiguous spans. Each span ends at the next wrap in either the host window or the device ring. Capture converts each span into its final position in the host snapshot.

This benchmark isolated one f16 cache on an RTX 5070 Ti Laptop GPU. The window holds 4,096 positions, the device ring has 4,608 slots, and each key and value row holds 1,024 elements. Each build ran twice, with 12 measured capture and restore pairs per position in each run, after one warm-up pair.

| Position | Live rows | Capture before P50 (ms) | Capture after P50 (ms) | Restore before P50 (ms) | Restore after P50 (ms) |
|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 8.88 | 0.15 | 9.55 | 0.06 |
| 1,024 | 1,024 | 11.07 | 1.82 | 10.44 | 0.63 |
| 9,472 | 4,096 | 17.92 | 7.27 | 13.53 | 2.75 |

The captured rows agree bit for bit with the full-ring capture mapped into host order. CUDA tests cover f16 and q8_0 windows, both wrap boundaries, and restoring the live rows into reused device buffers.

### Vulkan sliding-window snapshot transfers

Vulkan copies contiguous spans of live rows for both packed and planar caches. Each span is widened directly into its final position in the host snapshot.

The benchmark isolated a single f16 cache with a 4,096-position window, 4,608 physical slots, and 1,024 elements per key and value row. Each build had two launches per adapter, with 12 measured pairs per layout and position after one warm-up pair in each launch. At position 9,472 both the device ring and the host window wrap within the live rows.

| GPU | Layout | Position | Capture before P50 (ms) | Capture after P50 (ms) | Restore before P50 (ms) | Restore after P50 (ms) |
|:---|:---|---:|---:|---:|---:|---:|
| RTX 5070 Ti Laptop GPU | Packed | 128 | 14.10 | 1.04 | 12.64 | 0.70 |
| RTX 5070 Ti Laptop GPU | Packed | 9,472 | 25.12 | 20.36 | 25.67 | 13.41 |
| RTX 5070 Ti Laptop GPU | Planar | 128 | 15.41 | 1.26 | 13.34 | 0.94 |
| RTX 5070 Ti Laptop GPU | Planar | 9,472 | 27.04 | 23.24 | 28.61 | 15.44 |
| Intel Graphics | Packed | 128 | 13.93 | 1.32 | 12.42 | 0.95 |
| Intel Graphics | Packed | 9,472 | 24.50 | 21.08 | 23.92 | 14.12 |
| Intel Graphics | Planar | 128 | 15.38 | 1.31 | 12.24 | 0.79 |
| Intel Graphics | Planar | 9,472 | 22.39 | 22.24 | 23.73 | 13.73 |

The Vulkan regression checks cover windows before and after wrapping, context shorter than the window, and live rows restored into reused device buffers. The Inkling 2 test also checks the subsequent logits after snapshot restore.

### Batched Vulkan key-value snapshot transfers

A Vulkan snapshot submits the key and value copies together for each staging block. Each block uses at most 16 MiB, and format conversion runs directly between the mapping and the host snapshot.

Each build ran twice per adapter in an interleaved order, with 12 measured pairs per case in each run after a warm-up. The isolated f16 cache has 1,024 elements per key and value row. Both cases capture at position 9,472. The wrapped window holds 4,096 live rows, and the full context transfer spans three staging blocks.

| GPU | Layout | Cache | Capture before P50 (ms) | Capture after P50 (ms) | Restore before P50 (ms) | Restore after P50 (ms) |
|:---|:---|:---|---:|---:|---:|---:|
| RTX 5070 Ti Laptop GPU | Packed | Wrapped window | 22.02 | 14.16 | 16.34 | 6.88 |
| RTX 5070 Ti Laptop GPU | Packed | Full context | 45.80 | 30.64 | 32.43 | 13.55 |
| RTX 5070 Ti Laptop GPU | Planar | Wrapped window | 22.92 | 11.15 | 15.53 | 6.17 |
| RTX 5070 Ti Laptop GPU | Planar | Full context | 51.65 | 25.42 | 40.35 | 16.84 |
| Intel Graphics | Packed | Wrapped window | 20.81 | 13.39 | 14.07 | 5.88 |
| Intel Graphics | Packed | Full context | 45.73 | 29.86 | 34.01 | 13.70 |
| Intel Graphics | Planar | Wrapped window | 22.32 | 10.31 | 14.42 | 5.96 |
| Intel Graphics | Planar | Full context | 42.72 | 22.03 | 30.75 | 11.48 |

Both builds captured identical live rows and round-tripped them on both adapters. The regression suite also checks a full cache whose staging boundary falls inside a row.

### Reusable Vulkan snapshot staging

A Vulkan model grows and reuses up to 16 MiB of mapped KV staging and 4 MiB of mapped recurrent staging. A delta-rule layer transfers its matrices and live convolution tail together when they fit in the recurrent staging. Restore writes the convolution rows that the saved prefix can still read.

The Qwen3.5-4B Q8_0 model ran on the same RTX 5070 Ti Laptop GPU. Each build measured six whole-model captures and restores per prefix after one warm-up pair, reusing its device state. Both builds reproduced the continuation logits bit for bit.

| Prefix | Capture before P50 (ms) | Capture after P50 (ms) | Restore before P50 (ms) | Restore after P50 (ms) |
|---:|---:|---:|---:|---:|
| 4,096 | 159.2 | 121.9 | 75.4 | 54.0 |
| 8,192 | 287.6 | 233.0 | 124.9 | 96.5 |

The same model also served five measured Responses request pairs per length and build after a warm-up. Each pair alternated a cold request with a replay of its prompt, with an unrelated short request in between. The replay restored the expected prefix from the memory cache. Both builds returned the expected text. These prefill times include cache handling.

| Cached prefix | Cold before P50 (ms) | Cold after P50 (ms) | Warm before P50 (ms) | Warm after P50 (ms) |
|---:|---:|---:|---:|---:|
| 4,352 | 1,772.3 | 1,569.8 | 129.2 | 102.3 |
| 8,192 | 3,379.3 | 3,018.7 | 172.7 | 147.3 |

### Vulkan Warm Start capture from a current mark

Vulkan reuses the recurrent state of a mark captured from its current device
buffers at the snapshot position. Importing a state or opening a speculative
checkpoint clears eligibility for reuse. DeltaNet snapshots and checkpoints
share their host matrices until a write, and the compact snapshot encoder can
identify shared buffers without comparing their elements.

On Qwen3.5-4B Q8_0 and an RTX 5070 Ti Laptop GPU, each pair captured the same
live state with reuse enabled and disabled. The capture order alternated over
eight measured pairs after one warm-up pair. The 4,352-token control had no
mark at the capture position, so both settings took the full capture path.

| Prefix | Full capture P50 (ms) | Reuse enabled P50 (ms) | Median within-pair saving (ms) |
|---:|---:|---:|---:|
| 4,096 | 125.21 | 101.92 | 20.96 |
| 4,352 | 131.57 | 125.39 | 8.09 |
| 8,192 | 222.00 | 209.78 | 25.62 |

At each marked length, all eight measured pairs favored reuse. Captured state
and continuation logits after restore matched bit for bit. The provenance
regression also checks imported marks and speculative rollback at the same
position with different recurrent state.

For the Responses comparison with `ceda87b`, each build served four measured
capture and replay pairs per length after a warm-up. The 8,192-token case
extended a saved 7,936-token prefix. Prefill includes the new snapshot capture.
Each replay restored the expected prefix after an unrelated short request.

| Saved prefix | Capture prefill before P50 (ms) | Capture prefill after P50 (ms) | First token before P50 (ms) | First token after P50 (ms) | Replay prefill before/after P50 (ms) |
|---:|---:|---:|---:|---:|---:|
| 4,352 | 1,558.43 | 1,553.63 | 1,577.16 | 1,562.90 | 96.20 / 96.44 |
| 8,192 | 488.24 | 468.26 | 503.37 | 479.95 | 145.00 / 145.07 |

Both builds returned the expected Responses text. The first saved snapshot at
each length had the same SHA-256 payload hash across builds after excluding
the measured prefill rate and the enclosing checksum.

### Vulkan Warm Start key and value conversion

The packed path converts both planes in one pass on hosts with AVX2 and F16C.
On little-endian hosts the planar path converts directly between mapped half
values and the CPU snapshot planes. Runtime CPU feature selection uses the
portable packed converter on other hosts.

Each pair measured the original and new conversions using the same cache and
staging buffer. The order alternated over eight measured pairs per case and
launch after one warm-up pair. The values below pool two launches per adapter.
The test cache holds 1,024 elements per key and value row.

| GPU | Layout | Positions | Capture before P50 (ms) | Capture after P50 (ms) | Restore before P50 (ms) | Restore after P50 (ms) |
|:---|:---|---:|---:|---:|---:|---:|
| RTX 5070 Ti Laptop GPU | Packed | 1,024 | 3.33 | 1.83 | 1.24 | 0.89 |
| RTX 5070 Ti Laptop GPU | Packed | 8,192 | 24.74 | 13.37 | 10.32 | 5.80 |
| RTX 5070 Ti Laptop GPU | Planar | 1,024 | 2.25 | 2.01 | 1.04 | 0.96 |
| RTX 5070 Ti Laptop GPU | Planar | 8,192 | 17.91 | 16.36 | 8.53 | 7.14 |
| Intel Graphics | Packed | 1,024 | 3.10 | 1.75 | 1.19 | 0.86 |
| Intel Graphics | Packed | 8,192 | 25.69 | 13.92 | 11.92 | 6.68 |
| Intel Graphics | Planar | 1,024 | 2.31 | 2.22 | 1.68 | 1.19 |
| Intel Graphics | Planar | 8,192 | 18.78 | 16.31 | 9.38 | 7.89 |

Both conversions captured and restored the same bits on both adapters.
The conversion regression exercises every half-precision bit pattern,
arbitrary single-precision inputs, and a final partial vector.

The Responses test used Qwen3.5-4B Q8_0 on the RTX 5070 Ti Laptop GPU. Each
build ran in two fresh servers, in baseline, candidate, candidate, baseline
order, with three measured capture and replay pairs per case and launch after
a warm-up. The baseline was `68832df`. The 4,352-token capture started cold.
The 8,192-token capture extended a saved 7,936-token prefix. Each replay
restored the expected prefix after an unrelated short request.

| Saved prefix | Capture prefill before / after P50 (ms) | Capture first token before / after P50 (ms) | Replay prefill before / after P50 (ms) |
|---:|---:|---:|---:|
| 4,352 | 1,582.4 / 1,515.1 | 1,597.1 / 1,545.1 | 97.7 / 75.7 |
| 8,192 | 473.9 / 329.3 | 486.4 / 338.6 | 146.2 / 97.8 |

The snapshots sampled in all four launches had matching payload hashes at both
lengths after excluding the measured prefill rate and the enclosing checksum.
The 18 stateful Responses checks passed, including streaming and tool call
continuation across a server restart.

### CUDA recurrent snapshot history

CUDA captures the live convolution rows and restores the history needed to
resume at the saved position. Restore writes zeros into the history before
position zero so a short prefix can reuse a populated device buffer. DeltaNet
and Mamba-2 restore directly from the snapshot's recurrent matrices.

The RTX 5070 Ti Laptop GPU test used one DeltaNet layer with the same shape as
Qwen3.5-4B. Its convolution history is three rows of 8,192 floats in a 19-row
ring, and its recurrent matrices hold 524,288 floats. Each pair used the same
device state, alternating the order for 16 measured pairs after a warm-up.
The history wraps at position 8,191 and is contiguous at position 8,192.

| Position | Capture before P50 (ms) | Capture after P50 (ms) | Restore before P50 (ms) | Restore after P50 (ms) |
|---:|---:|---:|---:|---:|
| 2 | 0.652 | 0.579 | 0.885 | 0.349 |
| 8,191 | 0.649 | 0.590 | 0.875 | 0.326 |
| 8,192 | 0.669 | 0.595 | 0.886 | 0.204 |

One- and two-token Qwen prefixes reproduced continuation logits bit for bit
after restoration into populated device buffers. The fixed-shape Mamba-2
state also round-tripped a short prefix and wrapped history.

The Responses test used Qwen3.5-4B Q8_0 on the same GPU and compared with
`2394402`. Each build ran in two fresh servers in baseline, candidate,
candidate, baseline order. Each launch measured three capture and replay
pairs per length after a warm-up. The 4,608-token capture started cold,
and the 8,192-token capture extended a saved 7,680-token prefix. Each replay
restored the expected prefix after an unrelated short request.

| Saved prefix | Capture prefill before / after P50 (ms) | Replay cache lookup and restore before / after P50 (ms) | Replay first token before / after P50 (ms) |
|---:|---:|---:|---:|
| 4,608 | 1,281.9 / 1,248.4 | 45.5 / 28.3 | 140.1 / 124.3 |
| 8,192 | 403.0 / 377.2 | 65.5 / 46.1 | 148.7 / 134.1 |

Sampled snapshots at both lengths had matching payload hashes across the four
launches after excluding measured prefill rate and the enclosing checksum.
The three CUDA Inkling integration tests and 18 stateful Responses checks
passed, including tool call continuation across restart.

### Snapshot buffer ownership

CUDA and Vulkan capture and the disk reader build mixer states directly from
the buffers they produce. For a marked disk prefix the reader builds the
retained state from the saved mark and checksums the discarded buffers.

The allocation probe used Qwen3.5-4B Q8_0 and alternated the old and new paths
within each pair. Each decode measured four pairs after a warm-up. It started
after header parsing and used existing cache files. Allocated MiB counts the
total requested from the allocator during that interval.

| Disk case | Allocated before (MiB) | Allocated after (MiB) | Decode before P50 (ms) | Decode after P50 (ms) |
|:---|---:|---:|---:|---:|
| Version 1 raw, 4,096 tokens | 360.5 | 310.3 | 200.8 | 199.3 |
| Version 2 compact, 8,192 tokens | 1,449.9 | 997.6 | 526.8 | 531.4 |
| 4,096-token mark from the compact file | 741.6 | 490.3 | 380.7 | 378.9 |

The resulting live state and marks matched bit for bit in all three cases.
The same probe measured eight pairs after warm-up for the host assembly step,
with its buffers prepared before timing. The full capture assembly allocated
50.26 MiB before and 6.94 KiB after, with median time of 1.131 ms and 0.006 ms.
With a reusable current mark, assembly allocated 52.51 MiB before and
2.26 MiB after, with median time of 0.536 ms and 0.251 ms.

The CUDA Responses comparison against `dc03629` used Qwen3.5-4B Q8_0 on
the RTX 5070 Ti Laptop GPU with an in-memory cache. Each build ran in two
fresh servers in baseline, candidate, candidate, baseline order. Each launch
measured three capture and replay pairs per length after a warm-up. The
4,608-token capture started cold and the 8,192-token capture extended a
saved 7,680-token prefix.

| Saved prefix | Capture prefill before / after P50 (ms) | Replay first token before / after P50 (ms) |
|---:|---:|---:|
| 4,608 | 1,256.2 / 1,287.4 | 123.9 / 126.5 |
| 8,192 | 390.0 / 389.3 | 139.5 / 140.5 |

Fresh candidate servers replayed 4,096 tokens from the existing version 1
file and 8,192 tokens from the existing version 2 file. The 18 stateful
Responses checks passed.

### Direct snapshot decoding

The decoder reads retained raw words into the destination and converts packed
halves from one input block directly into the output. On x86-64 with AVX and
F16C, the conversion fills the destination's reserved capacity. Both readers
checksum the entire payload, including any discarded words and half blocks.

The CPU probe used the same Qwen3.5-4B Q8_0 cache files and started timing
after header parsing. For each case, six measured pairs after a warm-up
alternated between the original and direct decoders. The decoded live state
and marks matched bit for bit in both formats and at the retained checkpoint.

| Disk case | Decode before P50 (ms) | Decode after P50 (ms) | Median paired saving (ms) | Allocated MiB saved |
|:---|---:|---:|---:|---:|
| Version 1 raw, 4,096 tokens | 223.33 | 204.60 | 18.39 | 4 |
| Version 2 compact, 8,192 tokens | 543.60 | 521.33 | 26.48 | 30 |
| 4,096-token mark from the compact file | 392.43 | 384.17 | 6.61 | 15 |

The CUDA Responses comparison against `f9e6c3d` ran the same model on the
RTX 5070 Ti Laptop GPU. All observations came from fresh servers whose cache
files had already been read to verify their digests. Each build ran four
complete compact restores, two restores of an earlier checkpoint, and two
version 1 restores. Each request returned the expected text and reused the
expected token count.

| Saved file and reuse | Cache lookup and restore before / after P50 (ms) | First text before / after P50 (ms) |
|:---|---:|---:|
| Compact 8,192 tokens, full | 563.1 / 531.6 | 635.2 / 603.1 |
| Compact 12,288 tokens, reused 9,216 | 714.1 / 660.3 | 1,061.8 / 1,000.8 |
| Version 1, reused 4,096 | 228.1 / 208.8 | 1,815.4 / 1,757.4 |

The 18 stateful Responses checks also passed.

### Direct snapshot encoding

The writer checks half eligibility in batches on AVX2 hosts. It writes a
prepared half block as little-endian bytes and writes raw words directly on
little-endian hosts. The checksum still covers the same encoded words and
blocks in the same order.

The CPU probe encoded the state and logits from existing Qwen3.5-4B Q8_0
snapshots into a counting sink. Each case used six measured pairs after a
warm-up, alternating the original and direct writers. The two implementations
produced identical bytes in a separate comparison of both streams.

| Encoded snapshot | Encode before P50 (ms) | Encode after P50 (ms) | Median paired saving (ms) |
|:---|---:|---:|---:|
| Raw, 4,096 tokens | 76.26 | 74.57 | 1.63 |
| Compact, 8,192 tokens | 306.97 | 219.40 | 90.12 |

The CUDA Responses comparison against `2c9f7c1` used the same model on the
RTX 5070 Ti Laptop GPU. Each build ran three cold requests per length in
fresh servers, with independent cache directories. Publication was measured
when the final snapshot file appeared.

| Saved prefix | Publication after reply before / after P50 (ms) | Publication after request start before / after P50 (ms) | First text before / after P50 (ms) |
|---:|---:|---:|---:|
| 4,608 | 343.9 / 266.0 | 1,687.7 / 1,612.1 | 1,323.8 / 1,333.7 |
| 8,192 | 593.3 / 455.1 | 3,036.5 / 2,908.6 | 2,418.0 / 2,445.0 |

The snapshots matched across all launches after excluding the measured prefill
rate and the enclosing checksum. A fresh server of each build restored all
8,192 tokens from the other build's file and returned the expected text.
The 18 stateful Responses checks passed.

### Warm Start shared branches

The in-memory cache budget charges a shared host buffer once across live
states and checkpoint marks. An insertion checks whether the new state fits
before removing the in-memory entries it covers. When the cache contains
an exact match, the lookup compares candidate restores using one prefill
rate for that prompt. This accounts for cases where a sibling's rate was
measured on its uncached suffix. A timed prefix restore also bounds the
initial cost estimate for a complete restore, before the cache has timed
one directly.

The CUDA Responses comparison against `62b28cb` used Qwen3.5-4B Q8_0 on
the RTX 5070 Ti Laptop GPU with the default 1 GiB memory budget and disk
cache disabled. The two cached 4,608-token prefixes shared a 4,096-token
checkpoint. Each build ran six switches in each of two fresh servers,
with a short unrelated request between switches to displace the active
state. The table covers the 12 measured switches per build.

| Metric | Before | After |
|:---|---:|---:|
| Cached tokens on each switch | 4,096 | 4,608 |
| Cache lookup and restore P50 (ms) | 111.2 | 32.2 |
| Prefill P50 (ms) | 380.7 | 106.8 |
| First text P50 (ms) | 400.0 | 124.3 |
| Total request P50 (ms) | 424.2 | 136.9 |

Every request returned the expected text. After inserting a third,
unrelated 4,608-token prefix, the older branch missed the cache in both
builds. The 18 stateful Responses checks passed on the candidate.

### Warm Start across parallel slots

A model's CPU or CUDA slots share its Warm Start snapshots, memory budget
and disk writer. A slot can restore a prefix captured by another slot.
Snapshot selection releases the memory lock before disk reads and model
work. CUDA releases its seat before queuing writes.

The CUDA comparison against `f98b949` used Qwen3.5-4B Q8_0 on the RTX
5070 Ti Laptop GPU, two slots and a memory-only prompt cache. The driver
stored a 4,525-token turn, occupied its original slot with a 4,885-token
cold prompt, then sent a 4,551-token continuation to the other slot.
Each build ran two transfers in each direction, with a fresh server for
every transfer.

| Continuation on the other slot | Before | After |
|:---|---:|---:|
| Reused tokens | 0 | 4,096 |
| First text P50 / P95 (ms) | 2,462.3 / 2,580.5 | 394.3 / 410.5 |
| Total request P50 (ms) | 2,538.1 | 931.5 |

Every continuation returned the expected verification code. A CPU trial
reused 704 tokens from a snapshot made on the other slot. In a disk-backed
CUDA trial, the second slot published a 4,096-token snapshot and restored
it after the server restarted. The shared budget and disk writer regressions
passed, along with 18 stateful Responses checks.

### Warm Start with a resident prefix

CPU and CUDA slots compare their resident prefix with in-memory Warm Start
snapshots. A restore must cost less than prefilling the extra tokens it
reuses, using measured prefill and restore rates. This lets a short resident
branch give way to a much longer saved prefix.

The CUDA comparison against `de785f3` used Qwen3.5-4B Q8_0 on the RTX 5070
Ti Laptop GPU with one slot and a memory-only prompt cache. Each server
saved the prefix of a 4,488-token request, then alternated between shorter
branches and the original request. Each build ran four short switches and
one near-length switch in each of two fresh servers. Every request returned
the expected text.

| Return to the 4,488-token request | Before | After |
|:---|---:|---:|
| Cached tokens with 1,152 resident tokens | 1,152 | 4,096 |
| First text P50 / P95 for those switches (ms) | 868.2 / 963.4 | 168.3 / 213.8 |
| Cached tokens with 4,032 resident tokens | 4,032 | 4,032 |
| First text median for the two near-length switches (ms) | 147.9 | 160.0 |

A CPU check with an 856-token request increased reuse from 288 to 832 tokens.
The candidate passed the 18 stateful Responses checks.

### CUDA requests during a disk snapshot read

Warm Start releases the CUDA device while the host reads, decodes and
verifies a disk snapshot during generation or Zero Wait. It reacquires the
device before uploading the restored state. The disk cost estimate times
the host read and decode.

The comparison against `dcc317c` used Qwen3.5-4B Q8_0 on the RTX 5070 Ti
Laptop GPU with two slots and with RAD-1 and Zero Wait disabled. Each build
ran four fresh servers, in two blocks of baseline, candidate, candidate,
baseline. Each server ran an isolated short request, then a short request
sent 40 ms after another slot started a request with a disk hit. Both builds
restored 4,096 tokens from the same 346 MB snapshot. Every response returned
the expected text.

| Metric (ms) | Before P50 | After P50 |
|:---|---:|---:|
| Short request first text during the restore | 227.6 | 65.9 |
| Short request device wait during the restore | 177.9 | <0.001 |
| Isolated short request first text | 55.9 | 54.7 |
| Request with the disk hit, first text | 471.5 | 415.0 |
| Snapshot lookup and restore | 261.6 | 260.5 |

Zero Wait read the snapshot and prepared a 4,480-token resident prefix that
generation reused. A checksum failure fell back to cold prefill while the
short request completed on the other slot. The 18 stateful Responses checks
passed on the candidate.

### Concurrent reads of the same Warm Start snapshot

Requests for the same published snapshot can share a read and its decoded
state. A reader that decodes a longer prefix can also serve a request for
an earlier checkpoint. Oversized files can be decoded to a requested prefix.
CUDA releases the device while a request reads or waits for the shared state.

The comparison against `c5a2d23` used two CUDA slots, Qwen3.5-4B Q8_0 and
the RTX 5070 Ti Laptop GPU, with RAD-1 and Zero Wait disabled. Each build ran
eight fresh servers, using alternating blocks and reversing the starting
build for the repeat. In
each server, a second request started about 35 ms after the first occupied
a slot. Both restored 4,096 tokens from the same 346 MB snapshot and
produced the expected text. The read and memory figures are the changes
in the Windows process counters over those requests.
[I/O counters](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-io_counters),
[memory counters](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters_ex).

| Metric | Before | After |
|:---|---:|---:|
| Process bytes read (MB, every trial) | 692.0 | 346.0 |
| Peak working set increase, median (MB) | 1,021.2 | 593.6 |
| First request, first text median (ms) | 497.8 | 460.7 |
| Second request, first text median / max (ms) | 618.0 / 639.6 | 570.0 / 1,147.7 |

In the slower candidate trial, the first request spent 1,036 ms in prefill,
including 275 ms for lookup and restore. In the repeat, the candidate's
second requests reached first text in 553.7 to 581.1 ms.

Two requests reused 10,240 and 9,216 tokens from one read of a snapshot that
expands to 1.49 GB. In the checksum check, both requests fell back after a
single read of the damaged file. A version 1 snapshot restored, and the
candidate passed all 18 stateful Responses checks.

### Disk restores with a resident prefix

Warm Start considers disk snapshots alongside memory snapshots and the
resident sequence. A disk restore has to save enough prefill time beyond
the resident prefix to cover reading, verification, decoding and restoring
the state. Candidate ranking and branch marks use the same prefix lookup.

The comparison against `a35ac25` ran Qwen3.5-4B Q8_0 on one CUDA slot of
an RTX 5070 Ti Laptop GPU with RAD-1 and Zero Wait disabled. A short request
left 800 reusable resident tokens. The following 12,496-token request
matched a 12,288-token snapshot on disk. Each build ran four fresh servers
in alternating order. All responses returned the expected text.

| Return to the 12,496-token request | Before | After |
|:---|---:|---:|
| Cached tokens | 800 | 12,288 |
| Snapshot bytes read (MB) | 0 | 1,036.0 |
| First text median (ms) | 3,388.1 | 919.8 |

A control with 12,224 resident tokens used the resident sequence in both
builds, with zero bytes read during the 12,496-token request. With a damaged
snapshot, the candidate failed the checksum and completed the request from
its 800 resident tokens.

### Retaining the decoded prefix of an oversized snapshot

Warm Start can keep a decoded prefix in the shared memory cache after
verifying the disk snapshot. The prefix is subject to the memory budget.
An exact request ending at that prefix runs from an earlier point to
produce its final logits.

The comparison against `6ebd623` used Qwen3.5-4B Q8_0 on one CUDA slot of an
RTX 5070 Ti Laptop GPU. The snapshot expands to 1.49 GB, above the 1 GiB
memory budget. Each build ran four fresh servers in alternating order,
with Zero Wait enabled and RAD-1 disabled. The first draft of the shorter
branch read the file in both builds. An unrelated request displaced the
live sequence before each repeat and before an independent generation.
Each repeat prepared 8,736 tokens. The independent generation reused 8,192
tokens and returned the expected text in every trial.

| Metric | Before | After |
|:---|---:|---:|
| Snapshot bytes read per repeat (MB) | 1,036.0 | 0 |
| Repeated Zero Wait prefill median (ms, 8 samples) | 844.5 | 227.9 |
| Independent generation first text median (ms, 4 samples) | 1,051.3 | 416.9 |

A regression removed the disk file after decoding the prefix and checked
the logits bit for bit on an extension and an exact-prefix request. Tests
also covered concurrent reads, checksum failure, version 1 files, and 18
stateful Responses checks.

### Warm Start selection for Zero Wait

Zero Wait compares the resident sequence with longer memory and disk
snapshots when a draft starts or changes. Batches of the same draft reuse
the selected starting point. A checkpoint can supply the full state for
draft prefill even when the cache has no logits at that position.

The comparison against `ff65695` used Qwen3.5-4B Q8_0 on an RTX 5070 Ti
Laptop GPU with one slot and RAD-1 disabled. A short request left 800
reusable resident tokens. The next draft matched a 12,288-token disk
snapshot. Each build ran four fresh servers in alternating order.

| Long draft | Before | After |
|:---|---:|---:|
| Draft prefill median (ms) | 3,415.6 | 899.3 |
| Snapshot bytes read (MB) | 0 | 1,036.0 |
| Tokens reused by the formal request | 12,480 | 12,480 |

A draft that grew from 1,248 prepared tokens took 3,318.8 ms before and
906.6 ms after. Both builds continued from a 12,224-token resident prefix
with zero snapshot bytes read. After an edit inside the restored prefix,
the formal request reused 8,736 tokens and returned the edited answer.
With a damaged snapshot, the candidate discarded the file and prepared
12,480 tokens from the resident prefix.

The CPU and CUDA Zero Wait regressions and the 18 stateful Responses
checks passed on the candidate.

### Zero Wait yields its slot during snapshot reads

Zero Wait returns the inference slot before reading and verifying a
snapshot on the host. The current draft compares the decoded snapshot
with the slot's resident prefix when it resumes. Each engine allows one
draft read at a time.

Against `2f3bc7e`, each build ran four fresh servers on the same
single-slot CUDA setup above. A short Responses request arrived after the
long draft had read 34–36 MB of a 1,036 MB snapshot. The two requests used
different prefixes. Both builds served the short request's expected text.

| Measurement | Before | After |
|:---|---:|---:|
| Short request queue median (ms) | 822.5 | 0.001 |
| Short request time to first text median (ms) | 876.8 | 36.8 |
| Long draft prefill median (ms) | 908.7 | 889.0 |
| Tokens reused by the subsequent long request | 12,288 | 12,480 |

A newer draft prepared 800 tokens while the old snapshot was still being
read. The old draft returned zero prepared tokens, and the next request
reused the newer draft's 800 tokens. In a separate run, the cache rejected
a damaged snapshot and prepared all 12,480 tokens by recomputing. The short
request started during the failed read and waited less than 1 ms for a slot.

### Warm Start reads verified blocks

Version 3 snapshots store independently checked 64 KiB blocks. A prefix
restore verifies each block it reads and seeks past whole blocks outside
the retained state. Selection estimates how much of the file the prefix
needs. Versions 1 and 2 still use their whole-file checksum.

The comparison against `fea50a2` used Qwen3.5-4B Q8_0 on one CUDA slot of
an RTX 5070 Ti Laptop GPU. Both files held the same 12,288-token payload,
which expands to 1.49 GB. The 9,216-token branch ran on four fresh servers
per build in alternating order. The 8,192-token branch ran twice per
build. All requests returned the expected text.

| Branch | Metric | Before | After |
|:---|:---|---:|---:|
| 9,216 tokens | Snapshot bytes read (MB) | 1,036.0 | 786.9 |
| 9,216 tokens | First text median (ms) | 982.1 | 877.9 |
| 8,192 tokens | Tokens reused | 0 | 8,192 |
| 8,192 tokens | First text median (ms) | 2,550.4 | 822.3 |

The 8,192-token restore read 703.7 MB. Controls restored all 12,288 tokens
from version 3, the 9,216-token branch from version 2, and all 4,096 tokens
from a version 1 file. Each control read its entire file.

### Vulkan Zero Wait

Vulkan prepares draft tokens on an idle inference slot. An edited draft
can return to an earlier checkpoint by restoring the recurrent and
windowed layers that the checkpoint holds. A disk-backed draft releases
the slot while it reads the snapshot.

The comparison against `95b45e7` used Qwen3.5-4B Q8_0 on one slot of an
RTX 5070 Ti Laptop GPU with cooperative matrices and RAD-1 disabled.
Each build ran four fresh servers in alternating order. The driver sent
a Responses request after its draft had finished. Every request
returned the expected text.

| Measurement | Before | After |
|:---|---:|---:|
| Tokens prepared and reused | 0 | 3,840 |
| Prefill after sending, median (ms) | 1,339.2 | 78.3 |
| First text after sending, median (ms) | 1,347.7 | 80.3 |

With Warm Start disabled, an edited 2,390-token request reused 2,304
tokens when the edit itself was drafted on the matrix path. The scalar
path cut the existing draft back to a 2,048-token checkpoint and reused
that when the edited request arrived. A stored continuation also reused
3,072 of its 3,188 tokens.

After restarting a server with a saved snapshot, a draft read 493.4 MB
and prepared 5,632 tokens. An unrelated request arrived during the read,
entered the slot with less than 1 ms of queue time and returned the
expected text. The long request then reused those 5,632 tokens.

### Vulkan resident continuations

The matrix path can reuse the resident prompt after a reply. On models
with recurrent or windowed layers, it saves a checkpoint before the
final prompt batch. The next request restores the matching prefix and
prefills the remaining tokens, including any part of the reply that the
chat template includes in the history.

The comparison against `3330727` used Qwen3.5-4B Q8_0 on one slot of an
RTX 5070 Ti Laptop GPU with cooperative matrices, with Zero Wait and
RAD-1 disabled. Each build was measured on four fresh servers with Warm
Start disabled and two with Warm Start enabled. A 4,059-token Responses
request generated seven tokens. Its next turn, sent with
`previous_response_id`, took 4,079 input tokens.

| Warm Start | Measurement | Before | After |
|:---|:---|---:|---:|
| Disabled | Parent prefill, median (ms) | 1,222.2 | 1,250.1 |
| Disabled | Continuation tokens reused | 0 | 3,840 |
| Disabled | Continuation prefill, median (ms) | 1,211.0 | 85.0 |
| Disabled | Continuation first text, median (ms) | 1,233.1 | 113.0 |
| Enabled | Continuation tokens reused | 3,840 | 3,840 |
| Enabled | Continuation prefill, median (ms) | 102.3 | 81.8 |
| Enabled | Continuation first text, median (ms) | 127.5 | 104.2 |

The real-model test compares greedy output, seeded output, and the bits
of sampled token log probabilities against a cold prefill. The Responses
checks also cover a drafted continuation, a change to the instructions,
and a repeated prompt. The same Vulkan build passed 18 stored Responses
checks, including history recovery and tool continuations after a server
restart.

### Repeated image history

The server keeps a bounded cache of image embeddings per loaded projector,
following the cross-request reuse idea in [Basalt](https://github.com/jesdga95/basalt/pull/1921).
An image matches by its encoded bytes. A rolling history reuses the old
images and encodes the new ones.

Measured on Windows with an RTX 5070 Ti, Qwen3.5-4B Q8_0, the F32 projector,
and eight CPU threads. The server used the Vulkan backend, whose image
requests run on the CPU. Four fresh servers alternated in before/after/
after/before order against `e099a39`, with six measured samples per case
per server. Each request used three distinct 224×168 PNG frames. The
rolling case replaced one frame per request and retained the other two.
Warm Start, Zero Wait and RAD-1 were disabled for both builds.

| Request latency, median over 12 samples per build | Before (ms) | After (ms) |
|---|---:|---:|
| Count input tokens, three repeated frames | 1,505.1 | 15.8 |
| Count input tokens, two retained frames and one new frame | 1,523.9 | 569.1 |
| Stream first text, three repeated frames | 3,167.1 | 1,930.2 |

The two builds returned the same token counts, greedy replies and candidate
log probabilities. For an all-new history, the four-server run measured
1,550.0 and 1,683.1 ms. A separate check alternated 16 matched cold requests
between two resident CPU servers. It measured 1,399.8 and 1,422.9 ms, with a
median paired change of +1.64%.

Use `POST /v1/responses/input_tokens` with three inline images for the token
count measurements and streamed `POST /v1/responses` with greedy generation
for first text. Prime the repeated and rolling cases once before measuring.

### Multimodal prompt prefill on the GPU

Vulkan runs image embedding rows and text tokens through its prompt passes.
Grid rotary positions continue across image and text entries, while the
physical token positions still index the attention caches. Image embedding
reuse applies in each build below.

On the same RTX 5070 Ti, the benchmark used Qwen3.5-4B Q8_0 with the F32
projector, eight CPU threads and three cases using 224×168 PNGs. Each
median combines two fresh servers, five measured requests per case per
server. Warm Start, Zero Wait and RAD-1 were disabled. CUDA used NVIDIA's
13.3 compiler targeting `sm_120` and ran the vision projector on the GPU.

| Streamed first text, median (ms) | Vulkan before | Vulkan mixed prompts | CUDA |
|---|---:|---:|---:|
| Three repeated frames | 1,390.0 | 166.7 | 116.7 |
| Two retained frames and one new frame | 1,865.4 | 637.3 | 125.8 |
| One new frame | 1,221.1 | 555.8 | 82.3 |

All builds returned the same greedy text in these requests. A real-model
Vulkan test checks that the positions following two differently shaped
images survive decoding, state restore and rollback. The HTTP samples
measure inference from request submission to first visible text.

### CUDA encoding of new frames at a fixed cadence

The Qwen3-VL projector reuses its GPU work area for successive frames of the
same prepared size. It records the encoder kernels in a CUDA graph on the
first reuse and launches the graph after each subsequent pixel upload.

On the same RTX 5070 Ti, `/v1/responses/input_tokens` measured one new PNG
per request at 200 ms intervals. Four fresh CUDA servers ran in
before/after/after/before order with twenty samples per size after three
warm-up requests. The test generated all PNGs before starting the servers.
Each measured frame had unique bytes, so every sample encoded its image.

| Source size | Before CUDA work reuse (ms) | With CUDA work and graph reuse (ms) |
|---|---:|---:|
| 224×168 | 31.36 | 29.39 |
| 448×224 | 46.57 | 44.06 |

Both builds returned the same input token counts. The CUDA projector test
compares the embedding bits before and after reuse, with different pixels
at the same size and with a change in prepared size.

### Reusing a resident multimodal prefix

CUDA and Vulkan can keep up to two checkpoints at image boundaries in the
resident prompt. Each cache hit checks the text tokens, image positions,
image bytes and the projector identity. The device restores the sequence
to the matching boundary and processes the remaining prompt. The design
follows Basalt's visual-prefix reuse. [Basalt PR #1912](https://github.com/jesdga95/basalt/pull/1912)

The benchmark used the same RTX 5070 Ti, Qwen3.5-4B Q8_0 and F32 projector.
Each request used eleven 224×168 PNGs. The replacement case kept ten
images and sent a fresh final image. The follow-up case kept all eleven
images and edited the question after them. Both cases used streaming
`POST /v1/responses` with greedy sampling. The two builds already reused
image embeddings. Warm Start, Zero Wait and RAD-1 were disabled.

| Backend | Request | Reused tokens | First text before (ms) | First text after (ms) |
|---|---|---:|---:|---:|
| CUDA | New final image | 374 of 433 | 305.4 | 71.8 |
| CUDA | Follow-up question | 409 of 435 | 299.7 | 53.9 |
| Vulkan | New final image | 374 of 433 | 1,044.2 | 622.1 |
| Vulkan | Follow-up question | 409 of 435 | 485.0 | 70.6 |

Each median pools sixteen measured requests per build from four fresh
processes in before/after/after/before order. Changing the size of the
final image retained the earlier checkpoint. Replacing the first image
or dropping it from the history produced a cold prefill. Seeded sampling
returned the same text and log probabilities with and without a hit.

Separate CUDA replays kept eight pairs of 224×168 and 112×112 PNGs and
replaced both final images at each request. The baseline reused state
from a checkpoint immediately before the final image. Changing the
preceding image invalidated it. Each request decoded twenty tokens.
Each model and build served 48 measured requests across two fresh
processes. The 4B model used the F32 projector on CUDA. The 9B model
used the BF16 projector on the CPU in both builds.

| Model | Reused tokens | Complete response median before → after (ms) | Complete response p95 before → after (ms) |
|---|---:|---:|---:|
| Qwen3.5-4B Q8_0 | 444 of 537 | 580.2 → 246.5 | 602.7 → 256.7 |
| Qwen3.5-9B Q4_K_M | 444 of 537 | 1,191.6 → 773.1 | 1,232.2 → 791.9 |

The replies and input counts agreed across all runs. These measurements
use synthetic images and include the local HTTP response, image encoding,
prefill and decoding.

### CUDA vision projection for Qwen3.5-9B

The Qwen3.5-9B BF16 projector has 4,304 feed-forward channels. Adding
sixteen zero channels at upload allows CUDA to run that layer with its
32-element alignment. The same two-image replay used 444 cached tokens
and twenty output tokens per request in both builds.

| Device for vision encoding | Complete response median (ms) | Complete response p95 (ms) |
|---|---:|---:|
| CPU | 772.0 | 788.1 |
| CUDA | 284.9 | 301.1 |

Each build served 48 measured requests across two fresh processes. Input
token counts and output token counts agreed. One of the 24 distinct
requests changed the comma spacing of a generated list on CUDA, giving
a shorter list at the twenty-token cap. Each device reproduced its own
output on the repeated run. Server time outside prefill and decoding
fell from a median of 522.9 ms to 38.4 ms.

### CUDA batches for mixed image and text prompts

Single-GPU CUDA prefill keeps only the model state of earlier prompt
batches. For models with grid rotary positions it packs adjacent text
and image rows that already used the short-batch kernels. Each row keeps
its rotary coordinates, and each wide pass keeps its original boundaries.
The split between short and wide batches follows the arithmetic invariance
principle in [Basalt's batching design](https://github.com/jesdga95/basalt/blob/main/docs/architecture/continuous.md#row-classes).

The two-image replay used the same RTX 5070 Ti, projectors and image sizes
as above. Both builds reused 444 of 537 tokens and generated twenty tokens
per request. Each result pools 48 requests per build from four fresh
processes in before/after/after/before order. Warm Start, Zero Wait and
RAD-1 were disabled in both builds.

| Model | Prefill median before → after (ms) | Decode median before → after (ms) | Complete response p95 before → after (ms) |
|---|---:|---:|---:|
| Qwen3.5-4B Q8_0 | 102.1 → 84.4 | 183.5 → 182.3 | 344.0 → 329.6 |
| Qwen3.5-9B Q4_K_M | 128.4 → 107.7 | 203.2 → 203.9 | 417.8 → 397.8 |

Rebuilding the 18-image prompt with warm image embeddings reduced the
median time to first visible text from 562.7 to 429.7 ms on 4B and from
743.8 to 602.4 ms on 9B. Each build and model served sixteen measured
requests across two fresh processes. The prompt used a 448×224 frame
and a 112×112 crop for the final pair. Seeded tests matched the sampled
tokens and candidate log probabilities after replacing, resizing or
trimming images. The CUDA integration test compares the hidden states
and logits bitwise between packed and separate inputs.

### Visual prefix reuse after embedding eviction

The server can match a prompt using the content hashes and grids of
previously encoded images. After selecting the slot, it loads embedding
rows only for complete images outside the reusable prefix. Embeddings
still share the 64 MiB cache per projector. This applies the lazy loading
idea discussed for Basalt's media cache. [Basalt issue #1919](https://github.com/jesdga95/basalt/issues/1919)

The CUDA replay used Qwen3.5-9B Q4_K_M with the BF16 projector on the same
RTX 5070 Ti. Eight observations kept a 1024×640 frame and a 320×256 crop
each. The ninth pair changed on every measured request. The eighteen image
embeddings together accounted for about 101 MiB of FP32 rows. Both builds
reused 5,796 of 6,558 prompt tokens and generated twenty tokens in the
replacement test. Warm Start, Zero Wait and RAD-1 were disabled.

| Local HTTP latency, median | Before (ms) | After (ms) |
|---|---:|---:|
| Replace the final pair, first text | 3,077.5 | 635.9 |
| Replace the final pair, complete response | 3,301.3 | 855.3 |
| Same images with a new question, first text | 2,860.0 | 72.1 |
| Count the known prompt's tokens | 2,798.7 | 14.5 |

Four fresh processes ran in before/after/after/before order. Each build
served twelve replacements and two each of the follow-up and count
requests. In the replacement traces the median time outside model
prefill and decoding fell from 2,761.9 to 315.7 ms. Both builds returned
the same generated text, token counts and reused prefix lengths.
Seeded comparisons also matched the sampled tokens and candidate log
probabilities after resizing a tail image, changing an earlier image,
and trimming the history. The malformed PNG check returned HTTP 400 in
both builds.

### CUDA vision workspaces for alternating image sizes

The Qwen projector keeps up to two workspaces and their CUDA graphs for
recurring image grids, with a 384 MiB cap on retained device buffers. A
workspace over the cap is temporary. If an allocation runs out of device
memory, the projector releases its retained workspaces and retries once.
Basalt similarly makes room before retrying a vision workspace allocation.
[Basalt PR #515](https://github.com/jesdga95/basalt/pull/515)

The 9B projector uses a specialized FP32 attention kernel for its
72-element heads. It reads each tile's softmax weights once across the
three value stripes and preserves the key order of every accumulation.
At 2,560 patches, the CUDA event time for one attention layer on an RTX
5070 Ti decreased from 3.64 to 3.00 ms. Tests compare the generic and
specialized results bitwise for both partial and full tiles.

The same GPU served `/v1/responses/input_tokens` with fresh pixels on each
request. Each model and size pair used 48 measured requests per build,
across four fresh processes in before/after/after/before order. The table
uses input image sizes before preprocessing and includes image decode
and local HTTP overhead.

| Model | Frame and crop | Median before → after (ms) | p95 before → after (ms) |
|---|---|---:|---:|
| Qwen3.5-9B Q4_K_M | 1024×640 and 320×256 | 234.3 → 203.9 | 243.2 → 214.2 |
| Qwen3.5-9B Q4_K_M | 224×168 and 112×112 | 49.1 → 46.7 | 62.8 → 48.9 |
| Qwen3.5-4B Q8_0 | 1024×640 and 320×256 | 190.5 → 177.0 | 202.0 → 193.1 |
| Qwen3.5-4B Q8_0 | 224×168 and 112×112 | 31.25 → 31.27 | 43.8 → 33.6 |

In the 18-image prefix replay above, the 9B builds each served sixteen
requests that replaced the final frame and crop. Both reused 5,796 of
6,558 input tokens and generated twenty tokens. Median time to first
visible text went from 445.1 to 418.4 ms. The complete response median
went from 595.6 to 571.3 ms. The generated text and token counts matched.
Seeded runs also matched sampled tokens and candidate log probabilities
after replacing the final images, resizing, editing earlier observations
and trimming the history.

### CUDA tiles for FP16 vision projections

FP16 projections use 32×64 CUDA tiles for up to 2,560 inputs and 128×128
tiles for larger products. Both load fragments with `ldmatrix` and keep
the same two FP16 parts per input value and FP32 accumulation order.
Basalt reported the same numerical output after shrinking a Qwen4
prefill tile. [Basalt 0.7.2 release notes](https://github.com/jesdga95/basalt/releases/tag/v0.7.2)

Direct CUDA tests compared the previous and new products bitwise across
48 matrix shapes, including partial tiles. On the RTX 5070 Ti, the 9B
vision feed-forward down product (1,152 rows of 4,320 values) took 0.259
→ 0.048 ms for 64 inputs and 0.834 → 0.637 ms for 2,560 inputs.

The same GPU ran the Qwen3.5-9B Q4_K_M token-count benchmark above with
the BF16 projector and both workspace reuse and specialized attention
enabled in each build. Each size pair used 48 fresh image pairs per
build, across four processes in before/after/after/before order.

| Frame and crop | Median before → after (ms) | p95 before → after (ms) |
|---|---:|---:|
| 1024×640 and 320×256 | 206.0 → 178.4 | 218.9 → 192.3 |
| 224×168 and 112×112 | 47.2 → 31.3 | 58.8 → 33.7 |

Both 18-image replays replaced the last frame and crop and generated
twenty tokens. The large replay used 16 measured requests per build
and reused 5,796 of 6,558 input tokens. The small replay used 24 per
build and reused 444 of 537 input tokens.

| Replay | First visible text median before → after (ms) | Complete response median before → after (ms) |
|---|---:|---:|
| Large frame and crop | 420.9 → 402.2 | 575.6 → 555.2 |
| Small frame and crop | 134.5 → 111.2 | 282.1 → 263.1 |

The builds returned the same text and token counts. The large replay
also matched sampled tokens and candidate log probabilities through
resizing an image, replacing an earlier image and trimming the history.

### CUDA tiles for Q4_K and Q6_K prefill

On SM120, standalone Q4_K and Q6_K products with a reduction axis at least
as long as the output axis use 64×96 tiles for 65 to 96 inputs. Products
of 128 or 192 inputs use the 64×64 tile. Basalt also chooses narrower
prefill tiles that preserve output bits. [Basalt 0.7.2 release notes](https://github.com/jesdga95/basalt/releases/tag/v0.7.2)

CUDA event probes on the 18-image 9B replay attributed about 70 ms to
feed-forward layers and their input normalization over three prefill
batches of 512, 128 and 80 rows. On the same RTX 5070 Ti, direct tests
with Qwen3.5-9B Q4_K_M weights compared the tile outputs bitwise.

| Down projection, 4,096 output rows of 12,288 values | Inputs | Before (ms) | After (ms) |
|---|---:|---:|---:|
| Q4_K | 80 | 0.165 | 0.109 |
| Q6_K | 80 | 0.261 | 0.133 |
| Q4_K | 128 | 0.179 | 0.121 |
| Q6_K | 128 | 0.310 | 0.167 |

The large frame and crop replay used 32 measured requests per build,
across four processes in before/after/after/before order. Both builds
reused 5,796 of 6,558 input tokens and generated twenty tokens. The
prefill stage is measured on the server. First text and complete responses
are measured by the loopback HTTP client.

| Latency | Median before → after (ms) | p95 before → after (ms) |
|---|---:|---:|
| Model prefill | 192.8 → 185.0 | 194.7 → 187.3 |
| First visible text | 363.2 → 362.1 | 371.6 → 365.9 |
| Complete response | 503.5 → 501.6 | 511.8 → 507.2 |

The builds matched generated text, token counts and prefix lengths.
Seeded output and candidate log probabilities also matched after
resizing, replacing and trimming images.

### Device-resident CUDA image prefix checkpoints

The CUDA server can retain a single-device model's delta-rule matrices
and active convolution windows at recurring image boundaries. Full
attention keeps its existing prefix rows. The device snapshots have a
128 MiB budget per slot and leave the model's device reserve free.
Other layouts and memory pressure use host checkpoints. Basalt also
copies a resident slot's cache and running state directly on the device.
[Basalt session hooks](https://github.com/jesdga95/basalt/blob/main/docs/architecture/continuous.md#the-hooks-a-model-provides)

One Qwen3.5-9B checkpoint held 50.25 MiB. The same CUDA process alternated
host and device checkpoints on an RTX 5070 Ti, with 16 measured operations
per path and a stream synchronization before and after each operation.

| Operation | Host median (ms) | Device median (ms) |
|---|---:|---:|
| Save checkpoint | 14.46 | 1.66 |
| Restore checkpoint | 4.81 | 0.56 |

In the same-process prefill test, the model restored 5,796 cached text
tokens and consumed 640 frame rows, 80 crop rows and the trailing text.
The median over sixteen runs per path was 207.7 ms with host checkpoints
and 200.3 ms with device checkpoints. The logits matched bitwise.

The 18-image HTTP replays used four fresh processes in
before/after/after/before order. The 9B 1024×640 frame and 320×256 crop
replay reused 5,796 of 6,558 tokens and served 32 requests per build.
The 4B Q8_0 224×168 frame and 112×112 crop replay reused 444 of 537 tokens
and served 24 requests per build. Its server prefill statistics use 22
records per build because process shutdown cut the last timing record
of each trial short.

| Replay | Server prefill median before → after (ms) | First visible text median before → after (ms) |
|---|---:|---:|
| Qwen3.5-9B, large images | 194.8 → 191.6 | 378.4 → 377.0 |
| Qwen3.5-4B, small images | 61.4 → 56.3 | 91.6 → 90.1 |

Server prefill p95 was 207.7 → 209.1 ms on 9B and 62.8 → 58.2 ms on 4B.
Both builds returned the same generated text and prefix lengths.
Seeded 9B comparisons also matched the sampled tokens and candidate log
probabilities after resizing, replacing and trimming images.

### CUDA attention chunks in single-token decode

On SM120, a decoder with sixteen 256-wide query heads and four KV heads
uses four warps per 64-position chunk with a full f16 cache of at least
128 chunks. Each warp updates one of the four existing
softmax streams for two query heads. The first warp merges those streams
in their original order. Basalt likewise splits decode attention at
fixed positions so the sum order is independent of the decode window.
[Basalt attention precision](https://github.com/jesdga95/basalt/blob/main/docs/precision/qwen38-27b.md#where-each-stage-rounds)

On an RTX 5070 Ti, one CUDA process alternated the two chunk kernels at
each length. The table shows the median of 12 CUDA-event intervals of 32
launches per kernel. The attention outputs after combining the chunks
matched bitwise.

| Cache capacity | Positions attended | Previous (µs) | Four warps per chunk (µs) |
|---:|---:|---:|---:|
| 8,192 | 512 | 15.41 | 10.07 |
| 8,192 | 2,048 | 15.30 | 11.42 |
| 8,192 | 6,558 | 28.83 | 22.71 |
| 8,192 | 8,192 | 28.95 | 26.85 |
| 32,768 | 16,384 | 92.33 | 90.24 |
| 32,768 | 32,768 | 186.18 | 183.91 |

The Qwen3.5-9B Q4_K_M HTTP replay used 18 images per request, reusing
5,796 of 6,558 prompt tokens and producing 20 tokens. Four fresh server
processes in before/after/after/before order served 32 measured requests
per build. Server decode was 150.8 → 151.3 ms at the median and
168.5 → 161.0 ms at p95. The client's median complete response was
535.6 → 527.6 ms. Generated text, token counts and seeded candidate log
probabilities matched, including after resizing, replacing and trimming
images.

The CUDA tests also cover 512-wide Q8_0 KV heads. Their row loads now read
all sixteen quantized values per lane. The tests compare caches with
Q8_0 keys, values, and both against f16 during prefill and decode.

### Qwen vision attention and projection buffers on CUDA

The 72-wide attention kernel transfers four FP32 key and value elements
at a time. It pads each shared key by a full vector and accumulates the
dimensions and keys in the same order. The CUDA tests compare all output
bits to scalar attention for eight row counts from 1 to 2,560.

Qwen projectors reuse one input buffer and one projection buffer across
layers, including the final merger. Float-only projectors skip the Q8
copy of the activations. Mixed projectors keep it. The reuse follows
the same lifetime rule as [Basalt 0.7.0](https://github.com/jesdga95/basalt/releases/tag/v0.7.0).
Each projection finishes reading a buffer before its next writer runs
on the same stream.

The table counts allocated device arrays for the two retained image grids
(1,024×640 and 320×256). It excludes weights, CUDA graph overhead, the
language model and its caches.

| Qwen3.5 projector | Previous (MiB) | Reused (MiB) | Saved (MiB) |
|---|---:|---:|---:|
| 9B BF16 | 241.26 | 120.26 | 121.00 |
| 4B F32 | 219.22 | 112.52 | 106.70 |

On an RTX 5070 Ti with Qwen3.5-9B Q4_K_M and the BF16 projector,
four fresh servers ran in after/before/before/after order against
`0e89fd7`. The token-count test used 48 fresh image pairs per size
per build. The streaming test used 40 requests per build, replacing
the last frame and crop of an 18-image history. Each request reused
5,796 of 6,558 input tokens and generated 20 tokens.

| Measurement | Median before → after (ms) | p95 before → after (ms) |
|---|---:|---:|
| Token count, 1,024×640 and 320×256 | 172.62 → 157.73 | 179.35 → 164.79 |
| Token count, 224×168 and 112×112 | 31.30 → 31.31 | 33.04 → 33.30 |
| First visible text, large images | 373.16 → 355.10 | 393.02 → 364.63 |
| Complete response, large images | 522.78 → 503.67 | 537.92 → 517.89 |

The generated text, cache lengths, seeded samples and candidate log
probabilities matched, including after resizing, replacing and trimming
images. Small image pairs showed no measurable median speedup.

The 4B F32 projector uses 64-wide heads and keeps its existing attention
kernel. With 40 pairs per size per build, the median token-count latency
was 172.68 → 171.81 ms for large images and 31.49 → 31.30 ms for small
ones. Its main gain was lower memory use.

For a text-only reference on the same GPU, `kinetic bench` used CUDA,
three repetitions (best reported), 512 prompt tokens and 128 generated
tokens. The command disabled RAD-1, Warm Start, Zero Wait, Shortlist,
Torque and Convoy. The context depth applies to generation.

| Model | Prompt (tok/s) | Generation at depth 0 (tok/s) | At 6,144 | At 32,768 |
|---|---:|---:|---:|---:|
| Qwen3.5-9B Q4_K_M | 7,151 | 105.51 | 105.24 | 93.68 |
| Qwen3.5-4B Q8_0 | 11,869 | 121.08 | — | — |

## Share your numbers

Results from other hardware are welcome. Open a
[performance issue](https://github.com/Veloresearch/kinetic/issues/new?template=performance.yml)
with the script's output, or the two commands above and their output, your
CPU, GPU, RAM and driver version, and the llama.cpp build you compared with.
