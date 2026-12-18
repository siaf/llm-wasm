# Run the benchmarks yourself

All published numbers come from two machines, an AMD laptop and an Apple M4 Max ([white paper](white-paper.md), §5 and
§11). Measurements by other people on other hardware are welcome, including where llm.wasm loses or fails. One command
measures llm.wasm in your browser and native llama.cpp on the same machine, with the same model files and prompt.

## Run it

You need Git, Node 22, Google Chrome (or Edge) and an up-to-date GPU driver. Nothing is installed outside the repository
folder, and nothing is uploaded.

```sh
git clone https://github.com/siaf/llm-wasm && cd llm-wasm
npm ci
npm run bench:kit -- --label my-pc
```

`--label` names your machine in the results. Plug the machine in, choose its best-performance power mode and close other
programs: both engines use every core, and other work makes the numbers meaningless. The script waits for an idle CPU and
warns you if it doesn't get one.

| machine | options to add | download | time |
|---|---|---:|---|
| any | none (`minimal`: Qwen3-0.6B and Qwen3.5-0.8B) | 1.7 GB | ~20–25 min |
| AMD Strix Halo, 64–128 GB | `--machine strix-halo` | 46 GB | ~1–1.5 h |
| Apple Silicon, 64 GB or more | `--machine m4` | 46 GB | ~1–1.5 h |
| NVIDIA, 16 GB or more of VRAM, 36 GB or more of RAM | `--machine 4090 --budget 15` | 46 GB | ~1–1.5 h |

Times exclude the download. The larger sets add four mid-size models and Qwen4-35B-A3B. `--budget` is the GPU memory
llm.wasm may use for Qwen4, in GB: your card's VRAM minus about 1, because WebGPU doesn't report it. A card that holds the whole
model (48 GB or more) can use `--budget none --n-cpu-moe 0`.

Useful options:

- `--dry-run` lists the downloads and stops.
- `--fidelity` also checks accuracy (below).
- `--models qwen4-35b-a3b-ud-q4_k_m` runs only the models you name.
- `--channel msedge` uses Edge.
- `--backend cuda` compares with llama.cpp on CUDA. The default is Vulkan on Windows and Linux, CUDA for `4090` and Metal on a Mac.
- `--gpu-only` skips the CPU engines, for rented machines with a few shared cores.

If the browser part stops, run the same command again: it continues with what's missing. An engine that was running at
that moment is recorded as crashed and skipped for that model.

## Check accuracy too

Add `--fidelity`. It feeds the same tokens to llm.wasm (CPU and WebGPU) and to llama.cpp on the CPU, then compares the
predicted distributions at every position: KL divergence, top-1 agreement and perplexity. It also compares llama.cpp on
your GPU with llama.cpp on your CPU. That "floor" shows how much two correct implementations differ, so judge
llm.wasm's number against it. Method and reference values: [evals](evals.md).

It runs on Qwen3-0.6B by default. Name other models with `--fidelity qwen3-0.6b-q8_0,qwen3.5-0.8b-q8_0`.

## Read the results

The script ends with `results/kit-report-<label>.md` and `results/bench-<label>-<date>.tgz`.

- **Compare within one run.** Clocks and temperature move absolute numbers by 5–15 % between sessions, so use the ratio
  of llm.wasm to llama.cpp from the same run.
- **Small gaps are ties.** Each number is a median of 3 runs (2 for Qwen4).
- **Compare like with like.** Set llm.wasm on WebGPU against llama.cpp on the GPU, and the wasm engine against llama.cpp
  on the CPU (`ngl` 0).
- **Qwen4 drafts tokens.** llm.wasm uses speculative decoding on Qwen4 when it helps; `llama-bench` doesn't. For a run
  without it, use the browser page by hand with `&spec=0` ([run list](../bench/RUNS.md)).
- **The report's reference column** is our AMD laptop, not your machine.

## Share them

Open an issue with the [Benchmark results form](https://github.com/siaf/llm-wasm/issues/new/choose) and attach the
`.tgz`. It contains the raw numbers, the commit, and your CPU, RAM, GPU, driver, OS and browser versions. Your host name
is never recorded, and your home folder's path is replaced by `~`.

You can also publish them yourself. Please name the commit, the browser version and the llama.cpp build, all of which
are in the files.

## No WebGPU adapter

The script checks this first and stops before downloading anything.

- **Linux:** Chrome leaves WebGPU and Vulkan off on many GPUs. The script starts it with `--ignore-gpu-blocklist
  --enable-unsafe-webgpu --enable-features=Vulkan`, a combination
  [reported to work](https://huggingface.co/spaces/LiquidAI/LFM2-VL-WebGPU/discussions/2) on a Radeon 8060S under Ubuntu. We haven't
  tested Linux ourselves. Check that `vulkaninfo --summary` lists your GPU. Pass more flags with `--chrome-arg=--flag`.
- **Windows laptops with two GPUs:** set Chrome to "High performance" in Settings → System → Display → Graphics.
- **To measure the CPU engines only:** add `--no-webgpu`.

## Not measured yet

| hardware | what it would show |
|---|---|
| AMD Strix Halo, 128 GB | whether decode scales with about 2.9× the memory bandwidth of our AMD laptop; the larger Qwen4 quants |
| NVIDIA GPUs | WebGPU against CUDA; Qwen4 with part of its experts in RAM |
| Discrete AMD and Intel GPUs | the same, against Vulkan |
| x86 CPUs without AVX-512 | the CPU engine against llama.cpp's AVX2 code |
| Any Linux desktop | Chrome's Vulkan path |
