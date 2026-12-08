# Subgroup-matrix (chromium-experimental-subgroup-matrix) on the Radeon 860M (AMD, 2026-12-08): not offered

`node scripts/gpu-sgmat-bench.mjs --runs 2` (the Mac's `4a338b8`), Chrome 158 on Windows 11 with `--enable-unsafe-webgpu`,
Radeon 860M (RDNA 3, Adrenalin driver, Dawn on D3D12): the adapter offers `subgroups` and `subgroup-size-control`
(sizes 32-64) but **not** `chromium-experimental-subgroup-matrix`, and `adapter.info.subgroupMatrixConfigs` is empty, so
no kernel could run. Also tried with `--use-webgpu-adapter=vulkan`, `--enable-features=Vulkan --use-vulkan=native` and
`--enable-dawn-features=use_dxc`: same feature list (Chrome on Windows exposes the D3D12 adapter for WebGPU here).

So on this machine there is nothing to gain over the autotuned prefill matmul (int8 `dot4I8Packed` 64x128 tiles) until
Chrome exposes subgroup matrices on D3D12 (or WebGPU on Vulkan on Windows). llama.cpp Vulkan's prefill advantage on this
iGPU comes from `KHR_cooperative_matrix` (WMMA), which WebGPU doesn't reach here. NVIDIA / D3D12 (Intel laptop): to check.
