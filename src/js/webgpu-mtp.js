// Qwen4 MTP (nextn) draft block input for the WebGPU backend, imported by webgpu.js only when speculative decoding is on:
// per row t and hc stream s, [rmsnorm(embedding_t) * enorm | rmsnorm(h_t) * hnorm (over the whole hc * dim residual),
// stream s] - the eh_proj input of llama.cpp's qwen4exp graph_mtp.
import { RED } from './webgpu-kernels.js';

export const mtpIn = () => /* wgsl */ `
struct PI { dim: u32, hc: u32, eps: f32, en: u32, hn: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<uniform> p: PI;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> MH: array<f32>;
@group(0) @binding(3) var<storage, read> SP: array<f32>;
@group(0) @binding(4) var<storage, read_write> EH: array<f32>;
${RED('red', 256, (a, b) => `${a} + ${b}`)}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let s = wid.x;
  let t = wid.y;
  let hd = p.hc * p.dim;
  var se = 0.0;
  for (var i = li; i < p.dim; i += 256u) { let v = X[t * p.dim + i]; se += v * v; }
  let ie = 1.0 / sqrt(red_all(se, li) / f32(p.dim) + p.eps);
  var sh = 0.0;
  for (var i = li; i < hd; i += 256u) { let v = MH[t * hd + i]; sh += v * v; }
  let ih = 1.0 / sqrt(red_all(sh, li) / f32(hd) + p.eps);
  let o = (t * p.hc + s) * 2u * p.dim;
  for (var i = li; i < p.dim; i += 256u) {
    EH[o + i] = X[t * p.dim + i] * ie * SP[p.en + i];
    EH[o + p.dim + i] = MH[t * hd + s * p.dim + i] * ih * SP[p.hn + s * p.dim + i];
  }
}`;
