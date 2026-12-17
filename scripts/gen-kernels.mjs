// Generates the unrolled matrix kernels of src/wat/llm.wat (the region between the
// `;; @gen-kernels:begin` and `;; @gen-kernels:end` markers) and rewrites that region in place.
// llm.wat stays the committed source of truth; this script only saves writing out the unrolled
// bodies (8 column quads per block, 2 row halves, 4 tokens) one by one.
//
//   node scripts/gen-kernels.mjs            rewrite the region
//   node scripts/gen-kernels.mjs --check    exit 1 if the region is out of date
//
// Layout "Q8_0x8" (see the header of llm.wat): rows in groups of 8; per group and 32-column
// block b, 256 bytes: byte (h, k, r, j) at h*128 + k*16 + r*4 + j holds W[8g + 4h + r][32b + 4k + j]
// (h = row half, k = column quad, r = row in half, j = byte in quad). One v128 load = 4 rows x 4
// columns, so relaxed_dot_i8x16_i7x16 against a 4-byte x quad splatted to all lanes yields the
// 4 row sums in its 4 lanes directly (no horizontal reduction). Scales: f16, 8 per group-block
// (16 bytes, row order), converted exactly as (bits << 13) * 2^112.
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const file = fileURLToPath(new URL('../src/wat/llm.wat', import.meta.url));
const Z = '(v128.const i64x2 0 0)';
const C112 = '(v128.const f32x4 0x1p112 0x1p112 0x1p112 0x1p112)';
const lines = (a) => a.filter(Boolean).join('\n');
// Column quads per k-loop iteration (8 = fully unrolled block): decode kernels are DRAM-bound,
// rolling them costs < 5% in cache and nothing from DRAM; the 4-token prefill kernels are
// compute-bound and lose 10-25% when rolled (GEMM 72 / 62-67 / 55 GMAC/s at U = 8 / 2 / 1).
const U_MV = Number(process.env.ROLL_MV || 8), U_MM = Number(process.env.ROLL_MM || 8);
let U = 8;
// Wrap the quad bodies of one block: unrolled when U == 8, else a loop of 8/U iterations that
// advances the given pointers by 4*U (x) / 16*U (w) bytes per iteration.
function kloop(body, { xptrs, wptr = '$w' }) {
  if (U === 8) return body;
  const bump = [...xptrs.map((p) => `(local.set ${p} (i32.add (local.get ${p}) (i32.const ${4 * U})))`), `(local.set ${wptr} (i32.add (local.get ${wptr}) (i32.const ${16 * U})))`].join(' ');
  return `\n          (local.set $k (i32.const 0))\n          (loop $kq${body}\n            ${bump}\n            (local.set $k (i32.add (local.get $k) (i32.const 1)))\n            (br_if $kq (i32.lt_u (local.get $k) (i32.const ${8 / U}))))\n          (local.set ${wptr} (i32.add (local.get ${wptr}) (i32.const 128)))`;
}

// f16 x8 at `sc` -> f32 bit patterns of ws * 2^-112 (low / high 4 rows)
const sLo = (sc8) => `(i32x4.shl (i32x4.extend_low_i16x8_u ${sc8}) (i32.const 13))`;
const sHi = (sc8) => `(i32x4.shl (i32x4.extend_high_i16x8_u ${sc8}) (i32.const 13))`;

// ---------------------------------------------------------------- decode (one token), relaxed
// signed=false: sign trick on precomputed |x| (xq+cols) and sign masks (xq+2*cols)
// signed=true : relaxed_dot(w, x) directly (only where the dot is signed x signed, e.g. ARM SDOT)
function mvRelaxed(name, signed) {
  U = U_MV;
  const quads = [];
  for (let k = 0; k < U; k++) {
    if (signed) {
      quads.push(`
          (local.set $a (v128.load32_splat offset=${4 * k} (local.get $pa)))
          (local.set $d0 (i32x4.relaxed_dot_i8x16_i7x16_add_s (v128.load offset=${16 * k} (local.get $w)) (local.get $a) (local.get $d0)))
          (local.set $d1 (i32x4.relaxed_dot_i8x16_i7x16_add_s (v128.load offset=${128 + 16 * k} (local.get $w)) (local.get $a) (local.get $d1)))`);
    } else {
      quads.push(`
          (local.set $m (v128.load32_splat offset=${4 * k} (local.get $pm)))
          (local.set $a (v128.load32_splat offset=${4 * k} (local.get $pa)))
          (local.set $d0 (i32x4.relaxed_dot_i8x16_i7x16_add_s
            (i8x16.sub (v128.xor (v128.load offset=${16 * k} (local.get $w)) (local.get $m)) (local.get $m)) (local.get $a) (local.get $d0)))
          (local.set $d1 (i32x4.relaxed_dot_i8x16_i7x16_add_s
            (i8x16.sub (v128.xor (v128.load offset=${128 + 16 * k} (local.get $w)) (local.get $m)) (local.get $m)) (local.get $a) (local.get $d1)))`);
    }
  }
  return `
  (func $${name} (export "${name}") (type $mv)
    (param $q i32) (param $s i32) (param $xq i32) (param $xs i32) (param $y i32)
    (param $cols i32) (param $rb i32) (param $re i32)
    (local $w i32) (local $sc i32) (local $pa i32) (local $pm i32) (local $xsp i32) (local $xend i32) (local $k i32)
    (local $m v128) (local $a v128) (local $d0 v128) (local $d1 v128) (local $sc8 v128) (local $x4 v128)
    (local $acc0 v128) (local $acc1 v128)
    (local.set $w (i32.add (local.get $q) (i32.mul (local.get $rb) (local.get $cols))))
    (local.set $sc (i32.add (local.get $s) (i32.mul (local.get $rb) (i32.shr_u (local.get $cols) (i32.const 4)))))
    (local.set $xend (i32.add (local.get $xq) (local.get $cols)))
    (block $done
      (loop $rows
        (br_if $done (i32.ge_u (local.get $rb) (local.get $re)))
        (local.set $pa (i32.add (local.get $xq) ${signed ? '(i32.const 0)' : '(local.get $cols)'}))
        (local.set $pm (i32.add (local.get $pa) (local.get $cols)))
        (local.set $xsp (local.get $xs))
        (local.set $acc0 ${Z})
        (local.set $acc1 ${Z})
        (loop $blk
          (local.set $d0 ${Z})
          (local.set $d1 ${Z})${kloop(quads.join(''), { xptrs: signed ? ['$pa'] : ['$pa', '$pm'] })}
          (local.set $sc8 (v128.load (local.get $sc)))
          (local.set $x4 (f32x4.mul (v128.load32_splat (local.get $xsp)) ${C112}))
          (local.set $acc0 (f32x4.relaxed_madd (f32x4.convert_i32x4_s (local.get $d0)) (f32x4.mul ${sLo('(local.get $sc8)')} (local.get $x4)) (local.get $acc0)))
          (local.set $acc1 (f32x4.relaxed_madd (f32x4.convert_i32x4_s (local.get $d1)) (f32x4.mul ${sHi('(local.get $sc8)')} (local.get $x4)) (local.get $acc1)))${U === 8 ? `
          (local.set $w (i32.add (local.get $w) (i32.const 256)))
          (local.set $pm (i32.add (local.get $pm) (i32.const 32)))
          (local.set $pa (i32.add (local.get $pa) (i32.const 32)))` : ''}
          (local.set $sc (i32.add (local.get $sc) (i32.const 16)))
          (local.set $xsp (i32.add (local.get $xsp) (i32.const 4)))
          (br_if $blk (i32.lt_u (local.get $pa) (i32.add (local.get $xend) ${signed ? '(i32.const 0)' : '(local.get $cols)'}))))
        (v128.store (i32.add (local.get $y) (i32.shl (local.get $rb) (i32.const 2))) (local.get $acc0))
        (v128.store offset=16 (i32.add (local.get $y) (i32.shl (local.get $rb) (i32.const 2))) (local.get $acc1))
        (local.set $rb (i32.add (local.get $rb) (i32.const 8)))
        (br $rows))))`;
}

// ---------------------------------------------------------------- prefill: 8 rows x 4 tokens, relaxed
// Each weight v128 is loaded once per block and used for 4 tokens. Token t's activations are at
// xq + t*4*cols (|x| at +cols, masks at +2*cols, sums at +3*cols), its scales at xs + t*cols/8, its
// output at y + t*ys.
// Per (row, token) the arithmetic is exactly the decode kernel's (same block dots, same madd), so
// batched prefill stays bit-identical to token-by-token decode. n must be a multiple of 4.
function mmRelaxed(name, signed) {
  U = U_MM;
  const T = 4;
  const tok = (t) => [...Array(T).keys()].map(t);
  const quads = [];
  for (let k = 0; k < U; k++) {
    quads.push(`
            (local.set $w0 (v128.load offset=${16 * k} (local.get $w)))
            (local.set $w1 (v128.load offset=${128 + 16 * k} (local.get $w)))`);
    for (let t = 0; t < T; t++) {
      if (signed) {
        quads.push(`
            (local.set $a (v128.load32_splat offset=${4 * k} (local.get $p${t})))
            (local.set $d0_${t} (i32x4.relaxed_dot_i8x16_i7x16_add_s (local.get $w0) (local.get $a) (local.get $d0_${t})))
            (local.set $d1_${t} (i32x4.relaxed_dot_i8x16_i7x16_add_s (local.get $w1) (local.get $a) (local.get $d1_${t})))`);
      } else {
        quads.push(`
            (local.set $m (v128.load32_splat offset=${4 * k} (i32.add (local.get $p${t}) (local.get $cols))))
            (local.set $a (v128.load32_splat offset=${4 * k} (local.get $p${t})))
            (local.set $d0_${t} (i32x4.relaxed_dot_i8x16_i7x16_add_s (i8x16.sub (v128.xor (local.get $w0) (local.get $m)) (local.get $m)) (local.get $a) (local.get $d0_${t})))
            (local.set $d1_${t} (i32x4.relaxed_dot_i8x16_i7x16_add_s (i8x16.sub (v128.xor (local.get $w1) (local.get $m)) (local.get $m)) (local.get $a) (local.get $d1_${t})))`);
      }
    }
  }
  const fin = tok((t) => `
            (local.set $x4 (f32x4.mul (v128.load32_splat (i32.add (local.get $xsp) (i32.mul (local.get $xst) (i32.const ${t})))) ${C112}))
            (local.set $a0_${t} (f32x4.relaxed_madd (f32x4.convert_i32x4_s (local.get $d0_${t})) (f32x4.mul (local.get $slo) (local.get $x4)) (local.get $a0_${t})))
            (local.set $a1_${t} (f32x4.relaxed_madd (f32x4.convert_i32x4_s (local.get $d1_${t})) (f32x4.mul (local.get $shi) (local.get $x4)) (local.get $a1_${t})))`).join('');
  const st = tok((t) => `
          (local.set $yp (i32.add (i32.add (local.get $y) (i32.mul (i32.add (local.get $t) (i32.const ${t})) (local.get $ys))) (i32.shl (local.get $rb) (i32.const 2))))
          (v128.store (local.get $yp) (local.get $a0_${t}))
          (v128.store offset=16 (local.get $yp) (local.get $a1_${t}))`).join('');
  const ptrs = tok((t) => `
            (local.set $p${t} (i32.add (local.get $xq) (i32.add (i32.mul (i32.add (local.get $t) (i32.const ${t})) (local.get $xqt)) ${signed ? '(i32.const 0)' : '(local.get $cols)'})))`).join('');
  const zeroD = tok((t) => `(local.set $d0_${t} ${Z}) (local.set $d1_${t} ${Z})`).join(' ');
  const zeroA = tok((t) => `(local.set $a0_${t} ${Z}) (local.set $a1_${t} ${Z})`).join(' ');
  const bump = tok((t) => `(local.set $p${t} (i32.add (local.get $p${t}) (i32.const 32)))`).join(' ');
  return `
  (func $${name} (type $mmk)
    (param $q i32) (param $s i32) (param $xq i32) (param $xs i32) (param $y i32)
    (param $cols i32) (param $ys i32) (param $n i32) (param $rb i32) (param $re i32)
    (local $w i32) (local $sc i32) (local $xsp i32) (local $o i32) (local $t i32) (local $yp i32) (local $xqt i32) (local $xst i32) (local $k i32)
    (local $p0 i32) (local $p1 i32) (local $p2 i32) (local $p3 i32)
    (local $m v128) (local $a v128) (local $w0 v128) (local $w1 v128) (local $sc8 v128) (local $slo v128) (local $shi v128) (local $x4 v128)
    ${tok((t) => `(local $d0_${t} v128) (local $d1_${t} v128) (local $a0_${t} v128) (local $a1_${t} v128)`).join(' ')}
    (local.set $xqt (i32.shl (local.get $cols) (i32.const 2)))
    (local.set $xst (i32.shr_u (local.get $cols) (i32.const 3)))
    (block $done
      (loop $rows
        (br_if $done (i32.ge_u (local.get $rb) (local.get $re)))
        (local.set $t (i32.const 0))
        (loop $toks
          (local.set $w (i32.add (local.get $q) (i32.mul (local.get $rb) (local.get $cols))))
          (local.set $sc (i32.add (local.get $s) (i32.mul (local.get $rb) (i32.shr_u (local.get $cols) (i32.const 4)))))
          (local.set $xsp (i32.add (local.get $xs) (i32.mul (local.get $t) (local.get $xst))))${ptrs}
          (local.set $o (i32.const 0))
          ${zeroA}
          (loop $blk
            ${zeroD}${kloop(quads.join(''), { xptrs: tok((t) => `$p${t}`) })}
            (local.set $sc8 (v128.load (local.get $sc)))
            (local.set $slo ${sLo('(local.get $sc8)')})
            (local.set $shi ${sHi('(local.get $sc8)')})${fin}${U === 8 ? `
            (local.set $w (i32.add (local.get $w) (i32.const 256)))
            ${bump}` : ''}
            (local.set $sc (i32.add (local.get $sc) (i32.const 16)))
            (local.set $xsp (i32.add (local.get $xsp) (i32.const 4)))
            (local.set $o (i32.add (local.get $o) (i32.const 32)))
            (br_if $blk (i32.lt_u (local.get $o) (local.get $cols))))${st}
          (local.set $t (i32.add (local.get $t) (i32.const ${T})))
          (br_if $toks (i32.lt_u (local.get $t) (local.get $n))))
        (local.set $rb (i32.add (local.get $rb) (i32.const 8)))
        (br $rows))))`;
}

// ---------------------------------------------------------------- decode, plain SIMD128 (i16 dots)
// A 4-byte x quad is splatted (load32_splat) and widened to i16 [x0..x3, x0..x3]. Each w half
// widens to rows (0,1) / (2,3) and i32x4.dot_i16x8_s gives pair sums
// [r0 c01, r0 c23, r1 c01, r1 c23]; pairs are folded once per block.
function mvSimd(name) {
  U = U_MV;
  const quads = [];
  for (let k = 0; k < U; k++) {
    quads.push(`
          (local.set $xv (i16x8.extend_low_i8x16_s (v128.load32_splat offset=${4 * k} (local.get $pw))))
          (local.set $wv (v128.load offset=${16 * k} (local.get $w)))
          (local.set $p0 (i32x4.add (local.get $p0) (i32x4.dot_i16x8_s (i16x8.extend_low_i8x16_s (local.get $wv)) (local.get $xv))))
          (local.set $p1 (i32x4.add (local.get $p1) (i32x4.dot_i16x8_s (i16x8.extend_high_i8x16_s (local.get $wv)) (local.get $xv))))
          (local.set $wv (v128.load offset=${128 + 16 * k} (local.get $w)))
          (local.set $p2 (i32x4.add (local.get $p2) (i32x4.dot_i16x8_s (i16x8.extend_low_i8x16_s (local.get $wv)) (local.get $xv))))
          (local.set $p3 (i32x4.add (local.get $p3) (i32x4.dot_i16x8_s (i16x8.extend_high_i8x16_s (local.get $wv)) (local.get $xv))))`);
  }
  const fold = (a, b) => `(i32x4.add
            (i8x16.shuffle 0 1 2 3 8 9 10 11 16 17 18 19 24 25 26 27 (local.get ${a}) (local.get ${b}))
            (i8x16.shuffle 4 5 6 7 12 13 14 15 20 21 22 23 28 29 30 31 (local.get ${a}) (local.get ${b})))`;
  return `
  (func $${name} (export "${name}") (type $mv)
    (param $q i32) (param $s i32) (param $xq i32) (param $xs i32) (param $y i32)
    (param $cols i32) (param $rb i32) (param $re i32)
    (local $w i32) (local $sc i32) (local $pw i32) (local $xsp i32) (local $wend i32) (local $k i32)
    (local $xv v128) (local $wv v128) (local $p0 v128) (local $p1 v128) (local $p2 v128) (local $p3 v128)
    (local $sc8 v128) (local $x4 v128) (local $acc0 v128) (local $acc1 v128)
    (local.set $w (i32.add (local.get $q) (i32.mul (local.get $rb) (local.get $cols))))
    (local.set $sc (i32.add (local.get $s) (i32.mul (local.get $rb) (i32.shr_u (local.get $cols) (i32.const 4)))))
    (block $done
      (loop $rows
        (br_if $done (i32.ge_u (local.get $rb) (local.get $re)))
        (local.set $pw (local.get $xq))
        (local.set $wend (i32.add (local.get $w) (i32.shl (local.get $cols) (i32.const 3))))
        (local.set $xsp (local.get $xs))
        (local.set $acc0 ${Z})
        (local.set $acc1 ${Z})
        (loop $blk
          (local.set $p0 ${Z}) (local.set $p1 ${Z}) (local.set $p2 ${Z}) (local.set $p3 ${Z})${kloop(quads.join(''), { xptrs: ['$pw'] })}
          (local.set $sc8 (v128.load (local.get $sc)))
          (local.set $x4 (f32x4.mul (v128.load32_splat (local.get $xsp)) ${C112}))
          (local.set $acc0 (f32x4.add (local.get $acc0) (f32x4.mul (f32x4.convert_i32x4_s ${fold('$p0', '$p1')})
            (f32x4.mul ${sLo('(local.get $sc8)')} (local.get $x4)))))
          (local.set $acc1 (f32x4.add (local.get $acc1) (f32x4.mul (f32x4.convert_i32x4_s ${fold('$p2', '$p3')})
            (f32x4.mul ${sHi('(local.get $sc8)')} (local.get $x4)))))${U === 8 ? `
          (local.set $w (i32.add (local.get $w) (i32.const 256)))
          (local.set $pw (i32.add (local.get $pw) (i32.const 32)))` : ''}
          (local.set $sc (i32.add (local.get $sc) (i32.const 16)))
          (local.set $xsp (i32.add (local.get $xsp) (i32.const 4)))
          (br_if $blk (i32.lt_u (local.get $w) (local.get $wend))))
        (v128.store (i32.add (local.get $y) (i32.shl (local.get $rb) (i32.const 2))) (local.get $acc0))
        (v128.store offset=16 (i32.add (local.get $y) (i32.shl (local.get $rb) (i32.const 2))) (local.get $acc1))
        (local.set $rb (i32.add (local.get $rb) (i32.const 8)))
        (br $rows))))`;
}

// ---------------------------------------------------------------- scalar reference (not generated)
const scalar = `
  ;; Reference kernel: one row at a time, plain i32 multiply-adds (reads xq only).
  (func $matvec_q8_scalar (export "matvec_q8_scalar") (type $mv)
    (param $q i32) (param $s i32) (param $xq i32) (param $xs i32) (param $y i32)
    (param $cols i32) (param $rb i32) (param $re i32)
    (local $w i32) (local $sc i32) (local $b i32) (local $nb i32) (local $c i32) (local $isum i32) (local $acc f32)
    (local.set $nb (i32.shr_u (local.get $cols) (i32.const 5)))
    (local.set $re (i32.and (i32.add (local.get $re) (i32.const 7)) (i32.const -8)))
    (block $done
      (loop $rows
        (br_if $done (i32.ge_u (local.get $rb) (local.get $re)))
        ;; first byte of this row in its group-block; scale of this row in its group-block
        (local.set $w (i32.add (local.get $q) (i32.add (i32.mul (i32.and (local.get $rb) (i32.const -8)) (local.get $cols))
          (i32.add (i32.shl (i32.and (local.get $rb) (i32.const 4)) (i32.const 5)) (i32.shl (i32.and (local.get $rb) (i32.const 3)) (i32.const 2))))))
        (local.set $sc (i32.add (local.get $s) (i32.add (i32.mul (i32.and (local.get $rb) (i32.const -8)) (i32.shl (local.get $nb) (i32.const 1)))
          (i32.shl (i32.and (local.get $rb) (i32.const 7)) (i32.const 1)))))
        (local.set $acc (f32.const 0))
        (local.set $b (i32.const 0))
        (loop $blk
          (local.set $isum (i32.const 0))
          (local.set $c (i32.const 0))
          (loop $in
            ;; column c of the block: quad c>>2 at +16*(c>>2), byte c&3
            (local.set $isum (i32.add (local.get $isum) (i32.mul
              (i32.load8_s (i32.add (local.get $w) (i32.add (i32.shl (i32.shr_u (local.get $c) (i32.const 2)) (i32.const 4)) (i32.and (local.get $c) (i32.const 3)))))
              (i32.load8_s (i32.add (local.get $xq) (i32.add (i32.shl (local.get $b) (i32.const 5)) (local.get $c)))))))
            (local.set $c (i32.add (local.get $c) (i32.const 1)))
            (br_if $in (i32.lt_u (local.get $c) (i32.const 32))))
          (local.set $acc (f32.add (local.get $acc) (f32.mul (f32.convert_i32_s (local.get $isum))
            (f32.mul (f32.reinterpret_i32 (i32.shl (i32.load16_u (local.get $sc)) (i32.const 13)))
                     (f32.mul (f32.load (i32.add (local.get $xs) (i32.shl (local.get $b) (i32.const 2)))) (f32.const 0x1p112))))))
          (local.set $w (i32.add (local.get $w) (i32.const 256)))
          (local.set $sc (i32.add (local.get $sc) (i32.const 16)))
          (local.set $b (i32.add (local.get $b) (i32.const 1)))
          (br_if $blk (i32.lt_u (local.get $b) (local.get $nb))))
        (f32.store (i32.add (local.get $y) (i32.shl (local.get $rb) (i32.const 2))) (local.get $acc))
        (local.set $rb (i32.add (local.get $rb) (i32.const 1)))
        (br $rows))))`;

const stub = (name, type, params, exp = true) => `
  (func $${name}${exp ? ` (export "${name}")` : ''} (type ${type}) (param ${params}) unreachable)`;
const MV = 'i32 i32 i32 i32 i32 i32 i32 i32', MM = 'i32 i32 i32 i32 i32 i32 i32 i32 i32 i32';

// ================================================================ 4/6-bit kinds
// Repacked layouts: see src/js/quants.js. Per group-block (8 rows x 32 columns) the 16 weight
// vectors V[h][k] of the Q8_0x8 layout come from 8 nibble vectors P[k] (V[0][k] = low nibbles,
// V[1][k] = high nibbles) plus, for Q6_K, 4 vectors of 2-bit high planes. The codes are unsigned
// (0..15 / 0..63), i.e. valid i7 operands: relaxed_dot(x quad, codes) is exact on every engine
// (x86 pmaddubsw / VNNI and ARM SDOT agree), no sign trick. Offsets and mins come from the
// block sums that quantize_q8 writes at xq + 3*cols (8 bytes per 32-block: i16 sums S16a, S16b of
// its two 16-column halves, f32 xs*S32):
//   Q4_0: sum_c d(q-8)x = d*(dot - 8*S32)          Q4_1: d*dot + m*S32
//   Q4_K: d*sc*dot - dmin*m*S32                    Q6_K: d*(sc0*(dot0 - 32*S16a) + sc1*(dot1 - 32*S16b))
// Each (row, 32-block) contributes one exact i32 converted to f32 (Q4_1 / Q4_K: plus the min
// term), accumulated in the same order by the decode and the 4-token prefill kernels, so batched
// prefill stays bit-identical to token-by-token decode. f16 scales may be negative here: they are
// converted with their sign ((h<<16)>>3 & 0x8fffffff = f32 bits of h * 2^-112).
const QK = [
  { kind: 1, id: 'q4_0', flag: 'q40', qb: 128, sb: 16, sup: 0, bs: 18, name: 'Q4_0' },
  { kind: 2, id: 'q4_1', flag: 'q40', qb: 128, sb: 32, sup: 0, bs: 20, name: 'Q4_1' },
  { kind: 3, id: 'q4_k', flag: 'q4k', qb: 128, sb: 20, sup: 32, bs: 144, name: 'Q4_K' },
  { kind: 4, id: 'q6_k', flag: 'q6k', qb: 192, sb: 18, sup: 16, bs: 210, name: 'Q6_K' },
  // Q5_K = Q4_K + a fifth bit per weight (1-bit planes after the nibbles); same scales / epilogue
  { kind: 5, id: 'q5_k', flag: 'q5k', qb: 160, sb: 20, sup: 32, bs: 176, name: 'Q5_K' },
  // IQ4_XS: 4-bit codes mapped through the non-linear table kvalues_iq4nl (i8x16.swizzle) to SIGNED int8 values,
  // so the relaxed dot needs the sign trick of the Q8_0 path (sign(x)*w against |x|); per (row, 32-block) an int8
  // scale ls - 32, per (row, 256 columns) f16 d: w = d*(ls-32)*kvalues[q]. sbs: scale bytes per block (8 rows)
  { kind: 6, id: 'iq4_xs', flag: 'iq4', qb: 128, sb: 10, sup: 16, sbs: 8, bs: 136, name: 'IQ4_XS' },
  // Q2_K: 2-bit codes 0..3 (four 2-bit planes per 64 B group-block), per 16-column half a 4-bit scale and min
  // (packed in a byte per row, as in GGUF): w = d*sc*q - dmin*m. Per (row, 32-block): the halves' dots combine in
  // integers (sc0*dot0 + sc1*dot1), the mins as one i32x4.dot_i16x8_s of (m0, m1) pairs against the activation
  // half sums (S16a, S16b): dmin*xs*(m0*S16a + m1*S16b)
  { kind: 7, id: 'q2_k', flag: 'q2k', qb: 64, sb: 20, sup: 32, bs: 84, name: 'Q2_K' },
  // Q3_K: codes biased to 0..7 (2-bit planes + a 1-bit plane of the third bits): GGUF value = q - 4, so as Q6_K with
  // the offset 4 instead of 32: d*(sc0*(dot0 - 4*S16a) + sc1*(dot1 - 4*S16b)), int8 scales sc - 32 per half
  { kind: 8, id: 'q3_k', flag: 'q3k', qb: 96, sb: 18, sup: 16, bs: 110, name: 'Q3_K' },
  // IQ4_NL: Q4_0's layout (f16 d per 32-block) with IQ4_XS's non-linear table: w = d*kvalues[q] (sign trick)
  { kind: 9, id: 'iq4_nl', flag: 'iq4nl', qb: 128, sb: 16, sup: 0, bs: 18, name: 'IQ4_NL' },
];
const IQ4NL = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
const isIQ = (K) => K.kind === 6 || K.kind === 9;
const isQ23 = (K) => K.kind === 7 || K.kind === 8; // 2-bit planes (+ Q3_K's 1-bit plane)
const halves = (K) => K.kind === 4 || isQ23(K); // per-16-column scales: dots of both halves kept apart
const hasMin = (K) => isK45(K) || K.kind === 7; // d*sc*q - dmin*m kinds: dmin in the super-block header
const sbs = (K) => K.sbs ?? 16;
// scalar kvalues_iq4nl[n] (no SIMD in the scalar builds): the 16 int8 values as two i64 constants
const iq4Scalar = (n) => `(i32.extend8_s (i32.wrap_i64 (i64.shr_u (select (i64.const 0x${Buffer.from(Int8Array.from(IQ4NL.slice(8)).buffer).reverse().toString('hex')}) (i64.const 0x${Buffer.from(Int8Array.from(IQ4NL.slice(0, 8)).buffer).reverse().toString('hex')}) (i32.ge_u ${n} (i32.const 8))) (i64.extend_i32_u (i32.shl (i32.and ${n} (i32.const 7)) (i32.const 3))))))`;
const isK45 = (K) => K.kind === 3 || K.kind === 5; // d*sc*q - dmin*m kinds
const splat8 = (v) => `(v128.const i8x16 ${Array(16).fill(v).join(' ')})`;
const L = (n) => `(local.get ${n})`;
// Constants live in locals set once per call (V8 re-materializes a v128.const at every use).
const C0F = L('$k0f'), C30 = L('$k30'), MSGN = L('$kms'), CQ112 = L('$k112'), C10 = L('$k10'), C03 = L('$k03'), C04 = L('$k04');
const kInitAll = `(local.set $k0f ${splat8(15)}) (local.set $k30 ${splat8(48)})
    (local.set $kms (v128.const i32x4 0x8fffffff 0x8fffffff 0x8fffffff 0x8fffffff)) (local.set $k112 ${C112})`;
const kInitOf = (K) => kInitAll + (K.kind === 5 ? ` (local.set $k10 ${splat8(16)})` : '') + (isQ23(K) ? ` (local.set $k03 ${splat8(3)})` : '')
  + (K.kind === 8 ? ` (local.set $k04 ${splat8(4)})` : '') + (isIQ(K) ? ` (local.set $klut (v128.const i8x16 ${IQ4NL.join(' ')})) (local.set $cols2 (i32.shl (local.get $cols) (i32.const 1)))` : '');
// f16 x4 (any sign) -> f32 bits of h * 2^-112 (exact; denormal f32 if h is an f16 subnormal)
const h2f = (v, half) => `(v128.and (i32x4.shl (i32x4.extend_${half}_i16x8_s ${v}) (i32.const 13)) ${MSGN})`;
// f16 x4 -> f32, exact incl. f16 subnormals, never an f32 denormal: Q4_K / Q6_K super-scales are
// often f16 subnormals (Q6_K d ~ 1e-5), and x86 multiplies with denormal operands ~10x slower.
const h2fx = (v, half) => {
  const t = `(i32x4.extend_${half}_i16x8_s ${v})`;
  return `(v128.or (v128.and ${t} (v128.const i32x4 0x80000000 0x80000000 0x80000000 0x80000000))
            (v128.bitselect
              (f32x4.mul (f32x4.convert_i32x4_s (v128.and ${t} (v128.const i32x4 0x7fff 0x7fff 0x7fff 0x7fff))) (v128.const f32x4 0x1p-24 0x1p-24 0x1p-24 0x1p-24))
              (i32x4.add (i32x4.shl (v128.and ${t} (v128.const i32x4 0x7fff 0x7fff 0x7fff 0x7fff)) (i32.const 13)) (v128.const i32x4 0x38000000 0x38000000 0x38000000 0x38000000))
              (i32x4.lt_s (v128.and ${t} (v128.const i32x4 0x7fff 0x7fff 0x7fff 0x7fff)) (v128.const i32x4 0x400 0x400 0x400 0x400))))`;
};
const set = (n, e) => `(local.set ${n} ${e})`;
const madd = (a, b, c) => `(f32x4.relaxed_madd ${a} ${b} ${c})`;
// group offset of row rb in a repacked array: (rb/8) * (cols/32) * bytes per group-block
const goff = (base, bytes) => `(i32.add ${L(base)} (i32.mul (i32.mul (i32.shr_u ${L('$rb')} (i32.const 3)) (i32.shr_u ${L('$cols')} (i32.const 5))) (i32.const ${bytes})))`;

// weight vectors of column quad k -> $v0 (rows 0-3), $v1 (rows 4-7)
function unpack(K, k) {
  if (isQ23(K)) {
    // 2-bit plane vector k>>1: V[0][k] at bits 4*(k&1), V[1][k] at 4*(k&1) + 2 (i16 shifts of at most 6 keep each
    // byte's own bits in its low 2); Q3_K: bit 2 from the 1-bit plane k>>2, bit 2*(k&3) + h (shifts of at most 2 left
    // / 5 right never move a neighbouring byte's bit into bit 2)
    let s = k % 2 === 0 ? `
          ${set('$pk', `(v128.load offset=${8 * k} ${L('$w')})`)}` : '';
    const sh = (n) => (n ? `(i16x8.shr_u ${L('$pk')} (i32.const ${n}))` : L('$pk'));
    let v0 = `(v128.and ${sh(k % 2 ? 4 : 0)} ${C03})`, v1 = `(v128.and ${sh(k % 2 ? 6 : 2)} ${C03})`;
    if (K.kind === 8) {
      if (k % 4 === 0) s += ` ${set('$hk', `(v128.load offset=${64 + 4 * k} ${L('$w')})`)}`;
      const mv = (b) => (b < 2 ? `(i16x8.shl ${L('$hk')} (i32.const ${2 - b}))` : b === 2 ? L('$hk') : `(i16x8.shr_u ${L('$hk')} (i32.const ${b - 2}))`);
      v0 = `(v128.or ${v0} (v128.and ${mv(2 * (k & 3))} ${C04}))`;
      v1 = `(v128.or ${v1} (v128.and ${mv(2 * (k & 3) + 1)} ${C04}))`;
    }
    return s + `
          ${set('$v0', v0)}
          ${set('$v1', v1)}`;
  }
  const lo = `(v128.and ${L('$pk')} ${C0F})`, hi = `(v128.and (i16x8.shr_u ${L('$pk')} (i32.const 4)) ${C0F})`;
  let s = `
          ${set('$pk', `(v128.load offset=${16 * k} ${L('$w')})`)}`;
  if (K.kind === 5) {
    // fifth bits: plane vector k>>2, bit 2*(k&3) + h of each byte -> bit 4 (i16 shifts never move a
    // neighbouring byte's bit into bit 4 for shifts of at most 4 left / 3 right)
    if (k % 4 === 0) s += ` ${set('$hk', `(v128.load offset=${128 + 4 * k} ${L('$w')})`)}`;
    const mv = (b) => (b < 4 ? `(i16x8.shl ${L('$hk')} (i32.const ${4 - b}))` : b === 4 ? L('$hk') : `(i16x8.shr_u ${L('$hk')} (i32.const ${b - 4}))`);
    return s + `
          ${set('$v0', `(v128.or ${lo} (v128.and ${mv(2 * (k & 3))} ${C10}))`)}
          ${set('$v1', `(v128.or ${hi} (v128.and ${mv(2 * (k & 3) + 1)} ${C10}))`)}`;
  }
  if (isIQ(K)) return s + `
          ${set('$v0', `(i8x16.swizzle ${L('$klut')} ${lo})`)} ${set('$v1', `(i8x16.swizzle ${L('$klut')} ${hi})`)}`;
  if (K.kind !== 4) return s + `
          ${set('$v0', lo)} ${set('$v1', hi)}`;
  if (k % 2 === 0) s += ` ${set('$hk', `(v128.load offset=${128 + 8 * k} ${L('$w')})`)}`;
  const h0 = k % 2 === 0 ? `(i16x8.shl ${L('$hk')} (i32.const 4))` : L('$hk');
  const h1 = k % 2 === 0 ? `(i16x8.shl ${L('$hk')} (i32.const 2))` : `(i16x8.shr_u ${L('$hk')} (i32.const 2))`;
  return s + `
          ${set('$v0', `(v128.or ${lo} (v128.and ${h0} ${C30}))`)}
          ${set('$v1', `(v128.or ${hi} (v128.and ${h1} ${C30}))`)}`;
}
// i32x4 block dots: D0 rows 0-3, D1 rows 4-7 (Q6_K: of columns 0-15; D2 / D3 of columns 16-31)
const dsets = (K, k, t = '') => (halves(K) && k >= 4 ? [`$d2${t}`, `$d3${t}`] : [`$d0${t}`, `$d1${t}`]);
function relaxedDot(K, k, px, t = '') {
  const [a, b] = dsets(K, k, t);
  if (isIQ(K)) {
    // sign trick: relaxed_dot(sign(x)*w, |x|) (|x| at xq + cols, sign masks at xq + 2*cols, see quantize_q8)
    const sg = (v) => `(i8x16.sub (v128.xor ${L(v)} ${L('$m')}) ${L('$m')})`;
    return `
          ${set('$a', `(v128.load32_splat offset=${4 * k} (i32.add ${L(px)} ${L('$cols')}))`)}
          ${set('$m', `(v128.load32_splat offset=${4 * k} (i32.add ${L(px)} ${L('$cols2')}))`)}
          ${set(a, `(i32x4.relaxed_dot_i8x16_i7x16_add_s ${sg('$v0')} ${L('$a')} ${L(a)})`)}
          ${set(b, `(i32x4.relaxed_dot_i8x16_i7x16_add_s ${sg('$v1')} ${L('$a')} ${L(b)})`)}`;
  }
  return `
          ${set('$a', `(v128.load32_splat offset=${4 * k} ${L(px)})`)}
          ${set(a, `(i32x4.relaxed_dot_i8x16_i7x16_add_s ${L('$a')} ${L('$v0')} ${L(a)})`)}
          ${set(b, `(i32x4.relaxed_dot_i8x16_i7x16_add_s ${L('$a')} ${L('$v1')} ${L(b)})`)}`;
}
// SIMD128: x quad widened to i16 [x0..x3, x0..x3]; codes widened (unsigned) per row pair; pair
// sums [r c01, r c23, r' c01, r' c23] folded once per block
function simdDot(K, k) {
  const p = halves(K) && k >= 4 ? 4 : 0, P = (i) => `$p${p + i}`;
  const dot = (acc, v, half) => set(acc, `(i32x4.add ${L(acc)} (i32x4.dot_i16x8_s (i16x8.extend_${half}_i8x16_${isIQ(K) ? 's' : 'u'} ${L(v)}) ${L('$xv')}))`);
  return `
          ${set('$xv', `(i16x8.extend_low_i8x16_s (v128.load32_splat offset=${4 * k} ${L('$pa')}))`)}
          ${dot(P(0), '$v0', 'low')} ${dot(P(1), '$v0', 'high')}
          ${dot(P(2), '$v1', 'low')} ${dot(P(3), '$v1', 'high')}`;
}
const fold = (a, b) => `(i32x4.add
            (i8x16.shuffle 0 1 2 3 8 9 10 11 16 17 18 19 24 25 26 27 ${L(a)} ${L(b)})
            (i8x16.shuffle 4 5 6 7 12 13 14 15 20 21 22 23 28 29 30 31 ${L(a)} ${L(b)}))`;

// superblock header (Q4_K / Q6_K): d (and dmin) of the 8 rows as f32 (exact, see h2fx)
function header(K) {
  let s = `
          ${set('$sv', `(v128.load ${L('$sc')})`)} ${set('$dl0', h2fx(L('$sv'), 'low'))} ${set('$dl1', h2fx(L('$sv'), 'high'))}`;
  if (hasMin(K)) s += `
          ${set('$sv', `(v128.load offset=16 ${L('$sc')})`)} ${set('$ml0', h2fx(L('$sv'), 'low'))} ${set('$ml1', h2fx(L('$sv'), 'high'))}`;
  return s;
}
// per-block scale vectors (shared by all tokens)
function prep(K) {
  switch (K.kind) {
    case 1: return `
          ${set('$sv', `(v128.load ${L('$sc')})`)} ${set('$s0', h2f(L('$sv'), 'low'))} ${set('$s1', h2f(L('$sv'), 'high'))}`;
    case 2: return prep(QK[0]) + `
          ${set('$sv', `(v128.load offset=16 ${L('$sc')})`)} ${set('$m0', h2f(L('$sv'), 'low'))} ${set('$m1', h2f(L('$sv'), 'high'))}`;
    case 9: return prep(QK[0]);
    case 7: return `
          ${set('$sv', `(v128.load ${L('$scp')})`)}
          ${set('$lo', `(v128.and ${L('$sv')} ${C0F})`)} ${set('$hi', `(v128.and (i16x8.shr_u ${L('$sv')} (i32.const 4)) ${C0F})`)}
          ${set('$e', `(i16x8.extend_low_i8x16_u ${L('$lo')})`)}
          ${set('$s0', `(i32x4.extend_low_i16x8_u ${L('$e')})`)} ${set('$s1', `(i32x4.extend_high_i16x8_u ${L('$e')})`)}
          ${set('$e', `(i16x8.extend_low_i8x16_u ${L('$hi')})`)}
          ${set('$m0', `(i32x4.extend_low_i16x8_u ${L('$e')})`)} ${set('$m1', `(i32x4.extend_high_i16x8_u ${L('$e')})`)}
          ${set('$e', `(i8x16.shuffle 8 24 9 25 10 26 11 27 12 28 13 29 14 30 15 31 ${L('$lo')} ${L('$hi')})`)}
          ${set('$n0', `(i16x8.extend_low_i8x16_u ${L('$e')})`)} ${set('$n1', `(i16x8.extend_high_i8x16_u ${L('$e')})`)}`;
    case 3: case 5: return `
          ${set('$sv', `(v128.load ${L('$scp')})`)} ${set('$e', `(i16x8.extend_low_i8x16_u ${L('$sv')})`)}
          ${set('$s0', `(i32x4.extend_low_i16x8_u ${L('$e')})`)} ${set('$s1', `(i32x4.extend_high_i16x8_u ${L('$e')})`)}
          ${set('$e', `(i16x8.extend_high_i8x16_u ${L('$sv')})`)}
          ${set('$m0', `(f32x4.mul (f32x4.convert_i32x4_s (i32x4.extend_low_i16x8_u ${L('$e')})) ${L('$ml0')})`)}
          ${set('$m1', `(f32x4.mul (f32x4.convert_i32x4_s (i32x4.extend_high_i16x8_u ${L('$e')})) ${L('$ml1')})`)}`;
    case 4: case 8: return `
          ${set('$sv', `(v128.load ${L('$scp')})`)} ${set('$e', `(i16x8.extend_low_i8x16_s ${L('$sv')})`)}
          ${set('$s0', `(i32x4.extend_low_i16x8_s ${L('$e')})`)} ${set('$s1', `(i32x4.extend_high_i16x8_s ${L('$e')})`)}
          ${set('$e', `(i16x8.extend_high_i8x16_s ${L('$sv')})`)}
          ${set('$m0', `(i32x4.extend_low_i16x8_s ${L('$e')})`)} ${set('$m1', `(i32x4.extend_high_i16x8_s ${L('$e')})`)}`;
    case 6: return `
          ${set('$sv', `(v128.load64_zero ${L('$scp')})`)} ${set('$e', `(i16x8.extend_low_i8x16_s ${L('$sv')})`)}
          ${set('$s0', `(i32x4.extend_low_i16x8_s ${L('$e')})`)} ${set('$s1', `(i32x4.extend_high_i16x8_s ${L('$e')})`)}`;
  }
}
// one token's block epilogue: XS / PS = i32 exprs of its xs[b] / sums[b] addresses
function epi(K, XS, PS, t = '') {
  const D = (i) => L(`$d${i}${t}`), A = (i) => `$acc${i}${t}`;
  const sum = `(i32.add (i32.load16_s ${PS}) (i32.load16_s offset=2 ${PS}))`;
  // Q4_0 / Q4_1 scales are f32 bits * 2^-112 (2^112 folded into x4); Q4_K / Q6_K exact f32
  let s = `
          ${set('$x4', K.sup ? `(v128.load32_splat ${XS})` : `(f32x4.mul (v128.load32_splat ${XS}) ${CQ112})`)}`;
  const acc = (i, I, ws) => `
          ${set(A(i), madd(`(f32x4.convert_i32x4_s ${I})`, `(f32x4.mul ${ws} ${L('$x4')})`, L(A(i))))}`;
  switch (K.kind) {
    case 1:
      return s + ` ${set('$c', `(i32x4.splat (i32.shl ${sum} (i32.const 3)))`)}`
        + acc(0, `(i32x4.sub ${D(0)} ${L('$c')})`, L('$s0')) + acc(1, `(i32x4.sub ${D(1)} ${L('$c')})`, L('$s1'));
    case 2:
      return s + ` ${set('$xm', `(f32x4.mul (v128.load32_splat offset=4 ${PS}) ${CQ112})`)}`
        + acc(0, D(0), L('$s0')) + `
          ${set(A(0), madd(L('$m0'), L('$xm'), L(A(0))))}` + acc(1, D(1), L('$s1')) + `
          ${set(A(1), madd(L('$m1'), L('$xm'), L(A(1))))}`;
    case 3: case 5:
      return s + ` ${set('$xm', `(f32x4.neg (v128.load32_splat offset=4 ${PS}))`)}`
        + acc(0, `(i32x4.mul ${D(0)} ${L('$s0')})`, L('$dl0')) + `
          ${set(A(0), madd(L('$m0'), L('$xm'), L(A(0))))}` + acc(1, `(i32x4.mul ${D(1)} ${L('$s1')})`, L('$dl1')) + `
          ${set(A(1), madd(L('$m1'), L('$xm'), L(A(1))))}`;
    case 4: case 8: {
      const o = K.kind === 4 ? 5 : 2; // offset 32 / 4
      return s + ` ${set('$c', `(i32x4.splat (i32.shl (i32.load16_s ${PS}) (i32.const ${o})))`)} ${set('$c1', `(i32x4.splat (i32.shl (i32.load16_s offset=2 ${PS}) (i32.const ${o})))`)}`
        + acc(0, `(i32x4.add (i32x4.mul (i32x4.sub ${D(0)} ${L('$c')}) ${L('$s0')}) (i32x4.mul (i32x4.sub ${D(2)} ${L('$c1')}) ${L('$m0')}))`, L('$dl0'))
        + acc(1, `(i32x4.add (i32x4.mul (i32x4.sub ${D(1)} ${L('$c')}) ${L('$s1')}) (i32x4.mul (i32x4.sub ${D(3)} ${L('$c1')}) ${L('$m1')}))`, L('$dl1'));
    }
    case 7:
      // (S16a, S16b) i16 pairs in every lane pair: dot_i16x8_s with the (m0, m1) row pairs = m0*S16a + m1*S16b per row
      return s + ` ${set('$c', `(v128.load32_splat ${PS})`)} ${set('$xm', `(f32x4.neg ${L('$x4')})`)}`
        + acc(0, `(i32x4.add (i32x4.mul ${D(0)} ${L('$s0')}) (i32x4.mul ${D(2)} ${L('$m0')}))`, L('$dl0')) + `
          ${set(A(0), madd(`(f32x4.convert_i32x4_s (i32x4.dot_i16x8_s ${L('$n0')} ${L('$c')}))`, `(f32x4.mul ${L('$ml0')} ${L('$xm')})`, L(A(0))))}`
        + acc(1, `(i32x4.add (i32x4.mul ${D(1)} ${L('$s1')}) (i32x4.mul ${D(3)} ${L('$m1')}))`, L('$dl1')) + `
          ${set(A(1), madd(`(f32x4.convert_i32x4_s (i32x4.dot_i16x8_s ${L('$n1')} ${L('$c')}))`, `(f32x4.mul ${L('$ml1')} ${L('$xm')})`, L(A(1))))}`;
    case 9:
      return s + acc(0, D(0), L('$s0')) + acc(1, D(1), L('$s1'));
    case 6:
      return s + acc(0, `(i32x4.mul ${D(0)} ${L('$s0')})`, L('$dl0')) + acc(1, `(i32x4.mul ${D(1)} ${L('$s1')})`, L('$dl1'));
  }
}
const qLocals = (K) => `(local $w i32) (local $sc i32) (local $scp i32) (local $pa i32) (local $ps i32) (local $xsp i32) (local $xend i32) (local $bend i32)
    (local $pk v128) (local $hk v128) (local $v0 v128) (local $v1 v128) (local $a v128) (local $xv v128)
    (local $sv v128) (local $e v128) (local $s0 v128) (local $s1 v128) (local $m0 v128) (local $m1 v128)
    (local $dl0 v128) (local $dl1 v128) (local $ml0 v128) (local $ml1 v128) (local $x4 v128) (local $xm v128) (local $c v128) (local $c1 v128)
    (local $k0f v128) (local $k30 v128) (local $kms v128) (local $k112 v128)${K.kind === 5 ? ' (local $k10 v128)' : ''}${isIQ(K) ? ' (local $klut v128) (local $m v128) (local $cols2 i32)' : ''}${isQ23(K) ? ' (local $k03 v128)' : ''}${K.kind === 8 ? ' (local $k04 v128)' : ''}${K.kind === 7 ? ' (local $lo v128) (local $hi v128) (local $n0 v128) (local $n1 v128)' : ''}`;
const nd = (K) => (halves(K) ? 4 : 2);
// Block loops. body: per-block code (dots + epilogue). Non-K kinds: scales at $sc (+sb per block);
// K kinds: a header per 256 columns, per-block scales at $scp (+16).
function blocks(K, body, adv) {
  if (!K.sup) return `
        (loop $blk${body}
          ${set('$w', `(i32.add ${L('$w')} (i32.const ${K.qb}))`)} ${set('$sc', `(i32.add ${L('$sc')} (i32.const ${K.sb}))`)}${adv}
          (br_if $blk (i32.lt_u ${L('$pa')} ${L('$xend')})))`;
  return `
        (loop $sblk${header(K)}
          ${set('$scp', `(i32.add ${L('$sc')} (i32.const ${K.sup}))`)}
          ${set('$bend', `(i32.add ${L('$pa')} (i32.const 256))`)}
          (loop $blk${body}
            ${set('$w', `(i32.add ${L('$w')} (i32.const ${K.qb}))`)} ${set('$scp', `(i32.add ${L('$scp')} (i32.const ${sbs(K)}))`)}${adv}
            (br_if $blk (i32.lt_u ${L('$pa')} ${L('$bend')})))
          ${set('$sc', L('$scp'))}
          (br_if $sblk (i32.lt_u ${L('$pa')} ${L('$xend')})))`;
}

// ---------------------------------------------------------------- 4/6-bit decode kernels (relaxed / simd)
function mvQ(K, mode) {
  const name = `mv_${K.id}_${mode}`;
  let quads = '';
  for (let k = 0; k < 8; k++) quads += unpack(K, k) + (mode === 'relaxed' ? relaxedDot(K, k, '$pa') : simdDot(K, k));
  const zero = mode === 'relaxed'
    ? [...Array(nd(K)).keys()].map((i) => set(`$d${i}`, Z)).join(' ')
    : [...Array(2 * nd(K)).keys()].map((i) => set(`$p${i}`, Z)).join(' ');
  const folds = mode === 'relaxed' ? '' : [...Array(nd(K)).keys()].map((i) => `
          ${set(`$d${i}`, fold(`$p${2 * i}`, `$p${2 * i + 1}`))}`).join('');
  const body = `
          ${zero}${quads}${folds}${prep(K)}${epi(K, L('$xsp'), L('$ps'))}`;
  const adv = `
          ${set('$pa', `(i32.add ${L('$pa')} (i32.const 32))`)} ${set('$ps', `(i32.add ${L('$ps')} (i32.const 8))`)} ${set('$xsp', `(i32.add ${L('$xsp')} (i32.const 4))`)}`;
  return `
  (func $${name} (type $mv)
    (param $q i32) (param $s i32) (param $xq i32) (param $xs i32) (param $y i32)
    (param $cols i32) (param $rb i32) (param $re i32)
    ${qLocals(K)}
    (local $d0 v128) (local $d1 v128) (local $d2 v128) (local $d3 v128) (local $acc0 v128) (local $acc1 v128)
    (local $p0 v128) (local $p1 v128) (local $p2 v128) (local $p3 v128) (local $p4 v128) (local $p5 v128) (local $p6 v128) (local $p7 v128)
    ${kInitOf(K)}
    ${set('$w', goff('$q', K.qb))}
    ${set('$sc', goff('$s', K.sb))}
    ${set('$xend', `(i32.add ${L('$xq')} ${L('$cols')})`)}
    (block $done
      (loop $rows
        (br_if $done (i32.ge_u ${L('$rb')} ${L('$re')}))
        ${set('$pa', L('$xq'))}
        ${set('$ps', `(i32.add ${L('$xq')} (i32.mul ${L('$cols')} (i32.const 3)))`)}
        ${set('$xsp', L('$xs'))}
        ${set('$acc0', Z)} ${set('$acc1', Z)}${blocks(K, body, adv)}
        (v128.store (i32.add ${L('$y')} (i32.shl ${L('$rb')} (i32.const 2))) ${L('$acc0')})
        (v128.store offset=16 (i32.add ${L('$y')} (i32.shl ${L('$rb')} (i32.const 2))) ${L('$acc1')})
        ${set('$rb', `(i32.add ${L('$rb')} (i32.const 8))`)}
        (br $rows))))`;
}

// ---------------------------------------------------------------- 4/6-bit prefill: 8 rows x 4 tokens (relaxed)
function mmQ(K) {
  const T = 4, tok = (f) => [...Array(T).keys()].map(f);
  let quads = '';
  for (let k = 0; k < 8; k++) quads += unpack(K, k) + tok((t) => relaxedDot(K, k, `$p${t}`, `_${t}`)).join('');
  const zeroD = tok((t) => [...Array(nd(K)).keys()].map((i) => set(`$d${i}_${t}`, Z)).join(' ')).join(' ');
  const epis = tok((t) => epi(K, `(i32.add ${L('$xsp')} (i32.mul ${L('$xst')} (i32.const ${t})))`, `(i32.add ${L('$ps')} (i32.mul ${L('$xqt')} (i32.const ${t})))`, `_${t}`)).join('');
  const body = `
          ${zeroD}${quads}${prep(K)}${epis}`;
  const adv = `
          ${tok((t) => set(`$p${t}`, `(i32.add ${L(`$p${t}`)} (i32.const 32))`)).join(' ')}
          ${set('$ps', `(i32.add ${L('$ps')} (i32.const 8))`)} ${set('$xsp', `(i32.add ${L('$xsp')} (i32.const 4))`)}`;
  return `
  (func $mm4_${K.id}_relaxed (type $mmk)
    (param $q i32) (param $s i32) (param $xq i32) (param $xs i32) (param $y i32)
    (param $cols i32) (param $ys i32) (param $n i32) (param $rb i32) (param $re i32)
    ${qLocals(K)}
    (local $t i32) (local $yp i32) (local $xqt i32) (local $xst i32) (local $p0 i32) (local $p1 i32) (local $p2 i32) (local $p3 i32)
    ${tok((t) => `(local $d0_${t} v128) (local $d1_${t} v128) (local $d2_${t} v128) (local $d3_${t} v128) (local $acc0_${t} v128) (local $acc1_${t} v128)`).join('\n    ')}
    ${kInitOf(K)}
    ${set('$xqt', `(i32.shl ${L('$cols')} (i32.const 2))`)}
    ${set('$xst', `(i32.shr_u ${L('$cols')} (i32.const 3))`)}
    (block $done
      (loop $rows
        (br_if $done (i32.ge_u ${L('$rb')} ${L('$re')}))
        ${set('$t', '(i32.const 0)')}
        (loop $toks
          ${set('$w', goff('$q', K.qb))}
          ${set('$sc', goff('$s', K.sb))}
          ${set('$p0', `(i32.add ${L('$xq')} (i32.mul ${L('$t')} ${L('$xqt')}))`)}
          ${tok((t) => (t ? set(`$p${t}`, `(i32.add ${L('$p0')} (i32.mul ${L('$xqt')} (i32.const ${t})))`) : '')).join(' ')}
          ${set('$ps', `(i32.add ${L('$p0')} (i32.mul ${L('$cols')} (i32.const 3)))`)}
          ${set('$xsp', `(i32.add ${L('$xs')} (i32.mul ${L('$t')} ${L('$xst')}))`)}
          ${set('$pa', L('$p0'))}
          ${set('$xend', `(i32.add ${L('$p0')} ${L('$cols')})`)}
          ${tok((t) => `${set(`$acc0_${t}`, Z)} ${set(`$acc1_${t}`, Z)}`).join(' ')}${blocks(K, body, adv + `
          ${set('$pa', L('$p0'))}`)}${tok((t) => `
          ${set('$yp', `(i32.add (i32.add ${L('$y')} (i32.mul (i32.add ${L('$t')} (i32.const ${t})) ${L('$ys')})) (i32.shl ${L('$rb')} (i32.const 2)))`)}
          (v128.store ${L('$yp')} ${L(`$acc0_${t}`)})
          (v128.store offset=16 ${L('$yp')} ${L(`$acc1_${t}`)})`).join('')}
          ${set('$t', `(i32.add ${L('$t')} (i32.const ${T}))`)}
          (br_if $toks (i32.lt_u ${L('$t')} ${L('$n')})))
        ${set('$rb', `(i32.add ${L('$rb')} (i32.const 8))`)}
        (br $rows))))`;
}

// ---------------------------------------------------------------- K-family kinds (256-column superblocks), relaxed
// Activations in K format (quantize_k: one int8 scale per 256 columns, replicated in xs for every 32-block; same
// sums layout as quantize_q8), so a superblock's block terms combine exactly in integers and the float math runs
// once per superblock instead of once per 32-block (on this x86 + V8, the per-block cvt / mul / 2 madd of each
// (row, token) cost as much as the dots). Per (row, token, superblock), all exact i32:
//   Q4_K / Q5_K: I = sum_b sc_b * dot_b              M = sum_b m_b * S32_b      y += I*(d*x) + M*(dmin*-x)
//   Q6_K / Q3_K: I = sum_b sc0*(dot0 - o*S16a) + sc1*(dot1 - o*S16b)  (o = 32 / 4)  y += I*(d*x)
//   Q2_K:        I = sum_b sc0*dot0 + sc1*dot1       M = sum_b m0*S16a + m1*S16b  y += I*(d*x) + M*(dmin*-x)
//   IQ4_XS:      I = sum_b (ls-32) * dot_b                                         y += I*(d*x)
// (x = the token's scale of this superblock). Decode (8 rows x 1 token) and prefill (8 rows x 4 tokens) run the
// same per-(row, token) code, so batched prefill stays bit-identical to token-by-token decode.
function prepI(K) {
  if (K.kind !== 3 && K.kind !== 5) return prep(K);
  // block scales as i32 per row (the mins are applied at the superblock end, see sbEnd)
  return `
          ${set('$sv', `(v128.load ${L('$scp')})`)} ${set('$e', `(i16x8.extend_low_i8x16_u ${L('$sv')})`)}
          ${set('$s0', `(i32x4.extend_low_i16x8_u ${L('$e')})`)} ${set('$s1', `(i32x4.extend_high_i16x8_u ${L('$e')})`)}`;
}
// one token's block terms -> integer accumulators $ia0/1 (and $mi0/1 for Q2_K); PS = its sums[b] address
function iepi(K, PS, t) {
  const D = (i) => L(`$d${i}${t}`), add = (a, e) => set(`${a}${t}`, `(i32x4.add ${L(`${a}${t}`)} ${e})`);
  const mul = (a, b) => `(i32x4.mul ${a} ${L(b)})`;
  switch (K.kind) {
    case 3: case 5: return `
          ${add('$ia0', mul(D(0), '$s0'))} ${add('$ia1', mul(D(1), '$s1'))}`;
    // Q6_K / Q3_K: (dot - offset * S16) * sc per half, offset 32 / 4 (a bias sum at the superblock end instead, one
    // i32x4.dot_i16x8_s of (sc0, sc1) pairs per block, measured slower: 72 vs 77 GMAC/s)
    case 4: case 8: {
      const o = K.kind === 4 ? 5 : 2;
      return `
          ${set('$c', `(i32x4.splat (i32.shl (i32.load16_s ${PS}) (i32.const ${o})))`)} ${set('$c1', `(i32x4.splat (i32.shl (i32.load16_s offset=2 ${PS}) (i32.const ${o})))`)}
          ${add('$ia0', `(i32x4.add ${mul(`(i32x4.sub ${D(0)} ${L('$c')})`, '$s0')} ${mul(`(i32x4.sub ${D(2)} ${L('$c1')})`, '$m0')})`)}
          ${add('$ia1', `(i32x4.add ${mul(`(i32x4.sub ${D(1)} ${L('$c')})`, '$s1')} ${mul(`(i32x4.sub ${D(3)} ${L('$c1')})`, '$m1')})`)}`;
    }
    case 7: return `
          ${set('$c', `(v128.load32_splat ${PS})`)}
          ${add('$ia0', `(i32x4.add ${mul(D(0), '$s0')} ${mul(D(2), '$m0')})`)} ${add('$ia1', `(i32x4.add ${mul(D(1), '$s1')} ${mul(D(3), '$m1')})`)}
          ${add('$mi0', `(i32x4.dot_i16x8_s ${L('$n0')} ${L('$c')})`)} ${add('$mi1', `(i32x4.dot_i16x8_s ${L('$n1')} ${L('$c')})`)}`;
    case 6: return `
          ${add('$ia0', mul(D(0), '$s0'))} ${add('$ia1', mul(D(1), '$s1'))}`;
  }
}
// Q4_K / Q5_K mins of the superblock for T tokens: M = sum_b m_b * S32_b as 4 i32x4.dot_i16x8_s per row half and
// token, of block pairs: [m(r, 2j), m(r, 2j+1)] rows (from the scale bytes at $scb) against the token's (S32_2j,
// S32_2j+1) (the K format's contiguous i16 block sums at QS(t))
function sbMins(T, QS, sfx) {
  let s = '';
  for (let j = 0; j < 4; j++) {
    s += `
          ${set('$sv', `(v128.load offset=${32 * j} ${L('$scb')})`)} ${set('$e', `(v128.load offset=${32 * j + 16} ${L('$scb')})`)}
          ${set('$e', `(i8x16.shuffle 8 24 9 25 10 26 11 27 12 28 13 29 14 30 15 31 ${L('$sv')} ${L('$e')})`)}
          ${set('$m0', `(i16x8.extend_low_i8x16_u ${L('$e')})`)} ${set('$m1', `(i16x8.extend_high_i8x16_u ${L('$e')})`)}`;
    for (let t = 0; t < T; t++) {
      const f = (a, m) => set(`${a}${sfx(t)}`, j ? `(i32x4.add ${L(`${a}${sfx(t)}`)} (i32x4.dot_i16x8_s ${L(m)} ${L('$c')}))` : `(i32x4.dot_i16x8_s ${L(m)} ${L('$c')})`);
      s += `
          ${set('$c', `(v128.load32_splat offset=${4 * j} ${QS(t)})`)} ${f('$mi0', '$m0')} ${f('$mi1', '$m1')}`;
    }
  }
  return s;
}
// one token's superblock end: XS = its xs address of the superblock (any of its 8 equal block scales)
function sbEnd(K, XS, t) {
  const A = (i) => `$acc${i}${t}`, cv = (a) => `(f32x4.convert_i32x4_s ${L(`${a}${t}`)})`;
  let s = `
          ${set('$x4', `(v128.load32_splat ${XS})`)}
          ${set(A(0), madd(cv('$ia0'), `(f32x4.mul ${L('$dl0')} ${L('$x4')})`, L(A(0))))}
          ${set(A(1), madd(cv('$ia1'), `(f32x4.mul ${L('$dl1')} ${L('$x4')})`, L(A(1))))}`;
  if (hasMin(K)) s += `
          ${set('$xm', `(f32x4.neg ${L('$x4')})`)}
          ${set(A(0), madd(cv('$mi0'), `(f32x4.mul ${L('$ml0')} ${L('$xm')})`, L(A(0))))}
          ${set(A(1), madd(cv('$mi1'), `(f32x4.mul ${L('$ml1')} ${L('$xm')})`, L(A(1))))}`;
  return s;
}
// superblock / block loops of the K kernels (T tokens; $pa = token 0's x pointer, advanced by adv; $qs = token 0's
// K-format i16 block sums, QS(t) token t's)
function kBlocks(K, T, body, adv, XS, QS) {
  const tok = (f) => [...Array(T).keys()].map(f), sfx = (t) => (T === 1 ? '' : `_${t}`), k45 = isK45(K);
  const zero = tok((t) => [`$ia0`, `$ia1`, ...(hasMin(K) && !k45 ? ['$mi0', '$mi1'] : [])].map((a) => set(`${a}${sfx(t)}`, Z)).join(' ')).join(' ');
  return `
        (loop $sblk${header(K)}
          ${set('$scp', `(i32.add ${L('$sc')} (i32.const ${K.sup}))`)}
          ${set('$bend', `(i32.add ${L('$pa')} (i32.const 256))`)}
          ${set('$xsb', L('$xsp'))}${k45 ? ` ${set('$scb', L('$scp'))}` : ''}
          ${zero}
          (loop $blk${body}
            ${set('$w', `(i32.add ${L('$w')} (i32.const ${K.qb}))`)} ${set('$scp', `(i32.add ${L('$scp')} (i32.const ${sbs(K)}))`)}${adv}
            (br_if $blk (i32.lt_u ${L('$pa')} ${L('$bend')})))${k45 ? sbMins(T, QS, sfx) + `
          ${set('$qs', `(i32.add ${L('$qs')} (i32.const 16))`)}` : ''}${tok((t) => sbEnd(K, XS(t), sfx(t))).join('')}
          ${set('$sc', L('$scp'))}
          (br_if $sblk (i32.lt_u ${L('$pa')} ${L('$xend')})))`;
}
const kLocals = (K, sfx) => `(local $ia0${sfx} v128) (local $ia1${sfx} v128)${hasMin(K) ? ` (local $mi0${sfx} v128) (local $mi1${sfx} v128)` : ''}`;
function mvK(K) {
  let quads = '';
  for (let k = 0; k < 8; k++) quads += unpack(K, k) + relaxedDot(K, k, '$pa');
  const body = `
          ${[...Array(nd(K)).keys()].map((i) => set(`$d${i}`, Z)).join(' ')}${quads}${prepI(K)}${iepi(K, L('$ps'), '')}`;
  const adv = `
          ${set('$pa', `(i32.add ${L('$pa')} (i32.const 32))`)} ${set('$ps', `(i32.add ${L('$ps')} (i32.const 8))`)} ${set('$xsp', `(i32.add ${L('$xsp')} (i32.const 4))`)}`;
  return `
  (func $mv_${K.id}_relaxed (type $mv)
    (param $q i32) (param $s i32) (param $xq i32) (param $xs i32) (param $y i32)
    (param $cols i32) (param $rb i32) (param $re i32)
    ${qLocals(K)} (local $xsb i32) (local $scb i32) (local $qs i32)
    (local $d0 v128) (local $d1 v128) (local $d2 v128) (local $d3 v128) (local $acc0 v128) (local $acc1 v128) ${kLocals(K, '')}
    ${kInitOf(K)}
    ${set('$w', goff('$q', K.qb))}
    ${set('$sc', goff('$s', K.sb))}
    ${set('$xend', `(i32.add ${L('$xq')} ${L('$cols')})`)}
    (block $done
      (loop $rows
        (br_if $done (i32.ge_u ${L('$rb')} ${L('$re')}))
        ${set('$pa', L('$xq'))}
        ${set('$ps', `(i32.add ${L('$xq')} (i32.mul ${L('$cols')} (i32.const 3)))`)}
        ${set('$xsp', L('$xs'))}
        ${set('$qs', `(i32.add ${L('$xq')} (i32.add (i32.mul ${L('$cols')} (i32.const 3)) (i32.shr_u ${L('$cols')} (i32.const 2))))`)}
        ${set('$acc0', Z)} ${set('$acc1', Z)}${kBlocks(K, 1, body, adv, () => L('$xsb'), () => L('$qs'))}
        (v128.store (i32.add ${L('$y')} (i32.shl ${L('$rb')} (i32.const 2))) ${L('$acc0')})
        (v128.store offset=16 (i32.add ${L('$y')} (i32.shl ${L('$rb')} (i32.const 2))) ${L('$acc1')})
        ${set('$rb', `(i32.add ${L('$rb')} (i32.const 8))`)}
        (br $rows))))`;
}
function mmK(K) {
  const T = 4, tok = (f) => [...Array(T).keys()].map(f);
  let quads = '';
  for (let k = 0; k < 8; k++) quads += unpack(K, k) + tok((t) => relaxedDot(K, k, `$p${t}`, `_${t}`)).join('');
  const zeroD = tok((t) => [...Array(nd(K)).keys()].map((i) => set(`$d${i}_${t}`, Z)).join(' ')).join(' ');
  const iepis = tok((t) => iepi(K, `(i32.add ${L('$ps')} (i32.mul ${L('$xqt')} (i32.const ${t})))`, `_${t}`)).join('');
  const body = `
          ${zeroD}${quads}${prepI(K)}${iepis}`;
  const adv = `
          ${tok((t) => set(`$p${t}`, `(i32.add ${L(`$p${t}`)} (i32.const 32))`)).join(' ')}
          ${set('$ps', `(i32.add ${L('$ps')} (i32.const 8))`)} ${set('$xsp', `(i32.add ${L('$xsp')} (i32.const 4))`)}
          ${set('$pa', L('$p0'))}`;
  return `
  (func $mm4_${K.id}_relaxed (type $mmk)
    (param $q i32) (param $s i32) (param $xq i32) (param $xs i32) (param $y i32)
    (param $cols i32) (param $ys i32) (param $n i32) (param $rb i32) (param $re i32)
    ${qLocals(K)} (local $xsb i32) (local $scb i32) (local $qs i32)
    (local $t i32) (local $yp i32) (local $xqt i32) (local $xst i32) (local $p0 i32) (local $p1 i32) (local $p2 i32) (local $p3 i32)
    ${tok((t) => `(local $d0_${t} v128) (local $d1_${t} v128) (local $d2_${t} v128) (local $d3_${t} v128) (local $acc0_${t} v128) (local $acc1_${t} v128) ${kLocals(K, `_${t}`)}`).join('\n    ')}
    ${kInitOf(K)}
    ${set('$xqt', `(i32.shl ${L('$cols')} (i32.const 2))`)}
    ${set('$xst', `(i32.shr_u ${L('$cols')} (i32.const 3))`)}
    (block $done
      (loop $rows
        (br_if $done (i32.ge_u ${L('$rb')} ${L('$re')}))
        ${set('$t', '(i32.const 0)')}
        (loop $toks
          ${set('$w', goff('$q', K.qb))}
          ${set('$sc', goff('$s', K.sb))}
          ${set('$p0', `(i32.add ${L('$xq')} (i32.mul ${L('$t')} ${L('$xqt')}))`)}
          ${tok((t) => (t ? set(`$p${t}`, `(i32.add ${L('$p0')} (i32.mul ${L('$xqt')} (i32.const ${t})))`) : '')).join(' ')}
          ${set('$ps', `(i32.add ${L('$p0')} (i32.mul ${L('$cols')} (i32.const 3)))`)}
          ${set('$xsp', `(i32.add ${L('$xs')} (i32.mul ${L('$t')} ${L('$xst')}))`)}
          ${set('$pa', L('$p0'))}
          ${set('$xend', `(i32.add ${L('$p0')} ${L('$cols')})`)}
          ${set('$qs', `(i32.add ${L('$p0')} (i32.add (i32.mul ${L('$cols')} (i32.const 3)) (i32.shr_u ${L('$cols')} (i32.const 2))))`)}
          ${tok((t) => `${set(`$acc0_${t}`, Z)} ${set(`$acc1_${t}`, Z)}`).join(' ')}${kBlocks(K, T, body, adv, (t) => `(i32.add ${L('$xsb')} (i32.mul ${L('$xst')} (i32.const ${t})))`, (t) => `(i32.add ${L('$qs')} (i32.mul ${L('$xqt')} (i32.const ${t})))`)}${tok((t) => `
          ${set('$yp', `(i32.add (i32.add ${L('$y')} (i32.mul (i32.add ${L('$t')} (i32.const ${t})) ${L('$ys')})) (i32.shl ${L('$rb')} (i32.const 2)))`)}
          (v128.store ${L('$yp')} ${L(`$acc0_${t}`)})
          (v128.store offset=16 ${L('$yp')} ${L(`$acc1_${t}`)})`).join('')}
          ${set('$t', `(i32.add ${L('$t')} (i32.const ${T}))`)}
          (br_if $toks (i32.lt_u ${L('$t')} ${L('$n')})))
        ${set('$rb', `(i32.add ${L('$rb')} (i32.const 8))`)}
        (br $rows))))`;
}

// ---------------------------------------------------------------- 4/6-bit scalar kernels (one row at a time)
// code of column c in this row's group-block: nibble (sh = 4*h) of byte (c>>2)*16 + (c&3) at $wb
// (+ Q6_K: 2-bit plane at 128 + (c>>3)*16 + (c&3), shift 4*((c>>2)&1) + 2*h;
//    Q5_K: 1-bit plane at 128 + (c>>4)*16 + (c&3), shift 2*((c>>2)&3) + h)
const q5bit = (ld, base = 128, dst = 4) => `(i32.shl (i32.and (i32.shr_u ${ld(`(i32.add (i32.const ${base}) (i32.add (i32.shl (i32.shr_u ${L('$c')} (i32.const 4)) (i32.const 4)) (i32.and ${L('$c')} (i32.const 3))))`)}
              (i32.add (i32.shl (i32.and (i32.shr_u ${L('$c')} (i32.const 2)) (i32.const 3)) (i32.const 1)) (i32.shr_u ${L('$sh')} (i32.const 2)))) (i32.const 1)) (i32.const ${dst}))`;
// Q2_K / Q3_K code of column c: 2-bit plane at (c>>3)*16 + (c&3), shift 4*((c>>2)&1) + 2*h (+ Q3_K: the third
// bit from the 1-bit plane at 64 + (c>>4)*16 + (c&3), bit 2*((c>>2)&3) + h)
function q23code(K, ld) {
  const ch = `(i32.add (i32.shl (i32.shr_u ${L('$c')} (i32.const 3)) (i32.const 4)) (i32.and ${L('$c')} (i32.const 3)))`;
  const shh = `(i32.add (i32.shl (i32.and (i32.shr_u ${L('$c')} (i32.const 2)) (i32.const 1)) (i32.const 2)) (i32.shr_u ${L('$sh')} (i32.const 1)))`;
  const lo = `(i32.and (i32.shr_u ${ld(ch)} ${shh}) (i32.const 3))`;
  return K.kind === 8 ? `(i32.or ${lo} ${q5bit(ld, 64, 2)})` : lo;
}
function mvScalarQ(K) {
  const ld = (e) => `(i32.load8_u (i32.add ${L('$wb')} ${e}))`;
  const cq = `(i32.add (i32.shl (i32.shr_u ${L('$c')} (i32.const 2)) (i32.const 4)) (i32.and ${L('$c')} (i32.const 3)))`;
  let code = isQ23(K) ? q23code(K, ld) : `(i32.and (i32.shr_u ${ld(cq)} ${L('$sh')}) (i32.const 15))`;
  if (K.kind === 4) {
    const ch = `(i32.add (i32.const 128) (i32.add (i32.shl (i32.shr_u ${L('$c')} (i32.const 3)) (i32.const 4)) (i32.and ${L('$c')} (i32.const 3))))`;
    const shh = `(i32.add (i32.shl (i32.and (i32.shr_u ${L('$c')} (i32.const 2)) (i32.const 1)) (i32.const 2)) (i32.shr_u ${L('$sh')} (i32.const 1)))`;
    code = `(i32.or ${code} (i32.shl (i32.and (i32.shr_u ${ld(ch)} ${shh}) (i32.const 3)) (i32.const 4)))`;
  }
  if (K.kind === 5) code = `(i32.or ${code} ${q5bit(ld)})`;
  if (isIQ(K)) code = iq4Scalar(code);
  const prod = `(i32.mul ${code} (i32.load8_s (i32.add ${L('$xq')} (i32.add (i32.shl ${L('$b')} (i32.const 5)) ${L('$c')}))))`;
  const accum = halves(K)
    ? `${set('$v', prod)}
            (if (i32.lt_u ${L('$c')} (i32.const 16)) (then ${set('$i0', `(i32.add ${L('$i0')} ${L('$v')})`)}) (else ${set('$i1', `(i32.add ${L('$i1')} ${L('$v')})`)}))`
    : set('$i0', `(i32.add ${L('$i0')} ${prod})`);
  const sp = L('$sp'), sum = `(i32.add (i32.load16_s ${sp}) (i32.load16_s offset=2 ${sp}))`;
  const add = (e) => set('$acc', `(f32.add ${L('$acc')} ${e})`);
  const hs = (p) => `(call $h2fs (i32.load16_u ${p}))`;
  const r82 = `(i32.shl ${L('$r8')} (i32.const 1))`;
  let head = '', ep;
  if (K.sup) {
    head = `
          (if (i32.eqz (i32.and ${L('$b')} (i32.const 7)))
            (then
              ${set('$hp', `(i32.add ${L('$sg')} (i32.mul (i32.shr_u ${L('$b')} (i32.const 3)) (i32.const ${K.sb * 8})))`)}
              ${set('$dd', `(call $f16 (i32.load16_u (i32.add ${L('$hp')} ${r82})))`)}${hasMin(K) ? `
              ${set('$dm', `(call $f16 (i32.load16_u (i32.add ${L('$hp')} (i32.add (i32.const 16) ${r82}))))`)}` : ''}))
          ${set('$scp', `(i32.add (i32.add ${L('$hp')} (i32.const ${K.sup})) (i32.add (i32.shl (i32.and ${L('$b')} (i32.const 7)) (i32.const ${Math.log2(sbs(K))})) ${L('$r8')}))`)}`;
  }
  const sbase = `(i32.add ${L('$sg')} (i32.add (i32.mul ${L('$b')} (i32.const ${K.sb})) ${r82}))`;
  switch (K.kind) {
    case 1: ep = add(`(f32.mul (f32.convert_i32_s (i32.sub ${L('$i0')} (i32.shl ${sum} (i32.const 3)))) (f32.mul ${hs(sbase)} ${L('$x4')}))`); break;
    case 2: ep = `${add(`(f32.mul (f32.convert_i32_s ${L('$i0')}) (f32.mul ${hs(sbase)} ${L('$x4')}))`)}
          ${add(`(f32.mul ${hs(`(i32.add ${sbase} (i32.const 16))`)} (f32.mul (f32.load offset=4 ${sp}) (f32.const 0x1p112)))`)}`; break;
    case 3: case 5: ep = `${add(`(f32.mul (f32.convert_i32_s (i32.mul ${L('$i0')} (i32.load8_u ${L('$scp')}))) (f32.mul ${L('$dd')} ${L('$x4')}))`)}
          ${add(`(f32.mul (f32.mul (f32.convert_i32_s (i32.load8_u offset=8 ${L('$scp')})) ${L('$dm')}) (f32.neg (f32.load offset=4 ${sp})))`)}`; break;
    case 4: case 8: {
      const o = K.kind === 4 ? 5 : 2;
      ep = add(`(f32.mul (f32.convert_i32_s (i32.add
            (i32.mul (i32.load8_s ${L('$scp')}) (i32.sub ${L('$i0')} (i32.shl (i32.load16_s ${sp}) (i32.const ${o}))))
            (i32.mul (i32.load8_s offset=8 ${L('$scp')}) (i32.sub ${L('$i1')} (i32.shl (i32.load16_s offset=2 ${sp}) (i32.const ${o}))))))
            (f32.mul ${L('$dd')} ${L('$x4')}))`); break;
    }
    case 6: ep = add(`(f32.mul (f32.convert_i32_s (i32.mul ${L('$i0')} (i32.load8_s ${L('$scp')}))) (f32.mul ${L('$dd')} ${L('$x4')}))`); break;
    case 7: {
      const nib = (o, hi) => `(i32.${hi ? 'shr_u' : 'and'} (i32.load8_u offset=${o} ${L('$scp')}) (i32.const ${hi ? 4 : 15}))`;
      ep = `${add(`(f32.mul (f32.convert_i32_s (i32.add (i32.mul ${L('$i0')} ${nib(0, 0)}) (i32.mul ${L('$i1')} ${nib(0, 1)}))) (f32.mul ${L('$dd')} ${L('$x4')}))`)}
          ${add(`(f32.mul (f32.convert_i32_s (i32.add (i32.mul (i32.load16_s ${sp}) ${nib(8, 0)}) (i32.mul (i32.load16_s offset=2 ${sp}) ${nib(8, 1)})))
            (f32.mul ${L('$dm')} (f32.neg ${L('$x4')})))`)}`; break;
    }
    case 9: ep = add(`(f32.mul (f32.convert_i32_s ${L('$i0')}) (f32.mul ${hs(sbase)} ${L('$x4')}))`); break;
  }
  return `
  (func $mv_${K.id}_scalar (type $mv)
    (param $q i32) (param $s i32) (param $xq i32) (param $xs i32) (param $y i32)
    (param $cols i32) (param $rb i32) (param $re i32)
    (local $nb i32) (local $wb i32) (local $sg i32) (local $hp i32) (local $scp i32) (local $r8 i32) (local $sh i32) (local $b i32) (local $c i32)
    (local $v i32) (local $i0 i32) (local $i1 i32) (local $sp i32) (local $acc f32) (local $x4 f32) (local $dd f32) (local $dm f32)
    ${set('$nb', `(i32.shr_u ${L('$cols')} (i32.const 5))`)}
    ${set('$re', `(i32.and (i32.add ${L('$re')} (i32.const 7)) (i32.const -8))`)}
    (block $done
      (loop $rows
        (br_if $done (i32.ge_u ${L('$rb')} ${L('$re')}))
        ${set('$r8', `(i32.and ${L('$rb')} (i32.const 7))`)}
        ${set('$wb', `(i32.add ${goff('$q', K.qb)} (i32.shl (i32.and ${L('$r8')} (i32.const 3)) (i32.const 2)))`)}
        ${set('$sg', goff('$s', K.sb))}
        ${set('$sh', `(i32.shl (i32.shr_u ${L('$r8')} (i32.const 2)) (i32.const 2))`)}
        ${set('$acc', '(f32.const 0)')}
        ${set('$b', '(i32.const 0)')}
        (loop $blk${head}
          ${set('$i0', '(i32.const 0)')} ${set('$i1', '(i32.const 0)')} ${set('$c', '(i32.const 0)')}
          (loop $in
            ${accum}
            ${set('$c', `(i32.add ${L('$c')} (i32.const 1))`)}
            (br_if $in (i32.lt_u ${L('$c')} (i32.const 32))))
          ${set('$sp', `(i32.add (i32.add ${L('$xq')} (i32.mul ${L('$cols')} (i32.const 3))) (i32.shl ${L('$b')} (i32.const 3)))`)}
          ${set('$x4', K.sup ? `(f32.load (i32.add ${L('$xs')} (i32.shl ${L('$b')} (i32.const 2))))` : `(f32.mul (f32.load (i32.add ${L('$xs')} (i32.shl ${L('$b')} (i32.const 2)))) (f32.const 0x1p112))`)}
          ${ep}
          ${set('$wb', `(i32.add ${L('$wb')} (i32.const ${K.qb}))`)}
          ${set('$b', `(i32.add ${L('$b')} (i32.const 1))`)}
          (br_if $blk (i32.lt_u ${L('$b')} ${L('$nb')})))
        (f32.store (i32.add ${L('$y')} (i32.shl ${L('$rb')} (i32.const 2))) ${L('$acc')})
        ${set('$rb', `(i32.add ${L('$rb')} (i32.const 1))`)}
        (br $rows))))`;
}

// ---------------------------------------------------------------- embedding rows (dequantized like llama.cpp)
function embedQ(K) {
  const cq = `(i32.add (i32.shl (i32.shr_u ${L('$c')} (i32.const 2)) (i32.const 4)) (i32.and ${L('$c')} (i32.const 3)))`;
  let code = `(i32.and (i32.shr_u (i32.load8_u (i32.add ${L('$wb')} ${cq})) ${L('$sh')}) (i32.const 15))`;
  if (K.kind === 4) {
    const ch = `(i32.add (i32.const 128) (i32.add (i32.shl (i32.shr_u ${L('$c')} (i32.const 3)) (i32.const 4)) (i32.and ${L('$c')} (i32.const 3))))`;
    const shh = `(i32.add (i32.shl (i32.and (i32.shr_u ${L('$c')} (i32.const 2)) (i32.const 1)) (i32.const 2)) (i32.shr_u ${L('$sh')} (i32.const 1)))`;
    code = `(i32.or ${code} (i32.shl (i32.and (i32.shr_u (i32.load8_u (i32.add ${L('$wb')} ${ch})) ${shh}) (i32.const 3)) (i32.const 4)))`;
  }
  if (K.kind === 5) code = `(i32.or ${code} ${q5bit((e) => `(i32.load8_u (i32.add ${L('$wb')} ${e}))`)})`;
  if (isQ23(K)) code = q23code(K, (e) => `(i32.load8_u (i32.add ${L('$wb')} ${e}))`);
  const r82 = `(i32.shl ${L('$r8')} (i32.const 1))`, f16 = (p) => `(call $f16 (i32.load16_u ${p}))`;
  const sbase = `(i32.add ${L('$sg')} (i32.add (i32.mul ${L('$b')} (i32.const ${K.sb})) ${r82}))`;
  let pre = '', val;
  const v = `(f32.convert_i32_s ${L('$v')})`;
  switch (K.kind) {
    case 1: pre = set('$d', f16(sbase)); val = `(f32.mul (f32.convert_i32_s (i32.sub ${L('$v')} (i32.const 8))) ${L('$d')})`; break;
    case 9: pre = set('$d', f16(sbase)); val = `(f32.mul ${L('$d')} (f32.convert_i32_s ${iq4Scalar(L('$v'))}))`; break;
    case 2: pre = `${set('$d', f16(sbase))} ${set('$m', f16(`(i32.add ${sbase} (i32.const 16))`))}`; val = `(f32.add (f32.mul ${v} ${L('$d')}) ${L('$m')})`; break;
    case 3: case 4: case 5: case 6: case 7: case 8: {
      const hp = `(i32.add ${L('$sg')} (i32.mul (i32.shr_u ${L('$b')} (i32.const 3)) (i32.const ${K.sb * 8})))`;
      const scp = `(i32.add (i32.add ${L('$hp')} (i32.const ${K.sup})) (i32.add (i32.shl (i32.and ${L('$b')} (i32.const 7)) (i32.const ${Math.log2(sbs(K))})) ${L('$r8')}))`;
      pre = `${set('$hp', hp)} ${set('$scp', scp)}
        ${set('$d', f16(`(i32.add ${L('$hp')} ${r82})`))}`;
      if (K.kind === 7) {
        // per half: dl = d*sc, ml = dmin*m (4-bit fields of the packed bytes); y = dl*q - ml
        const dm = f16(`(i32.add ${L('$hp')} (i32.add (i32.const 16) ${r82}))`);
        const nib = (o, hi) => `(f32.convert_i32_s (i32.${hi ? 'shr_u' : 'and'} (i32.load8_u offset=${o} ${L('$scp')}) (i32.const ${hi ? 4 : 15})))`;
        pre += `
        ${set('$m', dm)}
        ${set('$d1', `(f32.mul ${L('$d')} ${nib(0, 0)})`)} ${set('$d2', `(f32.mul ${L('$d')} ${nib(0, 1)})`)}
        ${set('$m1', `(f32.mul ${L('$m')} ${nib(8, 0)})`)} ${set('$m2', `(f32.mul ${L('$m')} ${nib(8, 1)})`)}`;
        const hi = `(i32.ge_u ${L('$c')} (i32.const 16))`;
        val = `(f32.sub (f32.mul (select ${L('$d2')} ${L('$d1')} ${hi}) ${v}) (select ${L('$m2')} ${L('$m1')} ${hi}))`;
      } else if (isIQ(K)) {
        pre += `
        ${set('$d1', `(f32.mul ${L('$d')} (f32.convert_i32_s (i32.load8_s ${L('$scp')})))`)}`;
        val = `(f32.mul ${L('$d1')} (f32.convert_i32_s ${iq4Scalar(L('$v'))}))`;
      } else if (isK45(K)) {
        pre += `
        ${set('$d1', `(f32.mul ${L('$d')} (f32.convert_i32_s (i32.load8_u ${L('$scp')})))`)}
        ${set('$m1', `(f32.mul ${f16(`(i32.add ${L('$hp')} (i32.add (i32.const 16) ${r82}))`)} (f32.convert_i32_s (i32.load8_u offset=8 ${L('$scp')})))`)}`;
        val = `(f32.sub (f32.mul ${L('$d1')} ${v}) ${L('$m1')})`;
      } else {
        pre += `
        ${set('$d1', `(f32.mul ${L('$d')} (f32.convert_i32_s (i32.load8_s ${L('$scp')})))`)}
        ${set('$m1', `(f32.mul ${L('$d')} (f32.convert_i32_s (i32.load8_s offset=8 ${L('$scp')})))`)}`;
        val = `(f32.mul (select ${L('$m1')} ${L('$d1')} (i32.ge_u ${L('$c')} (i32.const 16))) (f32.convert_i32_s (i32.sub ${L('$v')} (i32.const ${K.kind === 8 ? 4 : 32}))))`;
      }
    }
  }
  return `
  (func $embed_${K.id} (param $q i32) (param $s i32) (param $dim i32) (param $tok i32) (param $out i32)
    (local $nb i32) (local $b i32) (local $c i32) (local $v i32) (local $wb i32) (local $sg i32) (local $r8 i32) (local $sh i32) (local $hp i32) (local $scp i32) (local $rb i32) (local $cols i32)
    (local $d f32) (local $m f32) (local $d1 f32) (local $m1 f32)${K.kind === 7 ? ' (local $d2 f32) (local $m2 f32)' : ''}
    ${set('$rb', L('$tok'))} ${set('$cols', L('$dim'))}
    ${set('$nb', `(i32.shr_u ${L('$dim')} (i32.const 5))`)}
    ${set('$r8', `(i32.and ${L('$tok')} (i32.const 7))`)}
    ${set('$sh', `(i32.shl (i32.shr_u ${L('$r8')} (i32.const 2)) (i32.const 2))`)}
    ${set('$wb', `(i32.add ${goff('$q', K.qb)} (i32.shl (i32.and ${L('$r8')} (i32.const 3)) (i32.const 2)))`)}
    ${set('$sg', goff('$s', K.sb))}
    (loop $bl
      ${pre}
      ${set('$c', '(i32.const 0)')}
      (loop $cl
        ${set('$v', code)}
        (f32.store ${L('$out')} ${val})
        ${set('$out', `(i32.add ${L('$out')} (i32.const 4))`)}
        ${set('$c', `(i32.add ${L('$c')} (i32.const 1))`)}
        (br_if $cl (i32.lt_u ${L('$c')} (i32.const 32))))
      ${set('$wb', `(i32.add ${L('$wb')} (i32.const ${K.qb}))`)}
      ${set('$b', `(i32.add ${L('$b')} (i32.const 1))`)}
      (br_if $bl (i32.lt_u ${L('$b')} ${L('$nb')}))))`;
}

// ---------------------------------------------------------------- load-time repack GGUF -> x8 (scalar)
// Thread tid converts 8-row groups [tid*G/nt, (tid+1)*G/nt). Each group's weight bytes are zeroed
// first, then every code is OR-ed into place (low/high nibble, 2-bit planes).
function repackQ(K) {
  const put = (addr, val) => `(call $or8 ${addr} ${val})`;
  // nibble address of column expression C in the block at base B (+ this row's 4*rr)
  const nib = (B, C) => `(i32.add ${B} (i32.add (i32.shl (i32.shr_u ${C} (i32.const 2)) (i32.const 4)) (i32.and ${C} (i32.const 3))))`;
  const shl = (v, s) => `(i32.shl ${v} ${s})`;
  const per = K.sup ? 256 : 32, nbk = K.sup ? 8 : 1; // columns per GGUF block, 32-blocks per GGUF block
  let rowBody;
  const qd = `(i32.add ${L('$qb')} (i32.shl (i32.and ${L('$r8')} (i32.const 3)) (i32.const 2)))`;
  if (!K.sup) {
    const qo = K.kind === 2 ? 4 : 2;
    rowBody = `
              (i32.store16 (i32.add ${L('$hp')} (i32.shl ${L('$r8')} (i32.const 1))) (i32.load16_u ${L('$sp')}))${K.kind === 2 ? `
              (i32.store16 offset=16 (i32.add ${L('$hp')} (i32.shl ${L('$r8')} (i32.const 1))) (i32.load16_u offset=2 ${L('$sp')}))` : ''}
              ${set('$qd', qd)}
              ${set('$j', '(i32.const 0)')}
              (loop $jl
                ${set('$x', `(i32.load8_u offset=${qo} (i32.add ${L('$sp')} ${L('$j')}))`)}
                ${put(nib(L('$qd'), L('$j')), shl(`(i32.and ${L('$x')} (i32.const 15))`, L('$h')))}
                ${put(nib(L('$qd'), `(i32.add ${L('$j')} (i32.const 16))`), shl(`(i32.shr_u ${L('$x')} (i32.const 4))`, L('$h')))}
                ${set('$j', `(i32.add ${L('$j')} (i32.const 1))`)}
                (br_if $jl (i32.lt_u ${L('$j')} (i32.const 16))))`;
  } else if (isQ23(K)) {
    // Q2_K: scales[16] @0, qs[64] @16, d @80, dmin @82. Q3_K: hmask[32] @0, qs[64] @32, scales[12] @96, d @108.
    // qs byte j (chunk j>>5, column c = j&31) holds the 2-bit codes of 32-blocks 4*(j>>5) + i at bits 2i; Q3_K's
    // third bit of that code is bit 4*(j>>5) + i of hmask[c]
    const q3 = K.kind === 8, qso = q3 ? 32 : 16;
    const plane = (B, v) => put(`(i32.add ${B} (i32.add (i32.shl (i32.shr_u ${L('$c')} (i32.const 3)) (i32.const 4)) (i32.and ${L('$c')} (i32.const 3))))`,
      shl(v, `(i32.add (i32.shl (i32.and (i32.shr_u ${L('$c')} (i32.const 2)) (i32.const 1)) (i32.const 2)) (i32.shr_u ${L('$h')} (i32.const 1)))`));
    const hbit = (B, v) => put(`(i32.add (i32.add ${B} (i32.const 64)) (i32.add (i32.shl (i32.shr_u ${L('$c')} (i32.const 4)) (i32.const 4)) (i32.and ${L('$c')} (i32.const 3))))`,
      shl(v, `(i32.add (i32.shl (i32.and (i32.shr_u ${L('$c')} (i32.const 2)) (i32.const 3)) (i32.const 1)) (i32.shr_u ${L('$h')} (i32.const 2)))`));
    const ld = (o) => `(i32.load8_u offset=${o} ${L('$sp')})`;
    // Q3_K scale j: low 4 bits of byte 96 + (j&7) (nibble j>>3), high 2 bits of byte 104 + (j&3) (pair j>>2), - 32
    const s3 = (j) => `(i32.sub (i32.or (i32.and (i32.shr_u ${ld(96 + (j & 7))} (i32.const ${4 * (j >> 3)})) (i32.const 15))
                (i32.shl (i32.and (i32.shr_u ${ld(104 + (j & 3))} (i32.const ${2 * (j >> 2)})) (i32.const 3)) (i32.const 4))) (i32.const 32))`;
    const head = q3 ? `
              (i32.store16 (i32.add ${L('$hp')} (i32.shl ${L('$r8')} (i32.const 1))) (i32.load16_u offset=108 ${L('$sp')}))${[...Array(8).keys()].map((j) => `
              (i32.store8 offset=${16 + 16 * j} (i32.add ${L('$hp')} ${L('$r8')}) ${s3(2 * j)})
              (i32.store8 offset=${24 + 16 * j} (i32.add ${L('$hp')} ${L('$r8')}) ${s3(2 * j + 1)})`).join('')}` : `
              (i32.store16 (i32.add ${L('$hp')} (i32.shl ${L('$r8')} (i32.const 1))) (i32.load16_u offset=80 ${L('$sp')}))
              (i32.store16 offset=16 (i32.add ${L('$hp')} (i32.shl ${L('$r8')} (i32.const 1))) (i32.load16_u offset=82 ${L('$sp')}))${[...Array(8).keys()].map((j) => `
              (i32.store8 offset=${32 + 16 * j} (i32.add ${L('$hp')} ${L('$r8')}) (i32.or (i32.and ${ld(2 * j)} (i32.const 15)) (i32.shl ${ld(2 * j + 1)} (i32.const 4))))
              (i32.store8 offset=${40 + 16 * j} (i32.add ${L('$hp')} ${L('$r8')}) (i32.or (i32.shr_u ${ld(2 * j)} (i32.const 4)) (i32.and ${ld(2 * j + 1)} (i32.const 0xf0))))`).join('')}`;
    const el = (i) => `
                ${set('$a', `(i32.add ${L('$qd')} (i32.mul (i32.add (i32.shl (i32.shr_u ${L('$j')} (i32.const 5)) (i32.const 2)) (i32.const ${i})) (i32.const ${K.qb})))`)}
                ${plane(L('$a'), `(i32.and (i32.shr_u ${L('$x')} (i32.const ${2 * i})) (i32.const 3))`)}${q3 ? `
                ${hbit(L('$a'), `(i32.and (i32.shr_u ${L('$y')} (i32.add (i32.shl (i32.shr_u ${L('$j')} (i32.const 5)) (i32.const 2)) (i32.const ${i}))) (i32.const 1))`)}` : ''}`;
    rowBody = `${head}
              ${set('$qd', qd)}
              ${set('$j', '(i32.const 0)')}
              (loop $jl
                ${set('$c', `(i32.and ${L('$j')} (i32.const 31))`)}
                ${set('$x', `(i32.load8_u offset=${qso} (i32.add ${L('$sp')} ${L('$j')}))`)}${q3 ? `
                ${set('$y', `(i32.load8_u (i32.add ${L('$sp')} ${L('$c')}))`)}` : ''}${[0, 1, 2, 3].map(el).join('')}
                ${set('$j', `(i32.add ${L('$j')} (i32.const 1))`)}
                (br_if $jl (i32.lt_u ${L('$j')} (i32.const 64))))`;
  } else if (isIQ(K)) {
    // IQ4_XS super-block: d (f16), scales_h (u16), scales_l[4], qs[128]: block j's 16 bytes = columns 0-15 (low
    // nibbles) and 16-31 (high nibbles); its scale ls = 4 bits of scales_l[j/2] | 2 bits of scales_h, stored as ls - 32
    const ls = (j) => `(i32.sub (i32.or (i32.and (i32.shr_u (i32.load8_u offset=${4 + (j >> 1)} ${L('$sp')}) (i32.const ${4 * (j & 1)})) (i32.const 15))
                (i32.shl (i32.and (i32.shr_u (i32.load16_u offset=2 ${L('$sp')}) (i32.const ${2 * j})) (i32.const 3)) (i32.const 4))) (i32.const 32))`;
    rowBody = `
              (i32.store16 (i32.add ${L('$hp')} (i32.shl ${L('$r8')} (i32.const 1))) (i32.load16_u ${L('$sp')}))${[...Array(8).keys()].map((j) => `
              (i32.store8 offset=${16 + 8 * j} (i32.add ${L('$hp')} ${L('$r8')}) ${ls(j)})`).join('')}
              ${set('$qd', qd)}
              ${set('$j', '(i32.const 0)')}
              (loop $jl
                ${set('$x', `(i32.load8_u offset=8 (i32.add ${L('$sp')} ${L('$j')}))`)}
                ${set('$c', `(i32.and ${L('$j')} (i32.const 15))`)}
                ${set('$a', `(i32.add ${L('$qd')} (i32.mul (i32.shr_u ${L('$j')} (i32.const 4)) (i32.const ${K.qb})))`)}
                ${put(nib(L('$a'), L('$c')), shl(`(i32.and ${L('$x')} (i32.const 15))`, L('$h')))}
                ${put(nib(L('$a'), `(i32.add ${L('$c')} (i32.const 16))`), shl(`(i32.shr_u ${L('$x')} (i32.const 4))`, L('$h')))}
                ${set('$j', `(i32.add ${L('$j')} (i32.const 1))`)}
                (br_if $jl (i32.lt_u ${L('$j')} (i32.const 128))))`;
  } else if (isK45(K)) {
    const q5 = K.kind === 5;
    // Q5_K: fifth bit of column c (0..31) of the block at B: plane byte B + 128 + (c>>4)*16 + (c&3), bit 2*((c>>2)&3) + h
    const plane = (B, bit) => put(`(i32.add (i32.add ${B} (i32.const 128)) (i32.add (i32.shl (i32.shr_u ${L('$c')} (i32.const 4)) (i32.const 4)) (i32.and ${L('$c')} (i32.const 3))))`,
      shl(bit, `(i32.add (i32.shl (i32.and (i32.shr_u ${L('$c')} (i32.const 2)) (i32.const 3)) (i32.const 1)) (i32.shr_u ${L('$h')} (i32.const 2)))`));
    const qhb = (o) => `(i32.and (i32.shr_u (i32.load8_u offset=16 (i32.add ${L('$sp')} ${L('$c')})) (i32.add (i32.shl (i32.shr_u ${L('$j')} (i32.const 5)) (i32.const 1)) (i32.const ${o}))) (i32.const 1))`;
    const sc = (j) => (j < 4 ? [`(i32.and (i32.load8_u offset=${4 + j} ${L('$sp')}) (i32.const 63))`, `(i32.and (i32.load8_u offset=${8 + j} ${L('$sp')}) (i32.const 63))`]
      : [`(i32.or (i32.and (i32.load8_u offset=${8 + j} ${L('$sp')}) (i32.const 15)) (i32.shl (i32.shr_u (i32.load8_u offset=${j} ${L('$sp')}) (i32.const 6)) (i32.const 4)))`,
        `(i32.or (i32.shr_u (i32.load8_u offset=${8 + j} ${L('$sp')}) (i32.const 4)) (i32.shl (i32.shr_u (i32.load8_u offset=${4 + j} ${L('$sp')}) (i32.const 6)) (i32.const 4)))`]);
    rowBody = `
              (i32.store16 (i32.add ${L('$hp')} (i32.shl ${L('$r8')} (i32.const 1))) (i32.load16_u ${L('$sp')}))
              (i32.store16 offset=16 (i32.add ${L('$hp')} (i32.shl ${L('$r8')} (i32.const 1))) (i32.load16_u offset=2 ${L('$sp')}))${[...Array(8).keys()].map((j) => `
              (i32.store8 offset=${32 + 16 * j} (i32.add ${L('$hp')} ${L('$r8')}) ${sc(j)[0]})
              (i32.store8 offset=${40 + 16 * j} (i32.add ${L('$hp')} ${L('$r8')}) ${sc(j)[1]})`).join('')}
              ${set('$qd', qd)}
              ${set('$j', '(i32.const 0)')}
              (loop $jl
                ;; byte j of the 128 code bytes: chunk j>>5 (64 values), column (j&31) of blocks 2*(j>>5) (low) and +1 (high)
                ${set('$x', `(i32.load8_u offset=${q5 ? 48 : 16} (i32.add ${L('$sp')} ${L('$j')}))`)}
                ${set('$c', `(i32.and ${L('$j')} (i32.const 31))`)}
                ${set('$a', `(i32.add ${L('$qd')} ${q5 ? `(i32.mul (i32.shr_u ${L('$j')} (i32.const 5)) (i32.const ${2 * K.qb}))` : `(i32.shl (i32.shr_u ${L('$j')} (i32.const 5)) (i32.const 8))`})`)}
                ${put(nib(L('$a'), L('$c')), shl(`(i32.and ${L('$x')} (i32.const 15))`, L('$h')))}
                ${put(nib(`(i32.add ${L('$a')} (i32.const ${K.qb}))`, L('$c')), shl(`(i32.shr_u ${L('$x')} (i32.const 4))`, L('$h')))}${q5 ? `
                ${plane(L('$a'), qhb(0))}
                ${plane(`(i32.add ${L('$a')} (i32.const ${K.qb}))`, qhb(1))}` : ''}
                ${set('$j', `(i32.add ${L('$j')} (i32.const 1))`)}
                (br_if $jl (i32.lt_u ${L('$j')} (i32.const 128))))`;
  } else {
    // Q6_K: half n = j>>5, l = j&31: H = qh[32n+l], A = ql[64n+l], B = ql[64n+32+l] -> blocks 4n..4n+3
    const plane = (blk, v) => put(`(i32.add (i32.add ${blk} (i32.const 128)) (i32.add (i32.shl (i32.shr_u ${L('$c')} (i32.const 3)) (i32.const 4)) (i32.and ${L('$c')} (i32.const 3))))`,
      shl(v, `(i32.add (i32.shl (i32.and (i32.shr_u ${L('$c')} (i32.const 2)) (i32.const 1)) (i32.const 2)) (i32.shr_u ${L('$h')} (i32.const 1)))`));
    const el = (i, lo, hi) => `
                ${set('$a', `(i32.add ${L('$qd')} (i32.add (i32.mul (i32.shr_u ${L('$j')} (i32.const 5)) (i32.const ${4 * K.qb})) (i32.const ${i * K.qb})))`)}
                ${put(nib(L('$a'), L('$c')), shl(lo, L('$h')))}
                ${plane(L('$a'), hi)}`;
    rowBody = `
              (i32.store16 (i32.add ${L('$hp')} (i32.shl ${L('$r8')} (i32.const 1))) (i32.load16_u offset=208 ${L('$sp')}))${[...Array(8).keys()].map((j) => `
              (i32.store8 offset=${16 + 16 * j} (i32.add ${L('$hp')} ${L('$r8')}) (i32.load8_u offset=${192 + 2 * j} ${L('$sp')}))
              (i32.store8 offset=${24 + 16 * j} (i32.add ${L('$hp')} ${L('$r8')}) (i32.load8_u offset=${193 + 2 * j} ${L('$sp')}))`).join('')}
              ${set('$qd', qd)}
              ${set('$j', '(i32.const 0)')}
              (loop $jl
                ${set('$c', `(i32.and ${L('$j')} (i32.const 31))`)}
                ${set('$x', `(i32.load8_u offset=128 (i32.add ${L('$sp')} ${L('$j')}))`)}
                ${set('$y', `(i32.load8_u (i32.add ${L('$sp')} (i32.add ${L('$j')} (i32.shl (i32.shr_u ${L('$j')} (i32.const 5)) (i32.const 5)))))`)}
                ${set('$z', `(i32.load8_u offset=32 (i32.add ${L('$sp')} (i32.add ${L('$j')} (i32.shl (i32.shr_u ${L('$j')} (i32.const 5)) (i32.const 5)))))`)}${el(0, `(i32.and ${L('$y')} (i32.const 15))`, `(i32.and ${L('$x')} (i32.const 3))`)}${el(1, `(i32.and ${L('$z')} (i32.const 15))`, `(i32.and (i32.shr_u ${L('$x')} (i32.const 2)) (i32.const 3))`)}${el(2, `(i32.shr_u ${L('$y')} (i32.const 4))`, `(i32.and (i32.shr_u ${L('$x')} (i32.const 4)) (i32.const 3))`)}${el(3, `(i32.shr_u ${L('$z')} (i32.const 4))`, `(i32.shr_u ${L('$x')} (i32.const 6))`)}
                ${set('$j', `(i32.add ${L('$j')} (i32.const 1))`)}
                (br_if $jl (i32.lt_u ${L('$j')} (i32.const 64))))`;
  }
  return `
  (func $repack_${K.id} (export "repack_${K.id}")
    (param $src i32) (param $rows i32) (param $cols i32) (param $q i32) (param $s i32) (param $tid i32) (param $nt i32)
    (local $nb i32) (local $nk i32) (local $g i32) (local $ge i32) (local $i i32) (local $r8 i32) (local $row i32) (local $sp i32)
    (local $hp i32) (local $qb i32) (local $qd i32) (local $h i32) (local $j i32) (local $x i32) (local $y i32) (local $z i32) (local $a i32) (local $c i32)
    ${set('$nb', `(i32.shr_u ${L('$cols')} (i32.const 5))`)}
    ${set('$nk', `(i32.div_u ${L('$cols')} (i32.const ${per}))`)}
    ${set('$ge', `(i32.shr_u (i32.add ${L('$rows')} (i32.const 7)) (i32.const 3))`)}
    ${set('$g', `(i32.div_u (i32.mul ${L('$ge')} ${L('$tid')}) ${L('$nt')})`)}
    ${set('$ge', `(i32.div_u (i32.mul ${L('$ge')} (i32.add ${L('$tid')} (i32.const 1))) ${L('$nt')})`)}
    (block $done
      (loop $groups
        (br_if $done (i32.ge_u ${L('$g')} ${L('$ge')}))
        ${set('$i', '(i32.const 0)')}
        (loop $blocks
          ;; GGUF block i of each row = ${nbk} group-block(s) at q + (g*nb + ${nbk}*i)*${K.qb}; scales at s + (g*nk + i)*${K.sb * nbk}
          ${set('$qb', `(i32.add ${L('$q')} (i32.mul (i32.add (i32.mul ${L('$g')} ${L('$nb')}) (i32.mul ${L('$i')} (i32.const ${nbk}))) (i32.const ${K.qb})))`)}
          ${set('$hp', `(i32.add ${L('$s')} (i32.mul (i32.add (i32.mul ${L('$g')} ${L('$nk')}) ${L('$i')}) (i32.const ${K.sb * nbk})))`)}
          (memory.fill ${L('$qb')} (i32.const 0) (i32.const ${K.qb * nbk}))
          ${set('$r8', '(i32.const 0)')}
          (loop $rr
            ${set('$row', `(i32.add (i32.shl ${L('$g')} (i32.const 3)) ${L('$r8')})`)}
            (if (i32.lt_u ${L('$row')} ${L('$rows')})
              (then
              ${set('$sp', `(i32.add ${L('$src')} (i32.mul (i32.add (i32.mul ${L('$row')} ${L('$nk')}) ${L('$i')}) (i32.const ${K.bs})))`)}
              ${set('$h', `(i32.shl (i32.shr_u ${L('$r8')} (i32.const 2)) (i32.const 2))`)}${rowBody}))
            ${set('$r8', `(i32.add ${L('$r8')} (i32.const 1))`)}
            (br_if $rr (i32.lt_u ${L('$r8')} (i32.const 8))))
          ${set('$i', `(i32.add ${L('$i')} (i32.const 1))`)}
          (br_if $blocks (i32.lt_u ${L('$i')} ${L('$nk')})))
        ${set('$g', `(i32.add ${L('$g')} (i32.const 1))`)}
        (br $groups))))`;
}

// ---------------------------------------------------------------- assembly
const ifFlag = (flag, body, stubs) => lines([`  ;;#if ${flag}`, body, ...(stubs ? ['  ;;#else', stubs] : []), '  ;;#endif']);
const stubsQ = (K) => [stub(`mv_${K.id}_scalar`, '$mv', MV, false), stub(`mv_${K.id}_simd`, '$mv', MV, false),
  stub(`mv_${K.id}_relaxed`, '$mv', MV, false), stub(`mm4_${K.id}_relaxed`, '$mmk', MM, false)].join('');
const kindQ = (K) => ifFlag(K.flag, lines([
  `  ;; ---- ${K.name} (kind ${K.kind})`,
  mvScalarQ(K),
  ifFlag('simd', mvQ(K, 'simd'), stub(`mv_${K.id}_simd`, '$mv', MV, false)),
  ifFlag('relaxed', (K.sup ? mvK(K) + mmK(K) : mvQ(K, 'relaxed') + mmQ(K)), stub(`mv_${K.id}_relaxed`, '$mv', MV, false) + stub(`mm4_${K.id}_relaxed`, '$mmk', MM, false)),
  embedQ(K),
  repackQ(K),
]), stubsQ(K));
const q8Stubs = [stub('matvec_q8_scalar', '$mv', MV), stub('matvec_q8_simd', '$mv', MV), stub('matvec_q8_relaxed', '$mv', MV),
  stub('matvec_q8_relaxed_signed', '$mv', MV), stub('mm4_q8_relaxed', '$mmk', MM, false), stub('mm4_q8_relaxed_signed', '$mmk', MM, false)].join('');
// kernel table: kind*8 + [scalar, simd, relaxed, relaxed_signed, mm4 x4]
const tableFns = [
  'matvec_q8_scalar matvec_q8_simd matvec_q8_relaxed matvec_q8_relaxed_signed mm4_none mm4_none mm4_q8_relaxed mm4_q8_relaxed_signed',
  ...QK.map((K) => `mv_${K.id}_scalar mv_${K.id}_simd mv_${K.id}_relaxed mv_${K.id}_relaxed mm4_none mm4_none mm4_${K.id}_relaxed mm4_${K.id}_relaxed`),
];
const flagsOf = [['q8', 1], ['q40', 6], ['q4k', 8], ['q6k', 16], ['q5k', 32], ['iq4', 64], ['q2k', 128], ['q3k', 256], ['iq4nl', 512]];
const tail = `
  ;; exported and growable: weight memories beyond memory 0 append a copy per memory (runtime.js addWeightMemories)
  (table (export "kt") ${8 * tableFns.length} funcref)
  (elem (i32.const 0) func
${tableFns.map((r) => '    ' + r.split(' ').map((f) => '$' + f).join(' ')).join('\n')})

  ;; bit mask of the kinds this build has kernels for (1 << kind)
  (func $kinds (export "kinds") (result i32) (local $m i32)
${flagsOf.map(([f, bit]) => `    ;;#if ${f}\n    (local.set $m (i32.or (local.get $m) (i32.const ${bit})))\n    ;;#endif`).join('\n')}
    (local.get $m))

  ;; dequantized row tok of a 4/6-bit embedding matrix of kind k
  (func $embed_k (export "embed_k") (param $k i32) (param $q i32) (param $s i32) (param $dim i32) (param $tok i32) (param $out i32)
${QK.map((K) => `    ;;#if ${K.flag}\n    (if (i32.eq (local.get $k) (i32.const ${K.kind})) (then (call $embed_${K.id} (local.get $q) (local.get $s) (local.get $dim) (local.get $tok) (local.get $out))))\n    ;;#endif`).join('\n')}
    )

  ;; 1 if a matrix record's kind field (kind + memory * ${tableFns.length}) is a K-family kind (256-column superblocks:
  ;; ${QK.filter((K) => K.sup).map((K) => K.name).join(', ')}): their relaxed kernels need K-format activations (quantize_k)
  (func $kfam (param $f i32) (result i32)
    (i32.and (i32.shr_u (i32.const ${QK.filter((K) => K.sup).reduce((m, K) => m | (1 << K.kind), 0)}) (i32.rem_u (local.get $f) (i32.const ${tableFns.length}))) (i32.const 1)))

  ;; f16 bits (any sign) -> f32 with the value h * 2^-112 (the kernels fold 2^112 into the x scale)
  (func $h2fs (param $h i32) (result f32)
    (f32.reinterpret_i32 (i32.and (i32.shr_s (i32.shl (local.get $h) (i32.const 16)) (i32.const 3)) (i32.const 0x8fffffff))))
  (func $or8 (param $a i32) (param $v i32)
    (i32.store8 (local.get $a) (i32.or (i32.load8_u (local.get $a)) (local.get $v))))`;

const region = lines([
  '  ;; @gen-kernels:begin  (generated by scripts/gen-kernels.mjs - edit the generator, not this region)',
  ifFlag('q8', lines([
    scalar,
    ifFlag('simd', mvSimd('matvec_q8_simd'), stub('matvec_q8_simd', '$mv', MV)),
    ifFlag('relaxed', lines([mvRelaxed('matvec_q8_relaxed', false), mvRelaxed('matvec_q8_relaxed_signed', true),
      mmRelaxed('mm4_q8_relaxed', false), mmRelaxed('mm4_q8_relaxed_signed', true)]),
    lines([stub('matvec_q8_relaxed', '$mv', MV), stub('matvec_q8_relaxed_signed', '$mv', MV),
      stub('mm4_q8_relaxed', '$mmk', MM, false), stub('mm4_q8_relaxed_signed', '$mmk', MM, false)])),
  ]), q8Stubs),
  ...QK.map(kindQ),
  stub('mm4_none', '$mmk', MM, false),
  tail,
  '  ;; @gen-kernels:end',
]);

const src = readFileSync(file, 'utf8');
const nl = src.includes('\r\n') ? '\r\n' : '\n';
const re = /  ;; @gen-kernels:begin[\s\S]*?;; @gen-kernels:end/;
if (!re.test(src)) { console.error('markers not found in llm.wat'); process.exit(1); }
const out = src.replace(re, region.replace(/\r?\n/g, nl));
if (process.argv.includes('--check')) {
  if (out !== src) { console.error('llm.wat kernel region is out of date: run node scripts/gen-kernels.mjs'); process.exit(1); }
  console.log('kernel region up to date');
} else if (out !== src) {
  writeFileSync(file, out);
  console.log('rewrote the kernel region of src/wat/llm.wat');
} else console.log('kernel region unchanged');
