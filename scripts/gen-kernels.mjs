// Generates the unrolled matrix kernels of src/wat/llm.wat (the region between the
// `;; @gen-kernels:begin` and `;; @gen-kernels:end` markers) and rewrites that region in place.
// llm.wat stays the committed source of truth; this script only saves typing the unrolled
// bodies (8 column quads per block, 2 row halves, 4 tokens) by hand.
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
// xq + t*3*cols (|x| at +cols, masks at +2*cols), its scales at xs + t*cols/8, its output at y + t*ys.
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
    (local.set $xqt (i32.mul (local.get $cols) (i32.const 3)))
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

// ---------------------------------------------------------------- scalar reference (hand-written)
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

const region = lines([
  '  ;; @gen-kernels:begin  (generated by scripts/gen-kernels.mjs - edit the generator, not this region)',
  scalar,
  '  ;;#if simd',
  mvSimd('matvec_q8_simd'),
  '  ;;#else',
  stub('matvec_q8_simd', '$mv', MV),
  '  ;;#endif',
  '  ;;#if relaxed',
  mvRelaxed('matvec_q8_relaxed', false),
  mvRelaxed('matvec_q8_relaxed_signed', true),
  mmRelaxed('mm4_q8_relaxed', false),
  mmRelaxed('mm4_q8_relaxed_signed', true),
  '  ;;#else',
  stub('matvec_q8_relaxed', '$mv', MV),
  stub('matvec_q8_relaxed_signed', '$mv', MV),
  stub('mm4_q8_relaxed', '$mmk', MM, false),
  stub('mm4_q8_relaxed_signed', '$mmk', MM, false),
  '  ;;#endif',
  stub('mm4_none', '$mmk', MM, false),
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
