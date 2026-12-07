;; llm.wat - hand-written WebAssembly kernels for llm.wasm (Qwen3-0.6B, Q8_0).
;;
;; Port of the llm.asm design: int8 x int8 dot products (vpmaddubsw-style), JS-owned
;; flat memory map, and N worker threads that run the same code in lockstep, split
;; matrix rows between them and meet at spin barriers.
;;
;; Build: scripts/build.mjs preprocesses ;;#if simd / relaxed / shared and emits
;;   llm.wasm (simd+relaxed+shared), llm-simd.wasm, llm-scalar.wasm and -st (non-shared,
;;   single-thread) twins. Kernels a build lacks are `unreachable` stubs.
;;
;; ---------------------------------------------------------------------------------
;; Memory conventions (all pointers are byte offsets into env.mem, owned by JS)
;;   Repacked "Q8_0x4" matrix W[rows][cols], cols % 32 == 0, rows padded to R4 = 4*ceil(rows/4)
;;   (padding rows: zero scales). Rows are interleaved in groups of 4 so that one group
;;   streams as ONE sequential read (row-major: 4 short streams -> 1.6x slower from DRAM):
;;     q : R4*cols int8, 16-byte aligned, values in [-127, 127];
;;         row r, block b (cols 32b..32b+31) at q + (r>>2)*4*cols + b*128 + (r&3)*32
;;     s : R4*cols/32 f32; scale of (r, b) at s + (r>>2)*cols/8 + b*16 + (r&3)*4
;;   Quantized activation of x[cols] (f32): xq = cols int8, xs = cols/32 f32.
;;   y[r] = sum_b s(r,b) * xs[b] * dot_i32(q(r,b), xq[32b..32b+32]);  y has R4 floats.
;;   Kernels work on whole groups: a range [row_begin, row_end) needs row_begin % 4 == 0
;;   and writes rows up to row_end rounded up to a multiple of 4.
;;   Control block `ctl` (512 bytes, 64-byte aligned, zeroed by JS; one per pool):
;;     ctl+0   barrier arrive count        ctl+64  barrier generation
;;     ctl+128 dynamic work counter (reset to 0 by every barrier)
;;     ctl+192 sleeping-waiter count       ctl+256 spin iterations before wait (JS sets)
;;     ctl+320 scratch (bench_read sink)
;;
;; Exports
;;   quantize_q8(x, xq, xs, n)                         SIMD (scalar in -scalar builds)
;;   quantize_q8_scalar(x, xq, xs, n)                  reference
;;   matvec(variant, q, s, xq, xs, y, cols, row_begin, row_end)   one thread, row range
;;     variant: 0 scalar, 1 simd (SIMD128), 2 relaxed (sign trick, portable),
;;              3 relaxed_signed (only correct where relaxed dot is signed x signed, e.g. ARM SDOT)
;;   matvec_q8_scalar / matvec_q8_simd / matvec_q8_relaxed / matvec_q8_relaxed_signed
;;     (q, s, xq, xs, y, cols, row_begin, row_end)
;;   barrier(ctl, nthreads)
;;   quantize_mt(x, xq, xs, n, tid, nthreads, ctl)    static block split + barrier
;;   matvec_mt(variant, q, s, xq, xs, y, rows, cols, tid, nthreads, ctl, chunk)
;;     chunk == 0: static even split over 4-row groups; chunk > 0: dynamic chunks of
;;     `chunk` rows (rounded up to 4) taken from ctl+128 with atomic add. Ends with barrier.
;;   bench_matvec(variant, q, s, qstride, sstride, ncopy, x, xq, xs, y, rows, cols, iters,
;;                tid, nthreads, ctl, chunk) -> f64 ms
;;     iters x (quantize_mt + matvec_mt) cycling over ncopy matrices at q+k*qstride,
;;     s+k*sstride (defeats the cache). Timed with env.now after an initial barrier.
;;   stress_mt(ctl, cnt, rows, chunk, iters, tid, nthreads) -> i32 errors   (test helper)
;;   bench_read(p, bytes, iters, tid, nthreads, ctl) -> f64 ms   (pure v128 read bandwidth)
;;
;; Every row is always computed by the same code in the same order (splits are 4-row
;; aligned), so results are bit-identical for any thread count / split mode.
;; SIMD kernels: 4 rows per pass share the x loads (and the sign-trick prep). Per block the
;; i32x4 dot is converted to f32 and accumulated lane-wise with the combined scale ws*xs
;; (ws via v128.load32_splat, xs splat hoisted); lanes are summed once per row at the end.
;; Relaxed kernels use f32x4.relaxed_madd (FMA where available): their last bits may differ
;; across engines (never across thread counts).
;; Variants tried (1 thread, Chromium 159, GB/s in-L3 / from DRAM): row-major + scalar
;; scale splat 50/24; row-major + load32_splat + madd (kept scheme) 58/23; 4-block scale
;; vectors + lane shuffles 58/-; x split as max(x,0),max(-x,0) with i16 dots 45/-;
;; x86-only w^0x80 with folded correction (correct only with non-saturating VNNI) 62/-;
;; 4-row interleaved layout (this file) 57/38; interleaved + inline scales 39-47/36.
(module
  ;;#if shared
  (import "env" "mem" (memory 1 65536 shared))
  ;;#else
  (import "env" "mem" (memory 1 65536))
  ;;#endif
  (import "env" "now" (func $now (result f64)))

  (type $mv (func (param i32 i32 i32 i32 i32 i32 i32 i32)))
  (table 4 4 funcref)
  (elem (i32.const 0) func $matvec_q8_scalar $matvec_q8_simd $matvec_q8_relaxed $matvec_q8_relaxed_signed)

  ;; ------------------------------------------------------------------ quantize
  (func $quantize_q8_scalar (export "quantize_q8_scalar")
    (param $x i32) (param $xq i32) (param $xs i32) (param $n i32)
    (local $end i32) (local $p i32) (local $bend i32) (local $amax f32) (local $d f32) (local $id f32)
    (local.set $end (i32.add (local.get $x) (i32.shl (local.get $n) (i32.const 2))))
    (block $done
      (loop $blk
        (br_if $done (i32.ge_u (local.get $x) (local.get $end)))
        (local.set $bend (i32.add (local.get $x) (i32.const 128)))
        (local.set $amax (f32.const 0))
        (local.set $p (local.get $x))
        (loop $mx
          (local.set $amax (f32.max (local.get $amax) (f32.abs (f32.load (local.get $p)))))
          (local.set $p (i32.add (local.get $p) (i32.const 4)))
          (br_if $mx (i32.lt_u (local.get $p) (local.get $bend))))
        (local.set $d (f32.div (local.get $amax) (f32.const 127)))
        (local.set $id (select (f32.div (f32.const 1) (local.get $d)) (f32.const 0)
                               (f32.ne (local.get $d) (f32.const 0))))
        (loop $qz
          (i32.store8 (local.get $xq)
            (i32.trunc_sat_f32_s (f32.nearest (f32.mul (f32.load (local.get $x)) (local.get $id)))))
          (local.set $xq (i32.add (local.get $xq) (i32.const 1)))
          (local.set $x (i32.add (local.get $x) (i32.const 4)))
          (br_if $qz (i32.lt_u (local.get $x) (local.get $bend))))
        (f32.store (local.get $xs) (local.get $d))
        (local.set $xs (i32.add (local.get $xs) (i32.const 4)))
        (br $blk))))

  ;;#if simd
  (func $quantize_q8 (export "quantize_q8")
    (param $x i32) (param $xq i32) (param $xs i32) (param $n i32)
    (local $end i32) (local $m v128) (local $iv v128) (local $d f32) (local $id f32)
    (local $v0 v128) (local $v1 v128) (local $v2 v128) (local $v3 v128)
    (local $v4 v128) (local $v5 v128) (local $v6 v128) (local $v7 v128)
    (local.set $end (i32.add (local.get $x) (i32.shl (local.get $n) (i32.const 2))))
    (block $done
      (loop $blk
        (br_if $done (i32.ge_u (local.get $x) (local.get $end)))
        (local.set $v0 (v128.load (local.get $x)))
        (local.set $v1 (v128.load offset=16 (local.get $x)))
        (local.set $v2 (v128.load offset=32 (local.get $x)))
        (local.set $v3 (v128.load offset=48 (local.get $x)))
        (local.set $v4 (v128.load offset=64 (local.get $x)))
        (local.set $v5 (v128.load offset=80 (local.get $x)))
        (local.set $v6 (v128.load offset=96 (local.get $x)))
        (local.set $v7 (v128.load offset=112 (local.get $x)))
        (local.set $m
          (f32x4.pmax
            (f32x4.pmax (f32x4.pmax (f32x4.abs (local.get $v0)) (f32x4.abs (local.get $v1)))
                        (f32x4.pmax (f32x4.abs (local.get $v2)) (f32x4.abs (local.get $v3))))
            (f32x4.pmax (f32x4.pmax (f32x4.abs (local.get $v4)) (f32x4.abs (local.get $v5)))
                        (f32x4.pmax (f32x4.abs (local.get $v6)) (f32x4.abs (local.get $v7))))))
        (local.set $m (f32x4.pmax (local.get $m)
          (i8x16.shuffle 8 9 10 11 12 13 14 15 0 1 2 3 4 5 6 7 (local.get $m) (local.get $m))))
        (local.set $m (f32x4.pmax (local.get $m)
          (i8x16.shuffle 4 5 6 7 0 1 2 3 12 13 14 15 8 9 10 11 (local.get $m) (local.get $m))))
        (local.set $d (f32.div (f32x4.extract_lane 0 (local.get $m)) (f32.const 127)))
        (local.set $id (select (f32.div (f32.const 1) (local.get $d)) (f32.const 0)
                               (f32.ne (local.get $d) (f32.const 0))))
        (local.set $iv (f32x4.splat (local.get $id)))
        (v128.store (local.get $xq)
          (i8x16.narrow_i16x8_s
            (i16x8.narrow_i32x4_s
              (i32x4.trunc_sat_f32x4_s (f32x4.nearest (f32x4.mul (local.get $v0) (local.get $iv))))
              (i32x4.trunc_sat_f32x4_s (f32x4.nearest (f32x4.mul (local.get $v1) (local.get $iv)))))
            (i16x8.narrow_i32x4_s
              (i32x4.trunc_sat_f32x4_s (f32x4.nearest (f32x4.mul (local.get $v2) (local.get $iv))))
              (i32x4.trunc_sat_f32x4_s (f32x4.nearest (f32x4.mul (local.get $v3) (local.get $iv)))))))
        (v128.store offset=16 (local.get $xq)
          (i8x16.narrow_i16x8_s
            (i16x8.narrow_i32x4_s
              (i32x4.trunc_sat_f32x4_s (f32x4.nearest (f32x4.mul (local.get $v4) (local.get $iv))))
              (i32x4.trunc_sat_f32x4_s (f32x4.nearest (f32x4.mul (local.get $v5) (local.get $iv)))))
            (i16x8.narrow_i32x4_s
              (i32x4.trunc_sat_f32x4_s (f32x4.nearest (f32x4.mul (local.get $v6) (local.get $iv))))
              (i32x4.trunc_sat_f32x4_s (f32x4.nearest (f32x4.mul (local.get $v7) (local.get $iv)))))))
        (f32.store (local.get $xs) (local.get $d))
        (local.set $x (i32.add (local.get $x) (i32.const 128)))
        (local.set $xq (i32.add (local.get $xq) (i32.const 32)))
        (local.set $xs (i32.add (local.get $xs) (i32.const 4)))
        (br $blk))))
  ;;#else
  (func $quantize_q8 (export "quantize_q8")
    (param $x i32) (param $xq i32) (param $xs i32) (param $n i32)
    (call $quantize_q8_scalar (local.get $x) (local.get $xq) (local.get $xs) (local.get $n)))
  ;;#endif

  ;; ------------------------------------------------------------------ matvec kernels
  ;; Reference kernel: one row at a time, plain i32 multiply-adds.
  (func $matvec_q8_scalar (export "matvec_q8_scalar") (type $mv)
    (param $q i32) (param $s i32) (param $xq i32) (param $xs i32) (param $y i32)
    (param $cols i32) (param $rb i32) (param $re i32)
    (local $w i32) (local $sc i32) (local $xp i32) (local $xsp i32) (local $xend i32)
    (local $bend i32) (local $isum i32) (local $acc f32)
    (local.set $xend (i32.add (local.get $xq) (local.get $cols)))
    (local.set $re (i32.and (i32.add (local.get $re) (i32.const 3)) (i32.const -4)))
    (block $done
      (loop $rows
        (br_if $done (i32.ge_u (local.get $rb) (local.get $re)))
        (local.set $w (i32.add (local.get $q)
          (i32.add (i32.mul (i32.and (local.get $rb) (i32.const -4)) (local.get $cols))
                   (i32.shl (i32.and (local.get $rb) (i32.const 3)) (i32.const 5)))))
        (local.set $sc (i32.add (local.get $s)
          (i32.add (i32.mul (i32.and (local.get $rb) (i32.const -4)) (i32.shr_u (local.get $cols) (i32.const 3)))
                   (i32.shl (i32.and (local.get $rb) (i32.const 3)) (i32.const 2)))))
        (local.set $xp (local.get $xq))
        (local.set $xsp (local.get $xs))
        (local.set $acc (f32.const 0))
        (loop $blk
          (local.set $isum (i32.const 0))
          (local.set $bend (i32.add (local.get $xp) (i32.const 32)))
          (loop $in
            (local.set $isum (i32.add (local.get $isum)
              (i32.add
                (i32.add (i32.mul (i32.load8_s (local.get $w)) (i32.load8_s (local.get $xp)))
                         (i32.mul (i32.load8_s offset=1 (local.get $w)) (i32.load8_s offset=1 (local.get $xp))))
                (i32.add (i32.mul (i32.load8_s offset=2 (local.get $w)) (i32.load8_s offset=2 (local.get $xp)))
                         (i32.mul (i32.load8_s offset=3 (local.get $w)) (i32.load8_s offset=3 (local.get $xp)))))))
            (local.set $w (i32.add (local.get $w) (i32.const 4)))
            (local.set $xp (i32.add (local.get $xp) (i32.const 4)))
            (br_if $in (i32.lt_u (local.get $xp) (local.get $bend))))
          (local.set $acc (f32.add (local.get $acc)
            (f32.mul (f32.convert_i32_s (local.get $isum))
                     (f32.mul (f32.load (local.get $sc)) (f32.load (local.get $xsp))))))
          (local.set $w (i32.add (local.get $w) (i32.const 96)))
          (local.set $sc (i32.add (local.get $sc) (i32.const 16)))
          (local.set $xsp (i32.add (local.get $xsp) (i32.const 4)))
          (br_if $blk (i32.lt_u (local.get $xp) (local.get $xend))))
        (f32.store (i32.add (local.get $y) (i32.shl (local.get $rb) (i32.const 2))) (local.get $acc))
        (local.set $rb (i32.add (local.get $rb) (i32.const 1)))
        (br $rows))))

  ;;#if simd
  ;; y[r..r+4) = horizontal sums of a0..a3 (transpose-add)
  (func $store4 (param $p i32) (param $a0 v128) (param $a1 v128) (param $a2 v128) (param $a3 v128)
    (local $u v128) (local $v v128)
    (local.set $u (f32x4.add
      (i8x16.shuffle 0 1 2 3 16 17 18 19 4 5 6 7 20 21 22 23 (local.get $a0) (local.get $a1))
      (i8x16.shuffle 8 9 10 11 24 25 26 27 12 13 14 15 28 29 30 31 (local.get $a0) (local.get $a1))))
    (local.set $v (f32x4.add
      (i8x16.shuffle 0 1 2 3 16 17 18 19 4 5 6 7 20 21 22 23 (local.get $a2) (local.get $a3))
      (i8x16.shuffle 8 9 10 11 24 25 26 27 12 13 14 15 28 29 30 31 (local.get $a2) (local.get $a3))))
    (v128.store (local.get $p) (f32x4.add
      (i8x16.shuffle 0 1 2 3 4 5 6 7 16 17 18 19 20 21 22 23 (local.get $u) (local.get $v))
      (i8x16.shuffle 8 9 10 11 12 13 14 15 24 25 26 27 28 29 30 31 (local.get $u) (local.get $v)))))

  ;; Plain SIMD128: x widened once per block (i16x8.extend_*_i8x16_s), each row widened and
  ;; multiplied with i32x4.dot_i16x8_s (pmaddwd). 4 rows (one group) per pass.
  (func $matvec_q8_simd (export "matvec_q8_simd") (type $mv)
    (param $q i32) (param $s i32) (param $xq i32) (param $xs i32) (param $y i32)
    (param $cols i32) (param $rb i32) (param $re i32)
    (local $w i32) (local $sc i32) (local $xp i32) (local $xsp i32) (local $xend i32)
    (local $xl0 v128) (local $xh0 v128) (local $xl1 v128) (local $xh1 v128) (local $w0 v128) (local $w1 v128)
    (local $a0 v128) (local $a1 v128) (local $a2 v128) (local $a3 v128) (local $xs4 v128)
    (local.set $xend (i32.add (local.get $xq) (local.get $cols)))
    (local.set $w (i32.add (local.get $q) (i32.mul (local.get $rb) (local.get $cols))))
    (local.set $sc (i32.add (local.get $s) (i32.mul (local.get $rb) (i32.shr_u (local.get $cols) (i32.const 3)))))
    (block $done
      (loop $rows
        (br_if $done (i32.ge_u (local.get $rb) (local.get $re)))
        (local.set $xp (local.get $xq))
        (local.set $xsp (local.get $xs))
        (local.set $a0 (v128.const i64x2 0 0))
        (local.set $a1 (v128.const i64x2 0 0))
        (local.set $a2 (v128.const i64x2 0 0))
        (local.set $a3 (v128.const i64x2 0 0))
        (loop $blk
          (local.set $w0 (v128.load (local.get $xp)))
          (local.set $w1 (v128.load offset=16 (local.get $xp)))
          (local.set $xl0 (i16x8.extend_low_i8x16_s (local.get $w0)))
          (local.set $xh0 (i16x8.extend_high_i8x16_s (local.get $w0)))
          (local.set $xl1 (i16x8.extend_low_i8x16_s (local.get $w1)))
          (local.set $xh1 (i16x8.extend_high_i8x16_s (local.get $w1)))
          (local.set $xs4 (v128.load32_splat (local.get $xsp)))
          ;; row 0
          (local.set $w0 (v128.load (local.get $w)))
          (local.set $w1 (v128.load offset=16 (local.get $w)))
          (local.set $a0 (f32x4.add (local.get $a0) (f32x4.mul
            (f32x4.convert_i32x4_s (i32x4.add
              (i32x4.add (i32x4.dot_i16x8_s (i16x8.extend_low_i8x16_s (local.get $w0)) (local.get $xl0))
                         (i32x4.dot_i16x8_s (i16x8.extend_high_i8x16_s (local.get $w0)) (local.get $xh0)))
              (i32x4.add (i32x4.dot_i16x8_s (i16x8.extend_low_i8x16_s (local.get $w1)) (local.get $xl1))
                         (i32x4.dot_i16x8_s (i16x8.extend_high_i8x16_s (local.get $w1)) (local.get $xh1)))))
            (f32x4.mul (v128.load32_splat (local.get $sc)) (local.get $xs4)))))
          ;; row 1
          (local.set $w0 (v128.load offset=32 (local.get $w)))
          (local.set $w1 (v128.load offset=48 (local.get $w)))
          (local.set $a1 (f32x4.add (local.get $a1) (f32x4.mul
            (f32x4.convert_i32x4_s (i32x4.add
              (i32x4.add (i32x4.dot_i16x8_s (i16x8.extend_low_i8x16_s (local.get $w0)) (local.get $xl0))
                         (i32x4.dot_i16x8_s (i16x8.extend_high_i8x16_s (local.get $w0)) (local.get $xh0)))
              (i32x4.add (i32x4.dot_i16x8_s (i16x8.extend_low_i8x16_s (local.get $w1)) (local.get $xl1))
                         (i32x4.dot_i16x8_s (i16x8.extend_high_i8x16_s (local.get $w1)) (local.get $xh1)))))
            (f32x4.mul (v128.load32_splat offset=4 (local.get $sc)) (local.get $xs4)))))
          ;; row 2
          (local.set $w0 (v128.load offset=64 (local.get $w)))
          (local.set $w1 (v128.load offset=80 (local.get $w)))
          (local.set $a2 (f32x4.add (local.get $a2) (f32x4.mul
            (f32x4.convert_i32x4_s (i32x4.add
              (i32x4.add (i32x4.dot_i16x8_s (i16x8.extend_low_i8x16_s (local.get $w0)) (local.get $xl0))
                         (i32x4.dot_i16x8_s (i16x8.extend_high_i8x16_s (local.get $w0)) (local.get $xh0)))
              (i32x4.add (i32x4.dot_i16x8_s (i16x8.extend_low_i8x16_s (local.get $w1)) (local.get $xl1))
                         (i32x4.dot_i16x8_s (i16x8.extend_high_i8x16_s (local.get $w1)) (local.get $xh1)))))
            (f32x4.mul (v128.load32_splat offset=8 (local.get $sc)) (local.get $xs4)))))
          ;; row 3
          (local.set $w0 (v128.load offset=96 (local.get $w)))
          (local.set $w1 (v128.load offset=112 (local.get $w)))
          (local.set $a3 (f32x4.add (local.get $a3) (f32x4.mul
            (f32x4.convert_i32x4_s (i32x4.add
              (i32x4.add (i32x4.dot_i16x8_s (i16x8.extend_low_i8x16_s (local.get $w0)) (local.get $xl0))
                         (i32x4.dot_i16x8_s (i16x8.extend_high_i8x16_s (local.get $w0)) (local.get $xh0)))
              (i32x4.add (i32x4.dot_i16x8_s (i16x8.extend_low_i8x16_s (local.get $w1)) (local.get $xl1))
                         (i32x4.dot_i16x8_s (i16x8.extend_high_i8x16_s (local.get $w1)) (local.get $xh1)))))
            (f32x4.mul (v128.load32_splat offset=12 (local.get $sc)) (local.get $xs4)))))
          (local.set $w (i32.add (local.get $w) (i32.const 128)))
          (local.set $sc (i32.add (local.get $sc) (i32.const 16)))
          (local.set $xp (i32.add (local.get $xp) (i32.const 32)))
          (local.set $xsp (i32.add (local.get $xsp) (i32.const 4)))
          (br_if $blk (i32.lt_u (local.get $xp) (local.get $xend))))
        (call $store4 (i32.add (local.get $y) (i32.shl (local.get $rb) (i32.const 2)))
          (local.get $a0) (local.get $a1) (local.get $a2) (local.get $a3))
        (local.set $rb (i32.add (local.get $rb) (i32.const 4)))
        (br $rows))))
  ;;#else
  (func $matvec_q8_simd (export "matvec_q8_simd") (type $mv)
    (param i32 i32 i32 i32 i32 i32 i32 i32) unreachable)
  ;;#endif

  ;;#if relaxed
  ;; Relaxed SIMD, portable sign trick (llama.cpp / vpmaddubsw):
  ;;   dot(w, x) = dot(sign(x)*w, |x|): operand b = |x| is in [0,127], so
  ;;   i32x4.relaxed_dot_i8x16_i7x16_add_s is deterministic on every engine (x86 pmaddubsw /
  ;;   vpdpbusd, ARM sdot), and pair sums 2*127*127 never saturate i16.
  ;;   sign(x)*w = (w ^ m) - m with m = (x < 0 ? -1 : 0); |x| and m are computed once per
  ;;   block and shared by the 4 rows.
  (func $matvec_q8_relaxed (export "matvec_q8_relaxed") (type $mv)
    (param $q i32) (param $s i32) (param $xq i32) (param $xs i32) (param $y i32)
    (param $cols i32) (param $rb i32) (param $re i32)
    (local $w i32) (local $sc i32) (local $xp i32) (local $xsp i32) (local $xend i32)
    (local $x0 v128) (local $x1 v128) (local $m0 v128) (local $m1 v128) (local $d v128) (local $xs4 v128)
    (local $a0 v128) (local $a1 v128) (local $a2 v128) (local $a3 v128)
    (local.set $xend (i32.add (local.get $xq) (local.get $cols)))
    (local.set $w (i32.add (local.get $q) (i32.mul (local.get $rb) (local.get $cols))))
    (local.set $sc (i32.add (local.get $s) (i32.mul (local.get $rb) (i32.shr_u (local.get $cols) (i32.const 3)))))
    (block $done
      (loop $rows
        (br_if $done (i32.ge_u (local.get $rb) (local.get $re)))
        (local.set $xp (local.get $xq))
        (local.set $xsp (local.get $xs))
        (local.set $a0 (v128.const i64x2 0 0))
        (local.set $a1 (v128.const i64x2 0 0))
        (local.set $a2 (v128.const i64x2 0 0))
        (local.set $a3 (v128.const i64x2 0 0))
        (loop $blk
          (local.set $x0 (v128.load (local.get $xp)))
          (local.set $x1 (v128.load offset=16 (local.get $xp)))
          (local.set $m0 (i8x16.lt_s (local.get $x0) (v128.const i64x2 0 0)))
          (local.set $m1 (i8x16.lt_s (local.get $x1) (v128.const i64x2 0 0)))
          (local.set $x0 (i8x16.abs (local.get $x0)))
          (local.set $x1 (i8x16.abs (local.get $x1)))
          (local.set $xs4 (v128.load32_splat (local.get $xsp)))
          ;; row 0
          (local.set $d (i32x4.relaxed_dot_i8x16_i7x16_add_s
            (i8x16.sub (v128.xor (v128.load (local.get $w)) (local.get $m0)) (local.get $m0))
            (local.get $x0) (v128.const i64x2 0 0)))
          (local.set $d (i32x4.relaxed_dot_i8x16_i7x16_add_s
            (i8x16.sub (v128.xor (v128.load offset=16 (local.get $w)) (local.get $m1)) (local.get $m1))
            (local.get $x1) (local.get $d)))
          (local.set $a0 (f32x4.relaxed_madd (f32x4.convert_i32x4_s (local.get $d))
            (f32x4.mul (v128.load32_splat (local.get $sc)) (local.get $xs4)) (local.get $a0)))
          ;; row 1
          (local.set $d (i32x4.relaxed_dot_i8x16_i7x16_add_s
            (i8x16.sub (v128.xor (v128.load offset=32 (local.get $w)) (local.get $m0)) (local.get $m0))
            (local.get $x0) (v128.const i64x2 0 0)))
          (local.set $d (i32x4.relaxed_dot_i8x16_i7x16_add_s
            (i8x16.sub (v128.xor (v128.load offset=48 (local.get $w)) (local.get $m1)) (local.get $m1))
            (local.get $x1) (local.get $d)))
          (local.set $a1 (f32x4.relaxed_madd (f32x4.convert_i32x4_s (local.get $d))
            (f32x4.mul (v128.load32_splat offset=4 (local.get $sc)) (local.get $xs4)) (local.get $a1)))
          ;; row 2
          (local.set $d (i32x4.relaxed_dot_i8x16_i7x16_add_s
            (i8x16.sub (v128.xor (v128.load offset=64 (local.get $w)) (local.get $m0)) (local.get $m0))
            (local.get $x0) (v128.const i64x2 0 0)))
          (local.set $d (i32x4.relaxed_dot_i8x16_i7x16_add_s
            (i8x16.sub (v128.xor (v128.load offset=80 (local.get $w)) (local.get $m1)) (local.get $m1))
            (local.get $x1) (local.get $d)))
          (local.set $a2 (f32x4.relaxed_madd (f32x4.convert_i32x4_s (local.get $d))
            (f32x4.mul (v128.load32_splat offset=8 (local.get $sc)) (local.get $xs4)) (local.get $a2)))
          ;; row 3
          (local.set $d (i32x4.relaxed_dot_i8x16_i7x16_add_s
            (i8x16.sub (v128.xor (v128.load offset=96 (local.get $w)) (local.get $m0)) (local.get $m0))
            (local.get $x0) (v128.const i64x2 0 0)))
          (local.set $d (i32x4.relaxed_dot_i8x16_i7x16_add_s
            (i8x16.sub (v128.xor (v128.load offset=112 (local.get $w)) (local.get $m1)) (local.get $m1))
            (local.get $x1) (local.get $d)))
          (local.set $a3 (f32x4.relaxed_madd (f32x4.convert_i32x4_s (local.get $d))
            (f32x4.mul (v128.load32_splat offset=12 (local.get $sc)) (local.get $xs4)) (local.get $a3)))
          (local.set $w (i32.add (local.get $w) (i32.const 128)))
          (local.set $sc (i32.add (local.get $sc) (i32.const 16)))
          (local.set $xp (i32.add (local.get $xp) (i32.const 32)))
          (local.set $xsp (i32.add (local.get $xsp) (i32.const 4)))
          (br_if $blk (i32.lt_u (local.get $xp) (local.get $xend))))
        (call $store4 (i32.add (local.get $y) (i32.shl (local.get $rb) (i32.const 2)))
          (local.get $a0) (local.get $a1) (local.get $a2) (local.get $a3))
        (local.set $rb (i32.add (local.get $rb) (i32.const 4)))
        (br $rows))))

  ;; Relaxed SIMD fed w (a) and x (b) directly. Correct only where the relaxed dot is
  ;; signed x signed (ARM SDOT); on x86 (pmaddubsw / vpdpbusd: b unsigned) it is WRONG.
  ;; JS enables it only after features.js probe == 'signed' + validation + benchmark.
  (func $matvec_q8_relaxed_signed (export "matvec_q8_relaxed_signed") (type $mv)
    (param $q i32) (param $s i32) (param $xq i32) (param $xs i32) (param $y i32)
    (param $cols i32) (param $rb i32) (param $re i32)
    (local $w i32) (local $sc i32) (local $xp i32) (local $xsp i32) (local $xend i32)
    (local $x0 v128) (local $x1 v128) (local $d v128) (local $xs4 v128)
    (local $a0 v128) (local $a1 v128) (local $a2 v128) (local $a3 v128)
    (local.set $xend (i32.add (local.get $xq) (local.get $cols)))
    (local.set $w (i32.add (local.get $q) (i32.mul (local.get $rb) (local.get $cols))))
    (local.set $sc (i32.add (local.get $s) (i32.mul (local.get $rb) (i32.shr_u (local.get $cols) (i32.const 3)))))
    (block $done
      (loop $rows
        (br_if $done (i32.ge_u (local.get $rb) (local.get $re)))
        (local.set $xp (local.get $xq))
        (local.set $xsp (local.get $xs))
        (local.set $a0 (v128.const i64x2 0 0))
        (local.set $a1 (v128.const i64x2 0 0))
        (local.set $a2 (v128.const i64x2 0 0))
        (local.set $a3 (v128.const i64x2 0 0))
        (loop $blk
          (local.set $x0 (v128.load (local.get $xp)))
          (local.set $x1 (v128.load offset=16 (local.get $xp)))
          (local.set $xs4 (v128.load32_splat (local.get $xsp)))
          (local.set $d (i32x4.relaxed_dot_i8x16_i7x16_add_s (v128.load (local.get $w)) (local.get $x0) (v128.const i64x2 0 0)))
          (local.set $d (i32x4.relaxed_dot_i8x16_i7x16_add_s (v128.load offset=16 (local.get $w)) (local.get $x1) (local.get $d)))
          (local.set $a0 (f32x4.relaxed_madd (f32x4.convert_i32x4_s (local.get $d))
            (f32x4.mul (v128.load32_splat (local.get $sc)) (local.get $xs4)) (local.get $a0)))
          (local.set $d (i32x4.relaxed_dot_i8x16_i7x16_add_s (v128.load offset=32 (local.get $w)) (local.get $x0) (v128.const i64x2 0 0)))
          (local.set $d (i32x4.relaxed_dot_i8x16_i7x16_add_s (v128.load offset=48 (local.get $w)) (local.get $x1) (local.get $d)))
          (local.set $a1 (f32x4.relaxed_madd (f32x4.convert_i32x4_s (local.get $d))
            (f32x4.mul (v128.load32_splat offset=4 (local.get $sc)) (local.get $xs4)) (local.get $a1)))
          (local.set $d (i32x4.relaxed_dot_i8x16_i7x16_add_s (v128.load offset=64 (local.get $w)) (local.get $x0) (v128.const i64x2 0 0)))
          (local.set $d (i32x4.relaxed_dot_i8x16_i7x16_add_s (v128.load offset=80 (local.get $w)) (local.get $x1) (local.get $d)))
          (local.set $a2 (f32x4.relaxed_madd (f32x4.convert_i32x4_s (local.get $d))
            (f32x4.mul (v128.load32_splat offset=8 (local.get $sc)) (local.get $xs4)) (local.get $a2)))
          (local.set $d (i32x4.relaxed_dot_i8x16_i7x16_add_s (v128.load offset=96 (local.get $w)) (local.get $x0) (v128.const i64x2 0 0)))
          (local.set $d (i32x4.relaxed_dot_i8x16_i7x16_add_s (v128.load offset=112 (local.get $w)) (local.get $x1) (local.get $d)))
          (local.set $a3 (f32x4.relaxed_madd (f32x4.convert_i32x4_s (local.get $d))
            (f32x4.mul (v128.load32_splat offset=12 (local.get $sc)) (local.get $xs4)) (local.get $a3)))
          (local.set $w (i32.add (local.get $w) (i32.const 128)))
          (local.set $sc (i32.add (local.get $sc) (i32.const 16)))
          (local.set $xp (i32.add (local.get $xp) (i32.const 32)))
          (local.set $xsp (i32.add (local.get $xsp) (i32.const 4)))
          (br_if $blk (i32.lt_u (local.get $xp) (local.get $xend))))
        (call $store4 (i32.add (local.get $y) (i32.shl (local.get $rb) (i32.const 2)))
          (local.get $a0) (local.get $a1) (local.get $a2) (local.get $a3))
        (local.set $rb (i32.add (local.get $rb) (i32.const 4)))
        (br $rows))))
  ;;#else
  (func $matvec_q8_relaxed (export "matvec_q8_relaxed") (type $mv)
    (param i32 i32 i32 i32 i32 i32 i32 i32) unreachable)
  (func $matvec_q8_relaxed_signed (export "matvec_q8_relaxed_signed") (type $mv)
    (param i32 i32 i32 i32 i32 i32 i32 i32) unreachable)
  ;;#endif

  (func $matvec (export "matvec")
    (param $variant i32) (param $q i32) (param $s i32) (param $xq i32) (param $xs i32) (param $y i32)
    (param $cols i32) (param $rb i32) (param $re i32)
    (call_indirect (type $mv) (local.get $q) (local.get $s) (local.get $xq) (local.get $xs) (local.get $y)
      (local.get $cols) (local.get $rb) (local.get $re) (local.get $variant)))

  ;; ------------------------------------------------------------------ threading
  ;; Generation barrier: arrive with atomic add; the last arriver resets the count and the
  ;; dynamic work counter, bumps the generation and wakes sleepers. Others spin on the
  ;; generation for ctl+256 iterations, then sleep in memory.atomic.wait32.
  (func $barrier (export "barrier") (param $ctl i32) (param $n i32)
    ;;#if shared
    (local $gen i32) (local $spin i32)
    (if (i32.gt_u (local.get $n) (i32.const 1))
      (then
        (local.set $gen (i32.atomic.load offset=64 (local.get $ctl)))
        (if (i32.eq (i32.atomic.rmw.add (local.get $ctl) (i32.const 1)) (i32.sub (local.get $n) (i32.const 1)))
          (then
            (i32.atomic.store (local.get $ctl) (i32.const 0))
            (i32.atomic.store offset=128 (local.get $ctl) (i32.const 0))
            (i32.atomic.store offset=64 (local.get $ctl) (i32.add (local.get $gen) (i32.const 1)))
            (if (i32.atomic.load offset=192 (local.get $ctl))
              (then (drop (memory.atomic.notify offset=64 (local.get $ctl) (i32.const -1)))))
            (return)))
        (local.set $spin (i32.load offset=256 (local.get $ctl)))
        (loop $spin
          (if (i32.ne (i32.atomic.load offset=64 (local.get $ctl)) (local.get $gen)) (then (return)))
          (local.set $spin (i32.sub (local.get $spin) (i32.const 1)))
          (br_if $spin (i32.gt_s (local.get $spin) (i32.const 0))))
        (drop (i32.atomic.rmw.add offset=192 (local.get $ctl) (i32.const 1)))
        (block $woke
          (loop $sleep
            (br_if $woke (i32.ne (i32.atomic.load offset=64 (local.get $ctl)) (local.get $gen)))
            (drop (memory.atomic.wait32 offset=64 (local.get $ctl) (local.get $gen) (i64.const -1)))
            (br $sleep)))
        (drop (i32.atomic.rmw.sub offset=192 (local.get $ctl) (i32.const 1)))
        (return)))
    ;;#endif
    (i32.atomic.store offset=128 (local.get $ctl) (i32.const 0)))

  (func $quantize_mt (export "quantize_mt")
    (param $x i32) (param $xq i32) (param $xs i32) (param $n i32)
    (param $tid i32) (param $nt i32) (param $ctl i32)
    (local $nb i32) (local $b0 i32) (local $b1 i32)
    (local.set $nb (i32.shr_u (local.get $n) (i32.const 5)))
    (local.set $b0 (i32.div_u (i32.mul (local.get $nb) (local.get $tid)) (local.get $nt)))
    (local.set $b1 (i32.div_u (i32.mul (local.get $nb) (i32.add (local.get $tid) (i32.const 1))) (local.get $nt)))
    (if (i32.lt_u (local.get $b0) (local.get $b1))
      (then
        (call $quantize_q8
          (i32.add (local.get $x) (i32.shl (local.get $b0) (i32.const 7)))
          (i32.add (local.get $xq) (i32.shl (local.get $b0) (i32.const 5)))
          (i32.add (local.get $xs) (i32.shl (local.get $b0) (i32.const 2)))
          (i32.shl (i32.sub (local.get $b1) (local.get $b0)) (i32.const 5)))))
    (call $barrier (local.get $ctl) (local.get $nt)))

  (func $matvec_mt (export "matvec_mt")
    (param $variant i32) (param $q i32) (param $s i32) (param $xq i32) (param $xs i32) (param $y i32)
    (param $rows i32) (param $cols i32) (param $tid i32) (param $nt i32) (param $ctl i32) (param $chunk i32)
    (local $g i32) (local $rb i32) (local $re i32)
    (if (i32.eqz (local.get $chunk))
      (then
        ;; static: contiguous 4-row-aligned ranges
        (local.set $g (i32.shr_u (i32.add (local.get $rows) (i32.const 3)) (i32.const 2)))
        (local.set $rb (i32.shl (i32.div_u (i32.mul (local.get $g) (local.get $tid)) (local.get $nt)) (i32.const 2)))
        (local.set $re (i32.shl (i32.div_u (i32.mul (local.get $g) (i32.add (local.get $tid) (i32.const 1))) (local.get $nt)) (i32.const 2)))
        (if (i32.gt_u (local.get $re) (local.get $rows)) (then (local.set $re (local.get $rows))))
        (if (i32.lt_u (local.get $rb) (local.get $re))
          (then (call $matvec (local.get $variant) (local.get $q) (local.get $s) (local.get $xq) (local.get $xs)
                  (local.get $y) (local.get $cols) (local.get $rb) (local.get $re)))))
      (else
        ;; dynamic: grab chunks from the shared counter until the rows run out
        (local.set $chunk (i32.and (i32.add (local.get $chunk) (i32.const 3)) (i32.const -4)))
        (block $done
          (loop $grab
            (local.set $rb (i32.atomic.rmw.add offset=128 (local.get $ctl) (local.get $chunk)))
            (br_if $done (i32.ge_u (local.get $rb) (local.get $rows)))
            (local.set $re (i32.add (local.get $rb) (local.get $chunk)))
            (if (i32.gt_u (local.get $re) (local.get $rows)) (then (local.set $re (local.get $rows))))
            (call $matvec (local.get $variant) (local.get $q) (local.get $s) (local.get $xq) (local.get $xs)
              (local.get $y) (local.get $cols) (local.get $rb) (local.get $re))
            (br $grab)))))
    (call $barrier (local.get $ctl) (local.get $nt)))

  ;; Test helper for barrier / work-counter races: each iteration the threads claim rows in
  ;; dynamic chunks and atomically bump cnt[row]; after a barrier every thread checks that
  ;; its rows were bumped exactly i+1 times; second barrier. Returns this thread's errors.
  (func $stress_mt (export "stress_mt")
    (param $ctl i32) (param $cnt i32) (param $rows i32) (param $chunk i32) (param $iters i32)
    (param $tid i32) (param $nt i32) (result i32)
    (local $i i32) (local $rb i32) (local $re i32) (local $err i32)
    (block $done
      (loop $it
        (br_if $done (i32.ge_u (local.get $i) (local.get $iters)))
        (block $claimed
          (loop $grab
            (local.set $rb (i32.atomic.rmw.add offset=128 (local.get $ctl) (local.get $chunk)))
            (br_if $claimed (i32.ge_u (local.get $rb) (local.get $rows)))
            (local.set $re (i32.add (local.get $rb) (local.get $chunk)))
            (if (i32.gt_u (local.get $re) (local.get $rows)) (then (local.set $re (local.get $rows))))
            (loop $bump
              (drop (i32.atomic.rmw.add (i32.add (local.get $cnt) (i32.shl (local.get $rb) (i32.const 2))) (i32.const 1)))
              (local.set $rb (i32.add (local.get $rb) (i32.const 1)))
              (br_if $bump (i32.lt_u (local.get $rb) (local.get $re))))
            (br $grab)))
        (call $barrier (local.get $ctl) (local.get $nt))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (local.set $rb (local.get $tid))
        (block $checked
          (loop $chk
            (br_if $checked (i32.ge_u (local.get $rb) (local.get $rows)))
            (if (i32.ne (i32.atomic.load (i32.add (local.get $cnt) (i32.shl (local.get $rb) (i32.const 2)))) (local.get $i))
              (then (local.set $err (i32.add (local.get $err) (i32.const 1)))))
            (local.set $rb (i32.add (local.get $rb) (local.get $nt)))
            (br $chk)))
        (call $barrier (local.get $ctl) (local.get $nt))
        (br $it)))
    (local.get $err))

  ;;#if simd
  (func $bench_read (export "bench_read")
    (param $p i32) (param $bytes i32) (param $iters i32) (param $tid i32) (param $nt i32) (param $ctl i32) (result f64)
    (local $t0 f64) (local $i i32) (local $a i32) (local $end i32) (local $acc v128)
    ;; each thread streams its static 64-byte-aligned slice of [p, p+bytes) per iteration
    (local.set $a (i32.add (local.get $p) (i32.shl (i32.div_u (i32.mul (i32.shr_u (local.get $bytes) (i32.const 6)) (local.get $tid)) (local.get $nt)) (i32.const 6))))
    (local.set $end (i32.add (local.get $p) (i32.shl (i32.div_u (i32.mul (i32.shr_u (local.get $bytes) (i32.const 6)) (i32.add (local.get $tid) (i32.const 1))) (local.get $nt)) (i32.const 6))))
    (call $barrier (local.get $ctl) (local.get $nt))
    (local.set $t0 (call $now))
    (block $done
      (loop $it
        (br_if $done (i32.ge_u (local.get $i) (local.get $iters)))
        (local.set $p (local.get $a))
        (block $end_
          (loop $rd
            (br_if $end_ (i32.ge_u (local.get $p) (local.get $end)))
            (local.set $acc (v128.xor (local.get $acc) (v128.xor
              (v128.xor (v128.load (local.get $p)) (v128.load offset=16 (local.get $p)))
              (v128.xor (v128.load offset=32 (local.get $p)) (v128.load offset=48 (local.get $p))))))
            (local.set $p (i32.add (local.get $p) (i32.const 64)))
            (br $rd)))
        (call $barrier (local.get $ctl) (local.get $nt))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $it)))
    (i32.atomic.store offset=320 (local.get $ctl) (i32x4.extract_lane 0 (local.get $acc)))
    (f64.sub (call $now) (local.get $t0)))
  ;;#else
  (func $bench_read (export "bench_read")
    (param i32 i32 i32 i32 i32 i32) (result f64) (f64.const -1))
  ;;#endif

  (func $bench_matvec (export "bench_matvec")
    (param $variant i32) (param $q i32) (param $s i32) (param $qstride i32) (param $sstride i32) (param $ncopy i32)
    (param $x i32) (param $xq i32) (param $xs i32) (param $y i32) (param $rows i32) (param $cols i32)
    (param $iters i32) (param $tid i32) (param $nt i32) (param $ctl i32) (param $chunk i32) (result f64)
    (local $t0 f64) (local $i i32) (local $k i32)
    (call $barrier (local.get $ctl) (local.get $nt))
    (local.set $t0 (call $now))
    (block $done
      (loop $it
        (br_if $done (i32.ge_u (local.get $i) (local.get $iters)))
        (call $quantize_mt (local.get $x) (local.get $xq) (local.get $xs) (local.get $cols)
          (local.get $tid) (local.get $nt) (local.get $ctl))
        (call $matvec_mt (local.get $variant)
          (i32.add (local.get $q) (i32.mul (local.get $k) (local.get $qstride)))
          (i32.add (local.get $s) (i32.mul (local.get $k) (local.get $sstride)))
          (local.get $xq) (local.get $xs) (local.get $y) (local.get $rows) (local.get $cols)
          (local.get $tid) (local.get $nt) (local.get $ctl) (local.get $chunk))
        (local.set $k (i32.add (local.get $k) (i32.const 1)))
        (if (i32.ge_u (local.get $k) (local.get $ncopy)) (then (local.set $k (i32.const 0))))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $it)))
    (f64.sub (call $now) (local.get $t0)))
)
