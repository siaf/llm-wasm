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
  ;;#if prof
  ;; Profiling build (llm-prof): thread 0 accumulates f64 ms per phase slot at d.prof (offset 160):
  ;; 0 serial (norms, quantize, residual)  1 qkv  2 attention  3 o  4 SwiGLU  5 gate|up  6 down
  ;; 7 lm_head  8 batch token-parallel phases  15 barrier wait (compute time is charged to the
  ;; current slot when the barrier is entered).
  (global $pon (mut i32) (i32.const 0))
  (global $pbase (mut i32) (i32.const 0))
  (global $pslot (mut i32) (i32.const 0))
  (global $plast (mut f64) (f64.const 0))
  (func $ptick (param $slot i32)
    (local $t f64) (local $p i32)
    (if (global.get $pon)
      (then
        (local.set $t (call $now))
        (local.set $p (i32.add (global.get $pbase) (i32.shl (local.get $slot) (i32.const 3))))
        (f64.store (local.get $p) (f64.add (f64.load (local.get $p)) (f64.sub (local.get $t) (global.get $plast))))
        (global.set $plast (local.get $t)))))
  (func $pphase (param $slot i32)
    (call $ptick (global.get $pslot))
    (global.set $pslot (local.get $slot)))
  (func $pstart (param $d i32) (param $tid i32)
    (global.set $pon (i32.eqz (local.get $tid)))
    (global.set $pbase (i32.load offset=160 (local.get $d)))
    (global.set $pslot (i32.const 0))
    (global.set $plast (call $now)))
  (func $barrier (export "barrier") (param $ctl i32) (param $n i32)
    (call $ptick (global.get $pslot))
    (call $barrier_impl (local.get $ctl) (local.get $n))
    (call $ptick (i32.const 15)))
  (func $barrier_impl (param $ctl i32) (param $n i32)
  ;;#else
  (func $pphase (param $slot i32))
  (func $pstart (param $d i32) (param $tid i32))
  (func $barrier (export "barrier") (param $ctl i32) (param $n i32)
  ;;#endif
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
    (i32.atomic.store offset=128 (local.get $ctl) (i32.const 0))
    ;;#else
    ;; -st builds must not contain ANY atomic opcode (Firefox rejects them unless the page is
    ;; crossOriginIsolated, even on non-shared memory): plain ops, single thread.
    (i32.store offset=128 (local.get $ctl) (i32.const 0))
    ;;#endif
    )

  ;; Dynamic work counter: returns ctl+128 and adds n (atomic in shared builds).
  (func $grab (param $ctl i32) (param $n i32) (result i32)
    ;;#if shared
    (i32.atomic.rmw.add offset=128 (local.get $ctl) (local.get $n))
    ;;#else
    (i32.load offset=128 (local.get $ctl))
    (i32.store offset=128 (local.get $ctl) (i32.add (i32.load offset=128 (local.get $ctl)) (local.get $n)))
    ;;#endif
    )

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
            (local.set $rb (call $grab (local.get $ctl) (local.get $chunk)))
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
            (local.set $rb (call $grab (local.get $ctl) (local.get $chunk)))
            (br_if $claimed (i32.ge_u (local.get $rb) (local.get $rows)))
            (local.set $re (i32.add (local.get $rb) (local.get $chunk)))
            (if (i32.gt_u (local.get $re) (local.get $rows)) (then (local.set $re (local.get $rows))))
            (loop $bump
              ;;#if shared
              (drop (i32.atomic.rmw.add (i32.add (local.get $cnt) (i32.shl (local.get $rb) (i32.const 2))) (i32.const 1)))
              ;;#else
              (i32.store (i32.add (local.get $cnt) (i32.shl (local.get $rb) (i32.const 2)))
                (i32.add (i32.load (i32.add (local.get $cnt) (i32.shl (local.get $rb) (i32.const 2)))) (i32.const 1)))
              ;;#endif
              (local.set $rb (i32.add (local.get $rb) (i32.const 1)))
              (br_if $bump (i32.lt_u (local.get $rb) (local.get $re))))
            (br $grab)))
        (call $barrier (local.get $ctl) (local.get $nt))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (local.set $rb (local.get $tid))
        (block $checked
          (loop $chk
            (br_if $checked (i32.ge_u (local.get $rb) (local.get $rows)))
            ;;#if shared
            (if (i32.ne (i32.atomic.load (i32.add (local.get $cnt) (i32.shl (local.get $rb) (i32.const 2)))) (local.get $i))
              (then (local.set $err (i32.add (local.get $err) (i32.const 1)))))
            ;;#else
            (if (i32.ne (i32.load (i32.add (local.get $cnt) (i32.shl (local.get $rb) (i32.const 2)))) (local.get $i))
              (then (local.set $err (i32.add (local.get $err) (i32.const 1)))))
            ;;#endif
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
    ;;#if shared
    (i32.atomic.store offset=320 (local.get $ctl) (i32x4.extract_lane 0 (local.get $acc)))
    ;;#else
    (i32.store offset=320 (local.get $ctl) (i32x4.extract_lane 0 (local.get $acc)))
    ;;#endif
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

  ;; ================================================================== forward pass (M2)
  ;; Qwen3 forward in the llm.asm style: every worker calls forward / forward_batch with the
  ;; same arguments and its tid; they split matrix rows (matvec_mt / matmul_mt) and heads,
  ;; and meet at barriers. Small serial ops (residual add, RMSNorm, activation quantization,
  ;; SwiGLU) run REDUNDANTLY in every thread on a per-thread copy of the residual stream
  ;; (bit-identical, same code + same inputs), which saves a barrier per op.
  ;; Decode = 5 barriers per layer (after qkv, attention, o, gate|up, down) + 1 (lm_head).
  ;;
  ;; Model descriptor `d` (written by src/js/model.js; byte offsets, i32 unless noted):
  ;;   0 n_layers  4 dim  8 n_heads  12 n_kv_heads  16 head_dim  20 hidden  24 vocab  28 ctx
  ;;   32 rms eps (f32)  36 kernel variant  48 output_norm
  ;;   52 rope table [ctx][cos hd/2 | sin hd/2] f32   56 K cache  60 V cache ([layer][kv_head][pos][head_dim] bf16)
  ;;   64 qkv  68 att  72 proj  76 gu  80 logits   (shared decode buffers, f32)
  ;;   84 per-thread base  88 per-thread stride  92 layer records  96 attn scale (f32)
  ;;   100 bx  104 bxq  108 bxs  112 bqkv  116 batt  120 bproj  124 bgu  128 tmax  (batch buffers)
  ;;   132 t_xb  136 t_xq  140 t_xs  144 t_sc  (offsets inside a thread's region; x is at +0)
  ;;   148 btok (i32 token ids for forward_batch)  160 profile timers (llm-prof)
  ;;   176 token_embd matrix record  192 lm_head matrix record (same as token_embd when tied)
  ;; Layer record (128 B): 0 attn_norm  4 q_norm  8 k_norm  12 ffn_norm (f32 vectors)
  ;;   16 qkv  32 o  48 gate|up  64 down (matrix records, see $mv)
  ;; Fused matrices (load time): qkv = [Wq; Wk; Wv] (q_dim + 2 kv_dim rows), gu = [Wgate; Wup].

  ;; ---- load time: GGUF Q8_0 -> Q8_0x4 ----
  ;; f16 -> f32 (exact for normals and subnormals; scales are never inf/nan)
  (func $f16 (param $h i32) (result f32)
    (f32.reinterpret_i32 (i32.or
      (i32.shl (i32.and (local.get $h) (i32.const 0x8000)) (i32.const 16))
      (i32.reinterpret_f32 (f32.mul
        (f32.reinterpret_i32 (i32.shl (i32.and (local.get $h) (i32.const 0x7fff)) (i32.const 13)))
        (f32.const 0x1p+112))))))

  ;; GGUF Q8_0 rows [0, rows) at src (34-byte blocks: f16 scale + 32 int8) -> Q8_0x4 matrix at
  ;; (q, s); this thread converts 4-row groups [tid*G/nt, (tid+1)*G/nt). -128 is clamped to -127
  ;; (sign trick). Padding rows are left as is (fresh memory is zero).
  (func $repack_q8_0 (export "repack_q8_0")
    (param $src i32) (param $rows i32) (param $cols i32) (param $q i32) (param $s i32) (param $tid i32) (param $nt i32)
    (local $nb i32) (local $g i32) (local $ge i32) (local $b i32) (local $r i32) (local $row i32)
    (local $sp i32) (local $blk i32) (local $qd i32) (local $k i32) (local $v i32)
    (local.set $nb (i32.shr_u (local.get $cols) (i32.const 5)))
    (local.set $ge (i32.shr_u (i32.add (local.get $rows) (i32.const 3)) (i32.const 2)))
    (local.set $g (i32.div_u (i32.mul (local.get $ge) (local.get $tid)) (local.get $nt)))
    (local.set $ge (i32.div_u (i32.mul (local.get $ge) (i32.add (local.get $tid) (i32.const 1))) (local.get $nt)))
    (block $done
      (loop $groups
        (br_if $done (i32.ge_u (local.get $g) (local.get $ge)))
        (local.set $b (i32.const 0))
        (loop $blocks
          (local.set $blk (i32.shl (i32.add (i32.mul (local.get $g) (local.get $nb)) (local.get $b)) (i32.const 2)))
          (local.set $r (i32.const 0))
          (loop $rr
            (local.set $row (i32.add (i32.shl (local.get $g) (i32.const 2)) (local.get $r)))
            (if (i32.lt_u (local.get $row) (local.get $rows))
              (then
                (local.set $sp (i32.add (local.get $src)
                  (i32.mul (i32.add (i32.mul (local.get $row) (local.get $nb)) (local.get $b)) (i32.const 34))))
                (f32.store (i32.add (local.get $s) (i32.shl (i32.add (local.get $blk) (local.get $r)) (i32.const 2)))
                  (call $f16 (i32.load16_u (local.get $sp))))
                (local.set $qd (i32.add (local.get $q) (i32.shl (i32.add (local.get $blk) (local.get $r)) (i32.const 5))))
                ;;#if simd
                (v128.store (local.get $qd) (i8x16.max_s (v128.load offset=2 (local.get $sp)) (i8x16.splat (i32.const -127))))
                (v128.store offset=16 (local.get $qd) (i8x16.max_s (v128.load offset=18 (local.get $sp)) (i8x16.splat (i32.const -127))))
                ;;#else
                (local.set $k (i32.const 0))
                (loop $kk
                  (local.set $v (i32.load8_s offset=2 (i32.add (local.get $sp) (local.get $k))))
                  (i32.store8 (i32.add (local.get $qd) (local.get $k))
                    (select (i32.const -127) (local.get $v) (i32.eq (local.get $v) (i32.const -128))))
                  (local.set $k (i32.add (local.get $k) (i32.const 1)))
                  (br_if $kk (i32.lt_u (local.get $k) (i32.const 32))))
                ;;#endif
                ))
            (local.set $r (i32.add (local.get $r) (i32.const 1)))
            (br_if $rr (i32.lt_u (local.get $r) (i32.const 4))))
          (local.set $b (i32.add (local.get $b) (i32.const 1)))
          (br_if $blocks (i32.lt_u (local.get $b) (local.get $nb))))
        (local.set $g (i32.add (local.get $g) (i32.const 1)))
        (br $groups))))

  ;; ---- f32 vector helpers (n multiple of 32 unless noted) ----
  ;;#if simd
  (func $hsum (param $v v128) (result f32)
    (local.set $v (f32x4.add (local.get $v)
      (i8x16.shuffle 8 9 10 11 12 13 14 15 0 1 2 3 4 5 6 7 (local.get $v) (local.get $v))))
    (f32.add (f32x4.extract_lane 0 (local.get $v)) (f32x4.extract_lane 1 (local.get $v))))

  ;; out = x * w / rms(x)   (out may alias x; n multiple of 8)
  (func $rmsnorm (param $out i32) (param $x i32) (param $w i32) (param $n i32) (param $eps f32)
    (local $i i32) (local $nb i32) (local $a0 v128) (local $a1 v128) (local $v v128) (local $sc v128)
    (local.set $nb (i32.shl (local.get $n) (i32.const 2)))
    (loop $l
      (local.set $v (v128.load (i32.add (local.get $x) (local.get $i))))
      (local.set $a0 (f32x4.add (local.get $a0) (f32x4.mul (local.get $v) (local.get $v))))
      (local.set $v (v128.load offset=16 (i32.add (local.get $x) (local.get $i))))
      (local.set $a1 (f32x4.add (local.get $a1) (f32x4.mul (local.get $v) (local.get $v))))
      (local.set $i (i32.add (local.get $i) (i32.const 32)))
      (br_if $l (i32.lt_u (local.get $i) (local.get $nb))))
    (local.set $sc (f32x4.splat (f32.div (f32.const 1) (f32.sqrt (f32.add
      (f32.div (call $hsum (f32x4.add (local.get $a0) (local.get $a1))) (f32.convert_i32_u (local.get $n)))
      (local.get $eps))))))
    (local.set $i (i32.const 0))
    (loop $m
      (v128.store (i32.add (local.get $out) (local.get $i))
        (f32x4.mul (f32x4.mul (v128.load (i32.add (local.get $x) (local.get $i))) (local.get $sc))
                   (v128.load (i32.add (local.get $w) (local.get $i)))))
      (local.set $i (i32.add (local.get $i) (i32.const 16)))
      (br_if $m (i32.lt_u (local.get $i) (local.get $nb)))))

  ;; x += y
  (func $vadd (param $x i32) (param $y i32) (param $n i32)
    (local $i i32) (local $nb i32)
    (local.set $nb (i32.shl (local.get $n) (i32.const 2)))
    (loop $l
      (v128.store (i32.add (local.get $x) (local.get $i))
        (f32x4.add (v128.load (i32.add (local.get $x) (local.get $i))) (v128.load (i32.add (local.get $y) (local.get $i)))))
      (local.set $i (i32.add (local.get $i) (i32.const 16)))
      (br_if $l (i32.lt_u (local.get $i) (local.get $nb)))))

  ;; exp(x), 4 lanes: 2^n * e^r, n = nearest(x*log2 e), Cody-Waite r in [-ln2/2, ln2/2],
  ;; degree-6 Taylor polynomial (rel. error < 2e-7). x clamped to [-87, 88].
  (func $exp4 (param $x v128) (result v128)
    (local $n v128) (local $r v128) (local $p v128)
    (local.set $x (f32x4.pmax (f32x4.pmin (local.get $x) (v128.const f32x4 88 88 88 88))
                              (v128.const f32x4 -87 -87 -87 -87)))
    (local.set $n (f32x4.nearest (f32x4.mul (local.get $x)
      (v128.const f32x4 1.44269504089 1.44269504089 1.44269504089 1.44269504089))))
    (local.set $r (f32x4.sub
      (f32x4.sub (local.get $x) (f32x4.mul (local.get $n) (v128.const f32x4 0.693359375 0.693359375 0.693359375 0.693359375)))
      (f32x4.mul (local.get $n) (v128.const f32x4 -2.12194440e-4 -2.12194440e-4 -2.12194440e-4 -2.12194440e-4))))
    (local.set $p (f32x4.add (f32x4.mul (v128.const f32x4 1.38888889e-3 1.38888889e-3 1.38888889e-3 1.38888889e-3) (local.get $r))
                             (v128.const f32x4 8.33333333e-3 8.33333333e-3 8.33333333e-3 8.33333333e-3)))
    (local.set $p (f32x4.add (f32x4.mul (local.get $p) (local.get $r))
                             (v128.const f32x4 4.16666667e-2 4.16666667e-2 4.16666667e-2 4.16666667e-2)))
    (local.set $p (f32x4.add (f32x4.mul (local.get $p) (local.get $r))
                             (v128.const f32x4 1.66666667e-1 1.66666667e-1 1.66666667e-1 1.66666667e-1)))
    (local.set $p (f32x4.add (f32x4.mul (local.get $p) (local.get $r)) (v128.const f32x4 0.5 0.5 0.5 0.5)))
    (local.set $p (f32x4.add (f32x4.mul (local.get $p) (local.get $r)) (v128.const f32x4 1 1 1 1)))
    (local.set $p (f32x4.add (f32x4.mul (local.get $p) (local.get $r)) (v128.const f32x4 1 1 1 1)))
    (f32x4.mul (local.get $p)
      (i32x4.shl (i32x4.add (i32x4.trunc_sat_f32x4_s (local.get $n)) (v128.const i32x4 127 127 127 127)) (i32.const 23))))

  ;; out = silu(g) * u = g * u / (1 + exp(-g))   (n multiple of 4)
  (func $silu_mul (param $out i32) (param $g i32) (param $u i32) (param $n i32)
    (local $i i32) (local $nb i32) (local $v v128)
    (local.set $nb (i32.shl (local.get $n) (i32.const 2)))
    (loop $l
      (local.set $v (v128.load (i32.add (local.get $g) (local.get $i))))
      (v128.store (i32.add (local.get $out) (local.get $i))
        (f32x4.div (f32x4.mul (local.get $v) (v128.load (i32.add (local.get $u) (local.get $i))))
                   (f32x4.add (v128.const f32x4 1 1 1 1) (call $exp4 (f32x4.neg (local.get $v))))))
      (local.set $i (i32.add (local.get $i) (i32.const 16)))
      (br_if $l (i32.lt_u (local.get $i) (local.get $nb)))))

  ;; bf16 -> f32 is a byte shuffle: 8 bf16 in a v128 -> lo/hi f32x4 (value in the high half).
  ;; sum a[i]*b[i], a f32, b bf16 (n multiple of 16)
  (func $dot (param $a i32) (param $b i32) (param $n i32) (result f32)
    (local $e i32) (local $k v128) (local $a0 v128) (local $a1 v128) (local $a2 v128) (local $a3 v128)
    (local.set $e (i32.add (local.get $a) (i32.shl (local.get $n) (i32.const 2))))
    (loop $l
      (local.set $k (v128.load (local.get $b)))
      (local.set $a0 (f32x4.add (local.get $a0) (f32x4.mul (v128.load (local.get $a)) (i8x16.shuffle 16 16 0 1 16 16 2 3 16 16 4 5 16 16 6 7 (local.get $k) (v128.const i64x2 0 0)))))
      (local.set $a1 (f32x4.add (local.get $a1) (f32x4.mul (v128.load offset=16 (local.get $a)) (i8x16.shuffle 16 16 8 9 16 16 10 11 16 16 12 13 16 16 14 15 (local.get $k) (v128.const i64x2 0 0)))))
      (local.set $k (v128.load offset=16 (local.get $b)))
      (local.set $a2 (f32x4.add (local.get $a2) (f32x4.mul (v128.load offset=32 (local.get $a)) (i8x16.shuffle 16 16 0 1 16 16 2 3 16 16 4 5 16 16 6 7 (local.get $k) (v128.const i64x2 0 0)))))
      (local.set $a3 (f32x4.add (local.get $a3) (f32x4.mul (v128.load offset=48 (local.get $a)) (i8x16.shuffle 16 16 8 9 16 16 10 11 16 16 12 13 16 16 14 15 (local.get $k) (v128.const i64x2 0 0)))))
      (local.set $a (i32.add (local.get $a) (i32.const 64)))
      (local.set $b (i32.add (local.get $b) (i32.const 32)))
      (br_if $l (i32.lt_u (local.get $a) (local.get $e))))
    (call $hsum (f32x4.add (f32x4.add (local.get $a0) (local.get $a1)) (f32x4.add (local.get $a2) (local.get $a3)))))

  ;; f32 -> bf16 (round to nearest even), n multiple of 8
  (func $store_bf16 (param $dst i32) (param $src i32) (param $n i32)
    (local $i i32) (local $v0 v128) (local $v1 v128)
    (loop $l
      (local.set $v0 (v128.load (i32.add (local.get $src) (local.get $i))))
      (local.set $v1 (v128.load offset=16 (i32.add (local.get $src) (local.get $i))))
      (local.set $v0 (i32x4.shr_u (i32x4.add (local.get $v0) (i32x4.add (v128.const i32x4 0x7fff 0x7fff 0x7fff 0x7fff)
        (v128.and (i32x4.shr_u (local.get $v0) (i32.const 16)) (v128.const i32x4 1 1 1 1)))) (i32.const 16)))
      (local.set $v1 (i32x4.shr_u (i32x4.add (local.get $v1) (i32x4.add (v128.const i32x4 0x7fff 0x7fff 0x7fff 0x7fff)
        (v128.and (i32x4.shr_u (local.get $v1) (i32.const 16)) (v128.const i32x4 1 1 1 1)))) (i32.const 16)))
      (v128.store (i32.add (local.get $dst) (i32.shr_u (local.get $i) (i32.const 1)))
        (i16x8.narrow_i32x4_u (local.get $v0) (local.get $v1)))
      (local.set $i (i32.add (local.get $i) (i32.const 32)))
      (br_if $l (i32.lt_u (local.get $i) (i32.shl (local.get $n) (i32.const 2))))))

  ;; In-place head RMSNorm (weight w) then NeoX RoPE: pairs (i, i+hd/2) rotated by the table
  ;; row r = [cos(pos*f_i) | sin(pos*f_i)], i < hd/2. dst may alias src.
  (func $norm_rope (param $dst i32) (param $src i32) (param $w i32) (param $r i32) (param $hd i32) (param $eps f32)
    (local $i i32) (local $h i32) (local $x0 v128) (local $x1 v128) (local $c v128) (local $s v128)
    (call $rmsnorm (local.get $dst) (local.get $src) (local.get $w) (local.get $hd) (local.get $eps))
    (local.set $h (i32.shl (local.get $hd) (i32.const 1)))
    (loop $l
      (local.set $x0 (v128.load (i32.add (local.get $dst) (local.get $i))))
      (local.set $x1 (v128.load (i32.add (i32.add (local.get $dst) (local.get $h)) (local.get $i))))
      (local.set $c (v128.load (i32.add (local.get $r) (local.get $i))))
      (local.set $s (v128.load (i32.add (i32.add (local.get $r) (local.get $h)) (local.get $i))))
      (v128.store (i32.add (local.get $dst) (local.get $i))
        (f32x4.sub (f32x4.mul (local.get $x0) (local.get $c)) (f32x4.mul (local.get $x1) (local.get $s))))
      (v128.store (i32.add (i32.add (local.get $dst) (local.get $h)) (local.get $i))
        (f32x4.add (f32x4.mul (local.get $x0) (local.get $s)) (f32x4.mul (local.get $x1) (local.get $c))))
      (local.set $i (i32.add (local.get $i) (i32.const 16)))
      (br_if $l (i32.lt_u (local.get $i) (local.get $h)))))

  ;; One attention head over positions [0, npos): K/V rows of this kv head start at kb/vb and
  ;; are `stride` bytes apart. sc: scratch for npos+3 scores. out[hd] = softmax(q.K*scale) V.
  (func $attend (param $q i32) (param $kb i32) (param $vb i32) (param $stride i32) (param $npos i32)
    (param $hd i32) (param $scale f32) (param $sc i32) (param $out i32)
    (local $t i32) (local $p i32) (local $s f32) (local $mx f32) (local $m4 v128) (local $e v128)
    (local $sum v128) (local $inv v128) (local $w v128) (local $o i32) (local $hb i32) (local $k v128)
    (local $a0 v128) (local $a1 v128) (local $a2 v128) (local $a3 v128)
    (local $a4 v128) (local $a5 v128) (local $a6 v128) (local $a7 v128)
    (local.set $mx (f32.const -inf))
    (local.set $p (local.get $kb))
    (loop $sl
      (local.set $s (f32.mul (call $dot (local.get $q) (local.get $p) (local.get $hd)) (local.get $scale)))
      (f32.store (i32.add (local.get $sc) (i32.shl (local.get $t) (i32.const 2))) (local.get $s))
      (local.set $mx (f32.max (local.get $mx) (local.get $s)))
      (local.set $p (i32.add (local.get $p) (local.get $stride)))
      (local.set $t (i32.add (local.get $t) (i32.const 1)))
      (br_if $sl (i32.lt_u (local.get $t) (local.get $npos))))
    ;; exp(s - max), lanes >= npos masked to 0
    (local.set $m4 (f32x4.splat (local.get $mx)))
    (local.set $t (i32.const 0))
    (loop $el
      (local.set $p (i32.add (local.get $sc) (i32.shl (local.get $t) (i32.const 2))))
      (local.set $e (v128.and
        (call $exp4 (f32x4.sub (v128.load (local.get $p)) (local.get $m4)))
        (i32x4.lt_s (i32x4.add (i32x4.splat (local.get $t)) (v128.const i32x4 0 1 2 3)) (i32x4.splat (local.get $npos)))))
      (v128.store (local.get $p) (local.get $e))
      (local.set $sum (f32x4.add (local.get $sum) (local.get $e)))
      (local.set $t (i32.add (local.get $t) (i32.const 4)))
      (br_if $el (i32.lt_u (local.get $t) (local.get $npos))))
    (local.set $inv (f32x4.splat (f32.div (f32.const 1) (call $hsum (local.get $sum)))))
    ;; out = sum_t p_t V_t, in strips of 32 floats held in 8 registers
    (local.set $hb (i32.shl (local.get $hd) (i32.const 2)))
    (loop $strip
      (local.set $a0 (v128.const i64x2 0 0)) (local.set $a1 (v128.const i64x2 0 0))
      (local.set $a2 (v128.const i64x2 0 0)) (local.set $a3 (v128.const i64x2 0 0))
      (local.set $a4 (v128.const i64x2 0 0)) (local.set $a5 (v128.const i64x2 0 0))
      (local.set $a6 (v128.const i64x2 0 0)) (local.set $a7 (v128.const i64x2 0 0))
      (local.set $p (i32.add (local.get $vb) (i32.shr_u (local.get $o) (i32.const 1))))
      (local.set $t (i32.const 0))
      (loop $vl
        (local.set $w (v128.load32_splat (i32.add (local.get $sc) (i32.shl (local.get $t) (i32.const 2)))))
        (local.set $k (v128.load (local.get $p)))
        (local.set $a0 (f32x4.add (local.get $a0) (f32x4.mul (local.get $w) (i8x16.shuffle 16 16 0 1 16 16 2 3 16 16 4 5 16 16 6 7 (local.get $k) (v128.const i64x2 0 0)))))
        (local.set $a1 (f32x4.add (local.get $a1) (f32x4.mul (local.get $w) (i8x16.shuffle 16 16 8 9 16 16 10 11 16 16 12 13 16 16 14 15 (local.get $k) (v128.const i64x2 0 0)))))
        (local.set $k (v128.load offset=16 (local.get $p)))
        (local.set $a2 (f32x4.add (local.get $a2) (f32x4.mul (local.get $w) (i8x16.shuffle 16 16 0 1 16 16 2 3 16 16 4 5 16 16 6 7 (local.get $k) (v128.const i64x2 0 0)))))
        (local.set $a3 (f32x4.add (local.get $a3) (f32x4.mul (local.get $w) (i8x16.shuffle 16 16 8 9 16 16 10 11 16 16 12 13 16 16 14 15 (local.get $k) (v128.const i64x2 0 0)))))
        (local.set $k (v128.load offset=32 (local.get $p)))
        (local.set $a4 (f32x4.add (local.get $a4) (f32x4.mul (local.get $w) (i8x16.shuffle 16 16 0 1 16 16 2 3 16 16 4 5 16 16 6 7 (local.get $k) (v128.const i64x2 0 0)))))
        (local.set $a5 (f32x4.add (local.get $a5) (f32x4.mul (local.get $w) (i8x16.shuffle 16 16 8 9 16 16 10 11 16 16 12 13 16 16 14 15 (local.get $k) (v128.const i64x2 0 0)))))
        (local.set $k (v128.load offset=48 (local.get $p)))
        (local.set $a6 (f32x4.add (local.get $a6) (f32x4.mul (local.get $w) (i8x16.shuffle 16 16 0 1 16 16 2 3 16 16 4 5 16 16 6 7 (local.get $k) (v128.const i64x2 0 0)))))
        (local.set $a7 (f32x4.add (local.get $a7) (f32x4.mul (local.get $w) (i8x16.shuffle 16 16 8 9 16 16 10 11 16 16 12 13 16 16 14 15 (local.get $k) (v128.const i64x2 0 0)))))
        (local.set $p (i32.add (local.get $p) (local.get $stride)))
        (local.set $t (i32.add (local.get $t) (i32.const 1)))
        (br_if $vl (i32.lt_u (local.get $t) (local.get $npos))))
      (local.set $p (i32.add (local.get $out) (local.get $o)))
      (v128.store (local.get $p) (f32x4.mul (local.get $a0) (local.get $inv)))
      (v128.store offset=16 (local.get $p) (f32x4.mul (local.get $a1) (local.get $inv)))
      (v128.store offset=32 (local.get $p) (f32x4.mul (local.get $a2) (local.get $inv)))
      (v128.store offset=48 (local.get $p) (f32x4.mul (local.get $a3) (local.get $inv)))
      (v128.store offset=64 (local.get $p) (f32x4.mul (local.get $a4) (local.get $inv)))
      (v128.store offset=80 (local.get $p) (f32x4.mul (local.get $a5) (local.get $inv)))
      (v128.store offset=96 (local.get $p) (f32x4.mul (local.get $a6) (local.get $inv)))
      (v128.store offset=112 (local.get $p) (f32x4.mul (local.get $a7) (local.get $inv)))
      (local.set $o (i32.add (local.get $o) (i32.const 128)))
      (br_if $strip (i32.lt_u (local.get $o) (local.get $hb)))))
    ;; Two q heads sharing one kv head (GQA group of 2: q1 = q0 + hd, out1 = out0 + hd): one pass
  ;; over K and one over V serve both heads. Same per-head arithmetic order as $attend.
  (func $attend2 (param $q i32) (param $kb i32) (param $vb i32) (param $npos i32) (param $hd i32)
    (param $scale f32) (param $sc i32) (param $sc2 i32) (param $out i32)
    (local $t i32) (local $p i32) (local $i i32) (local $hb i32) (local $rb i32) (local $q1 i32) (local $o i32) (local $kr v128)
    (local $s0 f32) (local $s1 f32) (local $m0 f32) (local $m1 f32)
    (local $a0 v128) (local $a1 v128) (local $a2 v128) (local $a3 v128)
    (local $b0 v128) (local $b1 v128) (local $b2 v128) (local $b3 v128)
    (local $k v128) (local $w0 v128) (local $w1 v128) (local $e v128) (local $mask v128)
    (local $sum0 v128) (local $sum1 v128) (local $inv0 v128) (local $inv1 v128)
    (local.set $hb (i32.shl (local.get $hd) (i32.const 2)))
    (local.set $q1 (i32.add (local.get $q) (local.get $hb)))
    (local.set $rb (i32.shl (local.get $hd) (i32.const 1)))
    (local.set $m0 (f32.const -inf))
    (local.set $m1 (f32.const -inf))
    (local.set $p (local.get $kb))
    (loop $sl
      (local.set $a0 (v128.const i64x2 0 0)) (local.set $a1 (v128.const i64x2 0 0))
      (local.set $a2 (v128.const i64x2 0 0)) (local.set $a3 (v128.const i64x2 0 0))
      (local.set $b0 (v128.const i64x2 0 0)) (local.set $b1 (v128.const i64x2 0 0))
      (local.set $b2 (v128.const i64x2 0 0)) (local.set $b3 (v128.const i64x2 0 0))
      (local.set $i (i32.const 0))
      (loop $dl
        ;; i: byte offset in the bf16 K row (16 values per step); q offset = 2i
        (local.set $kr (v128.load (i32.add (local.get $p) (local.get $i))))
        (local.set $k (i8x16.shuffle 16 16 0 1 16 16 2 3 16 16 4 5 16 16 6 7 (local.get $kr) (v128.const i64x2 0 0)))
        (local.set $a0 (f32x4.add (local.get $a0) (f32x4.mul (v128.load (i32.add (local.get $q) (i32.shl (local.get $i) (i32.const 1)))) (local.get $k))))
        (local.set $b0 (f32x4.add (local.get $b0) (f32x4.mul (v128.load (i32.add (local.get $q1) (i32.shl (local.get $i) (i32.const 1)))) (local.get $k))))
        (local.set $k (i8x16.shuffle 16 16 8 9 16 16 10 11 16 16 12 13 16 16 14 15 (local.get $kr) (v128.const i64x2 0 0)))
        (local.set $a1 (f32x4.add (local.get $a1) (f32x4.mul (v128.load offset=16 (i32.add (local.get $q) (i32.shl (local.get $i) (i32.const 1)))) (local.get $k))))
        (local.set $b1 (f32x4.add (local.get $b1) (f32x4.mul (v128.load offset=16 (i32.add (local.get $q1) (i32.shl (local.get $i) (i32.const 1)))) (local.get $k))))
        (local.set $kr (v128.load offset=16 (i32.add (local.get $p) (local.get $i))))
        (local.set $k (i8x16.shuffle 16 16 0 1 16 16 2 3 16 16 4 5 16 16 6 7 (local.get $kr) (v128.const i64x2 0 0)))
        (local.set $a2 (f32x4.add (local.get $a2) (f32x4.mul (v128.load offset=32 (i32.add (local.get $q) (i32.shl (local.get $i) (i32.const 1)))) (local.get $k))))
        (local.set $b2 (f32x4.add (local.get $b2) (f32x4.mul (v128.load offset=32 (i32.add (local.get $q1) (i32.shl (local.get $i) (i32.const 1)))) (local.get $k))))
        (local.set $k (i8x16.shuffle 16 16 8 9 16 16 10 11 16 16 12 13 16 16 14 15 (local.get $kr) (v128.const i64x2 0 0)))
        (local.set $a3 (f32x4.add (local.get $a3) (f32x4.mul (v128.load offset=48 (i32.add (local.get $q) (i32.shl (local.get $i) (i32.const 1)))) (local.get $k))))
        (local.set $b3 (f32x4.add (local.get $b3) (f32x4.mul (v128.load offset=48 (i32.add (local.get $q1) (i32.shl (local.get $i) (i32.const 1)))) (local.get $k))))
        (local.set $i (i32.add (local.get $i) (i32.const 32)))
        (br_if $dl (i32.lt_u (local.get $i) (local.get $rb))))
      (local.set $s0 (f32.mul (call $hsum (f32x4.add (f32x4.add (local.get $a0) (local.get $a1)) (f32x4.add (local.get $a2) (local.get $a3)))) (local.get $scale)))
      (local.set $s1 (f32.mul (call $hsum (f32x4.add (f32x4.add (local.get $b0) (local.get $b1)) (f32x4.add (local.get $b2) (local.get $b3)))) (local.get $scale)))
      (f32.store (i32.add (local.get $sc) (i32.shl (local.get $t) (i32.const 2))) (local.get $s0))
      (f32.store (i32.add (local.get $sc2) (i32.shl (local.get $t) (i32.const 2))) (local.get $s1))
      (local.set $m0 (f32.max (local.get $m0) (local.get $s0)))
      (local.set $m1 (f32.max (local.get $m1) (local.get $s1)))
      (local.set $p (i32.add (local.get $p) (local.get $rb)))
      (local.set $t (i32.add (local.get $t) (i32.const 1)))
      (br_if $sl (i32.lt_u (local.get $t) (local.get $npos))))
    (local.set $t (i32.const 0))
    (loop $el
      (local.set $mask (i32x4.lt_s (i32x4.add (i32x4.splat (local.get $t)) (v128.const i32x4 0 1 2 3)) (i32x4.splat (local.get $npos))))
      (local.set $p (i32.add (local.get $sc) (i32.shl (local.get $t) (i32.const 2))))
      (local.set $e (v128.and (call $exp4 (f32x4.sub (v128.load (local.get $p)) (f32x4.splat (local.get $m0)))) (local.get $mask)))
      (v128.store (local.get $p) (local.get $e))
      (local.set $sum0 (f32x4.add (local.get $sum0) (local.get $e)))
      (local.set $p (i32.add (local.get $sc2) (i32.shl (local.get $t) (i32.const 2))))
      (local.set $e (v128.and (call $exp4 (f32x4.sub (v128.load (local.get $p)) (f32x4.splat (local.get $m1)))) (local.get $mask)))
      (v128.store (local.get $p) (local.get $e))
      (local.set $sum1 (f32x4.add (local.get $sum1) (local.get $e)))
      (local.set $t (i32.add (local.get $t) (i32.const 4)))
      (br_if $el (i32.lt_u (local.get $t) (local.get $npos))))
    (local.set $inv0 (f32x4.splat (f32.div (f32.const 1) (call $hsum (local.get $sum0)))))
    (local.set $inv1 (f32x4.splat (f32.div (f32.const 1) (call $hsum (local.get $sum1)))))
    ;; V in strips of 16 floats, 4 accumulators per head
    (loop $strip
      (local.set $a0 (v128.const i64x2 0 0)) (local.set $a1 (v128.const i64x2 0 0))
      (local.set $a2 (v128.const i64x2 0 0)) (local.set $a3 (v128.const i64x2 0 0))
      (local.set $b0 (v128.const i64x2 0 0)) (local.set $b1 (v128.const i64x2 0 0))
      (local.set $b2 (v128.const i64x2 0 0)) (local.set $b3 (v128.const i64x2 0 0))
      (local.set $p (i32.add (local.get $vb) (i32.shr_u (local.get $o) (i32.const 1))))
      (local.set $t (i32.const 0))
      (loop $vl
        (local.set $w0 (v128.load32_splat (i32.add (local.get $sc) (i32.shl (local.get $t) (i32.const 2)))))
        (local.set $w1 (v128.load32_splat (i32.add (local.get $sc2) (i32.shl (local.get $t) (i32.const 2)))))
        (local.set $kr (v128.load (local.get $p)))
        (local.set $k (i8x16.shuffle 16 16 0 1 16 16 2 3 16 16 4 5 16 16 6 7 (local.get $kr) (v128.const i64x2 0 0)))
        (local.set $a0 (f32x4.add (local.get $a0) (f32x4.mul (local.get $w0) (local.get $k))))
        (local.set $b0 (f32x4.add (local.get $b0) (f32x4.mul (local.get $w1) (local.get $k))))
        (local.set $k (i8x16.shuffle 16 16 8 9 16 16 10 11 16 16 12 13 16 16 14 15 (local.get $kr) (v128.const i64x2 0 0)))
        (local.set $a1 (f32x4.add (local.get $a1) (f32x4.mul (local.get $w0) (local.get $k))))
        (local.set $b1 (f32x4.add (local.get $b1) (f32x4.mul (local.get $w1) (local.get $k))))
        (local.set $kr (v128.load offset=16 (local.get $p)))
        (local.set $k (i8x16.shuffle 16 16 0 1 16 16 2 3 16 16 4 5 16 16 6 7 (local.get $kr) (v128.const i64x2 0 0)))
        (local.set $a2 (f32x4.add (local.get $a2) (f32x4.mul (local.get $w0) (local.get $k))))
        (local.set $b2 (f32x4.add (local.get $b2) (f32x4.mul (local.get $w1) (local.get $k))))
        (local.set $k (i8x16.shuffle 16 16 8 9 16 16 10 11 16 16 12 13 16 16 14 15 (local.get $kr) (v128.const i64x2 0 0)))
        (local.set $a3 (f32x4.add (local.get $a3) (f32x4.mul (local.get $w0) (local.get $k))))
        (local.set $b3 (f32x4.add (local.get $b3) (f32x4.mul (local.get $w1) (local.get $k))))
        (local.set $p (i32.add (local.get $p) (local.get $rb)))
        (local.set $t (i32.add (local.get $t) (i32.const 1)))
        (br_if $vl (i32.lt_u (local.get $t) (local.get $npos))))
      (local.set $p (i32.add (local.get $out) (local.get $o)))
      (v128.store (local.get $p) (f32x4.mul (local.get $a0) (local.get $inv0)))
      (v128.store offset=16 (local.get $p) (f32x4.mul (local.get $a1) (local.get $inv0)))
      (v128.store offset=32 (local.get $p) (f32x4.mul (local.get $a2) (local.get $inv0)))
      (v128.store offset=48 (local.get $p) (f32x4.mul (local.get $a3) (local.get $inv0)))
      (local.set $p (i32.add (local.get $p) (local.get $hb)))
      (v128.store (local.get $p) (f32x4.mul (local.get $b0) (local.get $inv1)))
      (v128.store offset=16 (local.get $p) (f32x4.mul (local.get $b1) (local.get $inv1)))
      (v128.store offset=32 (local.get $p) (f32x4.mul (local.get $b2) (local.get $inv1)))
      (v128.store offset=48 (local.get $p) (f32x4.mul (local.get $b3) (local.get $inv1)))
      (local.set $o (i32.add (local.get $o) (i32.const 64)))
      (br_if $strip (i32.lt_u (local.get $o) (local.get $hb)))))
  ;;#else
  (func $rmsnorm (param $out i32) (param $x i32) (param $w i32) (param $n i32) (param $eps f32)
    (local $i i32) (local $nb i32) (local $ss f32) (local $v f32) (local $sc f32)
    (local.set $nb (i32.shl (local.get $n) (i32.const 2)))
    (loop $l
      (local.set $v (f32.load (i32.add (local.get $x) (local.get $i))))
      (local.set $ss (f32.add (local.get $ss) (f32.mul (local.get $v) (local.get $v))))
      (local.set $i (i32.add (local.get $i) (i32.const 4)))
      (br_if $l (i32.lt_u (local.get $i) (local.get $nb))))
    (local.set $sc (f32.div (f32.const 1) (f32.sqrt (f32.add
      (f32.div (local.get $ss) (f32.convert_i32_u (local.get $n))) (local.get $eps)))))
    (local.set $i (i32.const 0))
    (loop $m
      (f32.store (i32.add (local.get $out) (local.get $i))
        (f32.mul (f32.mul (f32.load (i32.add (local.get $x) (local.get $i))) (local.get $sc))
                 (f32.load (i32.add (local.get $w) (local.get $i)))))
      (local.set $i (i32.add (local.get $i) (i32.const 4)))
      (br_if $m (i32.lt_u (local.get $i) (local.get $nb)))))

  (func $vadd (param $x i32) (param $y i32) (param $n i32)
    (local $i i32) (local $nb i32)
    (local.set $nb (i32.shl (local.get $n) (i32.const 2)))
    (loop $l
      (f32.store (i32.add (local.get $x) (local.get $i))
        (f32.add (f32.load (i32.add (local.get $x) (local.get $i))) (f32.load (i32.add (local.get $y) (local.get $i)))))
      (local.set $i (i32.add (local.get $i) (i32.const 4)))
      (br_if $l (i32.lt_u (local.get $i) (local.get $nb)))))

  (func $expf (param $x f32) (result f32)
    (local $n f32) (local $r f32) (local $p f32)
    (local.set $x (f32.max (f32.min (local.get $x) (f32.const 88)) (f32.const -87)))
    (local.set $n (f32.nearest (f32.mul (local.get $x) (f32.const 1.44269504089))))
    (local.set $r (f32.sub (f32.sub (local.get $x) (f32.mul (local.get $n) (f32.const 0.693359375)))
                           (f32.mul (local.get $n) (f32.const -2.12194440e-4))))
    (local.set $p (f32.add (f32.mul (f32.const 1.38888889e-3) (local.get $r)) (f32.const 8.33333333e-3)))
    (local.set $p (f32.add (f32.mul (local.get $p) (local.get $r)) (f32.const 4.16666667e-2)))
    (local.set $p (f32.add (f32.mul (local.get $p) (local.get $r)) (f32.const 1.66666667e-1)))
    (local.set $p (f32.add (f32.mul (local.get $p) (local.get $r)) (f32.const 0.5)))
    (local.set $p (f32.add (f32.mul (local.get $p) (local.get $r)) (f32.const 1)))
    (local.set $p (f32.add (f32.mul (local.get $p) (local.get $r)) (f32.const 1)))
    (f32.mul (local.get $p) (f32.reinterpret_i32
      (i32.shl (i32.add (i32.trunc_sat_f32_s (local.get $n)) (i32.const 127)) (i32.const 23)))))

  (func $silu_mul (param $out i32) (param $g i32) (param $u i32) (param $n i32)
    (local $i i32) (local $nb i32) (local $v f32)
    (local.set $nb (i32.shl (local.get $n) (i32.const 2)))
    (loop $l
      (local.set $v (f32.load (i32.add (local.get $g) (local.get $i))))
      (f32.store (i32.add (local.get $out) (local.get $i))
        (f32.div (f32.mul (local.get $v) (f32.load (i32.add (local.get $u) (local.get $i))))
                 (f32.add (f32.const 1) (call $expf (f32.neg (local.get $v))))))
      (local.set $i (i32.add (local.get $i) (i32.const 4)))
      (br_if $l (i32.lt_u (local.get $i) (local.get $nb)))))

  (func $dot (param $a i32) (param $b i32) (param $n i32) (result f32)
    (local $e i32) (local $acc f32)
    (local.set $e (i32.add (local.get $a) (i32.shl (local.get $n) (i32.const 2))))
    (loop $l
      (local.set $acc (f32.add (local.get $acc) (f32.mul (f32.load (local.get $a))
        (f32.reinterpret_i32 (i32.shl (i32.load16_u (local.get $b)) (i32.const 16))))))
      (local.set $a (i32.add (local.get $a) (i32.const 4)))
      (local.set $b (i32.add (local.get $b) (i32.const 2)))
      (br_if $l (i32.lt_u (local.get $a) (local.get $e))))
    (local.get $acc))

  (func $store_bf16 (param $dst i32) (param $src i32) (param $n i32)
    (local $i i32) (local $v i32)
    (loop $l
      (local.set $v (i32.load (i32.add (local.get $src) (i32.shl (local.get $i) (i32.const 2)))))
      (i32.store16 (i32.add (local.get $dst) (i32.shl (local.get $i) (i32.const 1)))
        (i32.shr_u (i32.add (local.get $v) (i32.add (i32.const 0x7fff)
          (i32.and (i32.shr_u (local.get $v) (i32.const 16)) (i32.const 1)))) (i32.const 16)))
      (local.set $i (i32.add (local.get $i) (i32.const 1)))
      (br_if $l (i32.lt_u (local.get $i) (local.get $n)))))

  (func $norm_rope (param $dst i32) (param $src i32) (param $w i32) (param $r i32) (param $hd i32) (param $eps f32)
    (local $i i32) (local $h i32) (local $x0 f32) (local $x1 f32) (local $c f32) (local $s f32) (local $p i32)
    (call $rmsnorm (local.get $dst) (local.get $src) (local.get $w) (local.get $hd) (local.get $eps))
    (local.set $h (i32.shl (local.get $hd) (i32.const 1)))
    (loop $l
      (local.set $p (i32.add (local.get $dst) (local.get $i)))
      (local.set $x0 (f32.load (local.get $p)))
      (local.set $x1 (f32.load (i32.add (local.get $p) (local.get $h))))
      (local.set $c (f32.load (i32.add (local.get $r) (local.get $i))))
      (local.set $s (f32.load (i32.add (i32.add (local.get $r) (local.get $h)) (local.get $i))))
      (f32.store (local.get $p) (f32.sub (f32.mul (local.get $x0) (local.get $c)) (f32.mul (local.get $x1) (local.get $s))))
      (f32.store (i32.add (local.get $p) (local.get $h))
        (f32.add (f32.mul (local.get $x0) (local.get $s)) (f32.mul (local.get $x1) (local.get $c))))
      (local.set $i (i32.add (local.get $i) (i32.const 4)))
      (br_if $l (i32.lt_u (local.get $i) (local.get $h)))))

  (func $attend (param $q i32) (param $kb i32) (param $vb i32) (param $stride i32) (param $npos i32)
    (param $hd i32) (param $scale f32) (param $sc i32) (param $out i32)
    (local $t i32) (local $p i32) (local $i i32) (local $hb i32) (local $s f32) (local $mx f32) (local $sum f32) (local $w f32)
    (local.set $mx (f32.const -inf))
    (local.set $hb (i32.shl (local.get $hd) (i32.const 2)))
    (local.set $p (local.get $kb))
    (loop $sl
      (local.set $s (f32.mul (call $dot (local.get $q) (local.get $p) (local.get $hd)) (local.get $scale)))
      (f32.store (i32.add (local.get $sc) (i32.shl (local.get $t) (i32.const 2))) (local.get $s))
      (local.set $mx (f32.max (local.get $mx) (local.get $s)))
      (local.set $p (i32.add (local.get $p) (local.get $stride)))
      (local.set $t (i32.add (local.get $t) (i32.const 1)))
      (br_if $sl (i32.lt_u (local.get $t) (local.get $npos))))
    (local.set $t (i32.const 0))
    (loop $el
      (local.set $p (i32.add (local.get $sc) (i32.shl (local.get $t) (i32.const 2))))
      (local.set $s (call $expf (f32.sub (f32.load (local.get $p)) (local.get $mx))))
      (f32.store (local.get $p) (local.get $s))
      (local.set $sum (f32.add (local.get $sum) (local.get $s)))
      (local.set $t (i32.add (local.get $t) (i32.const 1)))
      (br_if $el (i32.lt_u (local.get $t) (local.get $npos))))
    (memory.fill (local.get $out) (i32.const 0) (local.get $hb))
    (local.set $p (local.get $vb))
    (local.set $t (i32.const 0))
    (loop $vl
      (local.set $w (f32.load (i32.add (local.get $sc) (i32.shl (local.get $t) (i32.const 2)))))
      (local.set $i (i32.const 0))
      (loop $il
        (f32.store (i32.add (local.get $out) (local.get $i))
          (f32.add (f32.load (i32.add (local.get $out) (local.get $i)))
                   (f32.mul (local.get $w) (f32.reinterpret_i32 (i32.shl
                     (i32.load16_u (i32.add (local.get $p) (i32.shr_u (local.get $i) (i32.const 1)))) (i32.const 16))))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br_if $il (i32.lt_u (local.get $i) (local.get $hb))))
      (local.set $p (i32.add (local.get $p) (local.get $stride)))
      (local.set $t (i32.add (local.get $t) (i32.const 1)))
      (br_if $vl (i32.lt_u (local.get $t) (local.get $npos))))
    (local.set $w (f32.div (f32.const 1) (local.get $sum)))
    (local.set $i (i32.const 0))
    (loop $nl
      (f32.store (i32.add (local.get $out) (local.get $i))
        (f32.mul (f32.load (i32.add (local.get $out) (local.get $i))) (local.get $w)))
      (local.set $i (i32.add (local.get $i) (i32.const 4)))
      (br_if $nl (i32.lt_u (local.get $i) (local.get $hb)))))
  (func $attend2 (param $q i32) (param $kb i32) (param $vb i32) (param $npos i32) (param $hd i32)
    (param $scale f32) (param $sc i32) (param $sc2 i32) (param $out i32)
    (call $attend (local.get $q) (local.get $kb) (local.get $vb) (i32.shl (local.get $hd) (i32.const 1)) (local.get $npos)
      (local.get $hd) (local.get $scale) (local.get $sc) (local.get $out))
    (call $attend (i32.add (local.get $q) (i32.shl (local.get $hd) (i32.const 2))) (local.get $kb) (local.get $vb)
      (i32.shl (local.get $hd) (i32.const 1)) (local.get $npos) (local.get $hd) (local.get $scale) (local.get $sc2)
      (i32.add (local.get $out) (i32.shl (local.get $hd) (i32.const 2)))))
  ;;#endif

  ;; ---- matrix records ----
  ;; A weight matrix is a 16-byte record: 0 kind (0 = Q8_0x4; future quant types get their own
  ;; kinds and kernels)  4 q  8 s  12 reserved. Kernel = table[kind*4 + variant].
  (func $mv (param $d i32) (param $m i32) (param $xq i32) (param $xs i32) (param $y i32) (param $rows i32) (param $cols i32)
    (param $tid i32) (param $nt i32) (param $ctl i32) (param $chunk i32)
    (call $matvec_mt (i32.add (i32.shl (i32.load (local.get $m)) (i32.const 2)) (i32.load offset=36 (local.get $d)))
      (i32.load offset=4 (local.get $m)) (i32.load offset=8 (local.get $m)) (local.get $xq) (local.get $xs) (local.get $y)
      (local.get $rows) (local.get $cols) (local.get $tid) (local.get $nt) (local.get $ctl) (local.get $chunk)))

  (func $mm (param $d i32) (param $m i32) (param $xq i32) (param $xs i32) (param $y i32) (param $rows i32) (param $cols i32)
    (param $ys i32) (param $n i32) (param $tid i32) (param $nt i32) (param $ctl i32) (param $chunk i32)
    (call $matmul_mt (i32.add (i32.shl (i32.load (local.get $m)) (i32.const 2)) (i32.load offset=36 (local.get $d)))
      (i32.load offset=4 (local.get $m)) (i32.load offset=8 (local.get $m)) (local.get $xq) (local.get $xs) (local.get $y)
      (local.get $rows) (local.get $cols) (local.get $ys) (local.get $n) (local.get $tid) (local.get $nt) (local.get $ctl) (local.get $chunk)))
  ;; ---- model pieces ----
  ;; out[dim] = row `tok` of the Q8_0x4 token embedding, dequantized
  (func $embed (param $d i32) (param $tok i32) (param $out i32)
    (local $nb i32) (local $b i32) (local $qp i32) (local $sp i32) (local $k i32) (local $sc f32)
    (local.set $nb (i32.shr_u (i32.load offset=4 (local.get $d)) (i32.const 5)))
    (local.set $qp (i32.add (i32.load offset=180 (local.get $d))
      (i32.add (i32.shl (i32.mul (i32.shr_u (local.get $tok) (i32.const 2)) (local.get $nb)) (i32.const 7))
               (i32.shl (i32.and (local.get $tok) (i32.const 3)) (i32.const 5)))))
    (local.set $sp (i32.add (i32.load offset=184 (local.get $d))
      (i32.add (i32.shl (i32.mul (i32.shr_u (local.get $tok) (i32.const 2)) (local.get $nb)) (i32.const 4))
               (i32.shl (i32.and (local.get $tok) (i32.const 3)) (i32.const 2)))))
    (loop $bl
      (local.set $sc (f32.load (local.get $sp)))
      (local.set $k (i32.const 0))
      (loop $kl
        (f32.store (local.get $out)
          (f32.mul (local.get $sc) (f32.convert_i32_s (i32.load8_s (i32.add (local.get $qp) (local.get $k))))))
        (local.set $out (i32.add (local.get $out) (i32.const 4)))
        (local.set $k (i32.add (local.get $k) (i32.const 1)))
        (br_if $kl (i32.lt_u (local.get $k) (i32.const 32))))
      (local.set $qp (i32.add (local.get $qp) (i32.const 128)))
      (local.set $sp (i32.add (local.get $sp) (i32.const 16)))
      (local.set $b (i32.add (local.get $b) (i32.const 1)))
      (br_if $bl (i32.lt_u (local.get $b) (local.get $nb)))))

  ;; q head h of the qkv row at `row`: QK-norm + RoPE in place
  (func $prep_q (param $d i32) (param $L i32) (param $row i32) (param $pos i32) (param $h i32)
    (local $hd i32) (local $p i32)
    (local.set $hd (i32.load offset=16 (local.get $d)))
    (local.set $p (i32.add (local.get $row) (i32.shl (i32.mul (local.get $h) (local.get $hd)) (i32.const 2))))
    (call $norm_rope (local.get $p) (local.get $p) (i32.load offset=4 (local.get $L))
      (i32.add (i32.load offset=52 (local.get $d)) (i32.shl (i32.mul (local.get $pos) (local.get $hd)) (i32.const 2)))
      (local.get $hd) (f32.load offset=32 (local.get $d))))

  ;; kv head g of the qkv row: K = rope(norm(k)) and V -> bf16 caches at (layer l, pos); tmp: hd f32 scratch
  (func $prep_kv (param $d i32) (param $L i32) (param $l i32) (param $row i32) (param $pos i32) (param $g i32) (param $tmp i32)
    (local $hd i32) (local $kvdim i32) (local $off i32) (local $src i32)
    (local.set $hd (i32.load offset=16 (local.get $d)))
    (local.set $kvdim (i32.mul (i32.load offset=12 (local.get $d)) (local.get $hd)))
    ;; cache layout [layer][kv head][pos][head_dim]: one head's rows are contiguous
    (local.set $off (i32.shl (i32.mul (i32.add
      (i32.mul (i32.add (i32.mul (local.get $l) (i32.load offset=12 (local.get $d))) (local.get $g)) (i32.load offset=28 (local.get $d)))
      (local.get $pos)) (local.get $hd)) (i32.const 1)))
    (local.set $src (i32.add (local.get $row) (i32.shl (i32.add
      (i32.mul (i32.load offset=8 (local.get $d)) (local.get $hd)) (i32.mul (local.get $g) (local.get $hd))) (i32.const 2))))
    (call $norm_rope (local.get $tmp) (local.get $src)
      (i32.load offset=8 (local.get $L))
      (i32.add (i32.load offset=52 (local.get $d)) (i32.shl (i32.mul (local.get $pos) (local.get $hd)) (i32.const 2)))
      (local.get $hd) (f32.load offset=32 (local.get $d)))
    (call $store_bf16 (i32.add (i32.load offset=56 (local.get $d)) (local.get $off)) (local.get $tmp) (local.get $hd))
    (call $store_bf16 (i32.add (i32.load offset=60 (local.get $d)) (local.get $off))
      (i32.add (local.get $src) (i32.shl (local.get $kvdim) (i32.const 2))) (local.get $hd)))

  ;; attention of the q heads of kv group g (q, out: first head of the group) over cached
  ;; positions [0, npos) of layer l; groups of 2 use the fused $attend2.
  (func $group_attend (param $d i32) (param $l i32) (param $g i32) (param $q i32) (param $npos i32) (param $sc i32) (param $out i32)
    (local $hd i32) (local $grp i32) (local $base i32) (local $h i32) (local $kb i32) (local $vb i32) (local $hb i32)
    (local.set $hd (i32.load offset=16 (local.get $d)))
    (local.set $hb (i32.shl (local.get $hd) (i32.const 2)))
    (local.set $grp (i32.div_u (i32.load offset=8 (local.get $d)) (i32.load offset=12 (local.get $d))))
    (local.set $base (i32.mul (i32.mul
      (i32.add (i32.mul (local.get $l) (i32.load offset=12 (local.get $d))) (local.get $g))
      (i32.load offset=28 (local.get $d))) (i32.shl (local.get $hd) (i32.const 1))))
    (local.set $kb (i32.add (i32.load offset=56 (local.get $d)) (local.get $base)))
    (local.set $vb (i32.add (i32.load offset=60 (local.get $d)) (local.get $base)))
    (if (i32.eq (local.get $grp) (i32.const 2))
      (then
        (call $attend2 (local.get $q) (local.get $kb) (local.get $vb) (local.get $npos) (local.get $hd)
          (f32.load offset=96 (local.get $d)) (local.get $sc)
          (i32.add (local.get $sc) (i32.shl (i32.add (i32.load offset=28 (local.get $d)) (i32.const 8)) (i32.const 2)))
          (local.get $out))
        (return)))
    (loop $hl
      (call $attend (i32.add (local.get $q) (i32.mul (local.get $h) (local.get $hb))) (local.get $kb) (local.get $vb)
        (i32.shl (local.get $hd) (i32.const 1)) (local.get $npos) (local.get $hd) (f32.load offset=96 (local.get $d)) (local.get $sc)
        (i32.add (local.get $out) (i32.mul (local.get $h) (local.get $hb))))
      (local.set $h (i32.add (local.get $h) (i32.const 1)))
      (br_if $hl (i32.lt_u (local.get $h) (local.get $grp)))))

  ;; decode attention unit = one kv head g: K/V of g -> cache (one writer per row; norm_rope works in
  ;; a per-thread scratch then the row is stored as bf16), then the
  ;; n_heads/n_kv_heads q heads that share it.
  (func $attn_unit (param $d i32) (param $L i32) (param $l i32) (param $pos i32) (param $g i32) (param $sc i32)
    (local $qkv i32) (local $h i32) (local $he i32) (local $grp i32) (local $off i32)
    (local.set $qkv (i32.load offset=64 (local.get $d)))
    (local.set $grp (i32.div_u (i32.load offset=8 (local.get $d)) (i32.load offset=12 (local.get $d))))
    (call $prep_kv (local.get $d) (local.get $L) (local.get $l) (local.get $qkv) (local.get $pos) (local.get $g) (local.get $sc))
    (local.set $h (i32.mul (local.get $g) (local.get $grp)))
    (local.set $he (i32.add (local.get $h) (local.get $grp)))
    (local.set $off (i32.shl (i32.mul (local.get $h) (i32.load offset=16 (local.get $d))) (i32.const 2)))
    (loop $hl
      (call $prep_q (local.get $d) (local.get $L) (local.get $qkv) (local.get $pos) (local.get $h))
      (local.set $h (i32.add (local.get $h) (i32.const 1)))
      (br_if $hl (i32.lt_u (local.get $h) (local.get $he))))
    (call $group_attend (local.get $d) (local.get $l) (local.get $g) (i32.add (local.get $qkv) (local.get $off))
      (i32.add (local.get $pos) (i32.const 1)) (local.get $sc) (i32.add (i32.load offset=68 (local.get $d)) (local.get $off))))
  (func $attn_decode (param $d i32) (param $L i32) (param $l i32) (param $pos i32) (param $sc i32)
    (param $tid i32) (param $nt i32) (param $ctl i32) (param $chunk i32)
    (local $nh i32) (local $h i32) (local $he i32)
    (local.set $nh (i32.load offset=12 (local.get $d)))
    (if (i32.eqz (local.get $chunk))
      (then
        (local.set $h (i32.div_u (i32.mul (local.get $nh) (local.get $tid)) (local.get $nt)))
        (local.set $he (i32.div_u (i32.mul (local.get $nh) (i32.add (local.get $tid) (i32.const 1))) (local.get $nt)))
        (block $done
          (loop $hl
            (br_if $done (i32.ge_u (local.get $h) (local.get $he)))
            (call $attn_unit (local.get $d) (local.get $L) (local.get $l) (local.get $pos) (local.get $h) (local.get $sc))
            (local.set $h (i32.add (local.get $h) (i32.const 1)))
            (br $hl))))
      (else
        (block $done2
          (loop $grab
            (local.set $h (call $grab (local.get $ctl) (i32.const 1)))
            (br_if $done2 (i32.ge_u (local.get $h) (local.get $nh)))
            (call $attn_unit (local.get $d) (local.get $L) (local.get $l) (local.get $pos) (local.get $h) (local.get $sc))
            (br $grab)))))
    (call $barrier (local.get $ctl) (local.get $nt)))

  ;; final RMSNorm + tied lm_head (token_embd) -> logits
  (func $lm_head (param $d i32) (param $x i32) (param $xb i32) (param $xq i32) (param $xs i32)
    (param $tid i32) (param $nt i32) (param $ctl i32) (param $chunk i32)
    (local $dim i32)
    (local.set $dim (i32.load offset=4 (local.get $d)))
    (call $rmsnorm (local.get $xb) (local.get $x) (i32.load offset=48 (local.get $d)) (local.get $dim) (f32.load offset=32 (local.get $d)))
    (call $quantize_q8 (local.get $xb) (local.get $xq) (local.get $xs) (local.get $dim))
    (call $mv (local.get $d) (i32.add (local.get $d) (i32.const 192))
      (local.get $xq) (local.get $xs) (i32.load offset=80 (local.get $d)) (i32.load offset=24 (local.get $d)) (local.get $dim)
      (local.get $tid) (local.get $nt) (local.get $ctl) (local.get $chunk)))

  ;; One token at position pos (KV cache holds positions < pos). Logits -> d.logits.
  (func $forward (export "forward")
    (param $d i32) (param $token i32) (param $pos i32) (param $tid i32) (param $nt i32) (param $ctl i32) (param $chunk i32)
    (local $l i32) (local $L i32) (local $nl i32) (local $dim i32) (local $qdim i32) (local $kvdim i32) (local $hidden i32)
    (local $var i32) (local $eps f32) (local $tb i32) (local $x i32) (local $xb i32) (local $xq i32) (local $xs i32) (local $sc i32)
    (local $qkv i32) (local $att i32) (local $proj i32) (local $gu i32)
    (local.set $nl (i32.load (local.get $d)))
    (local.set $dim (i32.load offset=4 (local.get $d)))
    (local.set $qdim (i32.mul (i32.load offset=8 (local.get $d)) (i32.load offset=16 (local.get $d))))
    (local.set $kvdim (i32.mul (i32.load offset=12 (local.get $d)) (i32.load offset=16 (local.get $d))))
    (local.set $hidden (i32.load offset=20 (local.get $d)))
    (local.set $eps (f32.load offset=32 (local.get $d)))
    (local.set $var (i32.load offset=36 (local.get $d)))
    (local.set $qkv (i32.load offset=64 (local.get $d)))
    (local.set $att (i32.load offset=68 (local.get $d)))
    (local.set $proj (i32.load offset=72 (local.get $d)))
    (local.set $gu (i32.load offset=76 (local.get $d)))
    (local.set $tb (i32.add (i32.load offset=84 (local.get $d)) (i32.mul (local.get $tid) (i32.load offset=88 (local.get $d)))))
    (local.set $x (local.get $tb))
    (local.set $xb (i32.add (local.get $tb) (i32.load offset=132 (local.get $d))))
    (local.set $xq (i32.add (local.get $tb) (i32.load offset=136 (local.get $d))))
    (local.set $xs (i32.add (local.get $tb) (i32.load offset=140 (local.get $d))))
    (local.set $sc (i32.add (local.get $tb) (i32.load offset=144 (local.get $d))))
    (call $pstart (local.get $d) (local.get $tid))
    (call $embed (local.get $d) (local.get $token) (local.get $x))
    (block $done
      (loop $layer
        (br_if $done (i32.ge_u (local.get $l) (local.get $nl)))
        (local.set $L (i32.add (i32.load offset=92 (local.get $d)) (i32.shl (local.get $l) (i32.const 7))))
        ;; attention
        (call $rmsnorm (local.get $xb) (local.get $x) (i32.load (local.get $L)) (local.get $dim) (local.get $eps))
        (call $quantize_q8 (local.get $xb) (local.get $xq) (local.get $xs) (local.get $dim))
        (call $pphase (i32.const 1))
        (call $mv (local.get $d) (i32.add (local.get $L) (i32.const 16))
          (local.get $xq) (local.get $xs) (local.get $qkv) (i32.add (local.get $qdim) (i32.shl (local.get $kvdim) (i32.const 1)))
          (local.get $dim) (local.get $tid) (local.get $nt) (local.get $ctl) (local.get $chunk))
        (call $pphase (i32.const 2))
        (call $attn_decode (local.get $d) (local.get $L) (local.get $l) (local.get $pos) (local.get $sc)
          (local.get $tid) (local.get $nt) (local.get $ctl) (local.get $chunk))
        (call $pphase (i32.const 0))
        (call $quantize_q8 (local.get $att) (local.get $xq) (local.get $xs) (local.get $qdim))
        (call $pphase (i32.const 3))
        (call $mv (local.get $d) (i32.add (local.get $L) (i32.const 32))
          (local.get $xq) (local.get $xs) (local.get $proj) (local.get $dim) (local.get $qdim)
          (local.get $tid) (local.get $nt) (local.get $ctl) (local.get $chunk))
        (call $pphase (i32.const 0))
        (call $vadd (local.get $x) (local.get $proj) (local.get $dim))
        ;; feed-forward
        (call $rmsnorm (local.get $xb) (local.get $x) (i32.load offset=12 (local.get $L)) (local.get $dim) (local.get $eps))
        (call $quantize_q8 (local.get $xb) (local.get $xq) (local.get $xs) (local.get $dim))
        (call $pphase (i32.const 5))
        (call $mv (local.get $d) (i32.add (local.get $L) (i32.const 48))
          (local.get $xq) (local.get $xs) (local.get $gu) (i32.shl (local.get $hidden) (i32.const 1)) (local.get $dim)
          (local.get $tid) (local.get $nt) (local.get $ctl) (local.get $chunk))
        (call $pphase (i32.const 4))
        (call $silu_mul (local.get $xb) (local.get $gu) (i32.add (local.get $gu) (i32.shl (local.get $hidden) (i32.const 2))) (local.get $hidden))
        (call $quantize_q8 (local.get $xb) (local.get $xq) (local.get $xs) (local.get $hidden))
        (call $pphase (i32.const 6))
        (call $mv (local.get $d) (i32.add (local.get $L) (i32.const 64))
          (local.get $xq) (local.get $xs) (local.get $proj) (local.get $dim) (local.get $hidden)
          (local.get $tid) (local.get $nt) (local.get $ctl) (local.get $chunk))
        (call $pphase (i32.const 0))
        (call $vadd (local.get $x) (local.get $proj) (local.get $dim))
        (local.set $l (i32.add (local.get $l) (i32.const 1)))
        (br $layer)))
    (call $pphase (i32.const 7))
    (call $lm_head (local.get $d) (local.get $x) (local.get $xb) (local.get $xq) (local.get $xs)
      (local.get $tid) (local.get $nt) (local.get $ctl) (local.get $chunk)))

  ;; ---- batched prefill ----
  ;; Y[t] = W X[t] for n tokens: rows are cut into L1-sized tiles (~16 KB of weights); each
  ;; tile is applied to all n activations before moving on, so every weight byte is read
  ;; from DRAM once per batch instead of once per token. Ends with a barrier.
  (func $mm_tile (param $var i32) (param $q i32) (param $s i32) (param $xq i32) (param $xs i32) (param $y i32)
    (param $cols i32) (param $ys i32) (param $n i32) (param $rb i32) (param $re i32)
    (local $t i32)
    (loop $tl
      (call $matvec (local.get $var) (local.get $q) (local.get $s)
        (i32.add (local.get $xq) (i32.mul (local.get $t) (local.get $cols)))
        (i32.add (local.get $xs) (i32.mul (local.get $t) (i32.shr_u (local.get $cols) (i32.const 3))))
        (i32.add (local.get $y) (i32.mul (local.get $t) (local.get $ys)))
        (local.get $cols) (local.get $rb) (local.get $re))
      (local.set $t (i32.add (local.get $t) (i32.const 1)))
      (br_if $tl (i32.lt_u (local.get $t) (local.get $n)))))

  (func $matmul_mt (export "matmul_mt")
    (param $var i32) (param $q i32) (param $s i32) (param $xq i32) (param $xs i32) (param $y i32)
    (param $rows i32) (param $cols i32) (param $ys i32) (param $n i32)
    (param $tid i32) (param $nt i32) (param $ctl i32) (param $chunk i32)
    (local $tile i32) (local $rb i32) (local $re i32) (local $end i32) (local $g i32)
    (local.set $tile (i32.and (i32.div_u (i32.const 16384) (local.get $cols)) (i32.const -4)))
    (if (i32.lt_u (local.get $tile) (i32.const 4)) (then (local.set $tile (i32.const 4))))
    (if (i32.gt_u (local.get $tile) (i32.const 64)) (then (local.set $tile (i32.const 64))))
    (if (i32.eqz (local.get $chunk))
      (then
        (local.set $g (i32.shr_u (i32.add (local.get $rows) (i32.const 3)) (i32.const 2)))
        (local.set $rb (i32.shl (i32.div_u (i32.mul (local.get $g) (local.get $tid)) (local.get $nt)) (i32.const 2)))
        (local.set $end (i32.shl (i32.div_u (i32.mul (local.get $g) (i32.add (local.get $tid) (i32.const 1))) (local.get $nt)) (i32.const 2)))
        (if (i32.gt_u (local.get $end) (local.get $rows)) (then (local.set $end (local.get $rows))))
        (block $done
          (loop $tiles
            (br_if $done (i32.ge_u (local.get $rb) (local.get $end)))
            (local.set $re (i32.add (local.get $rb) (local.get $tile)))
            (if (i32.gt_u (local.get $re) (local.get $end)) (then (local.set $re (local.get $end))))
            (call $mm_tile (local.get $var) (local.get $q) (local.get $s) (local.get $xq) (local.get $xs) (local.get $y)
              (local.get $cols) (local.get $ys) (local.get $n) (local.get $rb) (local.get $re))
            (local.set $rb (local.get $re))
            (br $tiles))))
      (else
        (block $done2
          (loop $grab
            (local.set $rb (call $grab (local.get $ctl) (local.get $tile)))
            (br_if $done2 (i32.ge_u (local.get $rb) (local.get $rows)))
            (local.set $re (i32.add (local.get $rb) (local.get $tile)))
            (if (i32.gt_u (local.get $re) (local.get $rows)) (then (local.set $re (local.get $rows))))
            (call $mm_tile (local.get $var) (local.get $q) (local.get $s) (local.get $xq) (local.get $xs) (local.get $y)
              (local.get $cols) (local.get $ys) (local.get $n) (local.get $rb) (local.get $re))
            (br $grab)))))
    (call $barrier (local.get $ctl) (local.get $nt)))

  ;; attention for batch token t (all heads) + quantize its output for the o projection
  (func $batch_attn (param $d i32) (param $l i32) (param $t i32) (param $pos0 i32) (param $sc i32)
    (local $hd i32) (local $qdim i32) (local $nh i32) (local $h i32) (local $row i32) (local $out i32) (local $grp i32)
    (local.set $hd (i32.load offset=16 (local.get $d)))
    (local.set $nh (i32.load offset=8 (local.get $d)))
    (local.set $grp (i32.div_u (local.get $nh) (i32.load offset=12 (local.get $d))))
    (local.set $qdim (i32.mul (local.get $nh) (local.get $hd)))
    (local.set $row (i32.add (i32.load offset=112 (local.get $d)) (i32.shl (i32.mul (local.get $t)
      (i32.add (local.get $qdim) (i32.shl (i32.mul (i32.load offset=12 (local.get $d)) (local.get $hd)) (i32.const 1)))) (i32.const 2))))
    (local.set $out (i32.add (i32.load offset=116 (local.get $d)) (i32.shl (i32.mul (local.get $t) (local.get $qdim)) (i32.const 2))))
    (loop $hl
      ;; $h = kv group; its first q head is h*grp
      (call $group_attend (local.get $d) (local.get $l) (local.get $h)
        (i32.add (local.get $row) (i32.shl (i32.mul (i32.mul (local.get $h) (local.get $grp)) (local.get $hd)) (i32.const 2)))
        (i32.add (i32.add (local.get $pos0) (local.get $t)) (i32.const 1)) (local.get $sc)
        (i32.add (local.get $out) (i32.shl (i32.mul (i32.mul (local.get $h) (local.get $grp)) (local.get $hd)) (i32.const 2))))
      (local.set $h (i32.add (local.get $h) (i32.const 1)))
      (br_if $hl (i32.lt_u (local.get $h) (i32.load offset=12 (local.get $d)))))
    (call $quantize_q8 (local.get $out)
      (i32.add (i32.load offset=104 (local.get $d)) (i32.mul (local.get $t) (local.get $qdim)))
      (i32.add (i32.load offset=108 (local.get $d)) (i32.mul (local.get $t) (i32.shr_u (local.get $qdim) (i32.const 3))))
      (local.get $qdim)))

  ;; Prefill n tokens (ids at d.btok) at positions pos0.. ; logits of the last one if `want`.
  ;; Token-parallel phases use a static split [t0, t1) that is the same in every phase, so
  ;; each residual row bx[t] is only ever touched by one thread. Results are bit-identical
  ;; to n calls of forward (same per-row code everywhere).
  (func $forward_batch (export "forward_batch")
    (param $d i32) (param $n i32) (param $pos0 i32) (param $tid i32) (param $nt i32) (param $ctl i32) (param $chunk i32) (param $want i32)
    (local $l i32) (local $L i32) (local $nl i32) (local $dim i32) (local $qdim i32) (local $kvdim i32) (local $hidden i32)
    (local $nh i32) (local $nkv i32) (local $qkvr i32) (local $var i32) (local $eps f32)
    (local $tb i32) (local $xb i32) (local $sc i32)
    (local $bx i32) (local $bxq i32) (local $bxs i32) (local $bqkv i32) (local $bproj i32) (local $bgu i32)
    (local $t i32) (local $t0 i32) (local $t1 i32) (local $h i32) (local $row i32) (local $xr i32)
    (local.set $nl (i32.load (local.get $d)))
    (local.set $dim (i32.load offset=4 (local.get $d)))
    (local.set $nh (i32.load offset=8 (local.get $d)))
    (local.set $nkv (i32.load offset=12 (local.get $d)))
    (local.set $qdim (i32.mul (local.get $nh) (i32.load offset=16 (local.get $d))))
    (local.set $kvdim (i32.mul (local.get $nkv) (i32.load offset=16 (local.get $d))))
    (local.set $qkvr (i32.add (local.get $qdim) (i32.shl (local.get $kvdim) (i32.const 1))))
    (local.set $hidden (i32.load offset=20 (local.get $d)))
    (local.set $eps (f32.load offset=32 (local.get $d)))
    (local.set $var (i32.load offset=36 (local.get $d)))
    (local.set $bx (i32.load offset=100 (local.get $d)))
    (local.set $bxq (i32.load offset=104 (local.get $d)))
    (local.set $bxs (i32.load offset=108 (local.get $d)))
    (local.set $bqkv (i32.load offset=112 (local.get $d)))
    (local.set $bproj (i32.load offset=120 (local.get $d)))
    (local.set $bgu (i32.load offset=124 (local.get $d)))
    (local.set $tb (i32.add (i32.load offset=84 (local.get $d)) (i32.mul (local.get $tid) (i32.load offset=88 (local.get $d)))))
    (local.set $xb (i32.add (local.get $tb) (i32.load offset=132 (local.get $d))))
    (local.set $sc (i32.add (local.get $tb) (i32.load offset=144 (local.get $d))))
    (local.set $t0 (i32.div_u (i32.mul (local.get $n) (local.get $tid)) (local.get $nt)))
    (local.set $t1 (i32.div_u (i32.mul (local.get $n) (i32.add (local.get $tid) (i32.const 1))) (local.get $nt)))
    (call $pstart (local.get $d) (local.get $tid))
    (local.set $t (local.get $t0))
    (block $e
      (loop $el
        (br_if $e (i32.ge_u (local.get $t) (local.get $t1)))
        (call $embed (local.get $d)
          (i32.load (i32.add (i32.load offset=148 (local.get $d)) (i32.shl (local.get $t) (i32.const 2))))
          (i32.add (local.get $bx) (i32.shl (i32.mul (local.get $t) (local.get $dim)) (i32.const 2))))
        (local.set $t (i32.add (local.get $t) (i32.const 1)))
        (br $el)))
    (block $done
      (loop $layer
        (br_if $done (i32.ge_u (local.get $l) (local.get $nl)))
        (local.set $L (i32.add (i32.load offset=92 (local.get $d)) (i32.shl (local.get $l) (i32.const 7))))
        (call $pphase (i32.const 8))
        ;; 1. residual (down output of the previous layer) + attn_norm + quantize
        (local.set $t (local.get $t0))
        (block $p1
          (loop $p1l
            (br_if $p1 (i32.ge_u (local.get $t) (local.get $t1)))
            (local.set $xr (i32.add (local.get $bx) (i32.shl (i32.mul (local.get $t) (local.get $dim)) (i32.const 2))))
            (if (local.get $l)
              (then (call $vadd (local.get $xr)
                (i32.add (local.get $bproj) (i32.shl (i32.mul (local.get $t) (local.get $dim)) (i32.const 2))) (local.get $dim))))
            (call $rmsnorm (local.get $xb) (local.get $xr) (i32.load (local.get $L)) (local.get $dim) (local.get $eps))
            (call $quantize_q8 (local.get $xb)
              (i32.add (local.get $bxq) (i32.mul (local.get $t) (local.get $dim)))
              (i32.add (local.get $bxs) (i32.mul (local.get $t) (i32.shr_u (local.get $dim) (i32.const 3))))
              (local.get $dim))
            (local.set $t (i32.add (local.get $t) (i32.const 1)))
            (br $p1l)))
        (call $barrier (local.get $ctl) (local.get $nt))
        (call $pphase (i32.const 1))
        ;; 2. qkv
        (call $mm (local.get $d) (i32.add (local.get $L) (i32.const 16))
          (local.get $bxq) (local.get $bxs) (local.get $bqkv) (local.get $qkvr) (local.get $dim)
          (i32.shl (local.get $qkvr) (i32.const 2)) (local.get $n) (local.get $tid) (local.get $nt) (local.get $ctl) (local.get $chunk))
        (call $pphase (i32.const 8))
        ;; 3. QK-norm + RoPE, K/V -> cache
        (local.set $t (local.get $t0))
        (block $p3
          (loop $p3l
            (br_if $p3 (i32.ge_u (local.get $t) (local.get $t1)))
            (local.set $row (i32.add (local.get $bqkv) (i32.shl (i32.mul (local.get $t) (local.get $qkvr)) (i32.const 2))))
            (local.set $h (i32.const 0))
            (loop $qh
              (call $prep_q (local.get $d) (local.get $L) (local.get $row) (i32.add (local.get $pos0) (local.get $t)) (local.get $h))
              (local.set $h (i32.add (local.get $h) (i32.const 1)))
              (br_if $qh (i32.lt_u (local.get $h) (local.get $nh))))
            (local.set $h (i32.const 0))
            (loop $kh
              (call $prep_kv (local.get $d) (local.get $L) (local.get $l) (local.get $row) (i32.add (local.get $pos0) (local.get $t)) (local.get $h) (local.get $sc))
              (local.set $h (i32.add (local.get $h) (i32.const 1)))
              (br_if $kh (i32.lt_u (local.get $h) (local.get $nkv))))
            (local.set $t (i32.add (local.get $t) (i32.const 1)))
            (br $p3l)))
        (call $barrier (local.get $ctl) (local.get $nt))
        (call $pphase (i32.const 2))
        ;; 4. attention (+ quantize) per token; causal lengths differ -> dynamic when chunk > 0
        (if (i32.eqz (local.get $chunk))
          (then
            (local.set $t (local.get $t0))
            (block $p4
              (loop $p4l
                (br_if $p4 (i32.ge_u (local.get $t) (local.get $t1)))
                (call $batch_attn (local.get $d) (local.get $l) (local.get $t) (local.get $pos0) (local.get $sc))
                (local.set $t (i32.add (local.get $t) (i32.const 1)))
                (br $p4l))))
          (else
            (block $p4d
              (loop $p4g
                (local.set $t (call $grab (local.get $ctl) (i32.const 1)))
                (br_if $p4d (i32.ge_u (local.get $t) (local.get $n)))
                (call $batch_attn (local.get $d) (local.get $l) (local.get $t) (local.get $pos0) (local.get $sc))
                (br $p4g)))))
        (call $barrier (local.get $ctl) (local.get $nt))
        (call $pphase (i32.const 3))
        ;; 5. o projection
        (call $mm (local.get $d) (i32.add (local.get $L) (i32.const 32))
          (local.get $bxq) (local.get $bxs) (local.get $bproj) (local.get $dim) (local.get $qdim)
          (i32.shl (local.get $dim) (i32.const 2)) (local.get $n) (local.get $tid) (local.get $nt) (local.get $ctl) (local.get $chunk))
        (call $pphase (i32.const 8))
        ;; 6. residual + ffn_norm + quantize
        (local.set $t (local.get $t0))
        (block $p6
          (loop $p6l
            (br_if $p6 (i32.ge_u (local.get $t) (local.get $t1)))
            (local.set $xr (i32.add (local.get $bx) (i32.shl (i32.mul (local.get $t) (local.get $dim)) (i32.const 2))))
            (call $vadd (local.get $xr)
              (i32.add (local.get $bproj) (i32.shl (i32.mul (local.get $t) (local.get $dim)) (i32.const 2))) (local.get $dim))
            (call $rmsnorm (local.get $xb) (local.get $xr) (i32.load offset=12 (local.get $L)) (local.get $dim) (local.get $eps))
            (call $quantize_q8 (local.get $xb)
              (i32.add (local.get $bxq) (i32.mul (local.get $t) (local.get $dim)))
              (i32.add (local.get $bxs) (i32.mul (local.get $t) (i32.shr_u (local.get $dim) (i32.const 3))))
              (local.get $dim))
            (local.set $t (i32.add (local.get $t) (i32.const 1)))
            (br $p6l)))
        (call $barrier (local.get $ctl) (local.get $nt))
        (call $pphase (i32.const 5))
        ;; 7. gate|up
        (call $mm (local.get $d) (i32.add (local.get $L) (i32.const 48))
          (local.get $bxq) (local.get $bxs) (local.get $bgu) (i32.shl (local.get $hidden) (i32.const 1)) (local.get $dim)
          (i32.shl (local.get $hidden) (i32.const 3)) (local.get $n) (local.get $tid) (local.get $nt) (local.get $ctl) (local.get $chunk))
        (call $pphase (i32.const 8))
        ;; 8. SwiGLU + quantize
        (local.set $t (local.get $t0))
        (block $p8
          (loop $p8l
            (br_if $p8 (i32.ge_u (local.get $t) (local.get $t1)))
            (local.set $row (i32.add (local.get $bgu) (i32.shl (i32.mul (local.get $t) (local.get $hidden)) (i32.const 3))))
            (call $silu_mul (local.get $xb) (local.get $row) (i32.add (local.get $row) (i32.shl (local.get $hidden) (i32.const 2))) (local.get $hidden))
            (call $quantize_q8 (local.get $xb)
              (i32.add (local.get $bxq) (i32.mul (local.get $t) (local.get $hidden)))
              (i32.add (local.get $bxs) (i32.mul (local.get $t) (i32.shr_u (local.get $hidden) (i32.const 3))))
              (local.get $hidden))
            (local.set $t (i32.add (local.get $t) (i32.const 1)))
            (br $p8l)))
        (call $barrier (local.get $ctl) (local.get $nt))
        (call $pphase (i32.const 6))
        ;; 9. down
        (call $mm (local.get $d) (i32.add (local.get $L) (i32.const 64))
          (local.get $bxq) (local.get $bxs) (local.get $bproj) (local.get $dim) (local.get $hidden)
          (i32.shl (local.get $dim) (i32.const 2)) (local.get $n) (local.get $tid) (local.get $nt) (local.get $ctl) (local.get $chunk))
        (local.set $l (i32.add (local.get $l) (i32.const 1)))
        (br $layer)))
    (call $pphase (i32.const 7))
    (if (local.get $want)
      (then
        (local.set $t (i32.shl (i32.mul (i32.sub (local.get $n) (i32.const 1)) (local.get $dim)) (i32.const 2)))
        (memory.copy (local.get $tb) (i32.add (local.get $bx) (local.get $t)) (i32.shl (local.get $dim) (i32.const 2)))
        (call $vadd (local.get $tb) (i32.add (local.get $bproj) (local.get $t)) (local.get $dim))
        (call $lm_head (local.get $d) (local.get $tb) (local.get $xb)
          (i32.add (local.get $tb) (i32.load offset=136 (local.get $d)))
          (i32.add (local.get $tb) (i32.load offset=140 (local.get $d)))
          (local.get $tid) (local.get $nt) (local.get $ctl) (local.get $chunk)))))
)
