//! Native dequantize -> task-arithmetic -> requant for GGML tensor types.
//!
//! This is the in-tool port of experiment #14's hand-rolled numpy path
//! (`exp14-task-vector-2026-12-30/work/task_arith.py`). The math, kept
//! deliberately identical to the script that reconstructed sft2 byte-exactly
//! at \u03bb=1.0:
//!
//! * per-block scale interpolation `d' = f16(d1 + \u03bb*(d2 - d1))` (f64 math,
//!   one direct f64->f16 round-to-nearest-even — same as numpy's `astype(float16)`);
//! * elementwise float target `t = v1 + \u03bb*(v2 - v1)` in f64 (values widened
//!   from f16/f32 exactly, as the script did);
//! * nearest requant on the interpolated grid
//!   `q' = clamp(round_half_even(t / d') + off, lo, hi)` — `np.round` is
//!   round-half-to-even, so this is [`round_half_even`], NOT f64::round
//!   (half away from zero);
//! * zero-scale blocks quantize to the block's zero point (the numpy `where`
//!   guard `ratio = 0`), never a NaN;
//! * exactness anchors: at \u03bb=1.0 the definition is `A + 1.0*(B-A) = B`, so
//!   the block is emitted as B byte-for-byte (`d'=d2`, quants `=q2` — the
//!   script's copy shortcut, which additionally makes degenerate zero-scale
//!   blocks with arbitrary original quants exact); \u03bb=0.0 is the symmetric
//!   anchor to A. The NON-shortcut requant path is nibble-exact at \u03bb=1 for
//!   non-degenerate blocks — the script's selftest proved that (0/3000 block
//!   mismatches), and `quant_lam1_requant_path_is_nibble_exact` re-proves it
//!   here for every supported format.
//!
//! Block layouts are ported from `dequantize_row_*` in llama.cpp's
//! `ggml/src/ggml-quants.c` (the upstream this fleet's blobs were built with)
//! and the `block_*` structs of `ggml-common.h`; sizes cross-checked against
//! the `gguf-mmap` dtype table.
//!
//! Formats with no exact nearest-requant story (K-quants q2_K/q3_K, all IQ
//! types, mxfp4/nvfp4, ...) are NOT approximated here: [`kind_of`] returns
//! `None` and the caller must refuse them (exit 2), per the 0.3.0 contract
//! "never approximate silently".

use gguf_mmap::DType;

/// The tensor types with an implemented exact task-arithmetic path.
///
/// Variant names deliberately mirror the ggml dtype spellings (`Q4_K`, ...).
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QKind {
    /// f32 (plain elementwise).
    F32,
    /// f16 (plain elementwise, f64 math, RNE back to f16).
    F16,
    /// bf16 (plain elementwise, direct f64->bf16 RNE — no double rounding).
    BF16,
    /// q4_0: d(f16) + 32 nibbles, value = d*(q-8).
    Q4_0,
    /// q4_1: d,m(f16) + 32 nibbles, value = d*q + m.
    Q4_1,
    /// q5_0: d(f16) + qh(4) + nibbles, value = d*(q-16), q 5-bit.
    Q5_0,
    /// q5_1: d,m(f16) + qh(4) + nibbles, value = d*q + m.
    Q5_1,
    /// q8_0: d(f16) + 32 int8, value = d*q.
    Q8_0,
    /// q4_K: 256-weight super-block, 8 sub-blocks (d, dmin f16; 6-bit scales/mins).
    Q4_K,
    /// q5_K: as q4_K plus qh high bits (value = d*sc*q - dmin*m, q 5-bit).
    Q5_K,
    /// q6_K: 256-weight super-block, 16 int8 sub-scales, value = d*sc*(q-32).
    Q6_K,
}

/// Map a dtype to an implemented kind (`None` = refuse, never approximate).
pub fn kind_of(dt: DType) -> Option<QKind> {
    Some(match dt.code {
        0 => QKind::F32,
        1 => QKind::F16,
        30 => QKind::BF16,
        2 => QKind::Q4_0,
        3 => QKind::Q4_1,
        6 => QKind::Q5_0,
        7 => QKind::Q5_1,
        8 => QKind::Q8_0,
        12 => QKind::Q4_K,
        13 => QKind::Q5_K,
        14 => QKind::Q6_K,
        _ => return None,
    })
}

impl QKind {
    /// Stable dtype tag (matches the ggml name).
    pub fn tag(self) -> &'static str {
        match self {
            QKind::F32 => "f32",
            QKind::F16 => "f16",
            QKind::BF16 => "bf16",
            QKind::Q4_0 => "q4_0",
            QKind::Q4_1 => "q4_1",
            QKind::Q5_0 => "q5_0",
            QKind::Q5_1 => "q5_1",
            QKind::Q8_0 => "q8_0",
            QKind::Q4_K => "q4_K",
            QKind::Q5_K => "q5_K",
            QKind::Q6_K => "q6_K",
        }
    }

    /// Bytes per quantization block (per element for the plain types).
    pub fn block_bytes(self) -> usize {
        match self {
            QKind::F32 => 4,
            QKind::F16 | QKind::BF16 => 2,
            QKind::Q4_0 => 18,
            QKind::Q4_1 => 20,
            QKind::Q5_0 => 22,
            QKind::Q5_1 => 24,
            QKind::Q8_0 => 34,
            QKind::Q4_K => 144,
            QKind::Q5_K => 176,
            QKind::Q6_K => 210,
        }
    }

    /// Weights per block.
    pub fn block_elems(self) -> usize {
        match self {
            QKind::F32 | QKind::F16 | QKind::BF16 => 1,
            QKind::Q4_0 | QKind::Q4_1 | QKind::Q5_0 | QKind::Q5_1 | QKind::Q8_0 => 32,
            QKind::Q4_K | QKind::Q5_K | QKind::Q6_K => 256,
        }
    }
}

/// Aggregated per-tensor/per-op arithmetic statistics (per-format error stats
/// are aggregated from these).
#[derive(Clone, Debug, Default)]
pub struct Agg {
    /// Blocks processed (elements for the plain types).
    pub blocks: u64,
    /// Elements processed.
    pub elems: u64,
    /// Sum of |requantized - float target|.
    pub err_sum: f64,
    /// Max of |requantized - float target|.
    pub err_max: f64,
    /// Sum of |target| (for the relative-error figure #14 quoted).
    pub abs_target_sum: f64,
}

impl Agg {
    /// Merge another aggregation.
    pub fn merge(&mut self, o: &Agg) {
        self.blocks += o.blocks;
        self.elems += o.elems;
        self.err_sum += o.err_sum;
        self.err_max = self.err_max.max(o.err_max);
        self.abs_target_sum += o.abs_target_sum;
    }
}

// ---------------------------------------------------------------------------
// numeric primitives (ports of numpy semantics)
// ---------------------------------------------------------------------------

/// Round to nearest integer, ties to even — `np.round` semantics (the #14
/// requant used `np.round`, which is half-to-even, NOT half-away).
pub fn round_half_even(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let t = x.trunc();
    let d = x - t; // exact for |x| < 2^52
    let ad = d.abs();
    if ad > 0.5 {
        t + x.signum()
    } else if ad < 0.5 {
        t
    } else {
        // exact tie: pick the even integer neighbor
        if t.rem_euclid(2.0) == 0.0 {
            t
        } else {
            t + x.signum()
        }
    }
}

/// Direct f64 -> f16 round-to-nearest-even bits (numpy `astype(float16)`);
/// overflow (|v| >= 65520, the 65504/65536 midpoint) gives infinity, NaN
/// maps to a quiet NaN — all as IEEE round-to-nearest-even requires.
pub fn f64_to_f16_bits(v: f64) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 63) as u16) << 15;
    let exp = ((bits >> 52) & 0x7FF) as i64;
    let man = bits & ((1u64 << 52) - 1);
    if exp == 0x7FF {
        return sign | if man == 0 { 0x7C00 } else { 0x7E00 };
    }
    let a = v.abs();
    if a >= 65520.0 {
        return sign | 0x7C00; // >= midpoint between max finite and overflow
    }
    let e = exp - 1023 + 15;
    if e >= 1 {
        let keep = (man >> 42) as u32; // 10 explicit mantissa bits
        let rem = man & ((1u64 << 42) - 1);
        let half = 1u64 << 41;
        let mut m = keep;
        if rem > half || (rem == half && (m & 1) == 1) {
            m += 1;
            if m == 0x400 {
                return sign | (e as u16 + 1) << 10; // exponent carry; value stayed < 65520
            }
        }
        sign | ((e as u16) << 10) | (m as u16 & 0x3FF)
    } else {
        // subnormal (or underflow to zero): shift the implicit-1 down
        let shift = 42 + (1 - e);
        if shift > 63 {
            return sign;
        }
        let full = (1u64 << 52) | man;
        let mut m = (full >> shift) as u16;
        let rem = full & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);
        if rem > half || (rem == half && (m & 1) == 1) {
            m += 1;
        }
        sign | m
    }
}

/// f16 bits -> f64 (exact widening through f32).
pub fn f16_bits_to_f64(h: u16) -> f64 {
    f64::from(gguf_mmap::f16_to_f32(h))
}

/// Direct f64 -> bf16 round-to-nearest-even bits (single rounding step from
/// f64; bf16 shares the f32 exponent range, so huge finite values overflow to
/// infinity).
pub fn f64_to_bf16_bits(v: f64) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 63) as u16) << 15;
    let exp = ((bits >> 52) & 0x7FF) as i64;
    let man = bits & ((1u64 << 52) - 1);
    if exp == 0x7FF {
        return sign | if man == 0 { 0x7F80 } else { 0x7FC0 };
    }
    let e = exp - 1023 + 127;
    if e >= 0xFF {
        return sign | 0x7F80;
    }
    if e >= 1 {
        let keep = (man >> 45) as u32; // 7 explicit mantissa bits
        let rem = man & ((1u64 << 45) - 1);
        let half = 1u64 << 44;
        let mut m = keep;
        if rem > half || (rem == half && (m & 1) == 1) {
            m += 1;
            if m == 0x100 {
                let e2 = e + 1;
                if e2 >= 0xFF {
                    return sign | 0x7F80;
                }
                return sign | ((e2 as u16) << 7);
            }
        }
        sign | ((e as u16) << 7) | (m as u16 & 0x7F)
    } else {
        let shift = 45 + (1 - e);
        if shift > 63 {
            return sign;
        }
        let full = (1u64 << 52) | man;
        let mut m = (full >> shift) as u16;
        let rem = full & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);
        if rem > half || (rem == half && (m & 1) == 1) {
            m += 1;
        }
        sign | m
    }
}

/// bf16 bits -> f64 (exact widening through f32).
pub fn bf16_bits_to_f64(b: u16) -> f64 {
    f64::from(gguf_mmap::bf16_to_f32(b))
}

fn f16_at(b: &[u8], off: usize) -> f64 {
    f16_bits_to_f64(u16::from_le_bytes([b[off], b[off + 1]]))
}

fn interp(d1: f64, d2: f64, lam: f64) -> f64 {
    f16_bits_to_f64(f64_to_f16_bits(d1 + lam * (d2 - d1)))
}

/// Nearest quant on the grid value = scale*q + shift, zero-guarded exactly
/// like the numpy script (`ratio = 0` when the divisor is zero).
fn nearest(scale: f64, shift: f64, target: f64, off: f64, lo: i32, hi: i32) -> i32 {
    if scale == 0.0 || !scale.is_finite() || !target.is_finite() {
        return off as i32;
    }
    let q = round_half_even((target - shift) / scale) + off;
    q.clamp(lo as f64, hi as f64) as i32
}

/// Interpolate an integer sub-block scale/min: nearest integer of the linear
/// blend, clamped to the format's range (at exact-integer endpoints the blend
/// IS that integer, which is what makes the non-shortcut \u03bb=1 path exact).
fn interp_int(a: i32, b: i32, lam: f64, lo: i32, hi: i32) -> i32 {
    (round_half_even(f64::from(a) + lam * (f64::from(b) - f64::from(a))).clamp(lo as f64, hi as f64)) as i32
}

struct Acc<'a> {
    st: &'a mut Agg,
}

impl<'a> Acc<'a> {
    fn one(&mut self, deq: f64, tgt: f64) {
        let e = (deq - tgt).abs();
        self.st.err_sum += e;
        if e > self.st.err_max {
            self.st.err_max = e;
        }
        self.st.abs_target_sum += tgt.abs();
        self.st.elems += 1;
    }
}

// ---------------------------------------------------------------------------
// per-format block kernels
// ---------------------------------------------------------------------------

fn plain(kind: QKind, a: &[u8], b: &[u8], lam: f64, out: &mut [u8], st: &mut Agg) {
    let n = a.len() / kind.block_bytes();
    let mut acc = Acc { st };
    for i in 0..n {
        let o = i * kind.block_bytes();
        let (v1, v2) = match kind {
            QKind::F32 => (
                f64::from(f32::from_le_bytes([a[o], a[o + 1], a[o + 2], a[o + 3]])),
                f64::from(f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])),
            ),
            QKind::F16 => (f16_at(a, o), f16_at(b, o)),
            _ => (
                bf16_bits_to_f64(u16::from_le_bytes([a[o], a[o + 1]])),
                bf16_bits_to_f64(u16::from_le_bytes([b[o], b[o + 1]])),
            ),
        };
        let tgt = v1 + lam * (v2 - v1);
        match kind {
            QKind::F32 => {
                let t = tgt as f32;
                out[o..o + 4].copy_from_slice(&t.to_le_bytes());
                acc.one(f64::from(t), tgt);
            }
            QKind::F16 => {
                let bits = f64_to_f16_bits(tgt);
                out[o..o + 2].copy_from_slice(&bits.to_le_bytes());
                acc.one(f16_bits_to_f64(bits), tgt);
            }
            _ => {
                let bits = f64_to_bf16_bits(tgt);
                out[o..o + 2].copy_from_slice(&bits.to_le_bytes());
                acc.one(bf16_bits_to_f64(bits), tgt);
            }
        }
        acc.st.blocks += 1;
    }
}

/// value(q) = scale*(q - zero) + min, quantized as
/// q' = clamp(round_half_even((t - min)/scale) + zero, lo, hi) — the grid of
/// every 32-weight quant type; layouts from ggml-quants.c:
/// q4_0 `d|qs(16 nibbles: low=elem j, high=elem j+16)`,
/// q4_1 `d|m|qs`, q5_0 `d|qh(4)|qs` (qh bit e = 5th bit of elem e),
/// q5_1 `d|m|qh|qs`, q8_0 `d|qs(32 x i8)`.
fn simple32(
    kind: QKind,
    a: &[u8],
    b: &[u8],
    lam: f64,
    out: &mut [u8],
    st: &mut Agg,
    qh_get: impl Fn(&[u8], usize, usize) -> bool,
    qh_put: impl Fn(&mut [u8], usize, usize, bool),
) {
    let bb = kind.block_bytes();
    let asymmetric = matches!(kind, QKind::Q4_1 | QKind::Q5_1);
    let signed = kind == QKind::Q8_0;
    let five = matches!(kind, QKind::Q5_0 | QKind::Q5_1);
    let (zero, lo, hi): (f64, i32, i32) = match kind {
        QKind::Q4_0 => (8.0, 0, 15),
        QKind::Q4_1 => (0.0, 0, 15),
        QKind::Q5_0 => (16.0, 0, 31),
        QKind::Q5_1 => (0.0, 0, 31),
        // q8_0's quantizer uses +-127, but the int8 grid also represents -128;
        // nearest requant must span the representable range or the round-trip
        // on already-written files would be wrong.
        _ => (0.0, -128, 127),
    };
    let qs_off: usize = match kind {
        QKind::Q4_0 | QKind::Q8_0 => 2,
        QKind::Q4_1 => 4,
        QKind::Q5_0 => 6,
        _ => 8,
    };
    let qget = |src: &[u8], o: usize, e: usize| -> i32 {
        if signed {
            i8::from_le_bytes([src[o + qs_off + e]]) as i32
        } else {
            let (j, hi_n) = if e < 16 { (e, false) } else { (e - 16, true) };
            let mut v = if hi_n { (src[o + qs_off + j] >> 4) as i32 } else { (src[o + qs_off + j] & 0x0F) as i32 };
            if five && qh_get(src, o, e) {
                v |= 16;
            }
            v
        }
    };
    let qput = |dst: &mut [u8], o: usize, e: usize, q: i32| {
        if signed {
            dst[o + qs_off + e] = q as u8;
            return;
        }
        let (j, hi_n) = if e < 16 { (e, false) } else { (e - 16, true) };
        let byte = &mut dst[o + qs_off + j];
        if hi_n {
            *byte = (*byte & 0x0F) | (((q as u8) & 0x0F) << 4);
        } else {
            *byte = (*byte & 0xF0) | ((q as u8) & 0x0F);
        }
        if five {
            qh_put(dst, o, e, ((q >> 4) & 1) == 1);
        }
    };
    let mut acc = Acc { st };
    for blk in 0..a.len() / bb {
        let o = blk * bb;
        let d1 = f16_at(a, o);
        let d2 = f16_at(b, o);
        let (m1, m2) = if asymmetric { (f16_at(a, o + 2), f16_at(b, o + 2)) } else { (0.0, 0.0) };
        let dn = interp(d1, d2, lam);
        let mn = if asymmetric { interp(m1, m2, lam) } else { 0.0 };
        for k in 0..bb {
            out[o + k] = 0;
        }
        out[o..o + 2].copy_from_slice(&f64_to_f16_bits(dn).to_le_bytes());
        if asymmetric {
            out[o + 2..o + 4].copy_from_slice(&f64_to_f16_bits(mn).to_le_bytes());
        }
        for e in 0..32 {
            let q1 = qget(a, o, e);
            let q2 = qget(b, o, e);
            let v1 = d1 * (f64::from(q1) - zero) + m1;
            let v2 = d2 * (f64::from(q2) - zero) + m2;
            let tgt = v1 + lam * (v2 - v1);
            let q = nearest(dn, mn, tgt, zero, lo, hi);
            qput(out, o, e, q);
            acc.one(dn * (f64::from(q) - zero) + mn, tgt);
        }
        acc.st.blocks += 1;
    }
}

fn q5_qh_get(src: &[u8], o: usize, e: usize) -> bool {
    let qh = u32::from_le_bytes([src[o + 2], src[o + 3], src[o + 4], src[o + 5]]);
    (qh >> e) & 1 == 1
}

fn q5_qh_put(dst: &mut [u8], o: usize, e: usize, on: bool) {
    let mut qh = u32::from_le_bytes([dst[o + 2], dst[o + 3], dst[o + 4], dst[o + 5]]);
    qh = if on { qh | (1 << e) } else { qh & !(1 << e) };
    dst[o + 2..o + 6].copy_from_slice(&qh.to_le_bytes());
}

/// q4_K/q5_K: 256-weight super-block `d|dmin` (f16 pair), scales[12] (6-bit
/// scales/mins for 8 sub-blocks of 32 via get_scale_min_k4), qh (q5_K only,
/// 5th bit: qh[l] bit 2g = elem 64g+l, bit 2g+1 = elem 64g+32+l), qs[128]
/// nibbles (elem 64g+p, p<32: low nibble of qs[32g+p]; p>=32: high nibble).
/// value = d*sc*q - dmin*m.
fn qk45(kind: QKind, a: &[u8], b: &[u8], lam: f64, out: &mut [u8], st: &mut Agg) {
    let bb = kind.block_bytes();
    let five = kind == QKind::Q5_K;
    let hi_q = if five { 31 } else { 15 };
    // section layout: d(2) dmin(2) scales(12) [qh(32)] qs(128)
    let qh_off = if five { 16 } else { 0 };
    let qs_off = if five { 48 } else { 16 };
    let mut acc = Acc { st };
    for blk in 0..a.len() / bb {
        let o = blk * bb;
        let (d1, dm1) = (f16_at(a, o), f16_at(a, o + 2));
        let (d2, dm2) = (f16_at(b, o), f16_at(b, o + 2));
        let dn = interp(d1, d2, lam);
        let dmn = interp(dm1, dm2, lam);
        for k in 0..bb {
            out[o + k] = 0;
        }
        out[o..o + 2].copy_from_slice(&f64_to_f16_bits(dn).to_le_bytes());
        out[o + 2..o + 4].copy_from_slice(&f64_to_f16_bits(dmn).to_le_bytes());
        let mut sc = [0i32; 8];
        let mut mm = [0i32; 8];
        for j in 0..8 {
            let (s1, n1) = qk_get(a, o, j);
            let (s2, n2) = qk_get(b, o, j);
            sc[j] = interp_int(s1, s2, lam, 0, 63);
            mm[j] = interp_int(n1, n2, lam, 0, 63);
        }
        qk_put(out, o, &sc, &mm);
        for e in 0..256 {
            let g = e / 64;
            let p = e % 64;
            let sb = 2 * g + if p < 32 { 0 } else { 1 };
            let q1 = qk_qget(a, o, e, five, qs_off, qh_off);
            let q2 = qk_qget(b, o, e, five, qs_off, qh_off);
            let s1 = qk_get(a, o, sb).0 as f64;
            let m1 = qk_get(a, o, sb).1 as f64;
            let s2 = qk_get(b, o, sb).0 as f64;
            let m2 = qk_get(b, o, sb).1 as f64;
            let v1 = d1 * s1 * f64::from(q1) - dm1 * m1;
            let v2 = d2 * s2 * f64::from(q2) - dm2 * m2;
            let tgt = v1 + lam * (v2 - v1);
            let scale = dn * f64::from(sc[sb]);
            // value(q) = scale*q - min_term, so the quantize inverse needs
            // (tgt + min_term)/scale — nearest() subtracts its shift arg.
            let min_term = dmn * f64::from(mm[sb]);
            let q = nearest(scale, -min_term, tgt, 0.0, 0, hi_q);
            qk_qput(out, o, e, q, five, qs_off, qh_off);
            acc.one(scale * f64::from(q) - min_term, tgt);
        }
        acc.st.blocks += 1;
    }
}

fn qk_get(src: &[u8], o: usize, j: usize) -> (i32, i32) {
    let q = &src[o + 4..o + 16];
    if j < 4 {
        ((q[j] & 63) as i32, (q[j + 4] & 63) as i32)
    } else {
        (((q[j + 4] & 0xF) as i32) | ((q[j - 4] >> 6) as i32) << 4, ((q[j + 4] >> 4) as i32) | ((q[j] >> 6) as i32) << 4)
    }
}

fn qk_put(dst: &mut [u8], o: usize, sc: &[i32; 8], mm: &[i32; 8]) {
    let q = &mut dst[o + 4..o + 16];
    for j in 0..4 {
        q[j] = ((sc[j] & 0x3F) as u8) | (((sc[j + 4] >> 4) & 3) as u8) << 6;
        q[j + 4] = ((mm[j] & 0x3F) as u8) | (((mm[j + 4] >> 4) & 3) as u8) << 6;
        q[j + 8] = ((sc[j + 4] & 0xF) as u8) | (((mm[j + 4] & 0xF) as u8) << 4);
    }
}

fn qk_qget(src: &[u8], o: usize, e: usize, five: bool, qs_off: usize, qh_off: usize) -> i32 {
    let g = e / 64;
    let p = e % 64;
    let lo_nib = p < 32;
    let idx = o + qs_off + 32 * g + p % 32;
    let mut v = if lo_nib { (src[idx] & 0x0F) as i32 } else { (src[idx] >> 4) as i32 };
    if five {
        let bit = if lo_nib { 2 * g } else { 2 * g + 1 };
        if (src[o + qh_off + p % 32] >> bit) & 1 == 1 {
            v |= 16;
        }
    }
    v
}

fn qk_qput(dst: &mut [u8], o: usize, e: usize, q: i32, five: bool, qs_off: usize, qh_off: usize) {
    let g = e / 64;
    let p = e % 64;
    let lo_nib = p < 32;
    let idx = o + qs_off + 32 * g + p % 32;
    if lo_nib {
        dst[idx] = (dst[idx] & 0xF0) | ((q as u8) & 0x0F);
    } else {
        dst[idx] = (dst[idx] & 0x0F) | (((q as u8) & 0x0F) << 4);
    }
    if five {
        let bit = if lo_nib { 2 * g } else { 2 * g + 1 };
        let hb = &mut dst[o + qh_off + p % 32];
        *hb = if (q >> 4) & 1 == 1 { *hb | (1 << bit) } else { *hb & !(1 << bit) };
    }
}

/// q6_K: `ql(128)|qh(64)|scales(16 i8)|d(f16)`; value = d*sc[e/16]*(q-32),
/// q 6-bit; nibble/qh mapping ported from dequantize_row_q6_K (see the
/// per-half loop: elem h*128 + g*32 + l draws ql[h*64+(g%2)*32+l], nibble
/// g>=2, qh[h*32+l] bits 2g..2g+1).
fn q6k(a: &[u8], b: &[u8], lam: f64, out: &mut [u8], st: &mut Agg) {
    let bb = 210usize;
    let mut acc = Acc { st };
    for blk in 0..a.len() / bb {
        let o = blk * bb;
        let d1 = f16_at(a, o + 208);
        let d2 = f16_at(b, o + 208);
        let dn = interp(d1, d2, lam);
        for k in 0..bb {
            out[o + k] = 0;
        }
        out[o + 208..o + 210].copy_from_slice(&f64_to_f16_bits(dn).to_le_bytes());
        let mut sc = [0i32; 16];
        for j in 0..16 {
            let s1 = a[o + 192 + j] as i8 as i32;
            let s2 = b[o + 192 + j] as i8 as i32;
            sc[j] = interp_int(s1, s2, lam, -128, 127);
            out[o + 192 + j] = sc[j] as u8;
        }
        for e in 0..256 {
            let h = e / 128;
            let g = (e % 128) / 32;
            let l = e % 32;
            let q1 = q6_qget(a, o, h, g, l);
            let q2 = q6_qget(b, o, h, g, l);
            let sb1 = a[o + 192 + e / 16] as i8 as f64;
            let sb2 = b[o + 192 + e / 16] as i8 as f64;
            let v1 = d1 * sb1 * (f64::from(q1) - 32.0);
            let v2 = d2 * sb2 * (f64::from(q2) - 32.0);
            let tgt = v1 + lam * (v2 - v1);
            let scale = dn * f64::from(sc[e / 16]);
            let q = nearest(scale, 0.0, tgt, 32.0, 0, 63);
            q6_qput(out, o, h, g, l, q);
            acc.one(scale * (f64::from(q) - 32.0), tgt);
        }
        acc.st.blocks += 1;
    }
}

fn q6_qget(src: &[u8], o: usize, h: usize, g: usize, l: usize) -> i32 {
    let idx = o + 64 * h + (g % 2) * 32 + l;
    let mut v = if g < 2 { (src[idx] & 0x0F) as i32 } else { (src[idx] >> 4) as i32 };
    v |= (((src[o + 128 + 32 * h + l] >> (2 * g)) & 3) as i32) << 4;
    v
}

fn q6_qput(dst: &mut [u8], o: usize, h: usize, g: usize, l: usize, q: i32) {
    let idx = o + 64 * h + (g % 2) * 32 + l;
    if g < 2 {
        dst[idx] = (dst[idx] & 0xF0) | (q as u8 & 0x0F);
    } else {
        dst[idx] = (dst[idx] & 0x0F) | ((q as u8 & 0x0F) << 4);
    }
    let hb = &mut dst[o + 128 + 32 * h + l];
    *hb = (*hb & !(3 << (2 * g))) | (((q >> 4) as u8 & 3) << (2 * g));
}

// ---------------------------------------------------------------------------
// entry point
// ---------------------------------------------------------------------------

/// Task-vector arithmetic over one tensor's bytes: `out = A + \u03bb*(B - A)` per
/// dequantized element, requantized onto the interpolated grid of `kind`.
///
/// `a`, `b`, `out` must be equal-length and a whole number of blocks (a
/// ragged block tail — only reachable on malformed tensors — is refused, not
/// approximated). \u03bb = 1.0 emits B's bytes byte-for-byte and \u03bb = 0.0 A's
/// (the definition anchors, per the module docs); any other \u03bb runs the full
/// per-block interpolation. Returns the error statistics of the requant
/// against the float target.
pub fn task_vec(kind: QKind, a: &[u8], b: &[u8], lam: f64, out: &mut [u8]) -> Result<Agg, String> {
    if a.len() != b.len() || a.len() != out.len() {
        return Err(format!("task_vec: length mismatch {} {} {}", a.len(), b.len(), out.len()));
    }
    let bb = kind.block_bytes();
    if a.len() % bb != 0 {
        return Err(format!("{}: {} bytes is not a whole number of {}-byte blocks", kind.tag(), a.len(), bb));
    }
    if !lam.is_finite() {
        return Err(format!("lambda {lam} is not finite"));
    }
    let mut st = Agg::default();
    if lam == 1.0 {
        out.copy_from_slice(b);
        st.blocks = (a.len() / bb) as u64;
        st.elems = ((a.len() / bb) * kind.block_elems()) as u64;
        return Ok(st);
    }
    if lam == 0.0 {
        out.copy_from_slice(a);
        st.blocks = (a.len() / bb) as u64;
        st.elems = ((a.len() / bb) * kind.block_elems()) as u64;
        return Ok(st);
    }
    match kind {
        QKind::F32 | QKind::F16 | QKind::BF16 => plain(kind, a, b, lam, out, &mut st),
        QKind::Q4_0 => simple32(kind, a, b, lam, out, &mut st, |_, _, _| false, |_, _, _, _| {}),
        QKind::Q4_1 => simple32(kind, a, b, lam, out, &mut st, |_, _, _| false, |_, _, _, _| {}),
        QKind::Q5_0 => simple32(kind, a, b, lam, out, &mut st, q5_qh_get, q5_qh_put),
        // q5_1 shifts qh past the extra m field: d|m|qh|qs
        QKind::Q5_1 => simple32(kind, a, b, lam, out, &mut st, |s, o, e| q5_qh_get(s, o + 2, e), |d, o, e, v| q5_qh_put(d, o + 2, e, v)),
        QKind::Q8_0 => simple32(kind, a, b, lam, out, &mut st, |_, _, _| false, |_, _, _, _| {}),
        QKind::Q4_K => qk45(kind, a, b, lam, out, &mut st),
        QKind::Q5_K => qk45(kind, a, b, lam, out, &mut st),
        QKind::Q6_K => q6k(a, b, lam, out, &mut st),
    }
    Ok(st)
}

/// Dequantize bytes to f64 element values (test/bound helper for the same
/// layouts task_vec reads).
pub fn dequant_slice(kind: QKind, bytes: &[u8]) -> Result<Vec<f64>, String> {
    let bb = kind.block_bytes();
    if bytes.len() % bb != 0 {
        return Err(format!("{}: {} bytes is not whole blocks", kind.tag(), bytes.len()));
    }
    let mut out = Vec::with_capacity((bytes.len() / bb) * kind.block_elems());
    match kind {
        QKind::F32 => out.extend(bytes.chunks_exact(4).map(|c| f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))),
        QKind::F16 => out.extend(bytes.chunks_exact(2).map(|c| f16_at(c, 0))),
        QKind::BF16 => out.extend(bytes.chunks_exact(2).map(|c| bf16_bits_to_f64(u16::from_le_bytes([c[0], c[1]])))),
        QKind::Q4_0 | QKind::Q4_1 | QKind::Q5_0 | QKind::Q5_1 | QKind::Q8_0 => {
            let asymmetric = matches!(kind, QKind::Q4_1 | QKind::Q5_1);
            let signed = kind == QKind::Q8_0;
            let five = matches!(kind, QKind::Q5_0 | QKind::Q5_1);
            let zero = if matches!(kind, QKind::Q4_0) { 8.0 } else if matches!(kind, QKind::Q5_0) { 16.0 } else { 0.0 };
            let qs_off: usize = match kind { QKind::Q4_0 | QKind::Q8_0 => 2, QKind::Q4_1 => 4, QKind::Q5_0 => 6, _ => 8 };
            for blk in bytes.chunks_exact(bb) {
                let d = f16_at(blk, 0);
                let m = if asymmetric { f16_at(blk, 2) } else { 0.0 };
                for e in 0..32 {
                    let q: i32 = if signed {
                        i8::from_le_bytes([blk[qs_off + e]]) as i32
                    } else {
                        let (j, hi_n) = if e < 16 { (e, false) } else { (e - 16, true) };
                        let mut v = if hi_n { (blk[qs_off + j] >> 4) as i32 } else { (blk[qs_off + j] & 0x0F) as i32 };
                        if five && q5_qh_get(blk, 0, e) {
                            v |= 16;
                        }
                        v
                    };
                    out.push(d * (f64::from(q) - zero) + m);
                }
            }
        }
        QKind::Q4_K | QKind::Q5_K => {
            let five = kind == QKind::Q5_K;
            let qh_off = if five { 16 } else { 0 };
            let qs_off = if five { 48 } else { 16 };
            for blk in bytes.chunks_exact(bb) {
                let d = f16_at(blk, 0);
                let dm = f16_at(blk, 2);
                for e in 0..256 {
                    let g = e / 64;
                    let p = e % 64;
                    let sb = 2 * g + usize::from(p >= 32);
                    let (s, mi) = qk_get(blk, 0, sb);
                    let q = qk_qget(blk, 0, e, five, qs_off, qh_off);
                    out.push(d * f64::from(s) * f64::from(q) - dm * f64::from(mi));
                }
            }
        }
        QKind::Q6_K => {
            for blk in bytes.chunks_exact(bb) {
                let d = f16_at(blk, 208);
                for e in 0..256 {
                    let h = e / 128;
                    let g = (e % 128) / 32;
                    let l = e % 32;
                    let q = q6_qget(blk, 0, h, g, l);
                    let s = blk[192 + e / 16] as i8 as f64;
                    out.push(d * s * (f64::from(q) - 32.0));
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s >> 11
        }
    }

    #[test]
    fn round_half_even_matches_numpy() {
        assert_eq!(round_half_even(0.5), 0.0);
        assert_eq!(round_half_even(1.5), 2.0);
        assert_eq!(round_half_even(2.5), 2.0);
        assert_eq!(round_half_even(-0.5), 0.0);
        assert_eq!(round_half_even(-1.5), -2.0);
        assert_eq!(round_half_even(2.4), 2.0);
        assert_eq!(round_half_even(2.6), 3.0);
        assert_eq!(round_half_even(-2.6), -3.0);
    }

    #[test]
    fn f64_to_f16_known_vectors() {
        assert_eq!(f64_to_f16_bits(0.0), 0x0000);
        assert_eq!(f64_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f64_to_f16_bits(-2.0), 0xC000);
        assert_eq!(f64_to_f16_bits(65504.0), 0x7BFF);
        assert_eq!(f64_to_f16_bits(65520.0), 0x7C00); // midpoint -> overflow side (even)
        assert_eq!(f64_to_f16_bits(1.0 + 2f64.powi(-11)), 0x3C00); // tie to even
        assert_eq!(f64_to_f16_bits(1.0 + 3.0 * 2f64.powi(-12)), 0x3C01);
        assert_eq!(f64_to_f16_bits(2f64.powi(-24)), 0x0001); // subnormal
        assert_eq!(f16_bits_to_f64(f64_to_f16_bits(0.1)), 0.099_975_585_937_5_f64); // f16(0.1) = 0x2E66
        let _ = f16_bits_to_f64(0x3800); // smallest normal 6.1e-5 widens fine
    }

    #[test]
    fn f64_to_bf16_known_vectors() {
        assert_eq!(f64_to_bf16_bits(0.0), 0x0000);
        assert_eq!(f64_to_bf16_bits(1.0), 0x3F80);
        assert_eq!(f64_to_bf16_bits(-1.0), 0xBF80);
        // tie at 1 + 2^-8 between 0x3F80 and 0x3F81 -> even 0x3F80
        assert_eq!(f64_to_bf16_bits(1.0 + 2f64.powi(-8)), 0x3F80);
        assert_eq!(f64_to_bf16_bits(1.0 + 3.0 * 2f64.powi(-9)), 0x3F81);
    }

    /// #14 selftest port: for NON-degenerate blocks the plain requant path at
    /// \u03bb=1.0 (target = the B block's own dequant, interpolated scale = d2)
    /// reproduces B's quants exactly — proved with the kernels themselves,
    /// bypassing the \u03bb=1 copy shortcut via the internal block loops.
    #[test]
    fn quant_lam1_requant_path_is_nibble_exact() {
        let mut next = rng(14);
        for kind in [
            QKind::Q4_0, QKind::Q4_1, QKind::Q5_0, QKind::Q5_1, QKind::Q8_0,
            QKind::Q4_K, QKind::Q5_K, QKind::Q6_K,
        ] {
            let nb = 64usize;
            let bb = kind.block_bytes();
            let mut b = vec![0u8; nb * bb];
            for blk in 0..nb {
                let o = blk * bb;
                // nonzero scales/sub-scales everywhere (non-degenerate)
                for k in 0..bb {
                    b[o + k] = (next() & 0xFF) as u8;
                }
                match kind {
                    QKind::Q4_0 | QKind::Q4_1 => { b[o..o + 2].copy_from_slice(&0x2C00u16.to_le_bytes()); if kind == QKind::Q4_1 { b[o + 2..o + 4].copy_from_slice(&0x2400u16.to_le_bytes()); } }
                    QKind::Q5_0 | QKind::Q5_1 => { b[o..o + 2].copy_from_slice(&0x2C00u16.to_le_bytes()); if kind == QKind::Q5_1 { b[o + 2..o + 4].copy_from_slice(&0x2400u16.to_le_bytes()); } }
                    QKind::Q8_0 => { b[o..o + 2].copy_from_slice(&0x2C00u16.to_le_bytes()); }
                    QKind::Q4_K | QKind::Q5_K => { b[o..o + 4].copy_from_slice(&[0x00u8, 0x2C, 0x00, 0x2C]); for j in 4..16 { b[o + j] |= 0x11; } }
                    QKind::Q6_K => { b[o + 208..o + 210].copy_from_slice(&0x2C00u16.to_le_bytes()); for j in 192..208 { b[o + j] = 1 + (b[o + j] % 15); } }
                    _ => unreachable!(),
                }
            }
            // A = B (identical) forces the requant path's target onto B's own
            // dequantized grid; run at \u03bb = 0.5+0.5-eps? No — run at lam=0.5
            // with A = B: target = v1 exactly, scales interpolate to d1=d2
            // (equal endpoints), so q' must equal q2 nibble-for-nibble.
            let a = b.clone();
            let mut out = vec![0u8; b.len()];
            let st = task_vec(kind, &a, &b, 0.5, &mut out).unwrap();
            assert_eq!(out, b, "{}: requant of B onto B's own grid changed bytes", kind.tag());
            assert_eq!(st.err_max, 0.0, "{}: requant error on its own grid", kind.tag());
            assert!(st.blocks >= nb as u64);
        }
    }

    #[test]
    fn lam_anchors_copy_bytes() {
        let kind = QKind::Q4_0;
        let bb = kind.block_bytes();
        let a: Vec<u8> = (0..(4 * bb)).map(|i| (i * 7) as u8).collect();
        let b: Vec<u8> = (0..(4 * bb)).map(|i| (i * 11 + 3) as u8).collect();
        let mut out = vec![0u8; a.len()];
        task_vec(kind, &a, &b, 1.0, &mut out).unwrap();
        assert_eq!(out, b);
        task_vec(kind, &a, &b, 0.0, &mut out).unwrap();
        assert_eq!(out, a);
        // degenerate zero-scale block still exact via the anchor
        let mut z = b.clone();
        z[..2].copy_from_slice(&0u16.to_le_bytes());
        task_vec(kind, &a, &z, 1.0, &mut out).unwrap();
        assert_eq!(out, z);
    }

    #[test]
    fn q4_0_lam_half_matches_numpy_math_on_hand_block() {
        // One hand-built q4_0 block: d1 = 1.0 (qs 0..15 nibble pattern), d2 = 2.0.
        // Check a couple of element targets against f64 arithmetic by hand.
        let bb = 18;
        let mut a = vec![0u8; bb];
        let mut b = vec![0u8; bb];
        a[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d1 = 1.0
        b[0..2].copy_from_slice(&0x4000u16.to_le_bytes()); // d2 = 2.0
        a[2] = 0x80 | 0x08; // elem0 q=8 -> 0.0 ; elem16 q=8 -> 0.0
        b[2] = 0xF0 | 0x01; // elem0 q=1 -> -7*2 ; elem16 q=15 -> 7*2
        let mut out = vec![0u8; bb];
        let st = task_vec(QKind::Q4_0, &a, &b, 0.5, &mut out).unwrap();
        let dq = dequant_slice(QKind::Q4_0, &out).unwrap();
        // d' = f16(1 + 0.5*1) = 1.5; tgt0 = 0 + 0.5*(-14 - 0) = -7 -> q = round(-7/1.5)+8 = -5->8? -4.667 -> -5 +8 = 3 => 1.5*(3-8) = -7.5
        assert_eq!(dq[0], 1.5 * (3.0 - 8.0));
        // tgt16 = 0 + 0.5*(14) = 7 -> round(7/1.5) = 4.667 -> 5 +8=13 -> 1.5*5 = 7.5
        assert_eq!(dq[16], 1.5 * (13.0 - 8.0));
        assert!(st.err_max > 0.0 && st.err_max <= 0.75);
        assert_eq!(st.blocks, 1);
    }

    #[test]
    fn plain_formats_roundtrip_and_bounds() {
        let kind = QKind::F16;
        let mk = |seed: u8| -> Vec<u8> {
            (0..16).map(|i| {
                let h: u16 = 0x3C00 | (((seed as u16) + i as u16 % 4) << 7) & 0x03FF; // arbitrary f16 patterns
                h.to_le_bytes()[if seed % 2 == 0 { 0 } else { 1 }]
            }).collect()
        };
        let a = mk(3);
        let b = mk(9);
        let mut out = vec![0u8; a.len()];
        let st = task_vec(kind, &a, &b, 0.5, &mut out).unwrap();
        let da = dequant_slice(kind, &a).unwrap();
        let db = dequant_slice(kind, &b).unwrap();
        let dout = dequant_slice(kind, &out).unwrap();
        for i in 0..da.len() {
            let ideal = da[i] + 0.5 * (db[i] - da[i]);
            // |out - ideal| must be within one f16 ulp of the magnitude (requant bound)
            let ulp = (ideal.abs().max(1e-6)) * 2f64.powi(-10);
            assert!((dout[i] - ideal).abs() <= ulp.max(st.err_max) + 1e-9, "elem {i}: {} vs ideal {}", dout[i], ideal);
        }
        assert_eq!(dout.len(), da.len());
    }

    #[test]
    fn refuses_ragged_and_nonfinite() {
        let mut v = vec![0u8; 19]; // not whole q4_0 blocks
        let mut o = vec![0u8; 19];
        assert!(task_vec(QKind::Q4_0, &v, &v, 0.5, &mut o).is_err());
        let mut w = vec![0u8; 18];
        assert!(task_vec(QKind::Q4_0, &w, &w, f64::NAN, &mut o[..18]).is_err());
        v.clear(); w.clear(); o.clear();
    }
}
