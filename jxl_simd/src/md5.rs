// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! Fast single-buffer and multi-buffer SIMD MD5 implementation.
//!
//! - Single-buffer [`compute`]: zero-allocation streaming padding with a
//!   hand-scheduled `x86_64` `NoLEA + GOpt` compression core (ported from the
//!   public-domain / CC0 `animetosho/md5-optimisation` schedule) and an
//!   optimized portable fallback using early-add reassociation and `GOpt`
//!   disjoint-mask addition.
//! - Multi-buffer [`compute_many`]: dynamically dispatched via [`simd_function!`]
//!   across AVX-512 (16 lanes), AVX2 (8 lanes), SSE4.2 / NEON / WASM128 (4 lanes),
//!   and Scalar (1 lane), combining `minio/md5-simd`-style lane-parallel hashing
//!   with 2x interleaved dual-batch scheduling and SIMD square transposes.

use crate::{F32SimdVec, I32SimdVec, SimdDescriptor, U32SimdVec, shl, shr, simd_function};

const IV: [u32; 4] = [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];

const K: [u32; 64] = [
    0xd76a_a478,
    0xe8c7_b756,
    0x2420_70db,
    0xc1bd_ceee,
    0xf57c_0faf,
    0x4787_c62a,
    0xa830_4613,
    0xfd46_9501,
    0x6980_98d8,
    0x8b44_f7af,
    0xffff_5bb1,
    0x895c_d7be,
    0x6b90_1122,
    0xfd98_7193,
    0xa679_438e,
    0x49b4_0821,
    0xf61e_2562,
    0xc040_b340,
    0x265e_5a51,
    0xe9b6_c7aa,
    0xd62f_105d,
    0x0244_1453,
    0xd8a1_e681,
    0xe7d3_fbc8,
    0x21e1_cde6,
    0xc337_07d6,
    0xf4d5_0d87,
    0x455a_14ed,
    0xa9e3_e905,
    0xfcef_a3f8,
    0x676f_02d9,
    0x8d2a_4c8a,
    0xfffa_3942,
    0x8771_f681,
    0x6d9d_6122,
    0xfde5_380c,
    0xa4be_ea44,
    0x4bde_cfa9,
    0xf6bb_4b60,
    0xbebf_bc70,
    0x289b_7ec6,
    0xeaa1_27fa,
    0xd4ef_3085,
    0x0488_1d05,
    0xd9d4_d039,
    0xe6db_99e5,
    0x1fa2_7cf8,
    0xc4ac_5665,
    0xf429_2244,
    0x432a_ff97,
    0xab94_23a7,
    0xfc93_a039,
    0x655b_59c3,
    0x8f0c_cc92,
    0xffef_f47d,
    0x8584_5dd1,
    0x6fa8_7e4f,
    0xfe2c_e6e0,
    0xa301_4314,
    0x4e08_11a1,
    0xf753_7e82,
    0xbd3a_f235,
    0x2ad7_d2bb,
    0xeb86_d391,
];

const MAX_LANES: usize = 16;

#[inline(always)]
fn finalize_state(state: [u32; 4]) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&state[0].to_le_bytes());
    out[4..8].copy_from_slice(&state[1].to_le_bytes());
    out[8..12].copy_from_slice(&state[2].to_le_bytes());
    out[12..16].copy_from_slice(&state[3].to_le_bytes());
    out
}

/// Portable safe Rust single-block MD5 compression using early-add
/// reassociation and `GOpt` disjoint-mask addition `(c & !d) + (b & d)`.
#[cfg_attr(target_arch = "x86_64", allow(dead_code))]
#[inline(always)]
pub(crate) fn compress_block_portable(state: &mut [u32; 4], block: &[u8; 64]) {
    let m: [u32; 16] = std::array::from_fn(|i| {
        let o = i * 4;
        u32::from_le_bytes([block[o], block[o + 1], block[o + 2], block[o + 3]])
    });
    let [mut a, mut b, mut c, mut d] = *state;

    macro_rules! rf {
        ($a:ident, $b:ident, $c:ident, $d:ident, $i:expr, $k:expr, $s:expr) => {
            let pre = $a.wrapping_add(K[$k]).wrapping_add(m[$i]);
            $a = pre
                .wrapping_add($d ^ ($b & ($c ^ $d)))
                .rotate_left($s)
                .wrapping_add($b);
        };
    }
    macro_rules! rg {
        ($a:ident, $b:ident, $c:ident, $d:ident, $i:expr, $k:expr, $s:expr) => {
            let pre = $a
                .wrapping_add(K[$k])
                .wrapping_add(m[$i])
                .wrapping_add($c & !$d);
            $a = pre
                .wrapping_add($b & $d)
                .rotate_left($s)
                .wrapping_add($b);
        };
    }
    macro_rules! rh {
        ($a:ident, $b:ident, $c:ident, $d:ident, $i:expr, $k:expr, $s:expr) => {
            let pre = $a.wrapping_add(K[$k]).wrapping_add(m[$i]);
            $a = pre
                .wrapping_add(($c ^ $d) ^ $b)
                .rotate_left($s)
                .wrapping_add($b);
        };
    }
    macro_rules! ri {
        ($a:ident, $b:ident, $c:ident, $d:ident, $i:expr, $k:expr, $s:expr) => {
            let pre = $a.wrapping_add(K[$k]).wrapping_add(m[$i]);
            $a = pre
                .wrapping_add($c ^ ($b | !$d))
                .rotate_left($s)
                .wrapping_add($b);
        };
    }

    rf!(a, b, c, d, 0, 0, 7);
    rf!(d, a, b, c, 1, 1, 12);
    rf!(c, d, a, b, 2, 2, 17);
    rf!(b, c, d, a, 3, 3, 22);
    rf!(a, b, c, d, 4, 4, 7);
    rf!(d, a, b, c, 5, 5, 12);
    rf!(c, d, a, b, 6, 6, 17);
    rf!(b, c, d, a, 7, 7, 22);
    rf!(a, b, c, d, 8, 8, 7);
    rf!(d, a, b, c, 9, 9, 12);
    rf!(c, d, a, b, 10, 10, 17);
    rf!(b, c, d, a, 11, 11, 22);
    rf!(a, b, c, d, 12, 12, 7);
    rf!(d, a, b, c, 13, 13, 12);
    rf!(c, d, a, b, 14, 14, 17);
    rf!(b, c, d, a, 15, 15, 22);

    rg!(a, b, c, d, 1, 16, 5);
    rg!(d, a, b, c, 6, 17, 9);
    rg!(c, d, a, b, 11, 18, 14);
    rg!(b, c, d, a, 0, 19, 20);
    rg!(a, b, c, d, 5, 20, 5);
    rg!(d, a, b, c, 10, 21, 9);
    rg!(c, d, a, b, 15, 22, 14);
    rg!(b, c, d, a, 4, 23, 20);
    rg!(a, b, c, d, 9, 24, 5);
    rg!(d, a, b, c, 14, 25, 9);
    rg!(c, d, a, b, 3, 26, 14);
    rg!(b, c, d, a, 8, 27, 20);
    rg!(a, b, c, d, 13, 28, 5);
    rg!(d, a, b, c, 2, 29, 9);
    rg!(c, d, a, b, 7, 30, 14);
    rg!(b, c, d, a, 12, 31, 20);

    rh!(a, b, c, d, 5, 32, 4);
    rh!(d, a, b, c, 8, 33, 11);
    rh!(c, d, a, b, 11, 34, 16);
    rh!(b, c, d, a, 14, 35, 23);
    rh!(a, b, c, d, 1, 36, 4);
    rh!(d, a, b, c, 4, 37, 11);
    rh!(c, d, a, b, 7, 38, 16);
    rh!(b, c, d, a, 10, 39, 23);
    rh!(a, b, c, d, 13, 40, 4);
    rh!(d, a, b, c, 0, 41, 11);
    rh!(c, d, a, b, 3, 42, 16);
    rh!(b, c, d, a, 6, 43, 23);
    rh!(a, b, c, d, 9, 44, 4);
    rh!(d, a, b, c, 12, 45, 11);
    rh!(c, d, a, b, 15, 46, 16);
    rh!(b, c, d, a, 2, 47, 23);

    ri!(a, b, c, d, 0, 48, 6);
    ri!(d, a, b, c, 7, 49, 10);
    ri!(c, d, a, b, 14, 50, 15);
    ri!(b, c, d, a, 5, 51, 21);
    ri!(a, b, c, d, 12, 52, 6);
    ri!(d, a, b, c, 3, 53, 10);
    ri!(c, d, a, b, 10, 54, 15);
    ri!(b, c, d, a, 1, 55, 21);
    ri!(a, b, c, d, 8, 56, 6);
    ri!(d, a, b, c, 15, 57, 10);
    ri!(c, d, a, b, 6, 58, 15);
    ri!(b, c, d, a, 13, 59, 21);
    ri!(a, b, c, d, 4, 60, 6);
    ri!(d, a, b, c, 11, 61, 10);
    ri!(c, d, a, b, 2, 62, 15);
    ri!(b, c, d, a, 9, 63, 21);

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
}

/// Hand-scheduled x86_64 single-block MD5 compression using the public-domain
/// `NoLEA + GOpt` schedule (1-round-ahead message preload, disjoint-mask
/// G-round addition, and integer-ALU `add` chains instead of 3-operand `lea`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn compress_block_x86_64(state: &mut [u32; 4], block: &[u8; 64]) {
    let [mut a, mut b, mut c, mut d] = *state;
    let initial = *state;
    let m = block.as_ptr();
    let t1: u32;
    let t2: u32;

    // SAFETY: `m` points to a valid 64-byte slice (`block: &[u8; 64]`), all
    // memory accesses are unaligned 32-bit reads at fixed offsets in `0..64`
    // (little-endian on x86_64), and `options(nostack, readonly)` holds.
    unsafe {
        std::arch::asm!(
            "add {a:e}, dword ptr [{m}]",
            "mov {t1:e}, {d:e}",
            // Round 1 (F)
            "xor {t1:e}, {c:e}\nadd {a:e}, -680876936\nand {t1:e}, {b:e}\nxor {t1:e}, {d:e}\nadd {d:e}, dword ptr [{m} + 4]\nadd {a:e}, {t1:e}\nrol {a:e}, 7\nmov {t1:e}, {c:e}\nadd {a:e}, {b:e}",
            "xor {t1:e}, {b:e}\nadd {d:e}, -389564586\nand {t1:e}, {a:e}\nxor {t1:e}, {c:e}\nadd {c:e}, dword ptr [{m} + 8]\nadd {d:e}, {t1:e}\nrol {d:e}, 12\nmov {t1:e}, {b:e}\nadd {d:e}, {a:e}",
            "xor {t1:e}, {a:e}\nadd {c:e}, 606105819\nand {t1:e}, {d:e}\nxor {t1:e}, {b:e}\nadd {b:e}, dword ptr [{m} + 12]\nadd {c:e}, {t1:e}\nrol {c:e}, 17\nmov {t1:e}, {a:e}\nadd {c:e}, {d:e}",
            "xor {t1:e}, {d:e}\nadd {b:e}, -1044525330\nand {t1:e}, {c:e}\nxor {t1:e}, {a:e}\nadd {a:e}, dword ptr [{m} + 16]\nadd {b:e}, {t1:e}\nrol {b:e}, 22\nmov {t1:e}, {d:e}\nadd {b:e}, {c:e}",
            "xor {t1:e}, {c:e}\nadd {a:e}, -176418897\nand {t1:e}, {b:e}\nxor {t1:e}, {d:e}\nadd {d:e}, dword ptr [{m} + 20]\nadd {a:e}, {t1:e}\nrol {a:e}, 7\nmov {t1:e}, {c:e}\nadd {a:e}, {b:e}",
            "xor {t1:e}, {b:e}\nadd {d:e}, 1200080426\nand {t1:e}, {a:e}\nxor {t1:e}, {c:e}\nadd {c:e}, dword ptr [{m} + 24]\nadd {d:e}, {t1:e}\nrol {d:e}, 12\nmov {t1:e}, {b:e}\nadd {d:e}, {a:e}",
            "xor {t1:e}, {a:e}\nadd {c:e}, -1473231341\nand {t1:e}, {d:e}\nxor {t1:e}, {b:e}\nadd {b:e}, dword ptr [{m} + 28]\nadd {c:e}, {t1:e}\nrol {c:e}, 17\nmov {t1:e}, {a:e}\nadd {c:e}, {d:e}",
            "xor {t1:e}, {d:e}\nadd {b:e}, -45705983\nand {t1:e}, {c:e}\nxor {t1:e}, {a:e}\nadd {a:e}, dword ptr [{m} + 32]\nadd {b:e}, {t1:e}\nrol {b:e}, 22\nmov {t1:e}, {d:e}\nadd {b:e}, {c:e}",
            "xor {t1:e}, {c:e}\nadd {a:e}, 1770035416\nand {t1:e}, {b:e}\nxor {t1:e}, {d:e}\nadd {d:e}, dword ptr [{m} + 36]\nadd {a:e}, {t1:e}\nrol {a:e}, 7\nmov {t1:e}, {c:e}\nadd {a:e}, {b:e}",
            "xor {t1:e}, {b:e}\nadd {d:e}, -1958414417\nand {t1:e}, {a:e}\nxor {t1:e}, {c:e}\nadd {c:e}, dword ptr [{m} + 40]\nadd {d:e}, {t1:e}\nrol {d:e}, 12\nmov {t1:e}, {b:e}\nadd {d:e}, {a:e}",
            "xor {t1:e}, {a:e}\nadd {c:e}, -42063\nand {t1:e}, {d:e}\nxor {t1:e}, {b:e}\nadd {b:e}, dword ptr [{m} + 44]\nadd {c:e}, {t1:e}\nrol {c:e}, 17\nmov {t1:e}, {a:e}\nadd {c:e}, {d:e}",
            "xor {t1:e}, {d:e}\nadd {b:e}, -1990404162\nand {t1:e}, {c:e}\nxor {t1:e}, {a:e}\nadd {a:e}, dword ptr [{m} + 48]\nadd {b:e}, {t1:e}\nrol {b:e}, 22\nmov {t1:e}, {d:e}\nadd {b:e}, {c:e}",
            "xor {t1:e}, {c:e}\nadd {a:e}, 1804603682\nand {t1:e}, {b:e}\nxor {t1:e}, {d:e}\nadd {d:e}, dword ptr [{m} + 52]\nadd {a:e}, {t1:e}\nrol {a:e}, 7\nmov {t1:e}, {c:e}\nadd {a:e}, {b:e}",
            "xor {t1:e}, {b:e}\nadd {d:e}, -40341101\nand {t1:e}, {a:e}\nxor {t1:e}, {c:e}\nadd {c:e}, dword ptr [{m} + 56]\nadd {d:e}, {t1:e}\nrol {d:e}, 12\nmov {t1:e}, {b:e}\nadd {d:e}, {a:e}",
            "xor {t1:e}, {a:e}\nadd {c:e}, -1502002290\nand {t1:e}, {d:e}\nxor {t1:e}, {b:e}\nadd {b:e}, dword ptr [{m} + 60]\nadd {c:e}, {t1:e}\nrol {c:e}, 17\nmov {t1:e}, {a:e}\nadd {c:e}, {d:e}",
            "xor {t1:e}, {d:e}\nadd {b:e}, 1236535329\nand {t1:e}, {c:e}\nxor {t1:e}, {a:e}\nadd {a:e}, dword ptr [{m} + 4]\nadd {b:e}, {t1:e}\nrol {b:e}, 22\nmov {t1:e}, {d:e}\nadd {b:e}, {c:e}",
            // Round 2 (G) with GOpt disjoint-mask addition
            "not {t1:e}\nadd {a:e}, -165796510\nand {t1:e}, {c:e}\nmov {t2:e}, {d:e}\nadd {d:e}, dword ptr [{m} + 24]\nadd {a:e}, {t1:e}\nand {t2:e}, {b:e}\nadd {a:e}, {t2:e}\nrol {a:e}, 5\nmov {t1:e}, {c:e}\nadd {a:e}, {b:e}",
            "not {t1:e}\nadd {d:e}, -1069501632\nand {t1:e}, {b:e}\nmov {t2:e}, {c:e}\nadd {c:e}, dword ptr [{m} + 44]\nadd {d:e}, {t1:e}\nand {t2:e}, {a:e}\nadd {d:e}, {t2:e}\nrol {d:e}, 9\nmov {t1:e}, {b:e}\nadd {d:e}, {a:e}",
            "not {t1:e}\nadd {c:e}, 643717713\nand {t1:e}, {a:e}\nmov {t2:e}, {b:e}\nadd {b:e}, dword ptr [{m}]\nadd {c:e}, {t1:e}\nand {t2:e}, {d:e}\nadd {c:e}, {t2:e}\nrol {c:e}, 14\nmov {t1:e}, {a:e}\nadd {c:e}, {d:e}",
            "not {t1:e}\nadd {b:e}, -373897302\nand {t1:e}, {d:e}\nmov {t2:e}, {a:e}\nadd {a:e}, dword ptr [{m} + 20]\nadd {b:e}, {t1:e}\nand {t2:e}, {c:e}\nadd {b:e}, {t2:e}\nrol {b:e}, 20\nmov {t1:e}, {d:e}\nadd {b:e}, {c:e}",
            "not {t1:e}\nadd {a:e}, -701558691\nand {t1:e}, {c:e}\nmov {t2:e}, {d:e}\nadd {d:e}, dword ptr [{m} + 40]\nadd {a:e}, {t1:e}\nand {t2:e}, {b:e}\nadd {a:e}, {t2:e}\nrol {a:e}, 5\nmov {t1:e}, {c:e}\nadd {a:e}, {b:e}",
            "not {t1:e}\nadd {d:e}, 38016083\nand {t1:e}, {b:e}\nmov {t2:e}, {c:e}\nadd {c:e}, dword ptr [{m} + 60]\nadd {d:e}, {t1:e}\nand {t2:e}, {a:e}\nadd {d:e}, {t2:e}\nrol {d:e}, 9\nmov {t1:e}, {b:e}\nadd {d:e}, {a:e}",
            "not {t1:e}\nadd {c:e}, -660478335\nand {t1:e}, {a:e}\nmov {t2:e}, {b:e}\nadd {b:e}, dword ptr [{m} + 16]\nadd {c:e}, {t1:e}\nand {t2:e}, {d:e}\nadd {c:e}, {t2:e}\nrol {c:e}, 14\nmov {t1:e}, {a:e}\nadd {c:e}, {d:e}",
            "not {t1:e}\nadd {b:e}, -405537848\nand {t1:e}, {d:e}\nmov {t2:e}, {a:e}\nadd {a:e}, dword ptr [{m} + 36]\nadd {b:e}, {t1:e}\nand {t2:e}, {c:e}\nadd {b:e}, {t2:e}\nrol {b:e}, 20\nmov {t1:e}, {d:e}\nadd {b:e}, {c:e}",
            "not {t1:e}\nadd {a:e}, 568446438\nand {t1:e}, {c:e}\nmov {t2:e}, {d:e}\nadd {d:e}, dword ptr [{m} + 56]\nadd {a:e}, {t1:e}\nand {t2:e}, {b:e}\nadd {a:e}, {t2:e}\nrol {a:e}, 5\nmov {t1:e}, {c:e}\nadd {a:e}, {b:e}",
            "not {t1:e}\nadd {d:e}, -1019803690\nand {t1:e}, {b:e}\nmov {t2:e}, {c:e}\nadd {c:e}, dword ptr [{m} + 12]\nadd {d:e}, {t1:e}\nand {t2:e}, {a:e}\nadd {d:e}, {t2:e}\nrol {d:e}, 9\nmov {t1:e}, {b:e}\nadd {d:e}, {a:e}",
            "not {t1:e}\nadd {c:e}, -187363961\nand {t1:e}, {a:e}\nmov {t2:e}, {b:e}\nadd {b:e}, dword ptr [{m} + 32]\nadd {c:e}, {t1:e}\nand {t2:e}, {d:e}\nadd {c:e}, {t2:e}\nrol {c:e}, 14\nmov {t1:e}, {a:e}\nadd {c:e}, {d:e}",
            "not {t1:e}\nadd {b:e}, 1163531501\nand {t1:e}, {d:e}\nmov {t2:e}, {a:e}\nadd {a:e}, dword ptr [{m} + 52]\nadd {b:e}, {t1:e}\nand {t2:e}, {c:e}\nadd {b:e}, {t2:e}\nrol {b:e}, 20\nmov {t1:e}, {d:e}\nadd {b:e}, {c:e}",
            "not {t1:e}\nadd {a:e}, -1444681467\nand {t1:e}, {c:e}\nmov {t2:e}, {d:e}\nadd {d:e}, dword ptr [{m} + 8]\nadd {a:e}, {t1:e}\nand {t2:e}, {b:e}\nadd {a:e}, {t2:e}\nrol {a:e}, 5\nmov {t1:e}, {c:e}\nadd {a:e}, {b:e}",
            "not {t1:e}\nadd {d:e}, -51403784\nand {t1:e}, {b:e}\nmov {t2:e}, {c:e}\nadd {c:e}, dword ptr [{m} + 28]\nadd {d:e}, {t1:e}\nand {t2:e}, {a:e}\nadd {d:e}, {t2:e}\nrol {d:e}, 9\nmov {t1:e}, {b:e}\nadd {d:e}, {a:e}",
            "not {t1:e}\nadd {c:e}, 1735328473\nand {t1:e}, {a:e}\nmov {t2:e}, {b:e}\nadd {b:e}, dword ptr [{m} + 48]\nadd {c:e}, {t1:e}\nand {t2:e}, {d:e}\nadd {c:e}, {t2:e}\nrol {c:e}, 14\nmov {t1:e}, {a:e}\nadd {c:e}, {d:e}",
            "not {t1:e}\nadd {b:e}, -1926607734\nand {t1:e}, {d:e}\nmov {t2:e}, {a:e}\nadd {a:e}, dword ptr [{m} + 20]\nadd {b:e}, {t1:e}\nand {t2:e}, {c:e}\nadd {b:e}, {t2:e}\nrol {b:e}, 20\nmov {t1:e}, {d:e}\nadd {b:e}, {c:e}",
            // Round 3 (H)
            "xor {t1:e}, {c:e}\nadd {a:e}, -378558\nadd {d:e}, dword ptr [{m} + 32]\nxor {t1:e}, {b:e}\nadd {a:e}, {t1:e}\nrol {a:e}, 4\nmov {t1:e}, {c:e}\nadd {a:e}, {b:e}",
            "xor {t1:e}, {b:e}\nadd {d:e}, -2022574463\nadd {c:e}, dword ptr [{m} + 44]\nxor {t1:e}, {a:e}\nadd {d:e}, {t1:e}\nrol {d:e}, 11\nmov {t1:e}, {b:e}\nadd {d:e}, {a:e}",
            "xor {t1:e}, {a:e}\nadd {c:e}, 1839030562\nadd {b:e}, dword ptr [{m} + 56]\nxor {t1:e}, {d:e}\nadd {c:e}, {t1:e}\nrol {c:e}, 16\nmov {t1:e}, {a:e}\nadd {c:e}, {d:e}",
            "xor {t1:e}, {d:e}\nadd {b:e}, -35309556\nadd {a:e}, dword ptr [{m} + 4]\nxor {t1:e}, {c:e}\nadd {b:e}, {t1:e}\nrol {b:e}, 23\nmov {t1:e}, {d:e}\nadd {b:e}, {c:e}",
            "xor {t1:e}, {c:e}\nadd {a:e}, -1530992060\nadd {d:e}, dword ptr [{m} + 16]\nxor {t1:e}, {b:e}\nadd {a:e}, {t1:e}\nrol {a:e}, 4\nmov {t1:e}, {c:e}\nadd {a:e}, {b:e}",
            "xor {t1:e}, {b:e}\nadd {d:e}, 1272893353\nadd {c:e}, dword ptr [{m} + 28]\nxor {t1:e}, {a:e}\nadd {d:e}, {t1:e}\nrol {d:e}, 11\nmov {t1:e}, {b:e}\nadd {d:e}, {a:e}",
            "xor {t1:e}, {a:e}\nadd {c:e}, -155497632\nadd {b:e}, dword ptr [{m} + 40]\nxor {t1:e}, {d:e}\nadd {c:e}, {t1:e}\nrol {c:e}, 16\nmov {t1:e}, {a:e}\nadd {c:e}, {d:e}",
            "xor {t1:e}, {d:e}\nadd {b:e}, -1094730640\nadd {a:e}, dword ptr [{m} + 52]\nxor {t1:e}, {c:e}\nadd {b:e}, {t1:e}\nrol {b:e}, 23\nmov {t1:e}, {d:e}\nadd {b:e}, {c:e}",
            "xor {t1:e}, {c:e}\nadd {a:e}, 681279174\nadd {d:e}, dword ptr [{m}]\nxor {t1:e}, {b:e}\nadd {a:e}, {t1:e}\nrol {a:e}, 4\nmov {t1:e}, {c:e}\nadd {a:e}, {b:e}",
            "xor {t1:e}, {b:e}\nadd {d:e}, -358537222\nadd {c:e}, dword ptr [{m} + 12]\nxor {t1:e}, {a:e}\nadd {d:e}, {t1:e}\nrol {d:e}, 11\nmov {t1:e}, {b:e}\nadd {d:e}, {a:e}",
            "xor {t1:e}, {a:e}\nadd {c:e}, -722521979\nadd {b:e}, dword ptr [{m} + 24]\nxor {t1:e}, {d:e}\nadd {c:e}, {t1:e}\nrol {c:e}, 16\nmov {t1:e}, {a:e}\nadd {c:e}, {d:e}",
            "xor {t1:e}, {d:e}\nadd {b:e}, 76029189\nadd {a:e}, dword ptr [{m} + 36]\nxor {t1:e}, {c:e}\nadd {b:e}, {t1:e}\nrol {b:e}, 23\nmov {t1:e}, {d:e}\nadd {b:e}, {c:e}",
            "xor {t1:e}, {c:e}\nadd {a:e}, -640364487\nadd {d:e}, dword ptr [{m} + 48]\nxor {t1:e}, {b:e}\nadd {a:e}, {t1:e}\nrol {a:e}, 4\nmov {t1:e}, {c:e}\nadd {a:e}, {b:e}",
            "xor {t1:e}, {b:e}\nadd {d:e}, -421815835\nadd {c:e}, dword ptr [{m} + 60]\nxor {t1:e}, {a:e}\nadd {d:e}, {t1:e}\nrol {d:e}, 11\nmov {t1:e}, {b:e}\nadd {d:e}, {a:e}",
            "xor {t1:e}, {a:e}\nadd {c:e}, 530742520\nadd {b:e}, dword ptr [{m} + 8]\nxor {t1:e}, {d:e}\nadd {c:e}, {t1:e}\nrol {c:e}, 16\nmov {t1:e}, {a:e}\nadd {c:e}, {d:e}",
            "xor {t1:e}, {d:e}\nadd {b:e}, -995338651\nadd {a:e}, dword ptr [{m}]\nxor {t1:e}, {c:e}\nadd {b:e}, {t1:e}\nrol {b:e}, 23\nmov {t1:e}, {d:e}\nadd {b:e}, {c:e}",
            // Round 4 (I)
            "not {t1:e}\nadd {a:e}, -198630844\nadd {d:e}, dword ptr [{m} + 28]\nor {t1:e}, {b:e}\nxor {t1:e}, {c:e}\nadd {a:e}, {t1:e}\nrol {a:e}, 6\nmov {t1:e}, {c:e}\nadd {a:e}, {b:e}",
            "not {t1:e}\nadd {d:e}, 1126891415\nadd {c:e}, dword ptr [{m} + 56]\nor {t1:e}, {a:e}\nxor {t1:e}, {b:e}\nadd {d:e}, {t1:e}\nrol {d:e}, 10\nmov {t1:e}, {b:e}\nadd {d:e}, {a:e}",
            "not {t1:e}\nadd {c:e}, -1416354905\nadd {b:e}, dword ptr [{m} + 20]\nor {t1:e}, {d:e}\nxor {t1:e}, {a:e}\nadd {c:e}, {t1:e}\nrol {c:e}, 15\nmov {t1:e}, {a:e}\nadd {c:e}, {d:e}",
            "not {t1:e}\nadd {b:e}, -57434055\nadd {a:e}, dword ptr [{m} + 48]\nor {t1:e}, {c:e}\nxor {t1:e}, {d:e}\nadd {b:e}, {t1:e}\nrol {b:e}, 21\nmov {t1:e}, {d:e}\nadd {b:e}, {c:e}",
            "not {t1:e}\nadd {a:e}, 1700485571\nadd {d:e}, dword ptr [{m} + 12]\nor {t1:e}, {b:e}\nxor {t1:e}, {c:e}\nadd {a:e}, {t1:e}\nrol {a:e}, 6\nmov {t1:e}, {c:e}\nadd {a:e}, {b:e}",
            "not {t1:e}\nadd {d:e}, -1894986606\nadd {c:e}, dword ptr [{m} + 40]\nor {t1:e}, {a:e}\nxor {t1:e}, {b:e}\nadd {d:e}, {t1:e}\nrol {d:e}, 10\nmov {t1:e}, {b:e}\nadd {d:e}, {a:e}",
            "not {t1:e}\nadd {c:e}, -1051523\nadd {b:e}, dword ptr [{m} + 4]\nor {t1:e}, {d:e}\nxor {t1:e}, {a:e}\nadd {c:e}, {t1:e}\nrol {c:e}, 15\nmov {t1:e}, {a:e}\nadd {c:e}, {d:e}",
            "not {t1:e}\nadd {b:e}, -2054922799\nadd {a:e}, dword ptr [{m} + 32]\nor {t1:e}, {c:e}\nxor {t1:e}, {d:e}\nadd {b:e}, {t1:e}\nrol {b:e}, 21\nmov {t1:e}, {d:e}\nadd {b:e}, {c:e}",
            "not {t1:e}\nadd {a:e}, 1873313359\nadd {d:e}, dword ptr [{m} + 60]\nor {t1:e}, {b:e}\nxor {t1:e}, {c:e}\nadd {a:e}, {t1:e}\nrol {a:e}, 6\nmov {t1:e}, {c:e}\nadd {a:e}, {b:e}",
            "not {t1:e}\nadd {d:e}, -30611744\nadd {c:e}, dword ptr [{m} + 24]\nor {t1:e}, {a:e}\nxor {t1:e}, {b:e}\nadd {d:e}, {t1:e}\nrol {d:e}, 10\nmov {t1:e}, {b:e}\nadd {d:e}, {a:e}",
            "not {t1:e}\nadd {c:e}, -1560198380\nadd {b:e}, dword ptr [{m} + 52]\nor {t1:e}, {d:e}\nxor {t1:e}, {a:e}\nadd {c:e}, {t1:e}\nrol {c:e}, 15\nmov {t1:e}, {a:e}\nadd {c:e}, {d:e}",
            "not {t1:e}\nadd {b:e}, 1309151649\nadd {a:e}, dword ptr [{m} + 16]\nor {t1:e}, {c:e}\nxor {t1:e}, {d:e}\nadd {b:e}, {t1:e}\nrol {b:e}, 21\nmov {t1:e}, {d:e}\nadd {b:e}, {c:e}",
            "not {t1:e}\nadd {a:e}, -145523070\nadd {d:e}, dword ptr [{m} + 44]\nor {t1:e}, {b:e}\nxor {t1:e}, {c:e}\nadd {a:e}, {t1:e}\nrol {a:e}, 6\nmov {t1:e}, {c:e}\nadd {a:e}, {b:e}",
            "not {t1:e}\nadd {d:e}, -1120210379\nadd {c:e}, dword ptr [{m} + 8]\nor {t1:e}, {a:e}\nxor {t1:e}, {b:e}\nadd {d:e}, {t1:e}\nrol {d:e}, 10\nmov {t1:e}, {b:e}\nadd {d:e}, {a:e}",
            "not {t1:e}\nadd {c:e}, 718787259\nadd {b:e}, dword ptr [{m} + 36]\nor {t1:e}, {d:e}\nxor {t1:e}, {a:e}\nadd {c:e}, {t1:e}\nrol {c:e}, 15\nmov {t1:e}, {a:e}\nadd {c:e}, {d:e}",
            "not {t1:e}\nadd {b:e}, -343485551\nor {t1:e}, {c:e}\nxor {t1:e}, {d:e}\nadd {b:e}, {t1:e}\nrol {b:e}, 21\nadd {b:e}, {c:e}",
            a = inout(reg) a,
            b = inout(reg) b,
            c = inout(reg) c,
            d = inout(reg) d,
            t1 = out(reg) t1,
            t2 = out(reg) t2,
            m = in(reg) m,
            options(nostack, readonly),
        );
    }
    let _ = (t1, t2);

    state[0] = initial[0].wrapping_add(a);
    state[1] = initial[1].wrapping_add(b);
    state[2] = initial[2].wrapping_add(c);
    state[3] = initial[3].wrapping_add(d);
}

#[inline(always)]
fn compress_block(state: &mut [u32; 4], block: &[u8; 64]) {
    #[cfg(target_arch = "x86_64")]
    {
        compress_block_x86_64(state, block);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        compress_block_portable(state, block);
    }
}

/// Computes the 128-bit MD5 digest of `data` without heap allocation.
#[inline]
pub fn compute(data: &[u8]) -> [u8; 16] {
    let mut state = IV;
    let (chunks, rem) = data.as_chunks::<64>();
    for block in chunks {
        compress_block(&mut state, block);
    }

    let mut tail = [0u8; 64];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    if rem.len() >= 56 {
        compress_block(&mut state, &tail);
        tail = [0u8; 64];
    }
    let bit_len = (data.len() as u64).wrapping_shl(3);
    tail[56..64].copy_from_slice(&bit_len.to_le_bytes());
    compress_block(&mut state, &tail);

    finalize_state(state)
}

#[inline(always)]
fn compress_simd_block<D: SimdDescriptor>(
    d: D,
    state: &mut [D::I32Vec; 4],
    m: &[D::I32Vec; 16],
) {
    let mut a = state[0];
    let mut b = state[1];
    let mut c = state[2];
    let mut dv = state[3];
    let all_ones = D::I32Vec::splat(d, -1);

    macro_rules! rotl {
        ($x:expr, $s:literal, $rs:literal) => {{
            let x = $x;
            shl!(x, $s) | shr!(x.bitcast_to_u32(), $rs).bitcast_to_i32()
        }};
    }
    macro_rules! rf {
        ($a:ident, $b:ident, $c:ident, $d:ident, $i:expr, $k:expr, $s:literal, $rs:literal) => {
            let pre = $a + D::I32Vec::splat(d, K[$k] as i32) + m[$i];
            let f = $d ^ ($b & ($c ^ $d));
            $a = rotl!(pre + f, $s, $rs) + $b;
        };
    }
    macro_rules! rg {
        ($a:ident, $b:ident, $c:ident, $d:ident, $i:expr, $k:expr, $s:literal, $rs:literal) => {
            let pre = $a + D::I32Vec::splat(d, K[$k] as i32) + m[$i] + ($c & ($d ^ all_ones));
            $a = rotl!(pre + ($b & $d), $s, $rs) + $b;
        };
    }
    macro_rules! rh {
        ($a:ident, $b:ident, $c:ident, $d:ident, $i:expr, $k:expr, $s:literal, $rs:literal) => {
            let pre = $a + D::I32Vec::splat(d, K[$k] as i32) + m[$i];
            let h = ($c ^ $d) ^ $b;
            $a = rotl!(pre + h, $s, $rs) + $b;
        };
    }
    macro_rules! ri {
        ($a:ident, $b:ident, $c:ident, $d:ident, $i:expr, $k:expr, $s:literal, $rs:literal) => {
            let pre = $a + D::I32Vec::splat(d, K[$k] as i32) + m[$i];
            let iv = $c ^ ($b | ($d ^ all_ones));
            $a = rotl!(pre + iv, $s, $rs) + $b;
        };
    }

    rf!(a, b, c, dv, 0, 0, 7, 25);
    rf!(dv, a, b, c, 1, 1, 12, 20);
    rf!(c, dv, a, b, 2, 2, 17, 15);
    rf!(b, c, dv, a, 3, 3, 22, 10);
    rf!(a, b, c, dv, 4, 4, 7, 25);
    rf!(dv, a, b, c, 5, 5, 12, 20);
    rf!(c, dv, a, b, 6, 6, 17, 15);
    rf!(b, c, dv, a, 7, 7, 22, 10);
    rf!(a, b, c, dv, 8, 8, 7, 25);
    rf!(dv, a, b, c, 9, 9, 12, 20);
    rf!(c, dv, a, b, 10, 10, 17, 15);
    rf!(b, c, dv, a, 11, 11, 22, 10);
    rf!(a, b, c, dv, 12, 12, 7, 25);
    rf!(dv, a, b, c, 13, 13, 12, 20);
    rf!(c, dv, a, b, 14, 14, 17, 15);
    rf!(b, c, dv, a, 15, 15, 22, 10);

    rg!(a, b, c, dv, 1, 16, 5, 27);
    rg!(dv, a, b, c, 6, 17, 9, 23);
    rg!(c, dv, a, b, 11, 18, 14, 18);
    rg!(b, c, dv, a, 0, 19, 20, 12);
    rg!(a, b, c, dv, 5, 20, 5, 27);
    rg!(dv, a, b, c, 10, 21, 9, 23);
    rg!(c, dv, a, b, 15, 22, 14, 18);
    rg!(b, c, dv, a, 4, 23, 20, 12);
    rg!(a, b, c, dv, 9, 24, 5, 27);
    rg!(dv, a, b, c, 14, 25, 9, 23);
    rg!(c, dv, a, b, 3, 26, 14, 18);
    rg!(b, c, dv, a, 8, 27, 20, 12);
    rg!(a, b, c, dv, 13, 28, 5, 27);
    rg!(dv, a, b, c, 2, 29, 9, 23);
    rg!(c, dv, a, b, 7, 30, 14, 18);
    rg!(b, c, dv, a, 12, 31, 20, 12);

    rh!(a, b, c, dv, 5, 32, 4, 28);
    rh!(dv, a, b, c, 8, 33, 11, 21);
    rh!(c, dv, a, b, 11, 34, 16, 16);
    rh!(b, c, dv, a, 14, 35, 23, 9);
    rh!(a, b, c, dv, 1, 36, 4, 28);
    rh!(dv, a, b, c, 4, 37, 11, 21);
    rh!(c, dv, a, b, 7, 38, 16, 16);
    rh!(b, c, dv, a, 10, 39, 23, 9);
    rh!(a, b, c, dv, 13, 40, 4, 28);
    rh!(dv, a, b, c, 0, 41, 11, 21);
    rh!(c, dv, a, b, 3, 42, 16, 16);
    rh!(b, c, dv, a, 6, 43, 23, 9);
    rh!(a, b, c, dv, 9, 44, 4, 28);
    rh!(dv, a, b, c, 12, 45, 11, 21);
    rh!(c, dv, a, b, 15, 46, 16, 16);
    rh!(b, c, dv, a, 2, 47, 23, 9);

    ri!(a, b, c, dv, 0, 48, 6, 26);
    ri!(dv, a, b, c, 7, 49, 10, 22);
    ri!(c, dv, a, b, 14, 50, 15, 17);
    ri!(b, c, dv, a, 5, 51, 21, 11);
    ri!(a, b, c, dv, 12, 52, 6, 26);
    ri!(dv, a, b, c, 3, 53, 10, 22);
    ri!(c, dv, a, b, 10, 54, 15, 17);
    ri!(b, c, dv, a, 1, 55, 21, 11);
    ri!(a, b, c, dv, 8, 56, 6, 26);
    ri!(dv, a, b, c, 15, 57, 10, 22);
    ri!(c, dv, a, b, 6, 58, 15, 17);
    ri!(b, c, dv, a, 13, 59, 21, 11);
    ri!(a, b, c, dv, 4, 60, 6, 26);
    ri!(dv, a, b, c, 11, 61, 10, 22);
    ri!(c, dv, a, b, 2, 62, 15, 17);
    ri!(b, c, dv, a, 9, 63, 21, 11);

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += dv;
}

#[inline(always)]
fn compress_simd_block_2x<D: SimdDescriptor>(
    d: D,
    st0: &mut [D::I32Vec; 4],
    st1: &mut [D::I32Vec; 4],
    m0: &[D::I32Vec; 16],
    m1: &[D::I32Vec; 16],
) {
    let (mut a0, mut b0, mut c0, mut d0) = (st0[0], st0[1], st0[2], st0[3]);
    let (mut a1, mut b1, mut c1, mut d1) = (st1[0], st1[1], st1[2], st1[3]);
    let all_ones = D::I32Vec::splat(d, -1);

    macro_rules! rotl {
        ($x:expr, $s:literal, $rs:literal) => {{
            let x = $x;
            shl!(x, $s) | shr!(x.bitcast_to_u32(), $rs).bitcast_to_i32()
        }};
    }
    macro_rules! rf2 {
        ($a0:ident, $b0:ident, $c0:ident, $d0:ident, $a1:ident, $b1:ident, $c1:ident, $d1:ident, $i:expr, $k:expr, $s:literal, $rs:literal) => {
            let kv = D::I32Vec::splat(d, K[$k] as i32);
            let p0 = $a0 + kv + m0[$i];
            let p1 = $a1 + kv + m1[$i];
            let f0 = $d0 ^ ($b0 & ($c0 ^ $d0));
            let f1 = $d1 ^ ($b1 & ($c1 ^ $d1));
            $a0 = rotl!(p0 + f0, $s, $rs) + $b0;
            $a1 = rotl!(p1 + f1, $s, $rs) + $b1;
        };
    }
    macro_rules! rg2 {
        ($a0:ident, $b0:ident, $c0:ident, $d0:ident, $a1:ident, $b1:ident, $c1:ident, $d1:ident, $i:expr, $k:expr, $s:literal, $rs:literal) => {
            let kv = D::I32Vec::splat(d, K[$k] as i32);
            let p0 = $a0 + kv + m0[$i] + ($c0 & ($d0 ^ all_ones));
            let p1 = $a1 + kv + m1[$i] + ($c1 & ($d1 ^ all_ones));
            $a0 = rotl!(p0 + ($b0 & $d0), $s, $rs) + $b0;
            $a1 = rotl!(p1 + ($b1 & $d1), $s, $rs) + $b1;
        };
    }
    macro_rules! rh2 {
        ($a0:ident, $b0:ident, $c0:ident, $d0:ident, $a1:ident, $b1:ident, $c1:ident, $d1:ident, $i:expr, $k:expr, $s:literal, $rs:literal) => {
            let kv = D::I32Vec::splat(d, K[$k] as i32);
            let p0 = $a0 + kv + m0[$i];
            let p1 = $a1 + kv + m1[$i];
            let h0 = ($c0 ^ $d0) ^ $b0;
            let h1 = ($c1 ^ $d1) ^ $b1;
            $a0 = rotl!(p0 + h0, $s, $rs) + $b0;
            $a1 = rotl!(p1 + h1, $s, $rs) + $b1;
        };
    }
    macro_rules! ri2 {
        ($a0:ident, $b0:ident, $c0:ident, $d0:ident, $a1:ident, $b1:ident, $c1:ident, $d1:ident, $i:expr, $k:expr, $s:literal, $rs:literal) => {
            let kv = D::I32Vec::splat(d, K[$k] as i32);
            let p0 = $a0 + kv + m0[$i];
            let p1 = $a1 + kv + m1[$i];
            let i0 = $c0 ^ ($b0 | ($d0 ^ all_ones));
            let i1 = $c1 ^ ($b1 | ($d1 ^ all_ones));
            $a0 = rotl!(p0 + i0, $s, $rs) + $b0;
            $a1 = rotl!(p1 + i1, $s, $rs) + $b1;
        };
    }

    rf2!(a0, b0, c0, d0, a1, b1, c1, d1, 0, 0, 7, 25);
    rf2!(d0, a0, b0, c0, d1, a1, b1, c1, 1, 1, 12, 20);
    rf2!(c0, d0, a0, b0, c1, d1, a1, b1, 2, 2, 17, 15);
    rf2!(b0, c0, d0, a0, b1, c1, d1, a1, 3, 3, 22, 10);
    rf2!(a0, b0, c0, d0, a1, b1, c1, d1, 4, 4, 7, 25);
    rf2!(d0, a0, b0, c0, d1, a1, b1, c1, 5, 5, 12, 20);
    rf2!(c0, d0, a0, b0, c1, d1, a1, b1, 6, 6, 17, 15);
    rf2!(b0, c0, d0, a0, b1, c1, d1, a1, 7, 7, 22, 10);
    rf2!(a0, b0, c0, d0, a1, b1, c1, d1, 8, 8, 7, 25);
    rf2!(d0, a0, b0, c0, d1, a1, b1, c1, 9, 9, 12, 20);
    rf2!(c0, d0, a0, b0, c1, d1, a1, b1, 10, 10, 17, 15);
    rf2!(b0, c0, d0, a0, b1, c1, d1, a1, 11, 11, 22, 10);
    rf2!(a0, b0, c0, d0, a1, b1, c1, d1, 12, 12, 7, 25);
    rf2!(d0, a0, b0, c0, d1, a1, b1, c1, 13, 13, 12, 20);
    rf2!(c0, d0, a0, b0, c1, d1, a1, b1, 14, 14, 17, 15);
    rf2!(b0, c0, d0, a0, b1, c1, d1, a1, 15, 15, 22, 10);

    rg2!(a0, b0, c0, d0, a1, b1, c1, d1, 1, 16, 5, 27);
    rg2!(d0, a0, b0, c0, d1, a1, b1, c1, 6, 17, 9, 23);
    rg2!(c0, d0, a0, b0, c1, d1, a1, b1, 11, 18, 14, 18);
    rg2!(b0, c0, d0, a0, b1, c1, d1, a1, 0, 19, 20, 12);
    rg2!(a0, b0, c0, d0, a1, b1, c1, d1, 5, 20, 5, 27);
    rg2!(d0, a0, b0, c0, d1, a1, b1, c1, 10, 21, 9, 23);
    rg2!(c0, d0, a0, b0, c1, d1, a1, b1, 15, 22, 14, 18);
    rg2!(b0, c0, d0, a0, b1, c1, d1, a1, 4, 23, 20, 12);
    rg2!(a0, b0, c0, d0, a1, b1, c1, d1, 9, 24, 5, 27);
    rg2!(d0, a0, b0, c0, d1, a1, b1, c1, 14, 25, 9, 23);
    rg2!(c0, d0, a0, b0, c1, d1, a1, b1, 3, 26, 14, 18);
    rg2!(b0, c0, d0, a0, b1, c1, d1, a1, 8, 27, 20, 12);
    rg2!(a0, b0, c0, d0, a1, b1, c1, d1, 13, 28, 5, 27);
    rg2!(d0, a0, b0, c0, d1, a1, b1, c1, 2, 29, 9, 23);
    rg2!(c0, d0, a0, b0, c1, d1, a1, b1, 7, 30, 14, 18);
    rg2!(b0, c0, d0, a0, b1, c1, d1, a1, 12, 31, 20, 12);

    rh2!(a0, b0, c0, d0, a1, b1, c1, d1, 5, 32, 4, 28);
    rh2!(d0, a0, b0, c0, d1, a1, b1, c1, 8, 33, 11, 21);
    rh2!(c0, d0, a0, b0, c1, d1, a1, b1, 11, 34, 16, 16);
    rh2!(b0, c0, d0, a0, b1, c1, d1, a1, 14, 35, 23, 9);
    rh2!(a0, b0, c0, d0, a1, b1, c1, d1, 1, 36, 4, 28);
    rh2!(d0, a0, b0, c0, d1, a1, b1, c1, 4, 37, 11, 21);
    rh2!(c0, d0, a0, b0, c1, d1, a1, b1, 7, 38, 16, 16);
    rh2!(b0, c0, d0, a0, b1, c1, d1, a1, 10, 39, 23, 9);
    rh2!(a0, b0, c0, d0, a1, b1, c1, d1, 13, 40, 4, 28);
    rh2!(d0, a0, b0, c0, d1, a1, b1, c1, 0, 41, 11, 21);
    rh2!(c0, d0, a0, b0, c1, d1, a1, b1, 3, 42, 16, 16);
    rh2!(b0, c0, d0, a0, b1, c1, d1, a1, 6, 43, 23, 9);
    rh2!(a0, b0, c0, d0, a1, b1, c1, d1, 9, 44, 4, 28);
    rh2!(d0, a0, b0, c0, d1, a1, b1, c1, 12, 45, 11, 21);
    rh2!(c0, d0, a0, b0, c1, d1, a1, b1, 15, 46, 16, 16);
    rh2!(b0, c0, d0, a0, b1, c1, d1, a1, 2, 47, 23, 9);

    ri2!(a0, b0, c0, d0, a1, b1, c1, d1, 0, 48, 6, 26);
    ri2!(d0, a0, b0, c0, d1, a1, b1, c1, 7, 49, 10, 22);
    ri2!(c0, d0, a0, b0, c1, d1, a1, b1, 14, 50, 15, 17);
    ri2!(b0, c0, d0, a0, b1, c1, d1, a1, 5, 51, 21, 11);
    ri2!(a0, b0, c0, d0, a1, b1, c1, d1, 12, 52, 6, 26);
    ri2!(d0, a0, b0, c0, d1, a1, b1, c1, 3, 53, 10, 22);
    ri2!(c0, d0, a0, b0, c1, d1, a1, b1, 10, 54, 15, 17);
    ri2!(b0, c0, d0, a0, b1, c1, d1, a1, 1, 55, 21, 11);
    ri2!(a0, b0, c0, d0, a1, b1, c1, d1, 8, 56, 6, 26);
    ri2!(d0, a0, b0, c0, d1, a1, b1, c1, 15, 57, 10, 22);
    ri2!(c0, d0, a0, b0, c1, d1, a1, b1, 6, 58, 15, 17);
    ri2!(b0, c0, d0, a0, b1, c1, d1, a1, 13, 59, 21, 11);
    ri2!(a0, b0, c0, d0, a1, b1, c1, d1, 4, 60, 6, 26);
    ri2!(d0, a0, b0, c0, d1, a1, b1, c1, 11, 61, 10, 22);
    ri2!(c0, d0, a0, b0, c1, d1, a1, b1, 2, 62, 15, 17);
    ri2!(b0, c0, d0, a0, b1, c1, d1, a1, 9, 63, 21, 11);

    st0[0] += a0;
    st0[1] += b0;
    st0[2] += c0;
    st0[3] += d0;
    st1[0] += a1;
    st1[1] += b1;
    st1[2] += c1;
    st1[3] += d1;
}

#[inline(always)]
fn transpose_load_blocks<D: SimdDescriptor>(
    d: D,
    inputs: &[&[u8]],
    offset: usize,
) -> [D::I32Vec; 16] {
    let lanes = D::F32Vec::LEN;
    if lanes == 8 {
        let mut mat0 = [<D::F32Vec as F32SimdVec>::UnderlyingArray::default(); 8];
        let mut mat1 = [<D::F32Vec as F32SimdVec>::UnderlyingArray::default(); 8];
        for l in 0..8 {
            let blk = &inputs[l][offset..offset + 64];
            let mut f0 = [0f32; 8];
            let mut f1 = [0f32; 8];
            for w in 0..8 {
                let o0 = w * 4;
                f0[w] = f32::from_bits(u32::from_le_bytes([
                    blk[o0],
                    blk[o0 + 1],
                    blk[o0 + 2],
                    blk[o0 + 3],
                ]));
                let o1 = (w + 8) * 4;
                f1[w] = f32::from_bits(u32::from_le_bytes([
                    blk[o1],
                    blk[o1 + 1],
                    blk[o1 + 2],
                    blk[o1 + 3],
                ]));
            }
            D::F32Vec::load(d, &f0).store_array(&mut mat0[l]);
            D::F32Vec::load(d, &f1).store_array(&mut mat1[l]);
        }
        D::F32Vec::transpose_square(d, &mut mat0, 1);
        D::F32Vec::transpose_square(d, &mut mat1, 1);
        std::array::from_fn(|w| {
            if w < 8 {
                D::F32Vec::load_array(d, &mat0[w]).bitcast_to_i32()
            } else {
                D::F32Vec::load_array(d, &mat1[w - 8]).bitcast_to_i32()
            }
        })
    } else if lanes == 4 {
        let mut mats = [[<D::F32Vec as F32SimdVec>::UnderlyingArray::default(); 4]; 4];
        for l in 0..4 {
            let blk = &inputs[l][offset..offset + 64];
            for (g, mat) in mats.iter_mut().enumerate() {
                let mut f = [0f32; 4];
                for (w, slot) in f.iter_mut().enumerate() {
                    let o = (g * 4 + w) * 4;
                    *slot = f32::from_bits(u32::from_le_bytes([
                        blk[o],
                        blk[o + 1],
                        blk[o + 2],
                        blk[o + 3],
                    ]));
                }
                D::F32Vec::load(d, &f).store_array(&mut mat[l]);
            }
        }
        for mat in &mut mats {
            D::F32Vec::transpose_square(d, mat, 1);
        }
        std::array::from_fn(|w| D::F32Vec::load_array(d, &mats[w / 4][w % 4]).bitcast_to_i32())
    } else {
        let mut words = [[0i32; MAX_LANES]; 16];
        for lane in 0..lanes {
            let blk = &inputs[lane][offset..offset + 64];
            for (w, word) in words.iter_mut().enumerate() {
                let o = w * 4;
                word[lane] =
                    u32::from_le_bytes([blk[o], blk[o + 1], blk[o + 2], blk[o + 3]]) as i32;
            }
        }
        std::array::from_fn(|w| D::I32Vec::load(d, &words[w]))
    }
}

#[inline(always)]
fn transpose_load_fixed_blocks<D: SimdDescriptor>(
    d: D,
    blocks: &[[u8; 64]; MAX_LANES],
    lanes: usize,
) -> [D::I32Vec; 16] {
    let mut words = [[0i32; MAX_LANES]; 16];
    for (lane, blk) in blocks.iter().enumerate().take(lanes) {
        for (w, word) in words.iter_mut().enumerate() {
            let o = w * 4;
            word[lane] = u32::from_le_bytes([blk[o], blk[o + 1], blk[o + 2], blk[o + 3]]) as i32;
        }
    }
    std::array::from_fn(|w| D::I32Vec::load(d, &words[w]))
}

simd_function!(
    compute_many_dispatch,
    d: D,
    fn compute_many_impl(inputs: &[&[u8]], outputs: &mut [[u8; 16]]) {
        assert!(outputs.len() >= inputs.len());
        let lanes = D::I32Vec::LEN;
        if lanes <= 1 || inputs.len() < lanes {
            for (inp, out) in inputs.iter().zip(outputs.iter_mut()) {
                *out = compute(inp);
            }
            return;
        }
        assert!(lanes <= MAX_LANES);

        let mut idx = 0;

        // Dual-batch 2x interleaved SIMD loop for 2 * lanes equal-length streams.
        while idx + 2 * lanes <= inputs.len() {
            let g0 = &inputs[idx..idx + lanes];
            let g1 = &inputs[idx + lanes..idx + 2 * lanes];
            let len = g0[0].len();
            if g0.iter().chain(g1.iter()).all(|s| s.len() == len) {
                let mut st0 = [
                    D::I32Vec::splat(d, IV[0] as i32),
                    D::I32Vec::splat(d, IV[1] as i32),
                    D::I32Vec::splat(d, IV[2] as i32),
                    D::I32Vec::splat(d, IV[3] as i32),
                ];
                let mut st1 = st0;
                let full_bytes = len & !63;
                let mut off = 0;
                while off < full_bytes {
                    let m0 = transpose_load_blocks(d, g0, off);
                    let m1 = transpose_load_blocks(d, g1, off);
                    compress_simd_block_2x(d, &mut st0, &mut st1, &m0, &m1);
                    off += 64;
                }
                let rem = len - full_bytes;
                let mut t0 = [[0u8; 64]; MAX_LANES];
                let mut t1 = [[0u8; 64]; MAX_LANES];
                for l in 0..lanes {
                    t0[l][..rem].copy_from_slice(&g0[l][full_bytes..]);
                    t0[l][rem] = 0x80;
                    t1[l][..rem].copy_from_slice(&g1[l][full_bytes..]);
                    t1[l][rem] = 0x80;
                }
                if rem >= 56 {
                    let m0 = transpose_load_fixed_blocks(d, &t0, lanes);
                    let m1 = transpose_load_fixed_blocks(d, &t1, lanes);
                    compress_simd_block_2x(d, &mut st0, &mut st1, &m0, &m1);
                    t0 = [[0u8; 64]; MAX_LANES];
                    t1 = [[0u8; 64]; MAX_LANES];
                }
                let bit_len = (len as u64).wrapping_shl(3).to_le_bytes();
                for l in 0..lanes {
                    t0[l][56..64].copy_from_slice(&bit_len);
                    t1[l][56..64].copy_from_slice(&bit_len);
                }
                let m0 = transpose_load_fixed_blocks(d, &t0, lanes);
                let m1 = transpose_load_fixed_blocks(d, &t1, lanes);
                compress_simd_block_2x(d, &mut st0, &mut st1, &m0, &m1);

                let mut w0 = [[0i32; MAX_LANES]; 4];
                let mut w1 = [[0i32; MAX_LANES]; 4];
                for w in 0..4 {
                    st0[w].store(&mut w0[w]);
                    st1[w].store(&mut w1[w]);
                }
                for l in 0..lanes {
                    outputs[idx + l] = finalize_state([
                        w0[0][l] as u32,
                        w0[1][l] as u32,
                        w0[2][l] as u32,
                        w0[3][l] as u32,
                    ]);
                    outputs[idx + lanes + l] = finalize_state([
                        w1[0][l] as u32,
                        w1[1][l] as u32,
                        w1[2][l] as u32,
                        w1[3][l] as u32,
                    ]);
                }
                idx += 2 * lanes;
            } else {
                break;
            }
        }

        // Single-batch 1x SIMD loop for `lanes` equal-length streams.
        while idx + lanes <= inputs.len() {
            let group = &inputs[idx..idx + lanes];
            let len = group[0].len();
            if group.iter().all(|s| s.len() == len) {
                let mut state = [
                    D::I32Vec::splat(d, IV[0] as i32),
                    D::I32Vec::splat(d, IV[1] as i32),
                    D::I32Vec::splat(d, IV[2] as i32),
                    D::I32Vec::splat(d, IV[3] as i32),
                ];
                let full_bytes = len & !63;
                let mut off = 0;
                while off < full_bytes {
                    let m = transpose_load_blocks(d, group, off);
                    compress_simd_block(d, &mut state, &m);
                    off += 64;
                }
                let rem = len - full_bytes;
                let mut tails = [[0u8; 64]; MAX_LANES];
                for l in 0..lanes {
                    tails[l][..rem].copy_from_slice(&group[l][full_bytes..]);
                    tails[l][rem] = 0x80;
                }
                if rem >= 56 {
                    let m = transpose_load_fixed_blocks(d, &tails, lanes);
                    compress_simd_block(d, &mut state, &m);
                    tails = [[0u8; 64]; MAX_LANES];
                }
                let bit_len = (len as u64).wrapping_shl(3).to_le_bytes();
                for tail in tails.iter_mut().take(lanes) {
                    tail[56..64].copy_from_slice(&bit_len);
                }
                let m = transpose_load_fixed_blocks(d, &tails, lanes);
                compress_simd_block(d, &mut state, &m);

                let mut out_words = [[0i32; MAX_LANES]; 4];
                for w in 0..4 {
                    state[w].store(&mut out_words[w]);
                }
                for l in 0..lanes {
                    outputs[idx + l] = finalize_state([
                        out_words[0][l] as u32,
                        out_words[1][l] as u32,
                        out_words[2][l] as u32,
                        out_words[3][l] as u32,
                    ]);
                }
            } else {
                for l in 0..lanes {
                    outputs[idx + l] = compute(group[l]);
                }
            }
            idx += lanes;
        }

        // Scalar tail for remaining inputs.
        while idx < inputs.len() {
            outputs[idx] = compute(inputs[idx]);
            idx += 1;
        }
    }
);

/// Computes MD5 digests for multiple independent buffers, using lane-parallel
/// SIMD (via `jxl_simd` dynamic dispatch) for equal-length batches.
///
/// # Panics
/// Panics if `outputs.len() < inputs.len()`.
pub fn compute_many(inputs: &[&[u8]], outputs: &mut [[u8; 16]]) {
    compute_many_dispatch(inputs, outputs);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_all_instruction_sets;

    fn compute_portable(data: &[u8]) -> [u8; 16] {
        let mut state = IV;
        let (chunks, rem) = data.as_chunks::<64>();
        for block in chunks {
            compress_block_portable(&mut state, block);
        }
        let mut tail = [0u8; 64];
        tail[..rem.len()].copy_from_slice(rem);
        tail[rem.len()] = 0x80;
        if rem.len() >= 56 {
            compress_block_portable(&mut state, &tail);
            tail = [0u8; 64];
        }
        let bit_len = (data.len() as u64).wrapping_shl(3);
        tail[56..64].copy_from_slice(&bit_len.to_le_bytes());
        compress_block_portable(&mut state, &tail);
        finalize_state(state)
    }

    fn to_hex(digest: [u8; 16]) -> String {
        digest.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn test_md5_rfc1321_vectors() {
        let vectors = [
            ("", "d41d8cd98f00b204e9800998ecf8427e"),
            ("a", "0cc175b9c0f1b6a831c399e269772661"),
            ("abc", "900150983cd24fb0d6963f7d28e17f72"),
            ("message digest", "f96b697d7cb7938d525a2f31aaf161d0"),
            (
                "abcdefghijklmnopqrstuvwxyz",
                "c3fcd3d76192e4007dfb496cca67e13b",
            ),
            (
                "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
                "d174ab98d277d9f5a5611c2c9f419d9f",
            ),
            (
                "12345678901234567890123456789012345678901234567890123456789012345678901234567890",
                "57edf4a22be3c955ac49da2e2107b67a",
            ),
            (
                "The quick brown fox jumps over the lazy dog",
                "9e107d9d372bb6826bd81d3542a419d6",
            ),
        ];

        for (input, expected) in vectors {
            assert_eq!(to_hex(compute(input.as_bytes())), expected);
            assert_eq!(to_hex(compute_portable(input.as_bytes())), expected);
        }
    }

    #[test]
    fn test_md5_boundary_lengths_match_portable() {
        let data: Vec<u8> = (0..=260u32)
            .map(|i| (i.wrapping_mul(131).wrapping_add(17)) as u8)
            .collect();
        for len in 0..data.len() {
            assert_eq!(
                compute(&data[..len]),
                compute_portable(&data[..len]),
                "mismatch at len={len}"
            );
        }
    }

    fn test_md5_many_matches_scalar<D: SimdDescriptor>(d: D) {
        // Includes signaling NaN bit patterns (0x7f800001, 0xff800001, 0xffffffff)
        // to ensure f32 transpose never alters any message bit.
        let special_words: [u32; 4] = [0x7f80_0001, 0xff80_0001, 0x7fff_ffff, 0xffff_ffff];
        for len in [0usize, 1, 55, 56, 63, 64, 65, 119, 120, 127, 128, 129, 528] {
            let bufs: Vec<Vec<u8>> = (0..19)
                .map(|lane| {
                    let mut v: Vec<u8> = (0..len)
                        .map(|i| ((lane * 37 + i * 13 + 7) & 0xff) as u8)
                        .collect();
                    if len >= 16 {
                        for (w, &word) in special_words.iter().enumerate() {
                            v[w * 4..w * 4 + 4].copy_from_slice(&word.to_le_bytes());
                        }
                    }
                    v
                })
                .collect();
            let slices: Vec<&[u8]> = bufs.iter().map(Vec::as_slice).collect();
            let mut outputs = vec![[0u8; 16]; slices.len()];
            compute_many_impl(d, &slices, &mut outputs);
            for (i, s) in slices.iter().enumerate() {
                assert_eq!(
                    outputs[i],
                    compute_portable(s),
                    "SIMD mismatch at len={len}, lane={i}"
                );
            }
        }
    }
    test_all_instruction_sets!(test_md5_many_matches_scalar);
}
