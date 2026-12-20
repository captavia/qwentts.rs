/// Philox4x32-10 PRNG matching PyTorch CUDA torch.rand() / cuRAND Philox4_32_10
/// and qwentts.cpp/src/philox.h.
const PHILOX_M0: u32 = 0xD251_1F53;
const PHILOX_M1: u32 = 0xCD9E_8D57;
const PHILOX_W0: u32 = 0x9E37_79B9;
const PHILOX_W1: u32 = 0xBB67_AE85;
const CURAND_2POW32_INV: f32 = 2.328_306_4e-10; // 1 / 2^32

#[derive(Clone, Copy)]
struct Philox4 {
    x: u32,
    y: u32,
    z: u32,
    w: u32,
}

#[inline]
fn mulhilo32(a: u32, b: u32) -> (u32, u32) {
    let prod = (a as u64) * (b as u64);
    ((prod >> 32) as u32, prod as u32)
}

#[inline]
fn philox_round(ctr: Philox4, k0: u32, k1: u32) -> Philox4 {
    let (hi0, lo0) = mulhilo32(PHILOX_M0, ctr.x);
    let (hi1, lo1) = mulhilo32(PHILOX_M1, ctr.z);
    Philox4 {
        x: hi1 ^ ctr.y ^ k0,
        y: lo1,
        z: hi0 ^ ctr.w ^ k1,
        w: lo0,
    }
}

#[inline]
fn philox4x32_10(mut ctr: Philox4, seed_lo: u32, seed_hi: u32) -> Philox4 {
    let mut k0 = seed_lo;
    let mut k1 = seed_hi;
    for r in 0..10 {
        ctr = philox_round(ctr, k0, k1);
        if r < 9 {
            k0 = k0.wrapping_add(PHILOX_W0);
            k1 = k1.wrapping_add(PHILOX_W1);
        }
    }
    ctr
}

#[inline]
pub fn philox_uniform_one(seed: u64, subseq: u64, ctr_lo: u32) -> f32 {
    let slo = seed as u32;
    let shi = (seed >> 32) as u32;
    let ctr = Philox4 {
        x: ctr_lo,
        y: 0,
        z: subseq as u32,
        w: (subseq >> 32) as u32,
    };
    let r = philox4x32_10(ctr, slo, shi);
    ((r.x as f32) + 0.5) * CURAND_2POW32_INV
}
