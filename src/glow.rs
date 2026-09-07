//! Cached ray-segment indexing and glow deposition.

use crate::math::V3;
use crate::matter::{Glow, BIG_R0, INFALL_SIG};

/// Every glow lives at radius <= BIG_R0.1 and reaches at most 3.5 sigmas
/// times the largest star scale (3x for the massive star; the superstar's
/// glow radius is capped at the same size, see `glow_list`) plus the
/// shell's radial thickness past it, so a segment whose midpoint is
/// inside this radius is worth recording for the deposition to chew on.
pub(crate) const GLOW_R: f64 = BIG_R0.1 + 3.5 * INFALL_SIG * 3.0 + 0.06 * BIG_R0.1;

/// A Gaussian contribution this far from a glow is below terminal colour
/// quantisation for stream-sized sources. Bright stellar glows use a wider
/// safety margin; the exact integrator remains in use for every retained
/// segment.
const GLOW_CUTOFF_DIM: f64 = 4.0;
const GLOW_CUTOFF_BRIGHT: f64 = 5.0;
/// The traced adaptive step is at most 1.1 scene units; this conservative
/// half-length keeps the midpoint reject from excluding any retained segment.
const GLOW_SEG_HALF_MAX: f64 = 1.0;

/// One recorded trace segment inside the glow shell, pre-rotated into the
/// glow's own coordinate frame: the midpoint `m` (the position the bin index
/// and the tail cutoff work on), the unit axis `u`, the length `dl` and the
/// midpoint's squared radius `r2` for the cheap radial pre-reject, the
/// transmittance that was in effect when it was traced, and the pixel it
/// belongs to. `sub` is the 2x4x4 fast-field cell, filled after binning, so
/// the per-frame replay does not redo three coordinate divisions. Everything
/// a glow needs about the segment is already here, so
/// the hot deposition loop is pure arithmetic: no square root, no division,
/// no re-derivation of the axis from the endpoints.
///
/// Storing these is what lets the glows move every frame without
/// re-integrating the geodesics: the deposition just replays the gaussian
/// sums over the bins it touches. `u` and `dl` are rounded to f32 at record
/// time; the resulting perpendicular-distance error is of order 1e-7
/// relative, the same magnitude as the f32 endpoint quantization the record
/// always had, and far below the display quantisation the cutoffs keep.
#[derive(Clone, Copy)]
pub(crate) struct Seg {
    pub(crate) m: [f32; 3],
    pub(crate) u: [f32; 3],
    pub(crate) dl: f32,
    /// squared midpoint radius, for the cheap radial pre-reject
    pub(crate) r2: f32,
    pub(crate) tr: f32,
    pub(crate) px: u32,
    pub(crate) sub: u8,
}

impl Seg {
    /// Record one step of a ray as a glow segment, unless it is degenerate
    /// or lies entirely outside the shell any glow can light.
    pub(crate) fn from_endpoints(p0: V3, p1: V3, tr: f64, px: usize) -> Option<Seg> {
        let sg = p1 - p0;
        let dl = sg.len();
        if dl <= 1e-12 {
            return None;
        }
        // one reciprocal instead of three divisions: the axis is rounded to
        // f32 right after anyway
        let inv_dl = dl.recip();
        let m = p0 + sg * 0.5;
        let rm = m.len();
        if rm >= GLOW_R {
            return None;
        }
        Some(Seg {
            m: [m.x as f32, m.y as f32, m.z as f32],
            u: [
                (sg.x * inv_dl) as f32,
                (sg.y * inv_dl) as f32,
                (sg.z * inv_dl) as f32,
            ],
            dl: dl as f32,
            r2: (rm * rm) as f32,
            tr: tr as f32,
            px: px as u32,
            sub: 0,
        })
    }
}

/// The axial factor of a segment's glow integral is separable: it is the
/// sum of one 1D function evaluated at the glow's axial distances from
/// the segment's two endpoints (see `segment_glow_weight`). So a single
/// small table of sqrt(pi/2) * erf(x / sqrt 2) with linear interpolation
/// covers every (dl, along) pair exactly - no clamped length axis, no zero
/// cutoff, no nearest-neighbour steps like the old 2D grid - and at 16 KB
/// it stays resident in L1 instead of streaming from L2.
pub(crate) const ERF_N: usize = 2048;
pub(crate) const ERF_X: f64 = 7.0; // erf(7/sqrt 2) = 1 - 2e-12: saturated
pub(crate) static ERF_LUT: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();

/// The field setup evaluates the same positive Gaussian exponent at every
/// active bin/source/subcell. A small linear table is faster than rebuilding
/// the degree-six exp polynomial for each setup sample; the stored f32 field
/// is already much coarser than this interpolation error.
pub(crate) const FAST_EXP_N: usize = 8192;
pub(crate) const FAST_EXP_X: f64 = 12.0;
pub(crate) static FAST_EXP_LUT: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();

pub(crate) fn build_fast_exp_lut() -> Vec<f32> {
    (0..=FAST_EXP_N)
        .map(|i| (-(i as f64 * FAST_EXP_X / FAST_EXP_N as f64)).exp() as f32)
        .collect()
}

#[inline(always)]
pub(crate) fn fast_exp_lut(x: f64, table: &[f32]) -> f32 {
    if x <= 0.0 {
        return 1.0;
    }
    if x >= FAST_EXP_X {
        return 0.0;
    }
    let f = x * FAST_EXP_N as f64 / FAST_EXP_X;
    let i = f as usize;
    let lo = table[i];
    lo + (table[i + 1] - lo) * (f - i as f64) as f32
}

pub(crate) fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let p = (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
        + 0.254_829_592)
        * t;
    sign * (1.0 - p * (-x * x).exp())
}

pub(crate) fn build_erf_lut() -> Vec<f32> {
    (0..=ERF_N)
        .map(|i| {
            let x = i as f64 / ERF_N as f64 * ERF_X;
            ((std::f64::consts::PI / 2.0).sqrt() * erf_approx(x / std::f64::consts::SQRT_2)) as f32
        })
        .collect()
}

/// e^(-x) for x >= 0 without the libm call: reduce to 2^(-x/ln 2), split
/// into an integer part (folded straight into the exponent bits) and a
/// reduced argument in [-ln2/2, ln2/2], and evaluate exp with the Taylor
/// polynomial of degree 6. The relative error stays below 2e-7 - two orders
/// under the display quantisation the glow cutoffs already enforce - and
/// the hot deposition loop saves the indirect call per touched segment.
#[inline(always)]
pub(crate) fn fast_exp_neg(x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    let y = -x * std::f64::consts::LOG2_E;
    let n = (y + 0.5).floor() as i32;
    let z = (y - n as f64) * std::f64::consts::LN_2;
    let p = 1.0
        + z * (1.0
            + z * (0.5 + z * (1.0 / 6.0 + z * (1.0 / 24.0 + z * (1.0 / 120.0 + z / 720.0)))));
    p * f64::from_bits(((n + 1023) as u64) << 52)
}

/// sqrt(pi/2) * erf(x / sqrt 2), odd in x, linear between nodes. Past
/// ERF_X the remaining tail is below 2e-12, so the saturated endpoint is
/// exact to well below the table's own resolution.
#[inline]
pub(crate) fn axial_end(x: f64, t: &[f32]) -> f64 {
    let a = x.abs();
    let v = if a >= ERF_X {
        (std::f64::consts::PI / 2.0).sqrt()
    } else {
        let f = a * (ERF_N as f64 / ERF_X);
        let i = (f as usize).min(ERF_N - 1);
        let lo = t[i] as f64;
        lo + (t[i + 1] as f64 - lo) * (f - i as f64)
    };
    if x < 0.0 {
        -v
    } else {
        v
    }
}

/// The exact line integral of the glow's gaussian exp(-d^2 / 2 sig^2)
/// along the segment, times the transmittance in effect when it was
/// traced: split the glow offset into its axial and perpendicular parts
/// (relative to the midpoint, which the tail cutoff already needs, so the
/// two share every product), keep the perpendicular factor as-is and
/// integrate the axial gaussian in closed form - erf at the distances from
/// both endpoints. The segment's stored unit axis and length make this
/// root-free and division-free.
/// Reference form of the exact integral, used by the quadrature test; the
/// deposition loop calls `segment_glow_weight_at` with the per-glow
/// constants it already has.
#[cfg(test)]
#[inline]
pub(crate) fn segment_glow_weight(gl: &Glow, s: &Seg, erf_t: &[f32]) -> f64 {
    let inv = gl.sig.recip();
    segment_glow_weight_at(
        gl,
        s,
        erf_t,
        inv,
        inv * inv * 0.5,
        gl.p.x - s.m[0] as f64,
        gl.p.y - s.m[1] as f64,
        gl.p.z - s.m[2] as f64,
    )
}

/// The exact line integral above, with the per-glow constants and the
/// midpoint offset already computed by the caller (the tail cutoff needs
/// the same products, so nothing is evaluated twice).
#[cfg(test)]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn segment_glow_weight_at(
    gl: &Glow,
    s: &Seg,
    erf_t: &[f32],
    inv: f64,
    inv2h: f64,
    dmx: f64,
    dmy: f64,
    dmz: f64,
) -> f64 {
    let dm2 = dmx * dmx + dmy * dmy + dmz * dmz;
    let q = dmx * s.u[0] as f64 + dmy * s.u[1] as f64 + dmz * s.u[2] as f64;
    let perp2 = (dm2 - q * q).max(0.0);
    let dl = s.dl as f64;
    let along = q + 0.5 * dl;
    let axial = axial_end(along * inv, erf_t) + axial_end((dl - along) * inv, erf_t);
    fast_exp_neg(perp2 * inv2h) * gl.sig * axial * s.tr as f64
}

/// Fast quadrature for the broad, low-contrast funnel groups. Their Gaussian
/// radius is comparable to a traced segment, so sampling the segment midpoint
/// is sufficient at terminal precision and avoids the two axial LUT lookups.
/// The midpoint offset and the folded inverse variance are exactly what the
/// tail cutoff and the exact path already computed.
#[inline(always)]
pub(crate) fn segment_glow_midpoint(dm2: f64, inv2h: f64, s: &Seg) -> f64 {
    fast_exp_neg(dm2 * inv2h) * s.dl as f64 * s.tr as f64
}

/// Constants used while replaying one glow over the static segment arena.
/// Keeping these separate from `Glow` makes the segment-centric hot loop
/// independent of the per-frame setup work (radius, cutoff and reciprocals).
#[derive(Clone, Copy)]
pub(crate) struct GlowParams {
    pub(crate) p: [f64; 3],
    pub(crate) c: [f64; 3],
    pub(crate) sig: f64,
    pub(crate) inv: f64,
    pub(crate) inv2h: f64,
    pub(crate) inner2: f64,
    pub(crate) outer2: f64,
    pub(crate) reach2: f64,
    pub(crate) range: isize,
    pub(crate) fast: bool,
}

impl GlowParams {
    pub(crate) fn new(gl: &Glow) -> GlowParams {
        let gr = gl.p.len();
        let rej = gl.sig * 3.5 + 0.06 * gr;
        let peak = gl.c[0].max(gl.c[1]).max(gl.c[2]);
        let cutoff = if peak < 1.0 {
            GLOW_CUTOFF_DIM
        } else {
            GLOW_CUTOFF_BRIGHT
        };
        let inner = (gr - rej - 1e-4).max(0.0);
        let outer = gr + rej + 1e-4;
        let reach = cutoff * gl.sig + GLOW_SEG_HALF_MAX;
        let inv = gl.sig.recip();
        GlowParams {
            p: [gl.p.x, gl.p.y, gl.p.z],
            c: gl.c,
            sig: gl.sig,
            inv,
            inv2h: inv * inv * 0.5,
            inner2: inner * inner,
            outer2: outer * outer,
            reach2: reach * reach,
            range: (rej / BIN_W).ceil() as isize + 1,
            fast: gl.fast,
        }
    }
}

/// The exact finite-segment integral for the segment-centric deposition path.
/// The midpoint offset and all glow constants are shared with the tail test,
/// so the hot loop does not repeat setup work for a segment/glow pair.
#[inline(always)]
pub(crate) fn segment_glow_weight_params(
    gl: &GlowParams,
    s: &Seg,
    erf_t: &[f32],
    dmx: f64,
    dmy: f64,
    dmz: f64,
) -> f64 {
    let dm2 = dmx * dmx + dmy * dmy + dmz * dmz;
    let q = dmx * s.u[0] as f64 + dmy * s.u[1] as f64 + dmz * s.u[2] as f64;
    let perp2 = (dm2 - q * q).max(0.0);
    let dl = s.dl as f64;
    let along = q + 0.5 * dl;
    let axial = axial_end(along * gl.inv, erf_t) + axial_end((dl - along) * gl.inv, erf_t);
    fast_exp_neg(perp2 * gl.inv2h) * gl.sig * axial * s.tr as f64
}

/// Add a glow to every conservative bin its tail can reach. The bit mask is
/// the key change from the old glow-major loop: a bin is visited once in the
/// frame even when many stream glows overlap it.
pub(crate) fn mark_glow_bins(
    gl: &GlowParams,
    bit: u64,
    bin_glows: &mut [u64],
    active_bins: &mut Vec<u32>,
) {
    let cell = |v: f64| (((v / BIN_W).floor() as isize) + BIN_C).clamp(0, BIN_N as isize - 1);
    let (gx, gy, gz) = (cell(gl.p[0]), cell(gl.p[1]), cell(gl.p[2]));
    let last = BIN_N as isize - 1;

    let axis_bounds = |i: isize| {
        if i == 0 || i == last {
            (0.0, GLOW_R * GLOW_R)
        } else {
            let lo = (i - BIN_C) as f64 * BIN_W;
            let hi = lo + BIN_W;
            let lo2 = lo * lo;
            let hi2 = hi * hi;
            let min2 = if lo <= 0.0 && hi >= 0.0 {
                0.0
            } else {
                lo2.min(hi2)
            };
            (min2, lo2.max(hi2))
        }
    };
    let point_axis_min = |i: isize, p: f64| {
        if i == 0 || i == last {
            0.0
        } else {
            let lo = (i - BIN_C) as f64 * BIN_W;
            let hi = lo + BIN_W;
            if p < lo {
                (p - lo) * (p - lo)
            } else if p > hi {
                (p - hi) * (p - hi)
            } else {
                0.0
            }
        }
    };
    let mut xdist = [0.0; BIN_N];
    let mut ydist = [0.0; BIN_N];
    let mut zdist = [0.0; BIN_N];
    for i in 0..BIN_N {
        xdist[i] = point_axis_min(i as isize, gl.p[0]);
        ydist[i] = point_axis_min(i as isize, gl.p[1]);
        zdist[i] = point_axis_min(i as isize, gl.p[2]);
    }

    for z in (gz - gl.range).max(0)..=(gz + gl.range).min(last) {
        let (zmin, zmax) = axis_bounds(z);
        for y in (gy - gl.range).max(0)..=(gy + gl.range).min(last) {
            let (ymin, ymax) = axis_bounds(y);
            for x in (gx - gl.range).max(0)..=(gx + gl.range).min(last) {
                if xdist[x as usize] + ydist[y as usize] + zdist[z as usize] > gl.reach2 {
                    continue;
                }
                let (xmin, xmax) = axis_bounds(x);
                if ymin + zmin + xmin > gl.outer2 || ymax + zmax + xmax < gl.inner2 {
                    continue;
                }
                let b = (x + BIN_N as isize * (y + BIN_N as isize * z)) as usize;
                if bin_glows[b] == 0 {
                    active_bins.push(b as u32);
                }
                bin_glows[b] |= bit;
            }
        }
    }
}

/// Evaluate all glows that can reach one segment. The segment is loaded once,
/// and its pixel accumulator is updated once after all glow contributions have
/// been summed. This removes the random pixel read/modify/write from the
/// innermost glow loop.
#[inline(always)]
pub(crate) fn segment_glow_add(
    s: &Seg,
    mask: u64,
    glows: &[GlowParams],
    erf_t: &[f32],
) -> [f64; 3] {
    let r2 = s.r2 as f64;
    let sx = s.m[0] as f64;
    let sy = s.m[1] as f64;
    let sz = s.m[2] as f64;
    let mut bits = mask;
    let mut add = [0.0; 3];
    while bits != 0 {
        let i = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        let gl = &glows[i];
        if r2 < gl.inner2 || r2 > gl.outer2 {
            continue;
        }
        let dmx = gl.p[0] - sx;
        let dmy = gl.p[1] - sy;
        let dmz = gl.p[2] - sz;
        let dm2 = dmx * dmx + dmy * dmy + dmz * dmz;
        if dm2 > gl.reach2 {
            continue;
        }
        let e = if gl.fast {
            segment_glow_midpoint(dm2, gl.inv2h, s)
        } else {
            segment_glow_weight_params(gl, s, erf_t, dmx, dmy, dmz)
        };
        add[0] += gl.c[0] * e;
        add[1] += gl.c[1] * e;
        add[2] += gl.c[2] * e;
    }
    add
}

/// Process a range of active spatial bins. Each segment belongs to exactly
/// one bin, so partitioning bins gives workers disjoint input without locks.
#[inline(always)]
pub(crate) fn add_fast_pixel(buf: &mut GlowBuf, px: u32, energy: f32) {
    // Fast field values are non-negative. Do not maintain a touched list for
    // this dense path; the reduction scans the small output grid once, which
    // is cheaper than a branch and push for every path segment.
    let dst = &mut buf.fast_px[px as usize];
    // All fast funnel primitives share this fixed shock-heated colour ratio;
    // keep only scalar energy in both the field and the worker buffer.
    *dst += energy;
}

#[inline(always)]
pub(crate) fn add_exact_pixel(buf: &mut GlowBuf, px: u32, add: [f64; 3]) {
    if add == [0.0; 3] {
        return;
    }
    let dst = &mut buf.px[px as usize];
    if *dst == [0.0; 3] {
        buf.touched.push(px);
    }
    dst[0] += add[0];
    dst[1] += add[1];
    dst[2] += add[2];
}

/// Merge one worker's scalar f32 funnel field and exact f64 stellar field into
/// the frame buffer. Keeping the two formats separate makes the hot funnel
/// loop cheap without weakening the exact source kernel's accumulation.
pub(crate) fn reduce_glow_buf(buf: &mut GlowBuf, st: &mut [[f64; 3]], lit: &mut Vec<u32>) {
    for (i, slot) in buf.fast_px.iter_mut().enumerate() {
        let energy = *slot;
        *slot = 0.0;
        if energy == 0.0 {
            continue;
        }
        let dst = &mut st[i];
        if *dst == [0.0; 3] {
            lit.push(i as u32);
        }
        let add = energy as f64;
        dst[0] += add;
        dst[1] += add * 0.75;
        dst[2] += add * 0.45;
    }
    for px in buf.touched.drain(..) {
        let i = px as usize;
        let add = buf.px[i];
        buf.px[i] = [0.0; 3];
        let dst = &mut st[i];
        if *dst == [0.0; 3] {
            lit.push(px);
        }
        dst[0] += add[0];
        dst[1] += add[1];
        dst[2] += add[2];
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn deposit_bin_range(
    active_bins: &[u32],
    begin: usize,
    end: usize,
    bin_field: &[u32],
    bin_fast: &[FastBin],
    fast_segs: &[FastSeg],
    fast_off: &[u32],
    segs: &[Seg],
    bin_off: &[u32],
    glows: &[GlowParams],
    erf_t: &[f32],
    replay_fast: bool,
    buf: &mut GlowBuf,
) {
    for &bin in &active_bins[begin..end] {
        let b = bin as usize;
        let slot = bin_field[b];
        let exact = if slot == u32::MAX {
            0
        } else {
            bin_fast[slot as usize].exact
        };
        if replay_fast && slot != u32::MAX && bin_fast[slot as usize].peak >= FAST_BIN_LOD_MIN {
            let field = &bin_fast[slot as usize].field;
            // The compact arena is built before this kernel whenever a fast
            // glow exists. Keeping the fallback out of the hot loop makes
            // the common sparse-matrix representation branch-free.
            for fs in &fast_segs[fast_off[b] as usize..fast_off[b + 1] as usize] {
                let fast = field[(fs.px_sub & FAST_SUB_MASK) as usize];
                add_fast_pixel(buf, fs.px_sub >> FAST_SUB_BITS, fast * fs.weight);
            }
        }
        if exact != 0 {
            for s in &segs[bin_off[b] as usize..bin_off[b + 1] as usize] {
                add_exact_pixel(buf, s.px, segment_glow_add(s, exact, glows, erf_t));
            }
        }
    }
}

#[inline(always)]
pub(crate) fn fast_subcell(s: &Seg, b: usize) -> usize {
    let bx = b % BIN_N;
    let by = (b / BIN_N) % BIN_N;
    let bz = b / (BIN_N * BIN_N);
    let lo_x = (bx as isize - BIN_C) as f64 * BIN_W;
    let lo_y = (by as isize - BIN_C) as f64 * BIN_W;
    let lo_z = (bz as isize - BIN_C) as f64 * BIN_W;
    let ix =
        (((s.m[0] as f64 - lo_x) / BIN_W * FAST_SUBDIV_X as f64) as usize).min(FAST_SUBDIV_X - 1);
    let iy =
        (((s.m[1] as f64 - lo_y) / BIN_W * FAST_SUBDIV_Y as f64) as usize).min(FAST_SUBDIV_Y - 1);
    let iz =
        (((s.m[2] as f64 - lo_z) / BIN_W * FAST_SUBDIV_Z as f64) as usize).min(FAST_SUBDIV_Z - 1);
    ix + FAST_SUBDIV_X * iy + FAST_SUBDIV_X * FAST_SUBDIV_Y * iz
}

/// Split active bins by segment count rather than by bin count. Photon-sphere
/// bins are much denser than the outer bins, so equal bin ranges otherwise
/// leave one worker with almost all of the frame's work.
pub(crate) fn split_bin_work(
    active_bins: &[u32],
    bin_off: &[u32],
    workers: usize,
) -> Vec<(usize, usize)> {
    let total: u64 = active_bins
        .iter()
        .map(|&b| (bin_off[b as usize + 1] - bin_off[b as usize]) as u64)
        .sum();
    let mut ranges = Vec::with_capacity(workers);
    let mut begin = 0;
    let mut remaining = total;
    for worker in 0..workers {
        if begin == active_bins.len() {
            break;
        }
        let left = (workers - worker) as u64;
        let target = remaining.div_ceil(left);
        let start = begin;
        let mut work = 0u64;
        while begin < active_bins.len() && (work < target || begin == start) {
            let b = active_bins[begin] as usize;
            work += (bin_off[b + 1] - bin_off[b]) as u64;
            begin += 1;
        }
        ranges.push((start, begin));
        remaining -= work;
    }
    ranges
}

/// Uniform bins over the cube of side BIN_N * BIN_W centred on the hole -
/// the whole region any glow can light up, out past where the massive
/// star spawns - so a glow only ever meets the segments physically near
/// it instead of all of them.
pub(crate) const BIN_N: usize = 75;
pub(crate) const BIN_W: f64 = 1.2;
/// Fast funnel fields keep reference resolution across the screen and use
/// half as many depth samples along the camera axis.
pub(crate) const FAST_SUBDIV_X: usize = 2;
pub(crate) const FAST_SUBDIV_Y: usize = 4;
pub(crate) const FAST_SUBDIV_Z: usize = 4;
pub(crate) const FAST_SUBCELLS: usize = FAST_SUBDIV_X * FAST_SUBDIV_Y * FAST_SUBDIV_Z;
pub(crate) const FAST_SUB_BITS: u32 = 5;
pub(crate) const FAST_SUB_MASK: u32 = (1 << FAST_SUB_BITS) - 1;
/// Midpoints of the scalar subcells on each bin axis.
pub(crate) const FAST_SUB_OFFSETS_X: [f64; FAST_SUBDIV_X] = [BIN_W * 0.25, BIN_W * 0.75];
pub(crate) const FAST_SUB_OFFSETS_YZ: [f64; FAST_SUBDIV_Y] =
    [BIN_W * 0.125, BIN_W * 0.375, BIN_W * 0.625, BIN_W * 0.875];
/// Importance threshold for the adaptive fast-field LOD experiment. Zero is
/// the reference path; non-zero values drop whole low-energy spatial bins
/// whose contribution cannot normally change a terminal pixel.
pub(crate) const FAST_BIN_LOD_MIN: f32 = 1.0e-8;
/// Experimental temporal froxel update. Dense funnel volumes update one
/// interleaved set of spatial bins per frame; small fast-glow lists retain
/// the exact per-frame path so ordinary stars and focused tests are unchanged.
pub(crate) const FAST_TEMPORAL_PHASES: u32 = 4;
/// the cube's centre: the bin index of the coordinate origin
pub(crate) const BIN_C: isize = (BIN_N as isize) / 2;

/// Spread temporal updates through all three volume axes. The original
/// `bin % phases` selected x-aligned slabs because x is the low-order bin
/// coordinate; after lensing those coherent slabs showed up as clumps
/// stepping forwards and backwards. For eight phases the low Morton bits
/// assign every cell in a 2x2x2 neighbourhood to a different frame.
#[inline]
pub(crate) fn fast_temporal_slot(bin: u32) -> u32 {
    let b = bin as usize;
    let x = b % BIN_N;
    let y = (b / BIN_N) % BIN_N;
    let z = b / (BIN_N * BIN_N);
    match FAST_TEMPORAL_PHASES {
        2 => ((x ^ y ^ z) & 1) as u32,
        4 => (((x ^ z) & 1) | (((y ^ z) & 1) << 1)) as u32,
        _ => ((x & 1) | ((y & 1) << 1) | ((z & 1) << 2)) as u32 % FAST_TEMPORAL_PHASES,
    }
}

/// Motion close to the photon sphere is strongly magnified on screen. Keep
/// that small central volume current every frame; interleave the much larger
/// outer ribbon where one-bin latency is visually far less noticeable.
#[inline]
pub(crate) fn fast_temporal_scheduled(bin: u32, phase: u32) -> bool {
    let b = bin as usize;
    let x = b % BIN_N;
    let y = (b / BIN_N) % BIN_N;
    let z = b / (BIN_N * BIN_N);
    let cx = x as isize - BIN_C;
    let cy = y as isize - BIN_C;
    let cz = z as isize - BIN_C;
    let inner = cx * cx + cy * cy + cz * cz <= 25;
    inner || fast_temporal_slot(bin) == phase
}

/// The bin a segment's midpoint falls in, clamped to the cube's edge.
pub(crate) fn bin_of(s: &Seg) -> usize {
    let c = |m: f32| ((((m as f64) / BIN_W).floor() as isize) + BIN_C).clamp(0, BIN_N as isize - 1);
    let x = c(s.m[0]);
    let y = c(s.m[1]);
    let z = c(s.m[2]);
    (x + BIN_N as isize * (y + BIN_N as isize * z)) as usize
}

/// Sort the segments into their bins: count per bin, turn the counts into
/// exclusive prefix offsets, then permute in place - each swap drops one
/// segment into its bin's next free slot, so no second arena is needed.
/// The bin index computed by the counting pass is kept in `bins` so the
/// permutation does not have to derive it again for every element (and for
/// every element swapped in): at ten million segments that is the better
/// part of the sort's cost. The scratch buffer is retained between
/// re-traces so its pages stay warm.
pub(crate) fn build_bins(
    segs: &mut [Seg],
    bin_off: &mut Vec<u32>,
    bins: &mut Vec<u32>,
    cur: &mut Vec<u32>,
) {
    bin_off.clear();
    bin_off.resize(BIN_N * BIN_N * BIN_N + 1, 0);
    bins.clear();
    bins.reserve(segs.len());
    for s in segs.iter() {
        let b = bin_of(s) as u32;
        bins.push(b);
        bin_off[b as usize + 1] += 1;
    }
    for i in 1..bin_off.len() {
        bin_off[i] += bin_off[i - 1];
    }
    let mut i = 0;
    // `cur` is a caller-owned scratch buffer: re-allocating the bin-offset
    // copy on every re-trace would fault in the same megabytes again and
    // again for no benefit.
    cur.clear();
    cur.extend_from_slice(&bin_off[..bin_off.len() - 1]);
    while i < segs.len() {
        let b = bins[i] as usize;
        if (i as u32) >= bin_off[b] && (i as u32) < bin_off[b + 1] {
            i += 1;
        } else {
            let t = cur[b] as usize;
            segs.swap(i, t);
            bins.swap(i, t);
            cur[b] += 1;
        }
    }
    // This is an I-frame-only pass. Cache the fast-field subcell while the
    // segment arena is already hot; P-frames can then select it with one byte
    // load instead of recomputing three bin-local coordinate divisions.
    for b in 0..bin_off.len() - 1 {
        for s in &mut segs[bin_off[b] as usize..bin_off[b + 1] as usize] {
            s.sub = fast_subcell(s, b) as u8;
        }
    }
}

/// Copy only the metadata needed by the fast funnel replay into a compact,
/// bin-aligned arena. The full segment records stay cold and are touched only
/// by bins containing exact stellar glows.
pub(crate) fn build_fast_arena(
    segs: &[Seg],
    bin_off: &[u32],
    out: &mut Vec<FastSeg>,
    off: &mut Vec<u32>,
) {
    out.clear();
    off.clear();
    off.reserve(bin_off.len());
    off.push(0);
    for b in 0..bin_off.len() - 1 {
        let start = out.len();
        for s in &segs[bin_off[b] as usize..bin_off[b + 1] as usize] {
            out.push(FastSeg {
                px_sub: (s.px << FAST_SUB_BITS) | s.sub as u32,
                weight: s.dl * s.tr,
            });
        }
        // Keep the field vector hot by retaining bin-major traversal, but
        // transpose each bin's scatter list into screen order. The output
        // writes then advance through nearby pixels instead of following the
        // arbitrary order left by the spatial permutation.
        out[start..].sort_unstable_by_key(|s| s.px_sub);
        // A ray can visit the same bin/subcell more than once near the
        // photon sphere. Fold those repeated matrix entries while the bin's
        // cache line is already hot; this is the sparse analogue of packing
        // a dense micro-tile before feeding it to the multiply pipeline.
        let mut write = start;
        for read in start..out.len() {
            let rec = out[read];
            if write > start && out[write - 1].px_sub == rec.px_sub {
                out[write - 1].weight += rec.weight;
            } else {
                out[write] = rec;
                write += 1;
            }
        }
        out.truncate(write);
        off.push(write as u32);
    }
}

/// Add one glow's light to `out`, indexed by pixel. This is the same sum the
/// trace used to carry inline - radial pre-reject and the gaussian line
/// integral with transmittance - but only over
/// the bins within the glow's reach, a few thousand segments instead of
/// every segment tested against every glow.
#[cfg(test)]
pub(crate) fn deposit_one_impl<F, const FAST: bool>(
    gl: &Glow,
    segs: &[Seg],
    bin_off: &[u32],
    out: &mut F,
) where
    F: FnMut(usize, [f64; 3]),
{
    let erf_t = ERF_LUT.get_or_init(build_erf_lut);
    let gr = gl.p.len();
    let rej = gl.sig * 3.5 + 0.06 * gr;
    let range = (rej / BIN_W).ceil() as isize + 1;
    let cell = |v: f64| (((v / BIN_W).floor() as isize) + BIN_C).clamp(0, BIN_N as isize - 1);
    let (gx, gy, gz) = (cell(gl.p.x), cell(gl.p.y), cell(gl.p.z));
    let last = BIN_N as isize - 1;

    // `bin_of` indexes a segment by its midpoint. Reject a bin when its
    // axis-aligned box cannot intersect the same radial shell as the glow.
    // This is conservative (and therefore does not change the deposited
    // image), but avoids walking the segment slice in most of the cube bins
    // that the old rectangular neighbourhood included merely by shape.
    let axis_bounds = |i: isize| {
        if i == 0 || i == last {
            // The bin index is clamped at the cube boundary. Recorded
            // segments can consequently lie beyond the nominal edge.
            (0.0, GLOW_R * GLOW_R)
        } else {
            let lo = (i - BIN_C) as f64 * BIN_W;
            let hi = lo + BIN_W;
            let lo2 = lo * lo;
            let hi2 = hi * hi;
            let min2 = if lo <= 0.0 && hi >= 0.0 {
                0.0
            } else {
                lo2.min(hi2)
            };
            (min2, lo2.max(hi2))
        }
    };
    let inner = (gr - rej - 1e-4).max(0.0);
    let outer = gr + rej + 1e-4;
    let inner2 = inner * inner;
    let outer2 = outer * outer;
    let peak = gl.c[0].max(gl.c[1]).max(gl.c[2]);
    let cutoff = if peak < 1.0 {
        GLOW_CUTOFF_DIM
    } else {
        GLOW_CUTOFF_BRIGHT
    };
    let reach = cutoff * gl.sig + GLOW_SEG_HALF_MAX;
    let reach2 = reach * reach;
    // The same conservative query, this time around the glow's actual
    // position rather than around the hole. It removes corner bins from the
    // rectangular neighbourhood before touching their segment slices.
    let point_axis_min = |i: isize, p: f64| {
        if i == 0 || i == last {
            // Clamped edge bins may contain points beyond the nominal cube.
            0.0
        } else {
            let lo = (i - BIN_C) as f64 * BIN_W;
            let hi = lo + BIN_W;
            if p < lo {
                (p - lo) * (p - lo)
            } else if p > hi {
                (p - hi) * (p - hi)
            } else {
                0.0
            }
        }
    };
    let mut xdist = [0.0; BIN_N];
    let mut ydist = [0.0; BIN_N];
    let mut zdist = [0.0; BIN_N];
    for i in 0..BIN_N {
        xdist[i] = point_axis_min(i as isize, gl.p.x);
        ydist[i] = point_axis_min(i as isize, gl.p.y);
        zdist[i] = point_axis_min(i as isize, gl.p.z);
    }
    // The Gaussian scale and the colour are glow-constant: fold them once
    // per glow instead of once per touched segment. Neither kernel needs a
    // further scale factor - the exact integral folds `gl.sig` in
    // analytically, the midpoint quadrature has none.
    let inv = gl.sig.recip();
    let inv2h = inv * inv * 0.5;
    let cs = gl.c;
    for z in (gz - range).max(0)..=(gz + range).min(last) {
        let (zmin, zmax) = axis_bounds(z);
        for y in (gy - range).max(0)..=(gy + range).min(last) {
            let (ymin, ymax) = axis_bounds(y);
            for x in (gx - range).max(0)..=(gx + range).min(last) {
                if xdist[x as usize] + ydist[y as usize] + zdist[z as usize] > reach2 {
                    continue;
                }
                let (xmin, xmax) = axis_bounds(x);
                if ymin + zmin + xmin > outer2 || ymax + zmax + xmax < inner2 {
                    continue;
                }
                let b = (x + BIN_N as isize * (y + BIN_N as isize * z)) as usize;
                for s in &segs[bin_off[b] as usize..bin_off[b + 1] as usize] {
                    // cheap radial pre-reject: the glow lives in a shell
                    // around the hole at its own radius. The squared form
                    // avoids the square root the record used to pay just to
                    // store an unsquared radius.
                    let r2 = s.r2 as f64;
                    if r2 < inner2 || r2 > outer2 {
                        continue;
                    }
                    // The Gaussian never reaches mathematical zero. The
                    // midpoint bound drops only tails below display
                    // quantisation, before paying for the two erf lookups
                    // and the exponential in the exact weight. The same
                    // offset then feeds the integral itself.
                    let (dmx, dmy, dmz) = (
                        gl.p.x - s.m[0] as f64,
                        gl.p.y - s.m[1] as f64,
                        gl.p.z - s.m[2] as f64,
                    );
                    let dm2 = dmx * dmx + dmy * dmy + dmz * dmz;
                    if dm2 > reach2 {
                        continue;
                    }
                    // The exact kernel folds in `gl.sig` analytically; the
                    // midpoint quadrature has no scale factor of its own, so
                    // both paths just multiply their kernel by the colour.
                    let e = if FAST {
                        segment_glow_midpoint(dm2, inv2h, s)
                    } else {
                        segment_glow_weight_at(gl, s, erf_t, inv, inv2h, dmx, dmy, dmz)
                    };
                    out(s.px as usize, [cs[0] * e, cs[1] * e, cs[2] * e]);
                }
            }
        }
    }
}

/// Dispatch once per glow, so the hot segment loop is monomorphized: funnel
/// groups contain no branch or axial-integral work, while stellar glows keep
/// the exact path.
#[cfg(test)]
#[inline]
pub(crate) fn deposit_one<F>(gl: &Glow, segs: &[Seg], bin_off: &[u32], out: &mut F)
where
    F: FnMut(usize, [f64; 3]),
{
    if gl.fast {
        deposit_one_impl::<F, true>(gl, segs, bin_off, out);
    } else {
        deposit_one_impl::<F, false>(gl, segs, bin_off, out);
    }
}

#[derive(Clone, Copy)]
pub(crate) struct FastSeg {
    /// Upper bits are the output pixel, low five bits the 2x4x4 subcell.
    /// Packing makes the hot sparse record 8 bytes instead of 12.
    pub(crate) px_sub: u32,
    pub(crate) weight: f32,
}

#[derive(Clone, Copy)]
pub(crate) struct FastBin {
    /// All fast funnel sources share one colour ratio, so the replay only
    /// needs their scalar energy field.
    pub(crate) field: [f32; FAST_SUBCELLS],
    pub(crate) peak: f32,
    pub(crate) exact: u64,
}

impl FastBin {
    pub(crate) fn zero() -> FastBin {
        FastBin {
            field: [0.0; FAST_SUBCELLS],
            peak: 0.0,
            exact: 0,
        }
    }
}

/// Apply one sparse matrix row's change directly to the persistent output
/// accumulator. `FastBin::field` is the 32-wide sampled source vector and the
/// packed `FastSeg` arena is the row's non-zero `(pixel, subcell)` entries.
/// Rejected experiment (kept as a note): replaying runs of equal pixels with
/// one register accumulator per run turned out SLOWER than the flat
/// per-row RMW loop (18 -> 26 ms on the dense benchmark). The flat loop's
/// scattered `fast_accum[px] += v` chains for different pixels overlap in the
/// OOO window, while a run forces a serial FMA dependency chain whose latency
/// dominates at the measured average run length of 2.37 rows.
#[inline]
pub(crate) fn apply_fast_bin_delta(
    bin: u32,
    old: &FastBin,
    new: &FastBin,
    fast_segs: &[FastSeg],
    fast_off: &[u32],
    fast_accum: &mut [f32],
) {
    let b = bin as usize;
    let Some((&seg_start, &seg_end)) = fast_off.get(b).zip(fast_off.get(b + 1)) else {
        return;
    };
    let old_enabled = old.peak >= FAST_BIN_LOD_MIN;
    let new_enabled = new.peak >= FAST_BIN_LOD_MIN;
    let rows = &fast_segs[seg_start as usize..seg_end as usize];
    match (old_enabled, new_enabled) {
        (false, false) => {}
        (false, true) => {
            for fs in rows {
                let sub = (fs.px_sub & FAST_SUB_MASK) as usize;
                fast_accum[(fs.px_sub >> FAST_SUB_BITS) as usize] += new.field[sub] * fs.weight;
            }
        }
        (true, false) => {
            for fs in rows {
                let sub = (fs.px_sub & FAST_SUB_MASK) as usize;
                fast_accum[(fs.px_sub >> FAST_SUB_BITS) as usize] -= old.field[sub] * fs.weight;
            }
        }
        (true, true) => {
            let mut delta = [0.0f32; FAST_SUBCELLS];
            for (i, value) in delta.iter_mut().enumerate() {
                *value = new.field[i] - old.field[i];
            }
            for fs in rows {
                let sub = (fs.px_sub & FAST_SUB_MASK) as usize;
                fast_accum[(fs.px_sub >> FAST_SUB_BITS) as usize] += delta[sub] * fs.weight;
            }
        }
    }
}

/// Merge the persistent scalar fast result into the frame's RGB side buffer.
/// The dense scan is over the small output grid, not the millions of cold
/// segment records. A negative value can only be round-off from subtract/add
/// deltas, so it is ignored rather than turning a glow into negative light.
pub(crate) fn merge_fast_accum(fast_accum: &[f32], st: &mut [[f64; 3]], lit: &mut Vec<u32>) {
    for (i, &energy) in fast_accum.iter().enumerate() {
        if energy <= 0.0 {
            continue;
        }
        let dst = &mut st[i];
        if *dst == [0.0; 3] {
            lit.push(i as u32);
        }
        let add = energy as f64;
        dst[0] += add;
        dst[1] += add * 0.75;
        dst[2] += add * 0.45;
    }
}

/// Fingerprint the inputs that affect one scalar fast source. A compact source
/// generation mask can then mark only bins touched by changed sources instead
/// of hashing every source again for every active bin.
#[inline]
pub(crate) fn fast_source_key(gl: &GlowParams) -> u64 {
    if !gl.fast {
        return 0;
    }
    let mut key = 0xcbf2_9ce4_8422_2325u64;
    for value in [
        gl.p[0].to_bits(),
        gl.p[1].to_bits(),
        gl.p[2].to_bits(),
        gl.c[0].to_bits(),
        gl.sig.to_bits(),
    ] {
        key ^= value;
        key = key.wrapping_mul(0x1000_0000_01b3);
        key = key.rotate_left(7);
    }
    key
}

#[derive(Clone, Copy)]
pub(crate) struct SourceLayout {
    exact: usize,
    fast_group_size: usize,
}

impl SourceLayout {
    pub(crate) fn new(exact: usize, fast: usize) -> SourceLayout {
        let available = u64::BITS as usize - exact;
        let fast_group_size = if fast == 0 {
            1
        } else {
            fast.div_ceil(available.max(1))
        };
        SourceLayout {
            exact,
            fast_group_size,
        }
    }

    #[inline]
    pub(crate) fn source_bit(self, index: usize) -> u64 {
        let bit = if index < self.exact {
            index
        } else {
            self.exact + (index - self.exact) / self.fast_group_size
        };
        1u64 << bit
    }

    #[inline]
    pub(crate) fn exact_mask(self) -> u64 {
        if self.exact == u64::BITS as usize {
            u64::MAX
        } else {
            (1u64 << self.exact) - 1
        }
    }
}

pub(crate) fn build_fast_bin(
    bin: u32,
    mask: u64,
    params: &[GlowParams],
    layout: SourceLayout,
    exp_t: &[f32],
) -> FastBin {
    let b = bin as usize;
    let bx = b % BIN_N;
    let by = (b / BIN_N) % BIN_N;
    let bz = b / (BIN_N * BIN_N);
    let lo = [
        (bx as isize - BIN_C) as f64 * BIN_W,
        (by as isize - BIN_C) as f64 * BIN_W,
        (bz as isize - BIN_C) as f64 * BIN_W,
    ];
    let mut bits = mask;
    let mut out = FastBin::zero();
    while bits != 0 {
        let i = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        if i < layout.exact {
            out.exact |= 1u64 << i;
            continue;
        }
        let group = i - layout.exact;
        let begin = layout.exact + group * layout.fast_group_size;
        let end = (begin + layout.fast_group_size).min(params.len());
        for gl in &params[begin..end] {
            let gx = gl.p[0] - lo[0];
            let gy = gl.p[1] - lo[1];
            let gz = gl.p[2] - lo[2];
            for (z, &z_offset) in FAST_SUB_OFFSETS_YZ.iter().enumerate() {
                let dz = gz - z_offset;
                for (y, &y_offset) in FAST_SUB_OFFSETS_YZ.iter().enumerate() {
                    let dy = gy - y_offset;
                    let base = FAST_SUBDIV_X * y + FAST_SUBDIV_X * FAST_SUBDIV_Y * z;
                    for (x, &x_offset) in FAST_SUB_OFFSETS_X.iter().enumerate() {
                        let dx = gx - x_offset;
                        let dm2 = dx * dx + dy * dy + dz * dz;
                        if dm2 <= gl.reach2 {
                            let e = fast_exp_lut(dm2 * gl.inv2h, exp_t);
                            out.field[base + x] += gl.c[0] as f32 * e;
                        }
                    }
                }
            }
        }
    }
    out.peak = out.field.iter().copied().fold(0.0, f32::max);
    out
}

pub(crate) fn build_fast_fields(
    active_bins: &[u32],
    bin_glows: &[u64],
    params: &[GlowParams],
    layout: SourceLayout,
    exp_t: &[f32],
    fields: &mut [FastBin],
    par: bool,
    nthreads: usize,
) {
    let workers = if par {
        nthreads.min(active_bins.len()).max(1)
    } else {
        1
    };
    let chunk = active_bins.len().div_ceil(workers).max(1);
    if workers == 1 {
        for (&bin, out) in active_bins.iter().zip(fields.iter_mut()) {
            *out = build_fast_bin(bin, bin_glows[bin as usize], params, layout, exp_t);
        }
    } else {
        std::thread::scope(|scope| {
            for (bins, out) in active_bins.chunks(chunk).zip(fields.chunks_mut(chunk)) {
                scope.spawn(move || {
                    for (&bin, dst) in bins.iter().zip(out.iter_mut()) {
                        *dst = build_fast_bin(bin, bin_glows[bin as usize], params, layout, exp_t);
                    }
                });
            }
        });
    }
}

/// Per-worker glow accumulation. `px` is dense so updates need no hashing;
/// `touched` makes clearing and reduction proportional to the number of lit
/// pixels rather than the size of the entire ray grid.
#[derive(Default)]
pub(crate) struct GlowBuf {
    /// Exact stellar contributions retain f64 accumulation.
    pub(crate) px: Vec<[f64; 3]>,
    pub(crate) touched: Vec<u32>,
    /// The sampled funnel field is already scalar f32; RGB is restored only
    /// during reduction, avoiding three channel updates per segment.
    pub(crate) fast_px: Vec<f32>,
}

impl GlowBuf {
    pub(crate) fn new() -> GlowBuf {
        GlowBuf::default()
    }

    pub(crate) fn resize(&mut self, len: usize) {
        if self.px.len() != len {
            self.px = vec![[0.0; 3]; len];
            self.touched.clear();
        }
        if self.fast_px.len() != len {
            self.fast_px = vec![0.0; len];
        }
    }
}

#[derive(Default)]
pub(crate) struct GlowCache {
    /// Glow emission is kept separate from the large, mostly cold `Geo`
    /// record. The deposition kernel writes this compact array at random
    /// pixel indices, so it no longer drags the sky and crossing data into
    /// cache for every segment contribution.
    pub(crate) st: Vec<[f64; 3]>,
    /// One bit per glow for every spatial bin. A segment can therefore find
    /// all possible sources with one compact load.
    pub(crate) bin_glows: Vec<u64>,
    /// Sparse fast-field samples, indexed through `bin_field`. They are kept
    /// only for active bins so the 75^3 query cube does not consume hundreds
    /// of megabytes for empty cells.
    pub(crate) bin_field: Vec<u32>,
    pub(crate) bin_fast: Vec<FastBin>,
    /// Persistent fields, addressed by the dense `bin_field` slot map. Slots
    /// survive frames so only bins whose source generation changed rebuild.
    pub(crate) fast_masks: Vec<u64>,
    /// Per-source fingerprints from the previous frame; their XOR-free bit
    /// mask is used to dirty dependent bins without scanning every source in
    /// every bin.
    pub(crate) fast_param_keys: Vec<u64>,
    /// Compact hot-path copy of the segment metadata needed by the sampled
    /// funnel field. The full `Seg` arena remains available only for exact
    /// stellar bins.
    pub(crate) fast_segs: Vec<FastSeg>,
    pub(crate) fast_off: Vec<u32>,
    /// Persistent scalar result of the fast sparse multiply, one value per
    /// output pixel. Dirty bins update this buffer by subtraction/addition;
    /// unchanged bins never revisit their segment records.
    pub(crate) fast_accum: Vec<f32>,
    pub(crate) active_bins: Vec<u32>,
    pub(crate) bufs: Vec<GlowBuf>,
    /// Pixels lit by the current deposition.
    pub(crate) lit: Vec<u32>,
    /// Pixels lit by the previous deposition and therefore dirty after clear.
    pub(crate) previous_lit: Vec<u32>,
    /// Reusable scratch for the dirty-bin update: the per-frame field rebuild
    /// writes up to `active_bins` entries, so reallocating (and zero-filling)
    /// them every frame is pure waste.
    pub(crate) dirty_bins: Vec<u32>,
    pub(crate) dirty_slots: Vec<u32>,
    pub(crate) dirty_fields: Vec<FastBin>,
    /// Sparse glow pixels are dynamic too, but do not belong in the trace mask.
    pub(crate) mask: Vec<bool>,
    pub(crate) grid_len: usize,
    pub(crate) fast_temporal_phase: u32,
}

impl GlowCache {
    pub(crate) fn new() -> GlowCache {
        GlowCache::default()
    }
}

/// Upper bound for all dense worker accumulators together. At very large ray
/// grids deposition uses fewer workers instead of multiplying memory use by
/// the machine's CPU count.
pub(crate) const GLOW_BUF_BUDGET: usize = 32 * 1024 * 1024;
/// Bound persistent fast-field slots so temporal coherence cannot turn a
/// long-running orbit into an unbounded cache. A slot is 144 bytes at the
/// current 2x4x4 sampling, so this is about 18 MiB plus the index table.
pub(crate) const FAST_FIELD_CACHE_MAX: usize = 131_072;

/// Lay the frame's glows over the cached geometry. Parallel workers retain
/// their dense accumulation buffers between frames, but reduce and clear only
/// pixels they actually touched. `lit` similarly identifies the Geo entries
/// that need clearing at the beginning of the next glow frame.
/// Deposit one <=64-glow chunk with a bin-major traversal. The old path was
/// glow-major: the same dense photon-sphere bin was streamed once per glow.
/// Here a segment is loaded once, the bin's glow bitmask selects its sources,
/// and the compact pixel accumulator is updated once.
#[allow(clippy::too_many_arguments)]
pub(crate) fn deposit_glow_chunk(
    segs: &[Seg],
    bin_off: &[u32],
    glows: &[Glow],
    grid_len: usize,
    cache: &mut GlowCache,
    par: bool,
    nthreads: usize,
    delta_fast: bool,
) {
    let bin_len = bin_off.len().saturating_sub(1);
    let same_bin_layout = cache.bin_glows.len() == bin_len;
    if !same_bin_layout {
        cache.bin_glows.resize(bin_len, 0);
        cache.bin_field.clear();
        cache.bin_fast.clear();
        cache.fast_masks.clear();
        cache.fast_param_keys.clear();
    }
    if cache.bin_field.len() != bin_len {
        cache.bin_field.resize(bin_len, u32::MAX);
    }

    // The masks are sparse in practice. Clear only the bins used by the
    // preceding chunk/frame instead of streaming the whole 421k-bin array.
    // The slot map and fields survive: they form the temporal cache. Keep the
    // old list long enough to subtract rows that disappear this frame.
    let previous_bins = if same_bin_layout {
        std::mem::take(&mut cache.active_bins)
    } else {
        cache.active_bins.clear();
        Vec::new()
    };
    for &bin in &previous_bins {
        cache.bin_glows[bin as usize] = 0;
    }

    // Exact sources keep one bit each because the segment integrator needs
    // their identity. Dense sources only need a dirty-generation bit: their
    // scalar fields are additive, so several sources can safely share one.
    // Keeping exact sources first preserves the direct bit -> parameter map.
    let mut params_storage = Vec::with_capacity(glows.len());
    params_storage.extend(glows.iter().filter(|gl| !gl.fast).map(GlowParams::new));
    let exact_count = params_storage.len();
    params_storage.extend(glows.iter().filter(|gl| gl.fast).map(GlowParams::new));
    let params: &[GlowParams] = &params_storage;
    let fast_count = params.len() - exact_count;
    let layout = SourceLayout::new(exact_count, fast_count);
    let temporal_volume = fast_count >= 16;
    let exp_t = FAST_EXP_LUT.get_or_init(build_fast_exp_lut);
    let mut changed_fast_mask = 0u64;
    let mut current_param_keys = Vec::with_capacity(params.len());
    let layout_changed = cache.fast_param_keys.len() != params.len();
    for (i, gl) in params.iter().enumerate() {
        let key = fast_source_key(gl);
        if gl.fast && (layout_changed || cache.fast_param_keys.get(i).copied() != Some(key)) {
            changed_fast_mask |= layout.source_bit(i);
        }
        current_param_keys.push(key);
    }
    for (i, gl) in params.iter().enumerate() {
        mark_glow_bins(
            gl,
            layout.source_bit(i),
            &mut cache.bin_glows,
            &mut cache.active_bins,
        );
    }
    // `mark_glow_bins` is deliberately conservative and also marks empty
    // bins. Removing those here keeps the work splitter focused on real
    // segments without changing the set of accepted contributions.
    cache.active_bins.retain(|&b| {
        let b = b as usize;
        bin_off[b] < bin_off[b + 1]
    });

    // If a moving source would grow the persistent cache past its budget,
    // discard old slots and rebuild the current working set. This bounds the
    // long-running process instead of trading temporal coherence for a leak.
    let persistent = cache.active_bins.len() <= FAST_FIELD_CACHE_MAX;
    let cache_reset = !persistent
        || cache.bin_fast.len().saturating_add(cache.active_bins.len()) > FAST_FIELD_CACHE_MAX;
    if cache_reset {
        // The old rows are no longer addressable after a reset. Start the
        // persistent output from zero and add the new working set below.
        cache.fast_accum.fill(0.0);
        cache.bin_field.fill(u32::MAX);
        cache.bin_fast.clear();
        cache.fast_masks.clear();
    }
    let use_delta = delta_fast && persistent;
    if cache.active_bins.is_empty() {
        if use_delta {
            // With no current rows the mathematical result is exactly zero.
            // Reset the dense accumulator directly instead of spending a
            // full sparse walk subtracting rows whose output is disappearing.
            cache.fast_accum.fill(0.0);
            let zero = FastBin::zero();
            for &bin in &previous_bins {
                let slot = cache.bin_field[bin as usize];
                if slot == u32::MAX {
                    continue;
                }
                cache.bin_fast[slot as usize] = zero;
                cache.fast_masks[slot as usize] = 0;
            }
            merge_fast_accum(&cache.fast_accum, &mut cache.st, &mut cache.lit);
        }
        cache.fast_param_keys = current_param_keys;
        return;
    }
    if use_delta {
        // A row that leaves the active set must be removed from the output
        // accumulator. Clear its cached field too, so reappearing in a later
        // frame is treated as a new row and gets added back.
        let zero = FastBin::zero();
        for &bin in &previous_bins {
            let b = bin as usize;
            if cache.bin_glows[b] != 0 {
                continue;
            }
            let slot = cache.bin_field[b];
            if slot == u32::MAX {
                continue;
            }
            let old = cache.bin_fast[slot as usize];
            apply_fast_bin_delta(
                bin,
                &old,
                &zero,
                &cache.fast_segs,
                &cache.fast_off,
                &mut cache.fast_accum,
            );
            cache.bin_fast[slot as usize] = zero;
            cache.fast_masks[slot as usize] = 0;
        }
    }

    if persistent {
        let mut dirty_bins = std::mem::take(&mut cache.dirty_bins);
        let mut dirty_slots = std::mem::take(&mut cache.dirty_slots);
        let mut dirty_fields = std::mem::take(&mut cache.dirty_fields);
        dirty_bins.clear();
        dirty_slots.clear();
        for &bin in &cache.active_bins {
            let b = bin as usize;
            let mask = cache.bin_glows[b];
            let exact = mask & layout.exact_mask();
            let fast_mask = mask & !exact;
            let slot = if cache.bin_field[b] == u32::MAX {
                let slot = cache.bin_fast.len() as u32;
                cache.bin_field[b] = slot;
                cache.bin_fast.push(FastBin::zero());
                cache.fast_masks.push(0);
                slot
            } else {
                cache.bin_field[b]
            };
            let slot_i = slot as usize;
            let new_slot = cache.fast_masks[slot_i] == 0 && cache.bin_fast[slot_i].exact == 0;
            let mask_changed = cache.fast_masks[slot_i] != fast_mask;
            let moving = (fast_mask & changed_fast_mask) != 0;
            let scheduled =
                !temporal_volume || fast_temporal_scheduled(bin, cache.fast_temporal_phase);
            if new_slot || ((!temporal_volume || scheduled) && (mask_changed || moving)) {
                dirty_bins.push(bin);
                dirty_slots.push(slot_i as u32);
            } else {
                // Exact masks are cheap to refresh even when the scalar field
                // is reusable: an exact glow may move inside its current bin.
                cache.bin_fast[slot_i].exact = exact;
            }
        }

        // Funnel groups are broad, low-contrast midpoint primitives. Rebuild
        // only dirty fields; the existing bin worker splitter still
        // parallelizes the misses without locks, while hits are just a slot
        // lookup.
        if !dirty_bins.is_empty() {
            // Grow-only scratch: `build_fast_fields` overwrites every entry
            // it is given, so a steady-state frame must not pay a zero-fill.
            // The capacity/len settle at the working-set maximum.
            if dirty_fields.len() < dirty_bins.len() {
                dirty_fields.resize(dirty_bins.len(), FastBin::zero());
            }
            let n = dirty_bins.len();
            build_fast_fields(
                &dirty_bins,
                &cache.bin_glows,
                params,
                layout,
                exp_t,
                &mut dirty_fields[..n],
                par,
                nthreads,
            );
            for i in 0..dirty_bins.len() {
                let bin = dirty_bins[i];
                let slot = dirty_slots[i] as usize;
                let field = dirty_fields[i];
                let old_field = cache.bin_fast[slot];
                if use_delta {
                    apply_fast_bin_delta(
                        bin,
                        &old_field,
                        &field,
                        &cache.fast_segs,
                        &cache.fast_off,
                        &mut cache.fast_accum,
                    );
                }
                cache.bin_fast[slot] = field;
                cache.fast_masks[slot] = cache.bin_glows[bin as usize] & !field.exact;
            }
        }
        cache.dirty_bins = dirty_bins;
        cache.dirty_slots = dirty_slots;
        cache.dirty_fields = dirty_fields;
    } else {
        // The active set itself is larger than the persistent cache budget.
        // Use the old bounded working-set path for this frame and release it
        // after reduction instead of allowing the cache to grow unbounded.
        cache
            .bin_fast
            .resize(cache.active_bins.len(), FastBin::zero());
        for (i, &bin) in cache.active_bins.iter().enumerate() {
            cache.bin_field[bin as usize] = i as u32;
        }
        build_fast_fields(
            &cache.active_bins,
            &cache.bin_glows,
            params,
            layout,
            exp_t,
            &mut cache.bin_fast,
            par,
            nthreads,
        );
    }

    let replay_exact = glows.iter().any(|gl| !gl.fast);
    if use_delta {
        // Fast rows have already updated the persistent scalar result. Merge
        // it once over the output grid; if the chunk contains only fast
        // sources there is no worker pass at all.
        merge_fast_accum(&cache.fast_accum, &mut cache.st, &mut cache.lit);
    }
    if !use_delta || replay_exact {
        if cache.grid_len != grid_len {
            // A size change is an I-frame event, so release all old worker
            // capacities once instead of letting several grid sizes accumulate.
            cache.bufs.clear();
            cache.grid_len = grid_len;
        }
        let bytes_per_buf = grid_len
            .saturating_mul(std::mem::size_of::<[f64; 3]>())
            .saturating_add(grid_len.saturating_mul(std::mem::size_of::<f32>()))
            .max(1);
        let memory_workers = (GLOW_BUF_BUDGET / bytes_per_buf).max(1);
        let nt = if par {
            nthreads.min(memory_workers).min(cache.active_bins.len())
        } else {
            1
        };
        let erf_t = ERF_LUT.get_or_init(build_erf_lut);

        let workers = nt.max(1);
        while cache.bufs.len() < workers {
            cache.bufs.push(GlowBuf::new());
        }
        for buf in cache.bufs.iter_mut().take(workers) {
            buf.resize(grid_len);
        }

        let replay_fast = !use_delta;
        if nt <= 1 {
            {
                let active_bins = &cache.active_bins;
                let bin_field = &cache.bin_field;
                let bin_fast = &cache.bin_fast;
                let fast_segs = &cache.fast_segs;
                let fast_off = &cache.fast_off;
                let buf = &mut cache.bufs[0];
                deposit_bin_range(
                    active_bins,
                    0,
                    active_bins.len(),
                    bin_field,
                    bin_fast,
                    fast_segs,
                    fast_off,
                    segs,
                    bin_off,
                    params,
                    erf_t,
                    replay_fast,
                    buf,
                );
            }
            reduce_glow_buf(&mut cache.bufs[0], &mut cache.st, &mut cache.lit);
        } else {
            let ranges = split_bin_work(&cache.active_bins, bin_off, nt);
            let active_bins = &cache.active_bins;
            let bin_field = &cache.bin_field;
            let bin_fast = &cache.bin_fast;
            let fast_segs = &cache.fast_segs;
            let fast_off = &cache.fast_off;
            let bufs = &mut cache.bufs;
            std::thread::scope(|sc| {
                for ((begin, end), buf) in ranges.iter().copied().zip(bufs.iter_mut().take(nt)) {
                    sc.spawn(move || {
                        deposit_bin_range(
                            active_bins,
                            begin,
                            end,
                            bin_field,
                            bin_fast,
                            fast_segs,
                            fast_off,
                            segs,
                            bin_off,
                            params,
                            erf_t,
                            replay_fast,
                            buf,
                        );
                    });
                }
            });
            // Reduction remains deterministic in worker/range order. Fast field
            // sums are accumulated in f32; exact stellar sums remain f64.
            for buf in cache.bufs.iter_mut().take(ranges.len()) {
                reduce_glow_buf(buf, &mut cache.st, &mut cache.lit);
            }
        }
    }

    for i in 0..cache.active_bins.len() {
        let b = cache.active_bins[i] as usize;
        cache.bin_glows[b] = 0;
    }
    if !persistent {
        for &bin in &cache.active_bins {
            cache.bin_field[bin as usize] = u32::MAX;
        }
        cache.bin_fast.clear();
        cache.fast_masks.clear();
        cache.fast_param_keys.clear();
        cache.active_bins.clear();
    }
    cache.fast_param_keys = current_param_keys;
    cache.fast_temporal_phase = (cache.fast_temporal_phase + 1) % FAST_TEMPORAL_PHASES;
}

/// Lay the frame's glows over the cached geometry. Previous glow pixels are
/// cleared first, then all current sources are deposited through one
/// bin-major pass. The compact `GlowCache::st` keeps this random-write path
/// out of the large cold geometry records.
pub(crate) fn deposit_glows(
    segs: &[Seg],
    bin_off: &[u32],
    glows: &[Glow],
    grid_len: usize,
    cache: &mut GlowCache,
    par: bool,
    nthreads: usize,
) {
    if cache.st.len() != grid_len {
        cache.st = vec![[0.0; 3]; grid_len];
        cache.fast_accum = vec![0.0; grid_len];
        cache.lit.clear();
        cache.previous_lit.clear();
        cache.mask.clear();
    }
    if cache.fast_accum.len() != grid_len {
        cache.fast_accum = vec![0.0; grid_len];
    }
    if cache.mask.len() != grid_len {
        cache.mask.clear();
        cache.mask.resize(grid_len, false);
    }

    // Clear the previous glow, but retain its coordinates until after this
    // frame is shaded: those pixels must be redrawn once without the glow.
    cache.previous_lit.clear();
    cache.previous_lit.append(&mut cache.lit);
    for &px in &cache.previous_lit {
        cache.st[px as usize] = [0.0; 3];
        cache.mask[px as usize] = true;
    }
    if glows.is_empty() || segs.is_empty() {
        // Run the empty chunk once so rows from the preceding frame are
        // subtracted from the persistent accumulator instead of leaving a
        // temporal glow behind.
        deposit_glow_chunk(segs, bin_off, &[], grid_len, cache, par, nthreads, true);
        return;
    }
    if glows.iter().any(|glow| glow.fast) && cache.fast_off.len() != bin_off.len() {
        build_fast_arena(segs, bin_off, &mut cache.fast_segs, &mut cache.fast_off);
    }
    if cache.grid_len != grid_len {
        cache.bufs.clear();
        cache.grid_len = grid_len;
    }

    // Exact kernels need one identity bit per source. Fast scalar fields are
    // additive and share the remaining generation bits, so a dense Tidal
    // stream can stay in one persistent pass instead of disabling delta
    // replay merely because it contains more than 64 tiny primitives.
    let exact_count = glows.iter().filter(|glow| !glow.fast).count();
    let grouped_fast = exact_count < u64::BITS as usize
        || (exact_count == u64::BITS as usize && exact_count == glows.len());
    let delta_fast = grouped_fast;
    if !delta_fast {
        // Multi-chunk source lists use the bounded replay path. Do not leave
        // the previous persistent result to be merged into this frame.
        cache.fast_accum.fill(0.0);
        cache.fast_masks.fill(0);
        cache.bin_fast.fill(FastBin::zero());
    }
    if grouped_fast {
        deposit_glow_chunk(
            segs, bin_off, glows, grid_len, cache, par, nthreads, delta_fast,
        );
    } else {
        for chunk in glows.chunks(u64::BITS as usize) {
            deposit_glow_chunk(segs, bin_off, chunk, grid_len, cache, par, nthreads, false);
        }
    }
}
