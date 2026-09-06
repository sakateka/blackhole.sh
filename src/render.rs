//! Geodesic tracing, scene shading and reusable frame caches.

use std::thread;

use crate::camera::{Camera as Cam, VIEW};
use crate::glow::*;
use crate::math::{fbm3, hash3i, heat, smoothstep, V3};
use crate::matter::{Glow, RS};
use crate::options::Opt;

// 1 unit == one Schwarzschild radius.
// event horizon  r = 1, photon sphere r = 1.5, ISCO r = 3,
// apparent shadow radius 3*sqrt(3)/2 = 2.6.

pub(crate) const R_IN: f64 = 3.05; // inner rim of the disk (just outside the ISCO)
pub(crate) const R_OUT: f64 = 11.0; // outer edge
pub(crate) const DISK_OPA: f64 = 0.05; // transmittance of one disk crossing (opaque disk)
pub(crate) const ESCAPE: f64 = 32.0; // where a ray is considered free again
pub(crate) const MAX_STEPS: usize = 900;
pub(crate) const EXPOSURE: f64 = 1.0; // tone map exposure
pub(crate) const BRIGHT: f64 = 3.0; // disk emission scale
pub(crate) const STAR_DENSITY: f64 = 0.74; // probability a cell is empty; lower = more stars
/// target Gaussian radius of a star core, in ray-grid pixels; the actual
/// angular sigma is derived from it so a star is a crisp dot at every
/// resolution instead of a fixed-angle blob
pub(crate) const STAR_CORE: f64 = 0.6;
pub(crate) const STAR_SCALE: [f64; 3] = [44.0, 74.0, 120.0];
pub(crate) const STAR_BRI: [f64; 3] = [1.0, 0.55, 0.30];
/// Soft cap on how fast the disk turbulence may drift, in device pixels per
/// second. The Keplerian pattern near the inner rim moves at ~1.6 rad/s,
/// which is over a thousand pixels per second on a sixel grid - fine noise
/// granules then jump dozens of pixels between frames and the disk turns into
/// strobing static. Character grids are coarse enough that the cap never
/// engages there; their calm look is what this reproduces at device size.
pub(crate) const TURB_MAX_PX: f64 = 300.0;

/// 0 for x <= 0, x/(1+x) above: lets the glow blaze without a hard clip.
#[inline]
fn softclip(x: f64) -> f64 {
    if x <= 0.0 {
        0.0
    } else {
        x / (1.0 + x)
    }
}

/// Schwarzschild "force" on a photon (exact for the shape of the orbit).
#[inline]
pub(crate) fn accel(p: V3, h2: f64) -> V3 {
    let r2 = p.len2();
    let r = r2.sqrt();
    let r5 = r2 * r2 * r; // |p|^5
    p * (-1.5 * h2 / r5)
}

// --------------------------------------------------------- sampled tables
//
// Three per-frame transcendental costs dominated the profile, and all three
// are smooth enough to pre-sample:
//  - the disk turbulence is fbm3 over (cos(phi), sin(phi), nz(rr)) - a 2D
//    field in (phi, radius), rasterised once into a texture;
//  - the tone curve (1 - e^-x)^(1/1.85) has infinite slope at 0; a larger
//    uniform table keeps the interpolation error below terminal resolution
//    while removing the per-channel sqrt;
//  - the star twinkle needs one sin per sky pixel - a 7th-order polynomial
//    is indistinguishable at the 0.18 amplitude it modulates.

pub(crate) const TURB_K: f64 = 2.1; // turbulence noise frequency (see disk_em / shade)
pub(crate) const TAU: f64 = std::f64::consts::TAU;
pub(crate) const TURB_PHI: usize = 1024;
pub(crate) const TURB_RR: usize = 512;
pub(crate) static TURB_TEX: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();

/// Fill the turbulence texture once. About half a million noise lookups -
/// a tenth of a second single-threaded, a few milliseconds across cores,
/// and afterwards every frame samples it instead of recomputing fbm3. The
/// caller supplies the worker limit so `--threads 1` stays serial end-to-end.
pub(crate) fn build_turb_tex(nthreads: usize) {
    let mut tex = vec![0.0f64; TURB_RR * TURB_PHI];
    let rows_per = TURB_RR.div_ceil(nthreads);
    thread::scope(|sc| {
        for (n, band) in tex.chunks_mut(rows_per * TURB_PHI).enumerate() {
            sc.spawn(move || {
                for (r, row) in band.chunks_mut(TURB_PHI).enumerate() {
                    let rr = R_IN + (n * rows_per + r) as f64 / TURB_RR as f64 * (R_OUT - R_IN);
                    let nz = rr * 0.55 + (rr * 0.21).sin() * 0.8;
                    for (i, v) in row.iter_mut().enumerate() {
                        let phi = (i as f64 + 0.5) / TURB_PHI as f64 * TAU;
                        *v = fbm3(phi.cos() * TURB_K, phi.sin() * TURB_K, nz);
                    }
                }
            });
        }
    });
    let _ = TURB_TEX.set(tex);
}

/// Bilinear sample of the turbulence at pattern angle `phi` (any range) and
/// disk radius `rr`. This is what a frame pays per disk crossing.
#[inline]
pub(crate) fn turb(phi: f64, rr: f64) -> f64 {
    let tex = TURB_TEX.get().expect("turbulence texture");
    let mut u = (phi * (TURB_PHI as f64 / TAU)).fract();
    if u < 0.0 {
        u += 1.0;
    }
    let v = ((rr - R_IN) / (R_OUT - R_IN)).clamp(0.0, 1.0) * TURB_RR as f64;
    let fu = u * TURB_PHI as f64;
    let iu = fu as usize % TURB_PHI;
    let au = fu - fu.floor();
    let iv = (v as usize).min(TURB_RR - 1);
    let av = v - v.floor();
    let iv1 = (iv + 1).min(TURB_RR - 1);
    let iu1 = (iu + 1) % TURB_PHI;
    let a = tex[iv * TURB_PHI + iu] + (tex[iv * TURB_PHI + iu1] - tex[iv * TURB_PHI + iu]) * au;
    let b = tex[iv1 * TURB_PHI + iu] + (tex[iv1 * TURB_PHI + iu1] - tex[iv1 * TURB_PHI + iu]) * au;
    a + (b - a) * av
}

/// tone curve, sampled on a uniform x grid. The larger table removes a sqrt
/// from every shaded disk channel while retaining terminal-level precision.
pub(crate) const TONE_N: usize = 16_384;
pub(crate) const TONE_MAX: f64 = 16.0;
pub(crate) static TONE: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();

pub(crate) fn build_tone() {
    let t: Vec<f64> = (0..=TONE_N)
        .map(|i| {
            let x = TONE_MAX * i as f64 / TONE_N as f64;
            (1.0 - (-x).exp()).powf(1.0 / 1.85)
        })
        .collect();
    let _ = TONE.set(t);
}

#[inline]
pub(crate) fn tone(x: f64) -> f64 {
    let t = TONE.get().expect("tone table");
    let s = (x.max(0.0) / TONE_MAX) * TONE_N as f64;
    let i = (s as usize).min(TONE_N - 1);
    let a = s - i as f64;
    t[i] + (t[i + 1] - t[i]) * a
}

/// sin to 1e-4 - all the twinkle needs (it modulates brightness by +-18%)
#[inline]
pub(crate) fn tw_sin(x: f64) -> f64 {
    let q = (x / std::f64::consts::PI).round();
    let y = x - q * std::f64::consts::PI;
    let s = if (q as i64) & 1 == 0 { 1.0 } else { -1.0 };
    let y2 = y * y;
    s * y * (1.0 - y2 * (1.0 / 6.0 - y2 * (1.0 / 120.0 - y2 * (1.0 / 5040.0))))
}

// ------------------------------------------------------------ the disk
//
#[inline]
pub(crate) fn local_orbit_beta(rr: f64) -> (f64, f64) {
    let beta2 = (0.5 * RS) / (rr - RS);
    (beta2.sqrt().min(0.85), beta2)
}

/// Time-independent part of the disk emission at one crossing: colour times
/// intensity with the turbulence streak factored out, because the streak is
/// the only thing that still moves once the geodesics are traced. Returns the
/// emission and the angular drift rate of the pattern at this radius, so a
/// frame only pays for one noise lookup per crossing.
pub(crate) fn disk_em(rr: f64, hp: V3, vd: V3) -> ([f64; 3], f64) {
    let u = (rr - R_IN) / (R_OUT - R_IN); // 0 at the inner rim, 1 at the outer edge

    let edge_in = smoothstep(0.0, 0.05, u); // hot, sharp inner rim
    let edge_out = 1.0 - smoothstep(0.72, 1.0, u); // cool, ragged outer edge
    let rad = (R_IN / rr).powf(1.55) * edge_in * edge_out;

    // local Keplerian speed seen by a static observer: v^2 = M/(r-2M), M=RS/2
    let rs_r = RS / rr;
    let (beta, beta2) = local_orbit_beta(rr);
    let gamma = 1.0 / (1.0 - beta2).max(1e-3).sqrt();

    // prograde orbital direction
    let d = (hp.x * hp.x + hp.z * hp.z).sqrt().max(1e-9);
    let bvec = V3::new(-hp.z / d, 0.0, hp.x / d) * beta;

    // g = (gravitational redshift) / (Doppler)
    let g = (1.0 - rs_r).sqrt() / (gamma * (1.0 + bvec.dot(vd)));
    let g = g.clamp(0.05, 4.0);

    let temp = ((R_IN / rr).powf(0.72) * (0.55 + 0.55 * g)).clamp(0.0, 1.0);
    // g^3 beaming, softened by an emissivity floor: a fully beaming disk leaves
    // the receding half of the frame empty, which reads as a bug, not as physics.
    let inten = rad * (0.35 + 0.65 * g * g * g) * BRIGHT;
    let c = heat(temp);
    let om = 1.6 * (R_IN / rr).powf(1.5); // pattern drift rate at this radius
    ([c[0] * inten, c[1] * inten, c[2] * inten], om)
}

// ------------------------------------------------------------- deep space

/// Deep space, split the same way as the disk: everything is computed once
/// per ray and only the twinkle phase is left for the frame. Display-referred
/// (0..1) on purpose - the tone curve below must not lift the void, or the
/// hole drowns in grey noise.
#[derive(Clone, Copy)]
pub(crate) struct Sky {
    /// stars at twinkle = 1 (tint already folded in)
    pub(crate) star: [f64; 3],
    /// the galactic band, which does not twinkle at all
    pub(crate) band: [f64; 3],
    /// twinkle = 0.82 + 0.18 sin(t * freq + phase), taken from the brightest
    /// contributing star cell
    pub(crate) freq: f64,
    pub(crate) phase: f64,
}

/// The galactic band weight exp(-(|y|·2.6)^1.6·1.4)·0.01 as a function of
/// |d.y|. It is a smooth 1D curve, so it is sampled once into a small table:
/// the powf+exp pair cost more than everything else in the sky lookup, and
/// with an orbiting camera the lookup runs for every sky pixel every frame.
pub(crate) static BAND_LUT: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();
pub(crate) fn band_w(ay: f64) -> f64 {
    let t = BAND_LUT.get_or_init(|| {
        (0..=512)
            .map(|i| {
                let y = i as f64 / 512.0;
                (-((y * 2.6).powf(1.6)) * 1.4).exp() * 0.010
            })
            .collect()
    });
    let f = (ay * 512.0).clamp(0.0, 511.999);
    let i = f as usize;
    let a = f - i as f64;
    t[i] * (1.0 - a) + t[i + 1] * a
}

pub(crate) const BAND_FACE_N: usize = 128;
pub(crate) static BAND_TEX: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();

#[cfg(test)]
pub(crate) fn band_exact(d: V3) -> f64 {
    let band = if d.y.abs() < 0.75 {
        band_w(d.y.abs())
    } else {
        0.0
    };
    if band > 1e-3 {
        band * band_noise(d)
    } else {
        0.0
    }
}

#[inline]
pub(crate) fn band_noise(d: V3) -> f64 {
    0.4 + 1.2 * fbm3(d.x * 3.0 + 11.0, d.y * 3.0, d.z * 3.0 - 7.0)
}

#[inline]
pub(crate) fn band_face(d: V3) -> (usize, f64, f64) {
    let (ax, ay, az) = (d.x.abs(), d.y.abs(), d.z.abs());
    if ax >= ay && ax >= az {
        (usize::from(d.x < 0.0), d.y / ax, d.z / ax)
    } else if ay >= az {
        (2 + usize::from(d.y < 0.0), d.x / ay, d.z / ay)
    } else {
        (4 + usize::from(d.z < 0.0), d.x / az, d.y / az)
    }
}

pub(crate) fn build_band_tex() -> Vec<f32> {
    let side = BAND_FACE_N + 1;
    let mut tex = vec![0.0; 6 * side * side];
    for face in 0..6 {
        let sign = if face & 1 == 0 { 1.0 } else { -1.0 };
        for y in 0..side {
            let v = y as f64 / BAND_FACE_N as f64 * 2.0 - 1.0;
            for x in 0..side {
                let u = x as f64 / BAND_FACE_N as f64 * 2.0 - 1.0;
                let d = match face / 2 {
                    0 => V3::new(sign, u, v),
                    1 => V3::new(u, sign, v),
                    _ => V3::new(u, v, sign),
                }
                .norm();
                tex[face * side * side + y * side + x] = band_noise(d) as f32;
            }
        }
    }
    tex
}

#[inline]
pub(crate) fn band_sample(d: V3) -> f64 {
    let band = if d.y.abs() < 0.75 {
        band_w(d.y.abs())
    } else {
        0.0
    };
    if band <= 1e-3 {
        return 0.0;
    }
    let tex = BAND_TEX.get_or_init(build_band_tex);
    let (face, u, v) = band_face(d);
    let side = BAND_FACE_N + 1;
    let fx = ((u + 1.0) * 0.5 * BAND_FACE_N as f64).clamp(0.0, BAND_FACE_N as f64);
    let fy = ((v + 1.0) * 0.5 * BAND_FACE_N as f64).clamp(0.0, BAND_FACE_N as f64);
    let x = (fx as usize).min(BAND_FACE_N - 1);
    let y = (fy as usize).min(BAND_FACE_N - 1);
    let (tx, ty) = (fx - x as f64, fy - y as f64);
    let i = face * side * side + y * side + x;
    let a = tex[i] as f64 + (tex[i + 1] as f64 - tex[i] as f64) * tx;
    let b = tex[i + side] as f64 + (tex[i + side + 1] as f64 - tex[i + side] as f64) * tx;
    band * (a + (b - a) * ty)
}

/// Star contribution (at twinkle = 1) and its twinkle parameters.
pub(crate) fn star_layer(d: V3, ppc0: f64) -> ([f64; 3], f64, f64) {
    let mut lum = 0.0;
    let mut tint = 0.0;
    let mut wmax = 0.0f64;
    let mut freq = 2.0;
    let mut phase = 0.0;
    for k in 0..3 {
        let p = d * STAR_SCALE[k as usize];
        let ci = [p.x.round() as i64, p.y.round() as i64, p.z.round() as i64];
        let h0 = hash3i(ci[0], ci[1], ci[2]);
        if h0 < STAR_DENSITY {
            continue; // empty cell
        }
        let dx = p.x - (ci[0] as f64 + (hash3i(ci[0] + 7, ci[1], ci[2]) - 0.5) * 0.6);
        let dy = p.y - (ci[1] as f64 + (hash3i(ci[0], ci[1] + 7, ci[2]) - 0.5) * 0.6);
        let dz = p.z - (ci[2] as f64 + (hash3i(ci[0], ci[1] + 7, ci[2] + 7) - 0.5) * 0.6);
        let r2 = dx * dx + dy * dy + dz * dz;
        // Gaussian point spread sized to the sampling pitch: `ppc0` is how many
        // ray pixels one layer-0 cell spans, so sigma in cells makes the core
        // ~STAR_CORE pixels wide. A fixed-angle falloff instead renders as soft
        // hand-sized blobs at device resolution - a film over the sky, not
        // stars - and buries the encoder in near-black colour strips.
        let ppc = ppc0 * STAR_SCALE[0] / STAR_SCALE[k as usize];
        let sigma = (STAR_CORE / ppc).clamp(0.02, 0.30);
        let s2 = r2 / (2.0 * sigma * sigma);
        if s2 > 30.0 {
            continue; // far out in the Gaussian tail
        }
        let f2 = (-s2).exp();
        let w = f2 * STAR_BRI[k as usize];
        lum += w * (0.4 + 0.6 * h0);
        tint += f2 * hash3i(ci[0] + 3, ci[1] + 11, ci[2] + 5);
        if w > wmax {
            // this layer dominates: its twinkle drives the whole pixel
            wmax = w;
            freq = 1.5 + h0 * 2.0;
            phase = h0 * 40.0;
        }
    }
    (
        [lum * (0.85 + 0.4 * tint), lum * (0.88 + 0.3 * tint), lum],
        freq,
        phase,
    )
}

pub(crate) fn stars(d: V3, ppc0: f64) -> Sky {
    let (star, freq, phase) = star_layer(d, ppc0);
    // World-fixed galactic band. A small cube map keeps orbiting-camera
    // lookups cheap while preserving its longitudinal fbm texture.
    let g = band_sample(d);
    Sky {
        star,
        band: [g * 0.7, g * 0.8, g],
        freq,
        phase,
    }
}

// --------------------------------------------------------- ray tracing
//
// Split into an expensive geometry pass and a cheap shading pass.
//
// The geometry - integrating the null geodesics - does not depend on time
// at all: with a still camera the ray paths are identical frame after frame.
// What changes with t is only the shading: the disk's turbulence drifts and
// the stars twinkle. So trace once per camera setup, keep for every pixel
// the plane crossings and the escape direction, and let each animation frame
// re-evaluate only the emission. Video codecs call these I-frames and
// P-frames; here a P-frame costs a fraction of the I-frame.

/// One crossing of the equatorial plane inside the disk, reduced to what a
/// frame actually needs: the position (for the noise phase), the radius, the
/// pattern drift rate and the fully pre-weighted static emission.
#[derive(Clone, Copy)]
pub(crate) struct Cross {
    /// azimuth of the crossing point, atan2(hp.z, hp.x) - a geometric
    /// constant of the cached geodesic, so the per-frame shading needs no
    /// atan2 at all (it only drifts the pattern by orb - t*om)
    pub(crate) phi: f64,
    /// angular drift rate of the turbulence pattern at this radius
    pub(crate) om: f64,
    /// static emission (colour, profile, Doppler beaming, transmittance and
    /// grazing fade all folded together); multiply by the streak and done
    pub(crate) em: [f64; 3],
    pub(crate) rr: f64,
}

/// Cached geometry of one pixel: where its ray crosses the disk, and the sky
/// behind it (None = captured or stuck near the photon sphere - either way no
/// sky shows). `esc` keeps the un-rotated escape direction so an orbiting
/// camera can re-look-up the star field without re-tracing.
#[derive(Clone, Copy)]
pub(crate) struct Geo {
    pub(crate) sky: Option<Sky>,
    pub(crate) esc: V3,
    pub(crate) n: u8,
    pub(crate) cr: [Cross; 3],
}

impl Geo {
    /// A pixel that cannot change while the camera holds still: no disk
    /// crossings and no star to twinkle (the band is static). Its value from
    /// the previous frame is still correct, so shading can skip it entirely.
    /// Glow state is kept in the compact side buffer, not in this cold record.
    pub(crate) fn is_static(&self) -> bool {
        self.n == 0 && !self.sky.is_some_and(|s| s.star != [0.0, 0.0, 0.0])
    }

    pub(crate) fn empty() -> Geo {
        Geo {
            sky: None,
            esc: V3::new(0.0, 0.0, 0.0),
            n: 0,
            cr: [Cross {
                phi: 0.0,
                om: 0.0,
                rr: 0.0,
                em: [0.0; 3],
            }; 3],
        }
    }
}

/// Geometry cache, invalidated whenever anything that bends the rays changes
/// (frame size, zoom, tilt, shift, camera orbit angle). The star no longer
/// takes part: its light is deposited per frame from the segment record.
pub(crate) struct GeoCache {
    pub(crate) key: (usize, usize, u64, u64, u64),
    pub(crate) geo: Vec<Geo>,
    /// one byte per pixel: true = can change between frames. Scanning this
    /// instead of the 90 MB of Geo structs is what makes the skip cheap.
    pub(crate) mask: Vec<bool>,
    /// the glow-shell segments of the last trace, binned by position: the
    /// per-frame glow deposition scans these instead of re-integrating
    pub(crate) segs: Vec<Seg>,
    pub(crate) bin_off: Vec<u32>,
    /// the bin index of every segment in `segs`, kept from the last
    /// `build_bins` counting pass so a re-trace's permutation reuses them
    pub(crate) bins: Vec<u32>,
    /// the per-bin write cursor of the last permutation, retained with its
    /// pages so a re-trace does not re-allocate it
    pub(crate) bin_cur: Vec<u32>,
    /// per-band segment arenas of the last parallel trace; retained (with
    /// their pages) so a re-trace does not fault in fresh hundreds of
    /// megabytes just to throw them away after the concatenation
    pub(crate) band_bufs: Vec<Vec<Seg>>,
    /// reusable per-worker glow accumulators and the Geo pixels lit in the
    /// previous frame; both avoid full-grid work during sparse deposition
    pub(crate) glow: GlowCache,
    /// whether the last frame had glows (the deposition must run once more
    /// to clear them after the star is gone)
    pub(crate) glow_was: bool,
}

impl GeoCache {
    pub(crate) fn new() -> GeoCache {
        // a key no camera setup can produce
        GeoCache {
            key: (0, 0, 1, 1, 1),
            geo: Vec::new(),
            mask: Vec::new(),
            segs: Vec::new(),
            bin_off: Vec::new(),
            bins: Vec::new(),
            bin_cur: Vec::new(),
            band_bufs: Vec::new(),
            glow: GlowCache::new(),
            glow_was: false,
        }
    }

    /// Reserve every segment-side arena once, before the first frame. All
    /// of these come out of the allocator as anonymous mmaps - free until
    /// touched - so sizing them up front costs nothing now, guarantees the
    /// (huge) reservation succeeds while the process is young, and keeps
    /// the pages warm for every re-trace after that. `bins` holds one
    /// `bin_of` result per segment; `bin_off` and `bin_cur` address the
    /// fixed bin cube.
    pub(crate) fn prime(&mut self, o: &Opt) {
        let (w, h) = grid_size(o);
        let cap = w * h * MAX_STEPS;
        self.segs.reserve(cap);
        self.bins.reserve(cap);
        self.bin_off.reserve(BIN_N * BIN_N * BIN_N + 1);
        self.bin_cur.reserve(BIN_N * BIN_N * BIN_N);
    }
}

#[inline]
pub(crate) fn record_glow_segment(p0: V3, p1: V3, tr: f64, px: usize, segs: &mut Vec<Seg>) {
    if let Some(s) = Seg::from_endpoints(p0, p1, tr, px) {
        segs.push(s);
    }
}

/// Integrate one ray backwards from the camera and record what the shading
/// will need later. Time-independent by construction; `ppc0` is the ray-grid
/// pitch in pixels per star cell, needed to size the star cores. Segments
/// inside the glow shell are appended to `segs` for the per-frame glow
/// deposition; `px` is the pixel the ray (and those segments) belong to.
pub(crate) fn trace_geo(
    cam: &Cam,
    dir: V3,
    ppc0: f64,
    om_max: f64,
    out: &mut Geo,
    px: usize,
    segs: &mut Vec<Seg>,
) {
    let mut p = cam.p;
    let mut v = dir;
    let h2 = p.cross(v).len2();
    let mut a = accel(p, h2);
    let mut tr = 1.0f64; // remaining transmittance
    let mut n = 0u8;
    let mut cr = [Cross {
        phi: 0.0,
        om: 0.0,
        rr: 0.0,
        em: [0.0; 3],
    }; 3];

    for _ in 0..MAX_STEPS {
        let r = p.len();
        if r <= RS {
            // swallowed: this pixel is the shadow
            *out = Geo {
                sky: None,
                esc: V3::new(0.0, 0.0, 0.0),
                n,
                cr,
            };
            return;
        }
        if r > ESCAPE && p.dot(v) > 0.0 {
            let esc = v.norm();
            *out = Geo {
                sky: Some(stars(esc, ppc0)),
                esc,
                n,
                cr,
            };
            return;
        }
        // adaptive step: fine near the hole, coarse far away. The cap may be
        // generous - out there the orbit is straight and only the sky lookup
        // is left to pay for.
        let dt = (0.045 * r).clamp(0.012, 1.1);
        let pn = p + v * dt + a * (0.5 * dt * dt);
        let an = accel(pn, h2);
        let vn = v + (a + an) * (0.5 * dt);

        // did we cross the equatorial plane?
        let mut disk_hit = None;
        if p.y * pn.y < 0.0 {
            let k = p.y / (p.y - pn.y);
            let hp = p + (pn - p) * k;
            let rr = (hp.x * hp.x + hp.z * hp.z).sqrt();
            // The disk is optically thick: the near side silhouettes everything
            // behind it, which is what carves the shadow out of the glow. Each
            // crossing lets only a few per cent of the light from behind
            // through, so three recorded crossings already cover everything
            // the eye can see (the fourth would arrive at 0.01% strength).
            if rr > R_IN && rr < R_OUT {
                let vd = (v + (vn - v) * k).norm(); // direction of travel (away from us)
                                                    // Grazing crossings pile an enormous projected area into a
                                                    // single row of pixels - fade them the way a real thin disk's
                                                    // photosphere limb-darkens edge-on.
                let graze = smoothstep(0.0, 0.045, vd.y.abs());
                if n < 3 {
                    let (mut em, om_raw) = disk_em(rr, hp, vd);
                    // soft speed cap (see TURB_MAX_PX): keeps the differential
                    // rotation but stops the inner rim from strobing
                    let om = om_max * (om_raw / om_max).tanh();
                    for e in em.iter_mut() {
                        *e *= tr * graze;
                    }
                    cr[n as usize] = Cross {
                        phi: hp.z.atan2(hp.x),
                        om,
                        rr,
                        em,
                    };
                    n += 1;
                }
                disk_hit = Some(hp);
            }
        }
        // Cache the spatial line element for moving glows. A disk crossing
        // splits it so light on the far side receives the post-disk opacity.
        if let Some(hp) = disk_hit {
            record_glow_segment(p, hp, tr, px, segs);
            tr *= DISK_OPA;
            record_glow_segment(hp, pn, tr, px, segs);
        } else {
            record_glow_segment(p, pn, tr, px, segs);
        }
        p = pn;
        v = vn;
        a = an;
    }
    // ran out of steps circling the photon sphere: no sky behind this pixel
    *out = Geo {
        sky: None,
        esc: V3::new(0.0, 0.0, 0.0),
        n,
        cr,
    };
}

/// Sky colour at time `t` - the twinkle is the only thing that moves.
pub(crate) fn sky_rgb(s: &Sky, t: f64) -> [f64; 3] {
    if s.star == [0.0, 0.0, 0.0] {
        return s.band; // no star: nothing to twinkle, the pixel is static
    }
    let tw = 0.82 + 0.18 * tw_sin(t * s.freq + s.phase);
    [
        s.star[0] * tw + s.band[0],
        s.star[1] * tw + s.band[1],
        s.star[2] * tw + s.band[2],
    ]
}

/// Everything a frame's shading needs, precomputed once per frame so the
/// per-pixel loop is pure arithmetic (no transcendentals buried inside).
pub(crate) struct ShCtx {
    pub(crate) t: f64,
    /// camera azimuth in radians (0 for a still camera)
    pub(crate) orb: f64,
    pub(crate) c: f64,
    pub(crate) s: f64,
    pub(crate) ppc0: f64,
}

/// Emission of one pixel at time `t` from cached geometry. This is all an
/// animation frame pays for once the geodesics are traced: one sine per sky
/// pixel, one noise lookup per disk crossing.
pub(crate) fn shade(g: &Geo, st: &[f64; 3], ctx: &ShCtx) -> [f64; 3] {
    let mut col = [0.0f64; 3]; // HDR disk light, tone mapped at the end
    for i in 0..g.n as usize {
        let c = &g.cr[i];
        // Schwarzschild is axially symmetric: the geometry seen from azimuth
        // `orb` is the azimuth-0 geometry rotated about the disk axis, so the
        // radius, Doppler and emission are unchanged and the turbulence phase
        // simply gains `orb`. The pattern itself lives in a pre-sampled
        // texture (see build_turb_tex).
        let phi = c.phi + ctx.orb - ctx.t * c.om;
        let streak = 0.42 + 1.25 * turb(phi, c.rr);
        col[0] += c.em[0] * streak;
        col[1] += c.em[1] * streak;
        col[2] += c.em[2] * streak;
    }
    // tonemap(0) = 0, so pure-sky pixels skip the exponentials entirely
    let c = if g.n > 0 { tonemap(col) } else { [0.0; 3] };
    let bg = match &g.sky {
        Some(cached) => {
            if ctx.orb == 0.0 {
                sky_rgb(cached, ctx.t)
            } else {
                // the star field does not rotate with the camera: look it up
                // again at the rotated escape direction (cheap - the geodesics
                // stay cached)
                let d = V3::new(
                    g.esc.x * ctx.c - g.esc.z * ctx.s,
                    g.esc.y,
                    g.esc.x * ctx.s + g.esc.z * ctx.c,
                );
                sky_rgb(&stars(d, ctx.ppc0), ctx.t)
            }
        }
        None => [0.0; 3],
    };
    // the infalling star's glow is steady; the funnel animation comes from
    // moving parcels and changing mass, not an artificial brightness pulse
    let mut gl = [0.0f64; 3];
    if *st != [0.0, 0.0, 0.0] {
        gl = [softclip(st[0]), softclip(st[1]), softclip(st[2])];
    }
    [
        (c[0] + bg[0] + gl[0]).clamp(0.0, 1.0),
        (c[1] + bg[1] + gl[1]).clamp(0.0, 1.0),
        (c[2] + bg[2] + gl[2]).clamp(0.0, 1.0),
    ]
}

pub(crate) fn tonemap(c: [f64; 3]) -> [f64; 3] {
    // exposure + filmic shoulder + display gamma, sampled (see build_tone)
    [
        tone(EXPOSURE * c[0]),
        tone(EXPOSURE * c[1]),
        tone(EXPOSURE * c[2]),
    ]
}

pub(crate) fn lum(c: &[f64]) -> f64 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

#[derive(Default)]
pub(crate) struct Frame {
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) px: Vec<[f64; 3]>,
}

/// Renders into `f`, reusing its pixel buffer between frames - a sixel frame
/// is a 14 MB allocation and re-allocating it every frame shows.
/// The ray grid for the current options: `rays` caps how many of the
/// terminal's sub-cells get traced, with a floor so tiny windows still fill
/// the picture. Both the per-frame sizing and the one-off arena priming
/// below share this, so the reservation can never disagree with what a
/// frame actually needs.
pub(crate) fn grid_size(o: &Opt) -> (usize, usize) {
    let s = (o.rays as f64 / (o.tpw as f64 * o.tph as f64))
        .min(1.0)
        .sqrt();
    let w = ((o.tpw as f64 * s).round() as usize).max(80);
    let h = ((o.tph as f64 * s).round() as usize).max(40);
    (w, h)
}

pub(crate) fn worker_count(requested: usize) -> usize {
    if requested > 0 {
        requested.clamp(1, 32)
    } else {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 32)
    }
}

pub(crate) fn render_frame(o: &Opt, t: f64, f: &mut Frame, cache: &mut GeoCache, glows: &[Glow]) {
    let (w, h) = grid_size(o);
    f.w = w;
    f.h = h;
    // keep the previous frame's pixels: every shaded pixel is overwritten and
    // static ones (see below) rely on their old value being still there.
    // Re-zeroing 8 MB per frame was pure waste.
    let resized = f.px.len() != w * h;
    if resized {
        f.px.clear();
        f.px.resize(w * h, [0.0; 3]);
    }
    let px = &mut f.px;
    let orbit = o.azi; // camera azimuth right now (kept by the caller)
                       // The camera may orbit, but the hole is axially symmetric: geometry is
                       // traced once at azimuth zero and shaded at the current azimuth (see
                       // `shade`), so an orbiting camera never pays for a re-trace.
    let cam = Cam::new(0.0, o.tilt.to_radians());
    let zoom = o.zoom;
    let shift = o.shift;

    let nthreads = worker_count(o.threads);
    // Small frames run faster on a single thread: spawning a worker costs
    // more than the shading it would do.
    let par = nthreads > 1 && w * h >= 96_000;
    let rows_per = h.div_ceil(nthreads);

    // pixels per star cell at layer 0: w pixels span 2*atan(VIEW/zoom*aspect)
    // radians, a layer-0 cell is 1/STAR_SCALE[0] radians wide
    let aspect = w as f64 / h as f64;
    let fov = 2.0 * (VIEW / zoom * aspect).atan();
    let ppc0 = w as f64 / (fov * STAR_SCALE[0]);
    let om_max = TURB_MAX_PX * fov / o.tpw as f64;

    // I-frame: full geodesic pass, only when the camera setup changes. The
    // orbit is deliberately absent from the key: rotation of the view is
    // handled in the shading, not by moving the camera. The stars are absent
    // for the same reason - their light is re-deposited every frame onto the
    // cached path segments by the glow pass below, so a moving star never
    // costs a re-trace.
    let key = (w, h, zoom.to_bits(), o.tilt.to_bits(), shift.to_bits());
    let mut invalidated = false;
    if cache.key != key || cache.geo.len() != w * h {
        invalidated = true;
        cache.key = key;
        // The re-trace overwrites every Geo entry, so old glow indices no
        // longer identify state that needs an explicit clear.
        cache.glow.lit.clear();
        cache.glow.previous_lit.clear();
        cache.glow.mask.clear();
        // The geometry is being replaced, so the side-buffered glow values
        // no longer belong to these pixels even when the grid size is stable.
        cache.glow.st.clear();
        cache.glow.fast_accum.clear();
        cache.glow.bin_glows.clear();
        cache.glow.bin_field.clear();
        cache.glow.bin_fast.clear();
        cache.glow.fast_masks.clear();
        cache.glow.fast_param_keys.clear();
        cache.glow.active_bins.clear();
        cache.glow.fast_segs.clear();
        cache.glow.fast_off.clear();
        // same reuse story as the pixel buffer: a stable-size re-trace (zoom)
        // overwrites every entry anyway
        if cache.geo.len() != w * h {
            cache.geo.clear();
            cache.geo.resize_with(w * h, Geo::empty);
            cache.mask.clear();
            cache.mask.resize(w * h, false);
        }
        let geo = &mut cache.geo;
        let mask = &mut cache.mask;
        // The arena can hold every ray at its step budget; reserving that
        // up front is free (untouched pages of the large allocation are
        // never faulted in) and removes the repeated doubling copies a
        // growing Vec of ten million segments otherwise pays. The arena -
        // and the per-band arenas below - are taken out of the cache and
        // put back, so a re-trace (zoom, tilt) reuses warm pages instead
        // of faulting in fresh hundreds of megabytes every time.
        let mut segs = std::mem::take(&mut cache.segs);
        segs.clear();
        segs.reserve(w * h * MAX_STEPS);
        if par {
            // each band collects the glow-lit path segments into its own
            // arena; concatenated in band order they arrive sorted by pixel,
            // which keeps the deposition pass cache-friendly
            let nband = h.div_ceil(rows_per);
            let mut local = std::mem::take(&mut cache.band_bufs);
            local.resize_with(nband, Vec::new);
            for buf in local.iter_mut() {
                buf.clear();
                buf.reserve(rows_per * w * MAX_STEPS);
            }
            thread::scope(|sc| {
                for (n, ((band, mband), slot)) in geo
                    .chunks_mut(rows_per * w)
                    .zip(mask.chunks_mut(rows_per * w))
                    .zip(local.iter_mut())
                    .enumerate()
                {
                    let cam = &cam;
                    sc.spawn(move || {
                        let y0 = n * rows_per;
                        for (j, (rowgeo, rowmask)) in
                            band.chunks_mut(w).zip(mband.chunks_mut(w)).enumerate()
                        {
                            let y = y0 + j;
                            for (x, (g, m)) in rowgeo.iter_mut().zip(rowmask.iter_mut()).enumerate()
                            {
                                let dir = cam.ray(x, y, w, h, zoom, shift);
                                trace_geo(cam, dir, ppc0, om_max, g, y * w + x, slot);
                                // remember which pixels can ever change - the
                                // P-frames scan this byte mask instead of
                                // streaming the whole geometry cache
                                *m = !g.is_static();
                            }
                        }
                    });
                }
            });
            for v in local.iter() {
                segs.extend_from_slice(v);
            }
            cache.band_bufs = local;
        } else {
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    let dir = cam.ray(x, y, w, h, zoom, shift);
                    trace_geo(&cam, dir, ppc0, om_max, &mut geo[i], i, &mut segs);
                    mask[i] = !geo[i].is_static();
                }
            }
        }
        // index the segment arena by position (in-place counting sort into
        // 1.2-unit cells): the per-frame glow pass then touches only the few
        // cells a glow can light instead of streaming the whole arena
        build_bins(
            &mut segs,
            &mut cache.bin_off,
            &mut cache.bins,
            &mut cache.bin_cur,
        );
        cache.segs = segs;
    }

    // Glow pass: the per-frame price of moving stars. The trace above pays
    // no attention to the glows - it only cached the path segments a glow
    // could ever light, binned by position. Every frame with live glows (and
    // once more after the last of them dies, to wipe the residual light)
    // re-deposits their light onto those segments: a small binned
    // neighbourhood scan per glow, instead of the full re-trace a moving
    // star used to force on every frame.
    let glow_now = !glows.is_empty();
    if glow_now || cache.glow_was {
        deposit_glows(
            &cache.segs,
            &cache.bin_off,
            glows,
            cache.geo.len(),
            &mut cache.glow,
            par,
            nthreads,
        );
        // `deposit_glows` has populated `lit`; make both old and new glow
        // pixels eligible for the cheap shading pass below.
        for &px in &cache.glow.lit {
            cache.glow.mask[px as usize] = true;
        }
    }

    // The shading pass always walks a dense glow buffer alongside the cached
    // geometry. With no stars there is no glow deposition to size that
    // buffer, but the black hole and the sky still need to be shaded.
    if cache.glow.st.len() != cache.geo.len() {
        cache.glow.st.resize(cache.geo.len(), [0.0; 3]);
    }

    // P-frame: re-shade the cached geometry for the current time and azimuth.
    // The one-off sample tables are wanted by the shading (and by nothing
    // else), so they are built here, once.
    if TURB_TEX.get().is_none() {
        build_turb_tex(nthreads);
    }
    if TONE.get().is_none() {
        build_tone();
    }
    let ctx = ShCtx {
        t,
        orb: orbit,
        c: orbit.cos(),
        s: orbit.sin(),
        ppc0,
    };
    // pixels that cannot change (no disk, no star, still camera) keep their
    // previous value; on the first frame or after a re-trace everything is
    // shaded so the buffer is fully written. The mask carries the decision
    // so this pass streams 320 KB, not the whole geometry cache.
    // Glow pixels are sparse dynamic pixels. Keep the normal trace mask for
    // disk/star animation, and add only the pixels touched by the glow pass.
    let skip_static = !invalidated && !resized && orbit == 0.0;
    // glow-lit pixels are not in the trace-time mask, so while any glow is
    // live (and for one frame after the last one dies) everything is
    // re-shaded; once the residual is cleared the cheap masked path is
    // valid again
    cache.glow_was = glow_now;
    if cache.glow.mask.len() != cache.geo.len() {
        cache.glow.mask.clear();
        cache.glow.mask.resize(cache.geo.len(), false);
    }
    let geo = &cache.geo;
    let glow_mask = &cache.glow.mask;
    let glow_st = &cache.glow.st;
    if par {
        thread::scope(|sc| {
            for (n, (((band, mband), gmband), stband)) in px
                .chunks_mut(rows_per * w)
                .zip(cache.mask.chunks(rows_per * w))
                .zip(glow_mask.chunks(rows_per * w))
                .zip(glow_st.chunks(rows_per * w))
                .enumerate()
            {
                let src = &geo[n * rows_per * w..];
                let ctx = &ctx;
                sc.spawn(move || {
                    if skip_static {
                        for ((((p, m), gm), g), st) in
                            band.iter_mut().zip(mband).zip(gmband).zip(src).zip(stband)
                        {
                            if !(*m || *gm) {
                                continue;
                            }
                            *p = shade(g, st, ctx);
                        }
                    } else {
                        for ((p, g), st) in band.iter_mut().zip(src).zip(stband) {
                            *p = shade(g, st, ctx);
                        }
                    }
                });
            }
        });
    } else if skip_static {
        for ((((p, m), gm), g), st) in px
            .iter_mut()
            .zip(cache.mask.iter())
            .zip(glow_mask.iter())
            .zip(geo.iter())
            .zip(glow_st.iter())
        {
            if !(*m || *gm) {
                continue;
            }
            *p = shade(g, st, &ctx);
        }
    } else {
        for ((p, g), st) in px.iter_mut().zip(geo.iter()).zip(glow_st.iter()) {
            *p = shade(g, st, &ctx);
        }
    }

    // The previous glow pixels were redrawn above after their old `st` value
    // was cleared. Keep only the current deposition in the sparse mask.
    for &px in &cache.glow.previous_lit {
        cache.glow.mask[px as usize] = false;
    }
    cache.glow.previous_lit.clear();
}
