//! Infalling-star and funnel simulation; produces frame-local glow sources.

use crate::camera::Camera as Cam;
use crate::math::{hash3i, heat, mix, smoothstep, V3};
use crate::options::{FunnelMode, Origin};

/// One scene unit equals one Schwarzschild radius.
pub(crate) const RS: f64 = 1.0;

// A star on its way through the disk and into the hole. The orbit is
// Newtonian in a Paczynski-Wiita pseudo-potential (a = -GM p / ((r-RS)^2 r)),
// which puts its innermost stable circle at 3 RS - the same radius the
// disk's inner rim sits at - so the plunge happens where it should. A
// whisper of drag eats angular momentum and turns the fly-by into an
// inspiral. The picture is a string of glowing points (the head, a cooling
// trail, and a remnant that lingers by the photon sphere): every traced ray
// picks up emission where it passes close to one, exactly like the disk
// crossings.

/// gravitational parameter of the pseudo-potential; v_circ(12) ~ 3.5, so a
/// whole orbit at the spawn radius takes a few tens of seconds on screen
pub(crate) const INFALL_GM: f64 = 120.0;
/// drag per unit time - the reason the orbit decays instead of holding
pub(crate) const INFALL_DRAG: f64 = 0.0045;
/// spawn radius range
pub(crate) const INFALL_R0: (f64, f64) = (11.0, 15.0);
/// spawn speed as a fraction of the local circular velocity (below 1: the
/// star arrives already doomed)
pub(crate) const INFALL_F0: (f64, f64) = (0.60, 0.85);
/// spawn inclination range, radians off the disk plane
pub(crate) const INFALL_INC: (f64, f64) = (0.15, 0.45);
/// below this radius the star is gone
pub(crate) const INFALL_SWALLOW: f64 = RS * 1.15;
/// the remnant a swallowed star leaves fades over about this much time
pub(crate) const INFALL_FADE: f64 = 2.6;
/// the trail drops a point whenever the head has moved this far
pub(crate) const INFALL_TRAIL_STEP: f64 = 1.1;
/// trail length in points
pub(crate) const INFALL_TRAIL_N: usize = 14;
/// Shed material loses angular momentum and feels more drag than the intact
/// star. That makes the old end of the trail spiral into the hole instead of
/// remaining frozen along the orbit the head has already travelled.
pub(crate) const INFALL_TRAIL_TANGENTIAL: f64 = 0.90;
pub(crate) const INFALL_TRAIL_DRAG: f64 = 0.030;
/// at most this many stars at once
pub(crate) const INFALL_MAX: usize = 3;
/// gaussian radii of head / trail point / remnant, in scene units
pub(crate) const INFALL_SIG: f64 = 0.85;
pub(crate) const INFALL_TRAIL_SIG: f64 = 0.38;
pub(crate) const INFALL_REM_SIG: f64 = 0.5;
/// emission weights of head / trail / remnant (soft-clipped when shaded)
pub(crate) const INFALL_HEAD_BRI: f64 = 15.0;
pub(crate) const INFALL_TRAIL_BRI: f64 = 3.2;
pub(crate) const INFALL_REM_BRI: f64 = 10.0;
/// the massive star (3x the hole): spawns far out on a near-circular
/// orbit and barely feels the drag, so the infall takes its time
pub(crate) const BIG_R0: (f64, f64) = (24.0, 33.0);
pub(crate) const BIG_F0: (f64, f64) = (0.58, 0.70);
pub(crate) const BIG_DRAG: f64 = INFALL_DRAG * 0.25;
/// the superstar: a parked giant several times the massive star's size,
/// held dead-still in the world frame while its envelope pours into the
/// hole through one long funnel. The default and spiral profiles keep a
/// coherent arc; the tidal profile gives each debris parcel a small spread
/// in energy and angular momentum, so it reads as a continuous sheared stream
/// rather than a row of projectiles. The frame never rotates: only the flow
/// inside the funnel moves, and the drain plays out over tens of minutes.
pub(crate) const SUPER_SC: f64 = 6.0;
/// where the donor sits (world frame): on the far side of the hole and
/// well off to the side of the view axis, so its glow stays a compact
/// blob at the frame's edge while the funnel sweeps across the picture
pub(crate) const SUPER_PARK: V3 = V3::new(-17.1, 2.0, -19.2);
/// |SUPER_PARK|, spelled out for the funnel's width taper
pub(crate) const SUPER_PARK_R: f64 = 25.8;
/// envelope mass bled into the funnel per second: at this rate the star
/// still keeps most of itself after ten minutes of watching
pub(crate) const SUPER_SHED_RATE: f64 = 0.00045;
/// The simulation keeps a tiny numerical core, but it is no longer rendered
/// as a star once the donor has been drained.
pub(crate) const SUPER_MIN_MASS: f64 = 0.05;
/// mass (and glow weight) of one shed parcel, and how many may be in
/// flight at once. Smaller parcels make the visible ribbon denser without
/// increasing the number of live glow deposits (they are grouped below).
pub(crate) const SUPER_SHED_W: f64 = 0.0002;
pub(crate) const SUPER_STREAM_MAX: usize = 160;
/// Number of neighbouring funnel parcels represented by one deposited glow.
/// Keeping this small preserves the shape while avoiding a full-grid deposit
/// for every microscopic parcel.
pub(crate) const SUPER_STREAM_GROUP: usize = 4;
/// The tidal profile is a debris stream, not a set of luminous bullets. Its
/// sheared launch distribution and bounded grouping keep the mass distribution
/// visually continuous while retaining the same total transfer rate.
pub(crate) const TIDAL_SHED_W: f64 = 0.0002;
pub(crate) const TIDAL_STREAM_MAX: usize = 160;
pub(crate) const TIDAL_STREAM_GROUP: usize = 4;
pub(crate) const TIDAL_STREAM_BRI: f64 = 260.0;
/// A grouped tidal glow is only a good approximation while its parcels are
/// near one another. Once they occupy separate orbital branches, gradually
/// replace it with individual deposits so that one fading parcel cannot
/// teleport the group's weighted centroid to another branch.
pub(crate) const TIDAL_GROUP_SPLIT_START: f64 = 2.0;
pub(crate) const TIDAL_GROUP_MAX_SPREAD: f64 = 3.0;
/// Guard the approximation against widely separated/unstable parcels. A
/// funnel glow larger than this would illuminate most of the cached ray grid
/// and both wash out the image and destroy the frame time.
pub(crate) const SUPER_STREAM_SIG_MAX: f64 = 2.4;
/// how the funnel leaves the donor: mostly tangential (perpendicular to
/// the star-hole line), a touch toward the hole - enough sideways speed
/// to swing a long arc around, little enough to keep diving inward
pub(crate) const SUPER_FUN_F: f64 = 0.90;
pub(crate) const SUPER_FUN_G: f64 = 0.10;
/// the bleed is diffuse shock-heated gas rather than a compact clump: it
/// couples to the field (drag shrinks the arc wrap by wrap until it
/// pours past the horizon) and shines far brighter per unit mass, which
/// is the only way a deliberately slow drain stays visible at all
pub(crate) const SUPER_STREAM_DRAG: f64 = 0.010;
// The default and spiral streams are rendered as paired, enlarged glows
// (see `glow_list`), so this is brightness per pair rather than brightness
// of an individual dot. The tidal profile supplies its own dimmer value.
pub(crate) const SUPER_STREAM_BRI: f64 = 420.0;
/// the funnel's gaussian radius at the spout (by the hole) and at the
/// throat (by the star)
pub(crate) const SUPER_SIG_TIP: f64 = 0.5;
pub(crate) const SUPER_SIG_ROOT: f64 = 1.25;
/// the donor's near-side envelope is stretched toward the hole as a smooth
/// lobe before the moving parcels take over
pub(crate) const SUPER_STRETCH_LEN: f64 = 6.5;
pub(crate) const SUPER_STRETCH_N: usize = 4;
/// how fast the massive star is torn apart inside its tidal radius
pub(crate) const INFALL_STRIP: f64 = 2.5;
/// how long a normal shed stream particle keeps glowing
pub(crate) const STREAM_LIFE: f64 = 6.0;
/// Superstar parcels are material in the persistent funnel, not fading
/// after-images: they stay until they cross the horizon. The test uses its
/// own finite horizon below.
pub(crate) const SUPER_STREAM_LIFE: f64 = f64::INFINITY;
/// stream particles alive at once, tops
pub(crate) const STREAM_MAX: usize = 24;
pub(crate) const STREAM_BRI: f64 = 6.0;
pub(crate) const STREAM_SIG: f64 = 0.45;
pub(crate) const MATTER_STEP: f64 = 0.02;

/// Render primitive emitted by the matter simulation, in the
/// camera-azimuth-0 trace frame.
#[derive(Clone, Copy)]
pub(crate) struct Glow {
    pub(crate) p: V3,
    pub(crate) c: [f64; 3],
    pub(crate) sig: f64,
    /// Broad funnel groups use the sampled midpoint path; stellar sources
    /// retain the exact finite-segment integral.
    pub(crate) fast: bool,
}

/// Tidal brightening: the stream shines harder the deeper it falls.
pub(crate) fn tide(r: f64) -> f64 {
    1.0 + 9.0 * (RS / r) * (RS / r)
}

/// A parcel should fade before crossing the horizon instead of disappearing
/// at full tidal brightness on one frame. This prevents the direct tidal
/// profile from producing a pulse each time a discrete parcel is swallowed.
pub(crate) fn funnel_horizon_fade(r: f64) -> f64 {
    smoothstep(INFALL_SWALLOW, 2.6, r)
}

/// One parcel shed into a star's trail. Unlike a screen-space after-image it
/// keeps moving under gravity, with reduced tangential speed and extra drag,
/// until it crosses the horizon.
pub(crate) struct Trail {
    pub(crate) p: V3,
    pub(crate) v: V3,
}

impl Trail {
    pub(crate) fn shed(p: V3, v: V3) -> Trail {
        let radial = p.norm();
        let vr = radial * v.dot(radial);
        let vt = v - vr;
        Trail {
            p,
            v: vr + vt * INFALL_TRAIL_TANGENTIAL,
        }
    }

    /// Advance one frame-sized slice, subdividing it near the horizon.
    /// Returns false once this parcel has been swallowed.
    pub(crate) fn advance(&mut self, mut dt: f64, gm: f64) -> bool {
        while dt > 1e-9 {
            let r = self.p.len();
            let h = (if r < 3.0 { 0.004_f64 } else { 0.02_f64 }).min(dt);
            self.v = self.v + Infall::acc(self.p, gm) * h;
            self.v = self.v * (1.0 - INFALL_TRAIL_DRAG * h);
            self.p = self.p + self.v * h;
            dt -= h;
            if self.p.len() <= INFALL_SWALLOW {
                return false;
            }
        }
        true
    }
}

/// A live star: position, velocity, the trail of where it has been and -
/// for the massive one - how much mass it has left plus the bookkeeping
/// for the streams it sheds on the way down.
pub(crate) struct Infall {
    pub(crate) p: V3,
    pub(crate) v: V3,
    pub(crate) tr: Vec<Trail>,
    /// position of the head when the last trail parcel was shed
    pub(crate) tr_at: V3,
    /// false after the head crosses the horizon; the Infall remains until
    /// its last trail parcel has followed it in
    pub(crate) alive: bool,
    /// size scale: 3.0 for the massive star, else 1.0
    pub(crate) sc: f64,
    /// remaining mass fraction: the massive star is stripped inside its
    /// tidal radius and the glow tracks sc * m^(1/3)
    pub(crate) m: f64,
    /// drag this star feels (a quarter of the usual for the massive one)
    pub(crate) drag: f64,
    /// streams shed so far, and the mass shed since the last one
    pub(crate) ns: u64,
    pub(crate) debt: f64,
    /// the superstar is parked: held at a fixed position so the frame
    /// never moves, and only its funnel flows. No orbital integration,
    /// no trail, no horizon crossing - just the bleed.
    pub(crate) parked: bool,
    /// Profile used by the superstar's shed material.
    pub(crate) funnel: FunnelMode,
}

impl Infall {
    /// Deterministic spawn from a seed, so `--star` always looks the same.
    pub(crate) fn spawn(seed: i64, sc: f64, d: V3, a: V3, b: V3, sf: Option<f64>) -> Infall {
        let rnd = |k: i64| hash3i(seed, k, 0x51A7);
        let (r0, f0, drag) = if sc > 1.5 {
            (BIG_R0, BIG_F0, BIG_DRAG)
        } else {
            (INFALL_R0, INFALL_F0, INFALL_DRAG)
        };
        let r = mix(r0.0, r0.1, rnd(1));
        let cw = if rnd(2) < 0.5 { -1.0 } else { 1.0 };
        let inc = mix(INFALL_INC.0, INFALL_INC.1, rnd(3));
        // --star-speed overrides the draw: the fraction of the local
        // circular speed the star starts at - 1 = a circular orbit,
        // 0 = a dead drop, negative = the orbit run backwards
        let f = sf.unwrap_or_else(|| mix(f0.0, f0.1, rnd(4)));
        // circular speed in the static pseudo-potential
        let vc = (INFALL_GM * r).sqrt() / (r - RS);
        let p = d * r;
        let v = a * (f * vc * inc.cos() * cw) + b * (f * vc * inc.sin());
        Infall {
            p,
            v,
            tr: vec![Trail::shed(p, v)],
            tr_at: p,
            alive: true,
            sc,
            m: 1.0,
            drag,
            ns: 0,
            debt: 0.0,
            parked: false,
            funnel: FunnelMode::Current,
        }
    }

    pub(crate) fn acc(p: V3, gm: f64) -> V3 {
        let r = p.len();
        p * (-gm / ((r - RS) * (r - RS) * r))
    }

    /// Symplectic Euler with the step shrunk near the hole, plus this
    /// star's drag - a quarter of the usual for the massive one. Inside
    /// its tidal radius the massive star is torn apart: every 0.02 of
    /// shed mass becomes a glowing stream particle. After the head crosses
    /// the horizon, keep advancing its trail until every parcel follows it.
    pub(crate) fn advance(&mut self, mut dt: f64, gm: f64, streams: &mut Vec<Stream>) -> bool {
        let rt = 0.9 * self.sc * (2.0f64 / 3.0).cbrt();
        while dt > 1e-9 {
            let r = self.p.len();
            let h = (if self.alive && r < 3.0 {
                0.004_f64
            } else {
                0.02_f64
            })
            .min(dt);

            // Existing trail material advances over the same time slice as
            // the head. Newly shed material is appended afterwards, at the
            // end of the slice, so large --frame time jumps stay consistent.
            self.tr.retain_mut(|q| q.advance(h, gm));

            if self.alive && !self.parked {
                self.v = self.v + Self::acc(self.p, gm) * h;
                self.v = self.v * (1.0 - self.drag * h);
                self.p = self.p + self.v * h;
                if self.sc > 1.5 && r < rt {
                    // inside the tidal radius the hole strips mass away
                    let requested =
                        self.m * INFALL_STRIP * ((rt / r) * (rt / r) * (rt / r) - 1.0) * h;
                    let next_mass = (self.m - requested).max(0.05);
                    self.debt += self.m - next_mass;
                    self.m = next_mass;
                }
                if (self.p - self.tr_at).len() > INFALL_TRAIL_STEP {
                    self.tr.push(Trail::shed(self.p, self.v));
                    self.tr_at = self.p;
                    if self.tr.len() > INFALL_TRAIL_N {
                        self.tr.remove(0);
                    }
                }
                if self.p.len() <= INFALL_SWALLOW {
                    self.alive = false;
                }
            }
            if self.alive && self.sc > 5.5 {
                // Roche-lobe overflow: the parked donor's envelope bleeds
                // into the funnel - slowly, so the transfer lasts
                let bleed = SUPER_SHED_RATE * h;
                let next_mass = (self.m - bleed).max(SUPER_MIN_MASS);
                self.debt += self.m - next_mass;
                self.m = next_mass;
            }
            if self.alive && self.sc > 5.5 && self.m <= SUPER_MIN_MASS {
                // The donor is exhausted. Let already-launched material fade
                // out briefly, then remove it normally; do not leave an
                // immortal line after the star has finished feeding.
                for stream in streams.iter_mut().filter(|stream| stream.fun) {
                    stream.life = stream.life.min(stream.age + STREAM_LIFE);
                }
                self.alive = false;
            }
            if self.alive && self.sc > 1.5 {
                let (w0, cap, fun) = if self.sc > 5.5 {
                    (self.funnel.shed_weight(), self.funnel.stream_cap(), true)
                } else {
                    (0.02, STREAM_MAX, false)
                };
                // Keep unmaterialized shed mass in `debt` while the visual
                // particle pool is full; never create or discard mass just
                // because the pool was reached.
                while self.debt > w0 && streams.len() < cap {
                    self.debt -= w0;
                    self.ns += 1;
                    // The funnel leaves the donor through L1. Each profile
                    // controls its orbital momentum; the tidal profile adds
                    // a deterministic physical spread to the debris below.
                    let (v, launch_offset) = if fun {
                        let r = self.p.len();
                        let vc = (INFALL_GM * r).sqrt() / (r - RS);
                        let rad = self.p.norm();
                        let (fun_f, fun_g) = self.funnel.launch_factors();
                        let tangent = V3::new(0.0, 1.0, 0.0).cross(rad);
                        // top/bottom origins are parallel to world-up; use
                        // world-x there so the funnel still has a tangent
                        let tan = if tangent.len2() < 1e-12 {
                            V3::new(1.0, 0.0, 0.0).cross(rad).norm()
                        } else {
                            tangent.norm()
                        };
                        if self.funnel == FunnelMode::Tidal {
                            // A disrupted star does not fire identical
                            // projectiles. The debris inherits a small
                            // spread in orbital energy, angular momentum and
                            // height; gravity then shears that spread into a
                            // broad, continuous stream. Keep the perturbation
                            // deterministic so pausing or changing FPS does
                            // not make the scene shimmer.
                            let signed =
                                |key: i64| hash3i(self.ns as i64, key, 0x071D_A1A1) * 2.0 - 1.0;
                            let energy = 1.0 + 0.12 * signed(1);
                            let angular = 1.0 + 0.10 * signed(2);
                            let normal = rad.cross(tan);
                            let v = tan * (fun_f * vc * energy * angular)
                                - rad * (fun_g * vc * energy)
                                + normal * (0.045 * vc * signed(3));
                            let offset = tan * (0.10 * signed(4)) + normal * (0.10 * signed(5));
                            (v, offset)
                        } else {
                            (
                                tan * (fun_f * vc) - rad * (fun_g * vc),
                                V3::new(0.0, 0.0, 0.0),
                            )
                        }
                    } else {
                        (
                            self.v * (0.95 + 0.10 * (self.ns % 4) as f64),
                            V3::new(0.0, 0.0, 0.0),
                        )
                    };
                    streams.push(Stream {
                        p: if fun {
                            self.p * (1.0 - 0.02) + launch_offset
                        } else {
                            self.p
                        },
                        v,
                        w: w0,
                        age: 0.0,
                        life: if fun { SUPER_STREAM_LIFE } else { STREAM_LIFE },
                        drag: if fun {
                            self.funnel.stream_drag()
                        } else {
                            INFALL_DRAG
                        },
                        bri: if fun {
                            self.funnel.stream_brightness()
                        } else {
                            STREAM_BRI
                        },
                        sig: STREAM_SIG,
                        fun,
                        funnel: self.funnel,
                        group: (self.ns - 1) / self.funnel.stream_group() as u64,
                    });
                }
            }
            dt -= h;
        }
        self.alive || !self.tr.is_empty()
    }
}

/// One particle of the mass a massive star shed: it feels the same static
/// pseudo-Newtonian pull (with its own drag: the superstar's diffuse bleed
/// couples to the field harder than a compact clump) and glows until it
/// crosses the horizon or cools off.
pub(crate) struct Stream {
    pub(crate) p: V3,
    pub(crate) v: V3,
    /// how much star mass it carries; `bri` is how brightly that mass
    /// shines - far above STREAM_BRI for the shock-heated funnel - `sig`
    /// its glow radius, and `fun` marks a funnel parcel (whose radius
    /// tapers toward the spout instead)
    pub(crate) w: f64,
    /// Stable aggregation bucket. It prevents removing the oldest parcel
    /// from shifting every subsequent group and making the line jump.
    pub(crate) group: u64,
    pub(crate) age: f64,
    pub(crate) life: f64,
    pub(crate) drag: f64,
    pub(crate) bri: f64,
    pub(crate) sig: f64,
    pub(crate) fun: bool,
    pub(crate) funnel: FunnelMode,
}

impl Stream {
    /// Returns None while the stream lives; Some(w) once it is gone,
    pub(crate) fn advance(&mut self, mut dt: f64, gm: f64) -> bool {
        let remaining = self.life - self.age;
        if remaining <= 0.0 {
            return false;
        }
        let cooled = dt >= remaining;
        dt = dt.min(remaining);
        self.age += dt;
        while dt > 1e-9 {
            let r = self.p.len();
            let h = (if r < 3.0_f64 { 0.004_f64 } else { 0.02_f64 }).min(dt);
            self.v = self.v + Infall::acc(self.p, gm) * h;
            self.v = self.v * (1.0 - self.drag * h);
            self.p = self.p + self.v * h;
            dt -= h;
            if self.p.len() <= INFALL_SWALLOW {
                return false;
            }
        }
        !cooled
    }
}

pub(crate) struct Remnant {
    pub(crate) p: V3,
    pub(crate) b: f64,
    pub(crate) sc: f64,
}

/// All the infall state the animation owns.
#[derive(Default)]
pub(crate) struct Stars {
    pub(crate) live: Vec<Infall>,
    /// the streams the massive stars are shedding
    pub(crate) streams: Vec<Stream>,
    /// a swallowed star leaves a glow parked just outside the photon sphere
    /// (the lensing smears it into an arc hugging the shadow), with its
    /// remaining brightness and its (mass-shrunk) glow scale
    pub(crate) rem: Vec<Remnant>,
    pub(crate) seed: i64,
}

impl Stars {
    pub(crate) fn new() -> Stars {
        Stars::default()
    }

    /// Pick the screen side the next star dives in from and freeze the
    /// screen basis at spawn time, so the star enters from the side the
    /// user asked for; with no --origin every star picks a side at random,
    /// except the first one, which enters from the left.
    pub(crate) fn origin_basis(
        &mut self,
        requested: Option<Origin>,
        azi: f64,
        tilt: f64,
    ) -> (V3, V3, V3) {
        self.seed += 1;
        let cam = Cam::new(azi, tilt.to_radians());
        let origin = requested.unwrap_or(if self.seed == 1 {
            Origin::Left
        } else {
            match (hash3i(self.seed, 0xC0DE, 0x51A7) * 6.0) as usize {
                0 => Origin::Left,
                1 => Origin::Right,
                2 => Origin::Top,
                3 => Origin::Bottom,
                4 => Origin::Front,
                _ => Origin::Back,
            }
        });
        origin.basis(&cam)
    }

    pub(crate) fn spawn(
        &mut self,
        big: bool,
        origin: Option<Origin>,
        azi: f64,
        tilt: f64,
        speed: Option<f64>,
    ) {
        if self.live.iter().filter(|inf| inf.alive).count() < INFALL_MAX {
            let (d, a, b) = self.origin_basis(origin, azi, tilt);
            self.live.push(Infall::spawn(
                self.seed,
                if big { 3.0 } else { 1.0 },
                d,
                a,
                b,
                speed,
            ));
        }
    }

    /// The superstar is meant to be the whole show, and the show is a
    /// diorama: the donor is parked at a fixed spot in the world frame,
    /// so the frame never moves - only the funnel between it and the hole
    /// does. `--origin` chooses the side on which that fixed donor is parked.
    pub(crate) fn spawn_super(
        &mut self,
        origin: Option<Origin>,
        azi: f64,
        tilt: f64,
        funnel: FunnelMode,
    ) {
        if self.live.iter().any(|inf| inf.sc > 5.5) {
            return;
        }
        let p = super_park(origin, azi, tilt);
        self.live.push(Infall {
            p,
            v: V3::new(0.0, 0.0, 0.0),
            tr: Vec::new(),
            tr_at: p,
            alive: true,
            sc: SUPER_SC,
            m: 1.0,
            drag: 0.0,
            ns: 0,
            debt: 0.0,
            parked: true,
            funnel,
        });
    }

    pub(crate) fn clear(&mut self) {
        self.live.clear();
        self.streams.clear();
        self.rem.clear();
    }

    /// Advance every star and stream in the static background potential; each
    /// star that crosses the horizon plants its own fading remnant glow.
    pub(crate) fn advance(&mut self, mut dt: f64) {
        while dt > 1e-9 {
            let h = dt.min(MATTER_STEP);
            let gm = INFALL_GM;

            // Advance streams and existing remnants before stars. Material
            // created by a star during this slice starts at the slice boundary
            // instead of being aged before birth. A parcel vanishes cleanly at
            // the horizon; it does not create a flickering flash at the hole.
            self.streams.retain_mut(|stream| stream.advance(h, gm));
            let fade = (-h / (INFALL_FADE * 0.35)).exp();
            self.rem.retain_mut(|rem| {
                rem.b *= fade;
                rem.b >= 0.02
            });

            let mut i = 0;
            while i < self.live.len() {
                let was_alive = self.live[i].alive;
                let keep = self.live[i].advance(h, gm, &mut self.streams);
                if was_alive && !self.live[i].alive && !self.live[i].parked {
                    let inf = &self.live[i];
                    let r = inf.p.len();
                    let p = if r > 1e-9 {
                        inf.p * (1.6 / r)
                    } else {
                        V3::new(1.6, 0.0, 0.0)
                    };
                    self.rem.push(Remnant {
                        p,
                        b: 1.0,
                        sc: inf.sc * inf.m.cbrt(),
                    });
                }
                if keep {
                    i += 1;
                } else {
                    self.live.remove(i);
                }
            }
            dt -= h;
        }
    }
}

/// The frame's glow list: heads, trails and any remnant, rotated from the
/// world frame into the trace frame - the same rotation the shading undoes
/// when it re-looks-up the sky for an orbiting camera.
pub(crate) fn glow_list(st: &Stars, orb: f64) -> Vec<Glow> {
    let (c, s) = (orb.cos(), orb.sin());
    let rot = |p: V3| V3::new(p.x * c + p.z * s, p.y, -p.x * s + p.z * c);
    let mut g: Vec<Glow> = Vec::new();
    for inf in &st.live {
        // the glow tracks the star's size and whatever mass it has left;
        // brightness follows the mass up to half again past the massive
        // star's, and the radius is capped at the massive star's - a bigger
        // or brighter blob would wash the frame whenever it sweeps near the
        // camera, and a bigger radius would reach past the shell of recorded
        // segments (GLOW_R) that the binned deposition scans
        let mass_scale = inf.m.cbrt();
        let scl = inf.sc * mass_scale;
        // The exhausted parked donor is a numerical bookkeeping core, not a
        // visible object. Its launched stream is allowed to finish fading.
        if inf.parked && inf.sc > 5.5 && inf.m <= SUPER_MIN_MASS {
            continue;
        }
        // The old caps made the superstar look frozen: its six-unit size was
        // clamped to the same visual size until almost all mass was gone.
        // Keep the initial cap for performance, but scale from frame one.
        let (vis, sig_scl) = if inf.sc > 5.5 {
            (4.5 * mass_scale, 2.2 * mass_scale)
        } else {
            (scl.min(4.5), scl.min(2.2))
        };
        if inf.alive {
            let head = heat(0.85);
            let w = INFALL_HEAD_BRI * tide(inf.p.len()) * vis;
            g.push(Glow {
                p: rot(inf.p),
                c: [head[0] * w, head[1] * w, head[2] * w],
                sig: INFALL_SIG * sig_scl,
                fast: false,
            });
            if inf.sc > 5.5 {
                // Stretch the donor's near-side envelope itself toward the
                // hole. These overlapping gaussians form one tapered lobe,
                // so the funnel visibly grows out of the star instead of
                // beginning as a disconnected bead.
                let radial = inf.p.norm();
                let stretch_len = inf.funnel.stretch_len() * mass_scale;
                for i in 0..inf.funnel.stretch_n() {
                    let u = (i + 1) as f64 / inf.funnel.stretch_n() as f64;
                    let distance = 0.65 * mass_scale + stretch_len * u;
                    let p = inf.p - radial * distance;
                    let lobe_w = w * inf.funnel.stretch_weight(u);
                    g.push(Glow {
                        p: rot(p),
                        c: [head[0] * lobe_w, head[1] * lobe_w, head[2] * lobe_w],
                        sig: mix(SUPER_SIG_ROOT, SUPER_SIG_TIP, u) * mass_scale,
                        fast: false,
                    });
                }
            }
        }
        // the trail: older parcels are dimmer and cooler
        let n = inf.tr.len().max(1);
        for (i, q) in inf.tr.iter().enumerate() {
            let u = i as f64 / n as f64; // 0 = oldest, 1 = newest
            let col = heat(0.25 + 0.5 * u);
            let w = mix(0.25, 1.0, u) * INFALL_TRAIL_BRI * tide(q.p.len()) * vis;
            g.push(Glow {
                p: rot(q.p),
                c: [col[0] * w, col[1] * w, col[2] * w],
                sig: INFALL_TRAIL_SIG * sig_scl,
                fast: false,
            });
        }
    }
    // The mass the massive star sheds: a cooler string of glows, each fading
    // with age. Adjacent funnel parcels are combined into one enlarged glow;
    // the tidal profile uses a sheared launch distribution and the group's
    // positional variance so the result is a diffuse debris ribbon instead
    // of luminous bullets. Grouping keeps the expensive glow-deposition work
    // bounded.
    let mut si = 0;
    while si < st.streams.len() {
        let first = &st.streams[si];
        if !first.fun {
            let b = 1.0 - first.age / first.life;
            let w = first.bri * first.w * b * tide(first.p.len());
            g.push(Glow {
                p: rot(first.p),
                c: [w, 0.75 * w, 0.45 * w],
                sig: first.sig,
                fast: false,
            });
            si += 1;
            continue;
        }

        // Group by the parcel's stable bucket, not by its current index. If
        // the oldest parcel is swallowed, index-based groups would all shift
        // and make the entire visible line jump sideways.
        let mut end = si + 1;
        while end < st.streams.len()
            && end - si < first.funnel.stream_group()
            && st.streams[end].fun
            && st.streams[end].group == first.group
        {
            end += 1;
        }
        let group = &st.streams[si..end];
        let mut spread2: f64 = 0.0;
        for (i, a) in group.iter().enumerate() {
            for b in &group[i + 1..] {
                spread2 = spread2.max((a.p - b.p).len2());
            }
        }
        let split_factor = if first.funnel != FunnelMode::Tidal {
            0.0
        } else if group.len() < first.funnel.stream_group()
            || group
                .iter()
                .any(|stm| funnel_horizon_fade(stm.p.len()) < 0.5)
        {
            1.0
        } else {
            smoothstep(
                TIDAL_GROUP_SPLIT_START,
                TIDAL_GROUP_MAX_SPREAD,
                spread2.sqrt(),
            )
        };

        let mut weight = 0.0;
        let mut position = V3::new(0.0, 0.0, 0.0);
        let mut sig2 = 0.0;
        let mut second_moment = 0.0;
        for stm in group {
            let b = 1.0 - stm.age / stm.life;
            let horizon = funnel_horizon_fade(stm.p.len());
            let w = stm.bri * stm.w * b * stm.funnel.stream_gain(stm.p.len()) * horizon;
            let sig = stm.funnel.stream_sig(stm.p.len());
            weight += w;
            position = position + stm.p * w;
            sig2 += sig * sig * w;
            second_moment += stm.p.len2() * w;
        }
        // Keep total brightness conserved while transitioning from the
        // grouped approximation to individual branch glows.
        let grouped_weight = weight * (1.0 - split_factor);
        if grouped_weight > 0.0 {
            position = position * weight.recip();
            // The tidal profile's grouped glow also carries the positional
            // variance of its parcels. This smooths the denser simulation
            // into a diffuse tube without depositing one glow per particle;
            // the cap keeps a wrapped group from lighting the whole frame.
            let variance = (second_moment * weight.recip() - position.len2()).max(0.0);
            let group_spread = if first.funnel == FunnelMode::Tidal {
                0.75 * variance
            } else {
                0.0
            };
            let sig = (sig2 * weight.recip() + group_spread)
                .sqrt()
                .clamp(0.35, SUPER_STREAM_SIG_MAX.min(1.5));
            g.push(Glow {
                p: rot(position),
                c: [grouped_weight, 0.75 * grouped_weight, 0.45 * grouped_weight],
                sig,
                fast: true,
            });
        }
        if split_factor > 0.0 {
            // A sheared stream can put neighbouring launch parcels on
            // different orbital branches. Keep each branch anchored to its
            // own position instead of letting a horizon fade move one large
            // weighted centroid across the frame.
            for stm in group {
                let b = 1.0 - stm.age / stm.life;
                let horizon = funnel_horizon_fade(stm.p.len());
                let w = stm.bri * stm.w * b * stm.funnel.stream_gain(stm.p.len()) * horizon;
                let w = w * split_factor;
                if w > 0.0 {
                    g.push(Glow {
                        p: rot(stm.p),
                        c: [w, 0.75 * w, 0.45 * w],
                        sig: stm.funnel.stream_sig(stm.p.len()),
                        fast: true,
                    });
                }
            }
        }
        si = end;
    }
    for rem in &st.rem {
        let col = heat(0.95);
        let w = INFALL_REM_BRI * rem.b * rem.sc;
        g.push(Glow {
            p: rot(rem.p),
            c: [col[0] * w, col[1] * w, col[2] * w],
            sig: INFALL_REM_SIG * rem.sc,
            fast: false,
        });
    }
    g
}

// Funnel physics belongs with the matter simulation, not CLI parsing.
impl FunnelMode {
    /// Fractions of the local circular speed: tangential and inward radial.
    pub(crate) fn launch_factors(self) -> (f64, f64) {
        match self {
            // Preserve the original almost-tangential funnel exactly.
            FunnelMode::Current => (SUPER_FUN_F, SUPER_FUN_G),
            // A tidal stream keeps more of the star's orbital momentum. It
            // therefore curves around the hole instead of looking like a
            // nozzle aimed straight at it.
            FunnelMode::Tidal => (0.62, 0.32),
            // Nearly circular launch: the stream spends longer wrapping
            // around the hole before the drag brings it in.
            FunnelMode::Spiral => (0.98, 0.04),
        }
    }

    /// Keep the simulation parcel size bounded; the tidal profile gets its
    /// smooth appearance from launch shear and grouped spatial variance, not
    /// from multiplying the number of render sources.
    pub(crate) fn shed_weight(self) -> f64 {
        match self {
            FunnelMode::Tidal => TIDAL_SHED_W,
            FunnelMode::Current | FunnelMode::Spiral => SUPER_SHED_W,
        }
    }

    pub(crate) fn stream_cap(self) -> usize {
        match self {
            FunnelMode::Tidal => TIDAL_STREAM_MAX,
            FunnelMode::Current | FunnelMode::Spiral => SUPER_STREAM_MAX,
        }
    }

    pub(crate) fn stream_group(self) -> usize {
        match self {
            FunnelMode::Tidal => TIDAL_STREAM_GROUP,
            FunnelMode::Current | FunnelMode::Spiral => SUPER_STREAM_GROUP,
        }
    }

    /// Tidal debris is mostly ballistic; the other profiles use the original
    /// stronger coupling so their deliberately compact funnels settle inward.
    pub(crate) fn stream_drag(self) -> f64 {
        match self {
            FunnelMode::Tidal => 0.003,
            FunnelMode::Current | FunnelMode::Spiral => SUPER_STREAM_DRAG,
        }
    }

    /// Lower per-particle emissivity prevents the debris from reading as a
    /// set of energy bolts while keeping its total luminosity tied to the
    /// same mass-transfer rate.
    pub(crate) fn stream_brightness(self) -> f64 {
        match self {
            FunnelMode::Tidal => TIDAL_STREAM_BRI,
            FunnelMode::Current | FunnelMode::Spiral => SUPER_STREAM_BRI,
        }
    }

    /// A real tidal stream can shock and brighten near pericentre, but it
    /// should not have the very sharp inverse-square pulse used by the
    /// theatrical funnel profiles.
    pub(crate) fn stream_gain(self, radius: f64) -> f64 {
        match self {
            FunnelMode::Tidal => 1.0 + 3.0 * (RS / radius) * (RS / radius),
            FunnelMode::Current | FunnelMode::Spiral => tide(radius),
        }
    }

    /// Gaussian radius along the funnel, wider at the donor than at the tip.
    pub(crate) fn stream_sig(self, radius: f64) -> f64 {
        let fraction = (radius / SUPER_PARK_R).clamp(0.0, 1.0);
        match self {
            FunnelMode::Current => mix(SUPER_SIG_TIP, SUPER_SIG_ROOT, fraction),
            FunnelMode::Tidal => mix(0.38, 1.10, fraction),
            FunnelMode::Spiral => mix(0.42, 0.95, fraction),
        }
    }

    /// The direct donor lobe should not hide the spiral profile. The tidal
    /// profile gets only a short, dim envelope extension; its debris stream
    /// should be the visible continuation rather than a straight beam.
    pub(crate) fn stretch_len(self) -> f64 {
        match self {
            FunnelMode::Current => SUPER_STRETCH_LEN,
            FunnelMode::Tidal => 2.8,
            FunnelMode::Spiral => 2.8,
        }
    }

    pub(crate) fn stretch_n(self) -> usize {
        match self {
            FunnelMode::Current => SUPER_STRETCH_N,
            FunnelMode::Tidal => 6,
            FunnelMode::Spiral => 6,
        }
    }

    pub(crate) fn stretch_weight(self, u: f64) -> f64 {
        match self {
            FunnelMode::Current | FunnelMode::Spiral => mix(0.46, 0.10, u),
            FunnelMode::Tidal => mix(0.22, 0.04, u),
        }
    }
}

impl Origin {
    /// Screen-frame basis at spawn time: `d` is the direction the star
    /// dives in from, `a` the in-plane tangent and `b` the out-of-plane
    /// lift - an orthonormal triple either way, so the orbit keeps its
    /// shape no matter which side the star enters from.
    pub(crate) fn basis(self, cam: &Cam) -> (V3, V3, V3) {
        let w = cam.p.norm(); // toward the camera, out of the screen
        match self {
            Origin::Left => (cam.r * -1.0, cam.u, w),
            Origin::Right => (cam.r, cam.u, w),
            Origin::Top => (cam.u, cam.r, w),
            Origin::Bottom => (cam.u * -1.0, cam.r, w),
            Origin::Front => (w, cam.r, cam.u),
            Origin::Back => (w * -1.0, cam.r, cam.u),
        }
    }
}

/// Park the superstar according to `--origin`. With no origin keep the
/// composed default position; for horizontal sides lift it just above the
/// disk, while front/back get a small sideways offset so the donor does not
/// sit exactly on the camera axis and flood the frame.
pub(crate) fn super_park(origin: Option<Origin>, azi: f64, tilt: f64) -> V3 {
    let Some(side) = origin else {
        return SUPER_PARK;
    };
    let cam = Cam::new(azi, tilt.to_radians());
    let (d, _, _) = side.basis(&cam);
    let d = match side {
        Origin::Left | Origin::Right => (d + V3::new(0.0, 0.08, 0.0)).norm(),
        Origin::Top | Origin::Bottom => d,
        Origin::Front | Origin::Back => (d + cam.r * 0.35 + V3::new(0.0, 0.04, 0.0)).norm(),
    };
    d * SUPER_PARK_R
}
