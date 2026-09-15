use std::time::Instant;

use crate::camera::Camera as Cam;
use crate::glow::*;
use crate::math::V3;
use crate::matter::*;
use crate::options::*;
use crate::render::*;
use crate::terminal::*;

fn test_stars(sc: f64, speed: f64, p: V3) -> Stars {
    let mut stars = Stars::new();
    let d = p.norm();
    let a = V3::new(-d.y, d.x, 0.0).norm();
    stars.live.push(Infall::spawn(
        1,
        sc,
        d,
        a,
        V3::new(0.0, 0.0, 1.0),
        Some(speed),
    ));
    stars
}

fn evolve(mut stars: Stars, total: f64, step: f64) -> Stars {
    let mut elapsed = 0.0;
    while elapsed < total - 1e-12 {
        let h = step.min(total - elapsed);
        stars.advance(h);
        elapsed += h;
    }
    stars
}

fn stripping_stars() -> Stars {
    let p = V3::new(2.2, 0.0, 0.0);
    let v = V3::new(0.0, 2.5, 0.0);
    let mut stars = Stars::new();
    stars.live.push(Infall {
        p,
        v,
        tr: vec![Trail::shed(p, v)],
        tr_at: p,
        alive: true,
        sc: 3.0,
        m: 1.0,
        drag: BIG_DRAG,
        ns: 0,
        debt: 0.0,
        parked: false,
        funnel: FunnelMode::Current,
    });
    stars
}

#[test]
fn empty_glow_frame_clears_previous_deposition() {
    let mut cache = GlowCache::new();
    cache.st = vec![[1.0, 0.5, 0.25]];
    cache.lit.push(0);

    deposit_glows(&[], &[], &[], 1, &mut cache, false, 1);

    assert_eq!(cache.st[0], [0.0; 3]);
    assert!(cache.lit.is_empty());
}

#[test]
fn empty_scene_is_shaded_and_responds_to_tilt() {
    let mut o = Opt {
        mode: Mode::Ascii,
        funnel: FunnelMode::Current,
        fps: 30.0,
        zoom: 1.0,
        speed: 1.0,
        orbit: 0.0,
        azi: 0.0,
        tilt: CAM_TILT,
        shift: 0.0,
        color: false,
        cols: 40,
        rows: 20,
        tpw: 80,
        tph: 80,
        rays: 40_000,
        threads: 1,
        one_shot: None,
        star: false,
        big_star: false,
        super_star: false,
        origin: None,
        star_speed: None,
        ramp: " .·:;+=*xX#%@█".chars().collect(),
    };
    let mut frame = Frame {
        w: 0,
        h: 0,
        px: Vec::new(),
    };
    let mut cache = GeoCache::new();

    render_frame(&o, 0.0, &mut frame, &mut cache, &[]);
    assert!(
        frame.px.iter().any(|p| *p != [0.0; 3]),
        "an empty scene must still shade the disk and sky"
    );
    let first = frame.px.clone();

    o.tilt = 30.0;
    render_frame(&o, 0.0, &mut frame, &mut cache, &[]);
    let max_error = first
        .iter()
        .zip(&frame.px)
        .map(|(a, b)| {
            (a[0] - b[0])
                .abs()
                .max((a[1] - b[1]).abs())
                .max((a[2] - b[2]).abs())
        })
        .fold(0.0, f64::max);
    assert!(max_error > 1e-6, "tilt did not change the empty scene");
}

#[test]
fn fast_delta_tracks_source_motion_and_clear() {
    let o = Opt {
        mode: Mode::Ascii,
        funnel: FunnelMode::Spiral,
        fps: 30.0,
        zoom: 1.0,
        speed: 1.0,
        orbit: 0.0,
        azi: 0.0,
        tilt: CAM_TILT,
        shift: 0.0,
        color: false,
        cols: 40,
        rows: 20,
        tpw: 80,
        tph: 80,
        rays: 40_000,
        threads: 1,
        one_shot: None,
        star: false,
        big_star: false,
        super_star: false,
        origin: None,
        star_speed: None,
        ramp: " .·:;+=*xX#%@█".chars().collect(),
    };
    let glow = |x| {
        vec![Glow {
            p: V3::new(x, 0.2, 0.0),
            c: [100.0, 75.0, 45.0],
            sig: 1.0,
            fast: true,
        }]
    };
    let first = glow(2.8);
    let moved = glow(3.1);
    let mut delta_frame = Frame {
        w: 0,
        h: 0,
        px: Vec::new(),
    };
    let mut delta_cache = GeoCache::new();
    render_frame(&o, 0.0, &mut delta_frame, &mut delta_cache, &first);
    assert!(delta_cache.glow.fast_accum.iter().any(|&e| e > 0.0));
    render_frame(&o, 1.0, &mut delta_frame, &mut delta_cache, &moved);

    let mut fresh_frame = Frame {
        w: 0,
        h: 0,
        px: Vec::new(),
    };
    let mut fresh_cache = GeoCache::new();
    render_frame(&o, 1.0, &mut fresh_frame, &mut fresh_cache, &moved);
    let max_error = delta_frame
        .px
        .iter()
        .zip(&fresh_frame.px)
        .map(|(a, b)| {
            (a[0] - b[0])
                .abs()
                .max((a[1] - b[1]).abs())
                .max((a[2] - b[2]).abs())
        })
        .fold(0.0, f64::max);
    assert!(max_error < 1e-5, "delta error: {max_error}");

    render_frame(&o, 2.0, &mut delta_frame, &mut delta_cache, &[]);
    let residual = delta_cache
        .glow
        .fast_accum
        .iter()
        .map(|&energy| energy.abs())
        .fold(0.0, f32::max);
    println!("delta residual: {residual}");
    assert!(residual < 1e-5);
}

#[test]
fn tone_table_stays_close_to_the_curve() {
    build_tone();
    let mut max_error = 0.0f64;
    for i in 0..100_001 {
        let x = TONE_MAX * i as f64 / 100_000.0;
        let exact = (1.0 - (-x).exp()).powf(1.0 / 1.85);
        max_error = max_error.max((tone(x) - exact).abs());
    }
    println!("tone LUT max error: {max_error:.6}");
    assert!(max_error < 0.01, "tone LUT max error: {max_error}");
}

#[test]
fn dense_fast_groups_conserve_sources_past_64_glows() {
    let count = 140;
    let group_size = fast_group_size(count);
    assert_eq!(group_size, 3);

    let mut mask = 0u64;
    for i in 0..count {
        mask |= fast_source_bit(i, group_size);
    }
    assert_eq!(mask.count_ones(), count.div_ceil(group_size) as u32);
    assert!(mask.count_ones() <= u64::BITS);

    let glow = Glow {
        p: V3::new(0.0, 0.0, 0.0),
        c: [1.0; 3],
        sig: 0.8,
        fast: true,
    };
    let params = vec![GlowParams::new(&glow); count];
    let exp_t = FAST_EXP_LUT.get_or_init(build_fast_exp_lut);
    let center = BIN_C as usize;
    let bin = center + BIN_N * (center + BIN_N * center);
    let grouped = build_fast_bin(bin as u32, mask, &params, group_size, exp_t);
    let single = build_fast_bin(bin as u32, 1, &params[..1], 1, exp_t);
    for (&got, &one) in grouped.field.iter().zip(&single.field) {
        let expected = (0..count).fold(0.0f32, |sum, _| sum + one);
        assert_eq!(got, expected);
    }
}

#[test]
fn gaussian_segment_integral_matches_numerical_quadrature() {
    // covers: glow mid-segment, glow near an end of a segment much
    // longer than sig (the old table clamped its length axis at 6 sig
    // and halved this), and glow just past an end (where the old table
    // hit its hard zero cutoff)
    let cases = [
        (
            V3::new(-0.8, 0.2, -0.1),
            V3::new(1.1, -0.3, 0.4),
            V3::new(0.15, 0.45, 0.2),
            0.38,
        ),
        (
            V3::new(-6.0, 0.2, -0.1),
            V3::new(6.0, -0.3, 0.4),
            V3::new(3.0, 0.2328, 0.4328),
            0.38,
        ),
        (
            V3::new(-6.0, 0.2, -0.1),
            V3::new(6.0, -0.3, 0.4),
            V3::new(6.6094, -0.0426, 0.7082),
            0.38,
        ),
    ];
    let erf_t = ERF_LUT.get_or_init(build_erf_lut);
    for (p0, p1, gp, sig) in cases {
        let seg = Seg::from_endpoints(p0, p1, 0.37, 0).expect("test segment in range");
        let glow = Glow {
            p: gp,
            c: [1.0; 3],
            sig,
            fast: false,
        };
        let n = 200_000;
        let mut numerical = 0.0;
        for i in 0..n {
            let u = (i as f64 + 0.5) / n as f64;
            let d = p0 + (p1 - p0) * u - glow.p;
            numerical += (-d.len2() / (2.0 * glow.sig * glow.sig)).exp();
        }
        numerical *= (p1 - p0).len() / n as f64 * seg.tr as f64;

        let params = GlowParams::new(&glow);
        let analytic = segment_glow_weight(
            &params,
            &seg,
            erf_t,
            glow.p.x - seg.m[0] as f64,
            glow.p.y - seg.m[1] as f64,
            glow.p.z - seg.m[2] as f64,
        );
        let error = (analytic - numerical).abs();
        assert!(
            error < 1e-6,
            "integral error: {error}, analytic={analytic}, numerical={numerical}"
        );
    }
}

#[test]
fn disk_crossing_splits_glow_transmittance() {
    let cam = Cam::new(0.0, 12.0_f64.to_radians());
    let target = V3::new(0.0, 0.0, 5.0);
    let mut geo = Geo::empty();
    let mut segs = Vec::new();
    trace_geo(
        &cam,
        (target - cam.p).norm(),
        3.0,
        10.0,
        &mut geo,
        0,
        &mut segs,
    );

    let split = segs.windows(2).any(|pair| {
        let a = &pair[0];
        let b = &pair[1];
        // segment a ends at its midpoint plus half its axis vector
        let ay = a.m[1] as f64 + 0.5 * a.dl as f64 * a.u[1] as f64;
        ay.abs() < 1e-5
            && (b.m[1] as f64 - 0.5 * b.dl as f64 * b.u[1] as f64).abs() < 1e-5
            && (b.tr as f64 - a.tr as f64 * DISK_OPA).abs() < 1e-6
    });

    assert!(geo.n > 0);
    assert!(split);
}

#[test]
#[ignore = "perf smoke: cargo test --release glow_deposit_throughput -- --ignored --nocapture"]
fn glow_deposit_throughput() {
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    let next = |rng: &mut u64| {
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        *rng as f64 / u64::MAX as f64
    };
    let v3 = |rng: &mut u64| {
        V3::new(
            next(rng) * 10.0 - 5.0,
            next(rng) * 10.0 - 5.0,
            next(rng) * 10.0 - 5.0,
        )
    };
    let mut segs = Vec::with_capacity(120_000);
    for i in 0..120_000 {
        let p0 = v3(&mut rng);
        let p1 = p0 + v3(&mut rng) * 0.5;
        let tr = 0.2 + 0.8 * next(&mut rng);
        if let Some(s) = Seg::from_endpoints(p0, p1, tr, i % 4096) {
            segs.push(s);
        }
    }
    let mut bin_off = Vec::new();
    let mut bins = Vec::new();
    let mut cur = Vec::new();
    build_bins(&mut segs, &mut bin_off, &mut bins, &mut cur);
    let glows: Vec<Glow> = (0..40)
        .map(|_| Glow {
            p: v3(&mut rng) * 0.8,
            c: [1.0; 3],
            sig: 0.38 + 0.5 * next(&mut rng),
            fast: false,
        })
        .collect();
    let mut acc = vec![0.0f64; 4096];
    let t0 = std::time::Instant::now();
    for gl in &glows {
        deposit_one(gl, &segs, &bin_off, &mut |px, add| {
            acc[px] += add[0] + add[1] + add[2];
        });
    }
    let dt = t0.elapsed();
    let total: f64 = acc.iter().sum();
    println!(
        "deposit 40 glows x 120k segs: {dt:?} ({:.0} us/glow), sum={total:.3}",
        dt.as_micros() / 40
    );
}

#[test]
#[ignore = "perf smoke: cargo test --release render_frame_throughput -- --ignored --nocapture"]
fn render_frame_throughput() {
    let o = Opt {
        mode: Mode::Sixel,
        funnel: FunnelMode::Spiral,
        fps: 240.0,
        zoom: 1.0,
        speed: 1.0,
        orbit: 0.0,
        azi: 0.0,
        tilt: CAM_TILT,
        shift: 0.0,
        color: true,
        cols: 80,
        rows: 24,
        tpw: 800,
        tph: 480,
        rays: 200_000,
        threads: 1,
        one_shot: None,
        star: false,
        big_star: false,
        super_star: true,
        origin: None,
        star_speed: None,
        ramp: " .·:;+=*xX#%@█".chars().collect(),
    };
    let mut stars = Stars::new();
    stars.spawn_super(None, 0.0, o.tilt, FunnelMode::Spiral);
    // Advance to a deliberately dense, steady superstar funnel before
    // tracing. The measured loop below replays the same cached geometry
    // and source list, so variants are compared at identical state.
    stars.advance(256.0);
    let glows = glow_list(&stars, 0.0);
    let mut frame = Frame {
        w: 0,
        h: 0,
        px: Vec::new(),
    };
    let mut cache = GeoCache::new();
    cache.prime(&o);
    render_frame(&o, 123.0, &mut frame, &mut cache, &glows);
    let t0 = Instant::now();
    for _ in 0..64 {
        stars.advance(0.03);
        let glows = glow_list(&stars, 0.0);
        render_frame(&o, 123.0, &mut frame, &mut cache, &glows);
    }
    let dt = t0.elapsed();
    println!(
            "render 64 dense frames: {dt:?} ({:.0} us/frame), streams={}, glows={}, segs={}, fast_segs={}, field_slots={}",
            dt.as_micros() as f64 / 64.0,
            stars.streams.len(),
            glows.len(),
            cache.segs.len(),
            cache.glow.fast_segs.len(),
            cache.glow.bin_fast.len(),
        );
    std::hint::black_box(frame.px[0]);
}

#[test]
fn shed_trail_loses_angular_momentum_and_falls_inward() {
    let p = V3::new(10.0, 0.0, 0.0);
    let circular = (INFALL_GM * p.len()).sqrt() / (p.len() - RS);
    let mut trail = Trail::shed(p, V3::new(0.0, circular, 0.0));

    assert!(trail.advance(2.0, INFALL_GM));
    assert!(trail.p.len() < p.len());
}

#[test]
fn large_time_jump_does_not_pre_age_a_remnant() {
    let one_jump = evolve(test_stars(1.0, 0.72, V3::new(1.0, 0.0, 0.0)), 20.0, 20.0);
    let many_frames = evolve(
        test_stars(1.0, 0.72, V3::new(1.0, 0.0, 0.0)),
        20.0,
        1.0 / 120.0,
    );
    let one_brightness = one_jump.rem.first().expect("one-jump remnant").b;
    let frame_brightness = many_frames.rem.first().expect("frame-step remnant").b;

    assert!(one_brightness > 0.8);
    assert!((one_brightness - frame_brightness).abs() < 0.05);
}

#[test]
fn cooling_stream_integrates_until_its_lifetime() {
    let mut stream = Stream {
        p: V3::new(10.0, 0.0, 0.0),
        v: V3::new(0.0, 1.0, 0.0),
        w: 0.02,
        age: STREAM_LIFE - 0.01,
        life: STREAM_LIFE,
        drag: INFALL_DRAG,
        bri: STREAM_BRI,
        sig: STREAM_SIG,
        fun: false,
        funnel: FunnelMode::Current,
        group: 0,
    };
    let before = stream.p;

    assert!(!stream.advance(0.02, INFALL_GM));
    assert!((stream.age - STREAM_LIFE).abs() < 1e-12);
    assert!((stream.p - before).len() > 0.0);
}

#[test]
fn stripping_conserves_unabsorbed_mass() {
    let mut stars = stripping_stars();
    let mut infall = stars.live.remove(0);
    infall.p = V3::new(1.3, 0.0, 0.0);
    let mut streams = Vec::new();

    infall.advance(0.02, INFALL_GM, &mut streams);
    let represented = infall.m + infall.debt + streams.iter().map(|s| s.w).sum::<f64>();

    assert!((represented - 1.0).abs() < 1e-12);
}

#[test]
fn simultaneous_infalls_keep_separate_remnants() {
    let make = |p: V3| Infall {
        p,
        v: p.norm() * -1.0,
        tr: vec![Trail::shed(p, p.norm() * -1.0)],
        tr_at: p,
        alive: true,
        sc: 1.0,
        m: 1.0,
        drag: INFALL_DRAG,
        ns: 0,
        debt: 0.0,
        parked: false,
        funnel: FunnelMode::Current,
    };
    let mut stars = Stars::new();
    stars.live.push(make(V3::new(1.16, 0.0, 0.0)));
    stars.live.push(make(V3::new(0.0, 1.16, 0.0)));

    stars.advance(0.02);

    assert_eq!(stars.rem.len(), 2);
}

#[test]
fn disk_uses_local_orbital_speed_not_its_square() {
    let (beta, beta2) = local_orbit_beta(3.05);

    assert!((beta2 - 0.24390243902439027).abs() < 1e-14);
    assert!((beta - beta2.sqrt()).abs() < 1e-14);
    assert!((beta - 0.49386479832479485).abs() < 1e-14);
}

#[test]
fn escaped_ray_is_stored_as_a_direction() {
    let cam = Cam::new(0.0, 12.0_f64.to_radians());
    let mut geo = Geo::empty();
    let mut segs = Vec::new();
    trace_geo(
        &cam,
        cam.ray(0, 0, 8, 8, 1.0, 0.0),
        3.0,
        10.0,
        &mut geo,
        0,
        &mut segs,
    );

    assert!(geo.sky.is_some());
    assert!((geo.esc.len() - 1.0).abs() < 1e-14);
}

#[test]
fn orbiting_sky_matches_a_full_lookup() {
    let esc = V3::new(0.31, -0.27, 0.91).norm();
    let orb = 0.73_f64;
    let ctx = ShCtx {
        t: 1.2345,
        orb,
        c: orb.cos(),
        s: orb.sin(),
        ppc0: 3.0,
    };
    let mut geo = Geo::empty();
    geo.sky = Some(stars(esc, ctx.ppc0));
    geo.esc = esc;
    let d = V3::new(
        esc.x * ctx.c - esc.z * ctx.s,
        esc.y,
        esc.x * ctx.s + esc.z * ctx.c,
    );
    let mut expected = sky_rgb(&stars(d, ctx.ppc0), ctx.t);
    for channel in &mut expected {
        *channel = channel.clamp(0.0, 1.0);
    }

    assert_eq!(shade(&geo, &[0.0; 3], &ctx), expected);
}

#[test]
fn galactic_band_texture_tracks_procedural_field() {
    let mut max_error = 0.0_f64;
    let mut total_error = 0.0_f64;
    let mut samples = 0usize;
    for yi in 0..81 {
        let y = -0.74 + 1.48 * yi as f64 / 80.0;
        let xz = (1.0 - y * y).sqrt();
        for ai in 0..256 {
            let a = TAU * ai as f64 / 256.0;
            let d = V3::new(xz * a.cos(), y, xz * a.sin());
            let error = (band_sample(d) - band_exact(d)).abs();
            max_error = max_error.max(error);
            total_error += error;
            samples += 1;
        }
    }

    let mean_error = total_error / samples as f64;
    assert!(
        max_error < 1e-4 && mean_error < 1e-5,
        "band error: max={max_error}, mean={mean_error}"
    );
}

#[test]
fn named_origins_match_screen_sides() {
    let cam = Cam::new(0.0, 0.0);
    let (left, _, _) = Origin::Left.basis(&cam);
    let (right, _, _) = Origin::Right.basis(&cam);
    let (front, _, _) = Origin::Front.basis(&cam);
    let (back, _, _) = Origin::Back.basis(&cam);
    let toward_camera = cam.p.norm();

    assert!(left.dot(cam.r) < 0.0);
    assert!(right.dot(cam.r) > 0.0);
    assert!(front.dot(toward_camera) > 0.0);
    assert!(back.dot(toward_camera) < 0.0);
}

#[test]
fn tidal_profile_uses_dense_sheared_debris() {
    assert!(FunnelMode::Tidal.shed_weight() <= FunnelMode::Current.shed_weight());
    assert!(FunnelMode::Tidal.stream_group() <= FunnelMode::Current.stream_group());
    assert!(FunnelMode::Tidal.stream_gain(2.0) < tide(2.0));

    let mut stars = Stars::new();
    stars.spawn_super(None, 0.0, CAM_TILT, FunnelMode::Tidal);
    stars.advance(4.0);

    assert!(stars.streams.len() > 8, "debris stream too sparse");
    assert!(
        stars
            .streams
            .windows(2)
            .any(|pair| (pair[0].v - pair[1].v).len() > 1e-6),
        "tidal parcels all follow the same ballistic path"
    );
}

#[test]
fn tidal_glow_splits_separated_or_incomplete_groups() {
    let parcel = |p| Stream {
        p,
        v: V3::new(0.0, 1.0, 0.0),
        w: TIDAL_SHED_W,
        group: 0,
        age: 0.0,
        life: SUPER_STREAM_LIFE,
        drag: FunnelMode::Tidal.stream_drag(),
        bri: FunnelMode::Tidal.stream_brightness(),
        sig: STREAM_SIG,
        fun: true,
        funnel: FunnelMode::Tidal,
    };
    let mut stars = Stars::new();
    stars.streams = vec![
        parcel(V3::new(10.0, 0.0, 0.0)),
        parcel(V3::new(10.5, 0.0, 0.0)),
        parcel(V3::new(10.5, 0.5, 0.0)),
        parcel(V3::new(11.0, 1.0, 0.0)),
    ];

    assert_eq!(
        glow_list(&stars, 0.0).len(),
        1,
        "compact group should stay merged"
    );

    stars.streams[3].p = V3::new(14.0, 0.0, 0.0);
    assert_eq!(
        glow_list(&stars, 0.0).len(),
        4,
        "separated tidal branches must not share one centroid"
    );

    stars.streams.pop();
    assert_eq!(
        glow_list(&stars, 0.0).len(),
        3,
        "an incomplete group must not jump when a parcel disappears"
    );
}

#[test]
fn super_star_parks_and_bleeds_slowly_through_the_funnel() {
    let mut stars = Stars::new();
    stars.spawn_super(None, 0.0, CAM_TILT, FunnelMode::Current);
    assert_eq!(stars.live.len(), 1);
    // a second superstar never joins the first
    stars.spawn_super(None, 0.0, CAM_TILT, FunnelMode::Current);
    assert_eq!(stars.live.len(), 1);

    // ten simulated minutes: the donor never moves an inch - the frame
    // holds still - while the funnel keeps drinking from it
    let p0 = stars.live[0].p;
    let st = evolve(stars, 600.0, 0.1);
    let inf = &st.live[0];
    assert!(inf.alive, "the star should outlast the drain");
    assert!((inf.p - p0).len() < 1e-12, "the parked star drifted");
    assert!(inf.m > 0.6, "drained too fast: m={}", inf.m);
    assert!(st.streams.len() > 20, "funnel too sparse");
    let flown: f64 = st.streams.iter().map(|s| s.w).sum();
    assert!(inf.m + flown <= 1.0 + 1e-9);
    assert!(1.0 - inf.m > flown, "some mass must already be swallowed");
    assert!(st.rem.is_empty(), "the hole must not flash when it feeds");
}

#[test]
fn super_star_origin_selects_the_parking_side() {
    let cam = Cam::new(0.0, CAM_TILT.to_radians());
    let left = super_park(Some(Origin::Left), 0.0, CAM_TILT);
    let right = super_park(Some(Origin::Right), 0.0, CAM_TILT);
    let top = super_park(Some(Origin::Top), 0.0, CAM_TILT);
    let bottom = super_park(Some(Origin::Bottom), 0.0, CAM_TILT);
    let front = super_park(Some(Origin::Front), 0.0, CAM_TILT);
    let back = super_park(Some(Origin::Back), 0.0, CAM_TILT);

    assert!(left.dot(cam.r) < 0.0 && right.dot(cam.r) > 0.0);
    assert!(top.dot(cam.u) > 0.0 && bottom.dot(cam.u) < 0.0);
    assert!(front.dot(cam.p.norm()) > 0.0 && back.dot(cam.p.norm()) < 0.0);
    assert!((super_park(None, 0.0, CAM_TILT) - SUPER_PARK).len() < 1e-12);
}

#[test]
fn superstar_glow_shrinks_with_remaining_mass() {
    let mut stars = Stars::new();
    stars.spawn_super(None, 0.0, CAM_TILT, FunnelMode::Current);
    let full = glow_list(&stars, 0.0);
    stars.live[0].m = 0.125;
    let reduced = glow_list(&stars, 0.0);
    assert!(reduced[0].sig < full[0].sig);
    assert!(reduced[0].c[0] < full[0].c[0]);
    assert!(reduced[1].sig < full[1].sig);
}

#[test]
fn super_star_near_side_is_stretched_toward_the_hole() {
    let mut stars = Stars::new();
    stars.spawn_super(None, 0.0, CAM_TILT, FunnelMode::Current);
    let glows = glow_list(&stars, 0.0);
    assert_eq!(glows.len(), 1 + SUPER_STRETCH_N);

    let radial = SUPER_PARK.norm();
    let head_projection = glows[0].p.dot(radial);
    let deepest_projection = glows
        .iter()
        .skip(1)
        .map(|glow| glow.p.dot(radial))
        .fold(f64::INFINITY, f64::min);
    assert!(
        deepest_projection < head_projection - SUPER_STRETCH_LEN,
        "near side was not elongated toward the hole"
    );
}

#[test]
fn funnel_parcels_take_the_long_way_round() {
    // one parcel launched exactly the way the parked donor sheds it: it
    // must swing a long arc (the funnel is the show) yet still arrive
    // within its own lifetime, so no shed mass is lost to cooling
    let r = SUPER_PARK.len();
    let vc = (INFALL_GM * r).sqrt() / (r - RS);
    let rad = SUPER_PARK.norm();
    let tan = V3::new(0.0, 1.0, 0.0).cross(rad).norm();
    let mut s = Stream {
        p: SUPER_PARK * (1.0 - 0.02),
        v: tan * (SUPER_FUN_F * vc) - rad * (SUPER_FUN_G * vc),
        w: SUPER_SHED_W,
        age: 0.0,
        life: SUPER_STREAM_LIFE,
        drag: SUPER_STREAM_DRAG,
        bri: SUPER_STREAM_BRI,
        sig: STREAM_SIG,
        fun: true,
        funnel: FunnelMode::Current,
        group: 0,
    };
    // near the horizon the PW speeds are so high that a 0.25 s sample
    // can hop straight past the swallow radius, so the early exit is
    // the arrival proof, not a sampled minimum radius
    let mut t = 0.0;
    const TEST_HORIZON: f64 = 300.0;
    while t < TEST_HORIZON {
        if !s.advance(0.25, INFALL_GM) {
            break;
        }
        t += 0.25;
    }
    assert!(t > 20.0, "fell in too fast: t={t}");
    assert!(t < TEST_HORIZON, "parcel did not arrive: t={t}");
}

#[test]
fn swallowed_parcels_do_not_flash_at_the_hole() {
    let mut stars = Stars::new();
    stars.streams.push(Stream {
        p: V3::new(2.0, 0.0, 0.0),
        v: V3::new(0.0, 0.0, 0.4),
        w: 0.01,
        age: 0.0,
        life: 100.0,
        drag: INFALL_DRAG,
        bri: STREAM_BRI,
        sig: STREAM_SIG,
        fun: false,
        funnel: FunnelMode::Current,
        group: 0,
    });
    stars.advance(0.5);
    assert!(stars.streams.is_empty());
    assert!(stars.rem.is_empty());
}

#[test]
fn speed_keys_step_multiplicatively_and_clamp() {
    assert!((step_speed(1.0, true) - SPEED_STEP).abs() < 1e-12);
    assert!((step_speed(1.0, false) - 1.0 / SPEED_STEP).abs() < 1e-12);
    assert_eq!(step_speed(1000.0, true), SPEED_MAX);
    assert_eq!(step_speed(1e-9, false), SPEED_MIN);
    // a backwards-running simulation stays backwards
    assert!((step_speed(-2.0, true) + 2.0 * SPEED_STEP).abs() < 1e-12);
    assert!(step_speed(-0.5, false) < 0.0);
}

#[test]
fn speed_keys_follow_the_physical_key_in_any_layout() {
    // a latin layout sends , / . (shifted: < / >); a russian layout sends
    // the cyrillic letters living on the same physical keys as two-byte
    // UTF-8 - first_char must yield the character, not the first byte
    assert_eq!(first_char(b","), ',');
    assert_eq!(first_char(b"<"), '<');
    assert_eq!(first_char(b"."), '.');
    assert_eq!(first_char(b">"), '>');
    // invalid UTF-8 falls back to the raw byte instead of garbage
    assert_eq!(first_char("\u{0431}".as_bytes()), '\u{0431}'); // б
    assert_eq!(first_char("\u{0411}".as_bytes()), '\u{0411}'); // Б
    assert_eq!(first_char("\u{044e}".as_bytes()), '\u{044e}'); // ю
    assert_eq!(first_char("\u{042e}".as_bytes()), '\u{042e}'); // Ю
    assert_eq!(first_char(&[0xff]), char::from(0xff_u8));
}

#[test]
fn orbit_advance_uses_wall_time_not_simulation_speed() {
    let wall_dt = 2.5;
    let orbit = 12.0;
    let slow_simulation_time = wall_dt * 0.25;
    let fast_simulation_time = wall_dt * 8.0;

    assert_ne!(slow_simulation_time, fast_simulation_time);
    let slow = advance_orbit(0.0, orbit, wall_dt);
    let fast = advance_orbit(0.0, orbit, wall_dt);

    assert_eq!(slow, fast);
    assert!((slow - orbit.to_radians() * wall_dt).abs() < 1e-12);
}

#[test]
fn alt_horizontal_arrows_decode_as_orbit_reset_keys() {
    assert_eq!(decode_escape_key(b"\x1b[1;3D"), Some(Key::AltLeft));
    assert_eq!(decode_escape_key(b"\x1b[1;3C"), Some(Key::AltRight));
    assert_eq!(decode_escape_key(b"\x1b[D"), Some(Key::Left));
    assert_eq!(decode_escape_key(b"\x1b[C"), Some(Key::Right));
}

#[test]
fn alt_speed_reset_works_without_shift_on_both_layouts() {
    for ch in ['<', '>', ',', '.', 'б', 'Б', 'ю', 'Ю'] {
        assert!(is_alt_speed_reset(ch), "Alt+{ch} should reset speed");
    }
    assert!(!is_alt_speed_reset('x'));
}
