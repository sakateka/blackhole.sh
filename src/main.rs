//! blackhole - a relativistic black hole for the terminal
//!
//! Light is integrated along real null geodesics of the Schwarzschild metric.
//! In units of the Schwarzschild radius the spatial path of a photon obeys
//!
//!     d2x/dl2 = -3/2 * h2 * x / |x|^5,      h2 = |x x dx/dl|^2
//!
//! which is exact (it is the u'' + u = 3mu^2 orbit equation written in cartesian
//! form).  Everything the picture shows - the shadow, the photon ring, the arc
//! of the far side of the disk over the top of the hole - comes out of that one
//! line.  The thin disk is sampled where a ray crosses the equatorial plane;
//! on top of the geometry there is special-relativistic Doppler beaming and
//! gravitational redshift, both driven by the local Keplerian velocity.
//!
//! No external crates.

use std::io::Write;
use std::time::{Duration, Instant};

mod camera;
mod display;
mod glow;
mod math;
mod matter;
mod options;
mod render;
mod terminal;

use display::{draw_into, Screen, StatusLine, StatusMetrics, KITTY_DELETE_IMAGE};
use matter::{glow_list, Stars};
use options::{parse_opt, Mode};
use render::{render_frame, Frame, GeoCache};
use terminal::{
    advance_orbit, is_alt_speed_reset, poll_key, step_speed, Key, RawTerm, ORBIT_MAX, ORBIT_STEP,
    TILT_LIMIT, TILT_STEP,
};

// ---------------------------------------------------------------- main

fn main() {
    let mut o = parse_opt();
    let mut out = String::with_capacity(1 << 22);

    if let Some(n) = o.one_shot {
        let wall_t = n / o.fps;
        let t = wall_t * o.speed;
        let final_azi = advance_orbit(o.azi, o.orbit, wall_t);
        let mut f = Frame::default();
        let mut cache = GeoCache::new();
        cache.prime(&o);
        let mut stars = Stars::new();
        if o.super_star {
            stars.spawn_super(o.origin, o.azi, o.tilt, o.funnel);
            stars.advance(t);
        } else if o.big_star || o.star {
            stars.spawn(o.big_star, o.origin, o.azi, o.tilt, o.star_speed);
            stars.advance(t);
        }
        o.azi = final_azi;
        let glows = glow_list(&stars, o.azi);
        let render_start = Instant::now();
        render_frame(&o, t, &mut f, &mut cache, &glows);
        let render_ms = render_start.elapsed().as_secs_f64() * 1000.0;
        let mut scr = Screen::new();
        draw_into(
            &o,
            &f,
            &mut out,
            &mut scr,
            Some(StatusLine::single(t, false, o.fps, render_ms)),
        );
        println!("{out}");
        return;
    }

    let _raw = RawTerm::new();
    let mut so = std::io::stdout();
    print!("\x1b[?1049h\x1b[?25l\x1b[2J"); // alt screen, hide cursor, clear
    let _ = so.flush();

    let mut t = 0.0;
    let mut paused = false;
    let mut drawn = false; // a paused, up-to-date frame needs no work at all
    let mut scr = Screen::new();
    let mut f = Frame::default();
    let mut cache = GeoCache::new();
    cache.prime(&o);
    let mut stars = Stars::new();
    if o.super_star {
        stars.spawn_super(o.origin, o.azi, o.tilt, o.funnel);
    } else if o.big_star || o.star {
        stars.spawn(o.big_star, o.origin, o.azi, o.tilt, o.star_speed);
    }
    let mut last = Instant::now();
    // Measured frame rate of actually drawn frames, smoothed with an EMA so
    // the status readout does not flicker. While paused nothing is produced,
    // so the reading freezes; resuming re-arms it without counting the gap.
    let mut fps = 0.0f64;
    let mut last_draw: Option<Instant> = None;
    let mut status_metrics = StatusMetrics::new();
    loop {
        let step = last.elapsed().as_secs_f64();
        last = Instant::now();
        if !paused {
            t += step * o.speed;
            o.azi = advance_orbit(o.azi, o.orbit, step);
            stars.advance(step * o.speed);
        }
        if !paused || !drawn {
            let glows = glow_list(&stars, o.azi);
            let render_start = Instant::now();
            render_frame(&o, t, &mut f, &mut cache, &glows);
            let render_ms = render_start.elapsed().as_secs_f64() * 1000.0;
            let refresh_status = status_metrics.update(Instant::now(), fps, render_ms);
            let status = refresh_status.then(|| status_metrics.line(t, paused));
            out.clear();
            out.push_str("\x1b[H");
            draw_into(&o, &f, &mut out, &mut scr, status);
            let _ = so.write_all(out.as_bytes());
            let _ = so.flush();
            let now = Instant::now();
            if let Some(prev) = last_draw {
                let dt = now.duration_since(prev).as_secs_f64();
                if dt > 1e-9 {
                    fps += (1.0 / dt - fps) * 0.2;
                }
            }
            last_draw = Some(now);
            drawn = true;
        }

        // frame pacing: sleep the remaining budget in one call. Keys are
        // polled once per frame either way (see below), so coarse 1 ms
        // sleep-polling here bought nothing - it just burned several
        // milliseconds of CPU per frame waking up over and over.
        let budget = Duration::from_secs_f64(1.0 / o.fps);
        let left = budget.saturating_sub(last.elapsed());
        if !left.is_zero() {
            std::thread::sleep(left);
        }
        if let Some(k) = poll_key() {
            match k {
                Key::Esc | Key::Char('q') | Key::Char('c') => break,
                // Bind the physical comma/period keys too: shifted `<`/`>`
                // arrive as `,`/`.` when Alt is pressed without Shift. The
                // Cyrillic aliases cover the same physical keys on RU layout.
                Key::AltChar(ch) if is_alt_speed_reset(ch) => {
                    o.speed = 1.0;
                }
                Key::Char(' ') => {
                    paused = !paused;
                    last_draw = None;
                    status_metrics.rearm(Instant::now());
                    drawn = false;
                }
                Key::Char('+') | Key::Char('=') => {
                    o.zoom = (o.zoom * 1.15).clamp(0.25, 6.0);
                    drawn = false;
                }
                Key::Char('-') | Key::Char('_') => {
                    o.zoom = (o.zoom / 1.15).clamp(0.25, 6.0);
                    drawn = false;
                }
                // simulation speed: < slower, > faster. Terminals report
                // whatever the current layout puts on the key, so match the
                // unshifted latin , / . and the cyrillic letters living on
                // the same physical keys (б / ю, shifted Б / Ю) - neither
                // shift state nor layout changes the binding
                Key::Char('<') | Key::Char(',') | Key::Char('б') | Key::Char('Б') => {
                    o.speed = step_speed(o.speed, false);
                }
                Key::Char('>') | Key::Char('.') | Key::Char('ю') | Key::Char('Ю') => {
                    o.speed = step_speed(o.speed, true);
                }
                // tilt the camera over/under the disk plane; tilt is part of
                // the geometry cache key, so the next frame re-traces
                Key::Up => {
                    o.tilt = (o.tilt + TILT_STEP).min(TILT_LIMIT);
                    drawn = false;
                }
                Key::Down => {
                    o.tilt = (o.tilt - TILT_STEP).max(-TILT_LIMIT);
                    drawn = false;
                }
                // orbit rate: faster / slower (through zero into reverse).
                // The azimuth itself is accumulated state, so the view never
                // jumps when the rate changes. The rate is not part of the
                // geometry cache key (axial symmetry), so this costs nothing.
                Key::Right => {
                    o.orbit = (o.orbit + ORBIT_STEP).min(ORBIT_MAX);
                }
                Key::Left => {
                    o.orbit = (o.orbit - ORBIT_STEP).max(-ORBIT_MAX);
                }
                Key::AltLeft | Key::AltRight => {
                    o.orbit = 0.0;
                }
                // drop another star into the well / clear the ones in flight
                Key::Char('s') => {
                    stars.spawn(false, o.origin, o.azi, o.tilt, o.star_speed);
                    drawn = false;
                }
                Key::Char('S') => {
                    stars.spawn(true, o.origin, o.azi, o.tilt, o.star_speed);
                    drawn = false;
                }
                Key::Char('b') => {
                    stars.spawn_super(o.origin, o.azi, o.tilt, o.funnel);
                    drawn = false;
                }
                Key::Char('x') => {
                    stars.clear();
                    drawn = false;
                }
                _ => {}
            }
            if paused && !drawn {
                status_metrics.rearm(Instant::now());
            }
        }
    }
    if o.mode == Mode::Kitty {
        print!("{KITTY_DELETE_IMAGE}");
    }
    print!("\x1b[0m\x1b[0m\x1b[?25h\x1b[?1049l");
    let _ = so.flush();
}

#[cfg(test)]
mod tests;
