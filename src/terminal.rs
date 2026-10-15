//! Terminal capability queries, raw-mode lifetime and keyboard decoding.

use std::env;
use std::io::{Read, Write};
use std::process::Command;
use std::thread;
use std::time::Duration;

/// Size of one character cell in device pixels, asked from the terminal with
/// XTWINOPS `CSI 16 t` (reply `CSI 6 ; height ; width t`). Used by graphics modes.
/// A terminal that does not answer gets the usual 10x20 guess.
pub(crate) fn cell_pixels() -> (usize, usize) {
    use std::io::IsTerminal;
    if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
        return (10, 20);
    }
    let _ = Command::new("stty")
        .args(["raw", "-echo", "min", "0", "time", "1"])
        .status();
    let mut so = std::io::stdout();
    let _ = so.write_all(b"\x1b[16t");
    let _ = so.flush();
    let mut got = Vec::new();
    let mut buf = [0u8; 32];
    for _ in 0..3 {
        // `time 1` above makes each read give up after 100 ms
        match std::io::stdin().read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(k) => {
                got.extend_from_slice(&buf[..k]);
                if got.ends_with(b"t") {
                    break;
                }
            }
        }
    }
    let _ = Command::new("stty").args(["sane"]).status();
    let s = String::from_utf8_lossy(&got);
    let body = s.trim_start_matches('\x1b').trim_start_matches('[');
    let body = body.trim_end_matches('t');
    let mut it = body.split(';');
    if it.next() == Some("6") {
        if let (Some(h), Some(w)) = (it.next(), it.next()) {
            if let (Ok(h), Ok(w)) = (h.parse::<usize>(), w.parse::<usize>()) {
                if h > 0 && w > 0 {
                    return (w, h);
                }
            }
        }
    }
    (10, 20)
}

pub(crate) fn term_size() -> (usize, usize) {
    // ask the tty first (works when stdin is a terminal)
    if let Ok(out) = Command::new("stty")
        .arg("size")
        .stdin(std::process::Stdio::inherit())
        .stderr(std::process::Stdio::null())
        .output()
    {
        if let Some((c, r)) = parse_size(&String::from_utf8_lossy(&out.stdout)) {
            return (c, r);
        }
    }
    if let Ok(out) = Command::new("stty")
        .args(["-F", "/dev/tty", "size"])
        .output()
    {
        if let Some((c, r)) = parse_size(&String::from_utf8_lossy(&out.stdout)) {
            return (c, r);
        }
    }
    if let (Some(c), Some(r)) = (
        env::var("COLUMNS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok()),
        env::var("LINES").ok().and_then(|v| v.parse::<usize>().ok()),
    ) {
        if c > 0 && r > 0 {
            return (c, r);
        }
    }
    (100, 32)
}

pub(crate) fn parse_size(s: &str) -> Option<(usize, usize)> {
    let mut it = s.split_whitespace();
    let r = it.next()?.parse::<usize>().ok()?;
    let c = it.next()?.parse::<usize>().ok()?;
    if r > 0 && c > 0 {
        Some((c, r))
    } else {
        None
    }
}

pub(crate) struct RawTerm;

impl RawTerm {
    pub(crate) fn new() -> RawTerm {
        let _ = Command::new("stty")
            .args(["raw", "-echo", "min", "0", "time", "0"])
            .status();
        RawTerm
    }
}

impl Drop for RawTerm {
    fn drop(&mut self) {
        let _ = Command::new("stty").args(["sane"]).status();
    }
}

/// A keypress, with arrow escape sequences told apart from a plain Esc.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Key {
    Char(char),
    /// A character prefixed by ESC, as sent by terminals for Alt+key.
    AltChar(char),
    Esc,
    Up,
    Down,
    Left,
    Right,
    AltUp,
    AltDown,
    AltLeft,
    AltRight,
}

/// Camera tilt step per arrow press, in degrees (terminals auto-repeat held
/// keys, so this is also the slew rate: ~1 deg per press at ~25 cps).
pub(crate) const TILT_STEP: f64 = 1.0;
/// Stay away from exactly +-90 deg: there the camera basis degenerates
/// (forward becomes parallel to the world-up axis).
pub(crate) const TILT_LIMIT: f64 = 80.0;

/// Orbit rate step per arrow press, in degrees per second (held keys
/// auto-repeat, so this is also how fast the rate itself slews). Alt+left or
/// Alt+right resets the rate to zero.
pub(crate) const ORBIT_STEP: f64 = 1.0;
pub(crate) const ORBIT_MAX: f64 = 90.0;

/// Simulation-speed multiplier per < / > press and the range it is clamped
/// to (held keys auto-repeat here too, exactly like the zoom and tilt keys).
pub(crate) const SPEED_STEP: f64 = 1.15;
pub(crate) const SPEED_MIN: f64 = 1.0 / 64.0;
pub(crate) const SPEED_MAX: f64 = 128.0;

/// One press of the speed keys: multiplicative like the zoom keys, clamped
/// to the range above, and preserving the direction of a negative
/// `--speed -n` (time running backwards) instead of flipping it.
pub(crate) fn step_speed(speed: f64, up: bool) -> f64 {
    let s = if up {
        (speed.abs() * SPEED_STEP).min(SPEED_MAX)
    } else {
        (speed.abs() / SPEED_STEP).max(SPEED_MIN)
    };
    if speed < 0.0 {
        -s
    } else {
        s
    }
}

/// Advance the camera by wall-clock time. Unlike the disk and infalling
/// matter, the camera orbit is a presentation control and must not be scaled
/// by the simulation-speed multiplier.
#[inline]
pub(crate) fn advance_orbit(azi: f64, orbit: f64, wall_dt: f64) -> f64 {
    azi + orbit.to_radians() * wall_dt
}

/// The first UTF-8 character of a keypress, or the raw byte as a fallback
/// for anything that is not valid UTF-8. A terminal in a non-Latin layout
/// sends multi-byte characters for the very physical keys whose ASCII a
/// Latin layout would produce, so decoding properly (instead of taking the
/// first byte) is what lets a binding follow the key, not the layout.
pub(crate) fn first_char(b: &[u8]) -> char {
    std::str::from_utf8(b)
        .ok()
        .and_then(|s| s.chars().next())
        .unwrap_or_else(|| b[0] as char)
}

#[inline]
pub(crate) fn is_alt_speed_reset(ch: char) -> bool {
    matches!(ch, '<' | '>' | ',' | '.' | 'б' | 'Б' | 'ю' | 'Ю')
}

pub(crate) fn arrow_key(c: u8, alt: bool) -> Option<Key> {
    match (c, alt) {
        (b'A', false) => Some(Key::Up),
        (b'B', false) => Some(Key::Down),
        (b'C', false) => Some(Key::Right),
        (b'D', false) => Some(Key::Left),
        (b'A', true) => Some(Key::AltUp),
        (b'B', true) => Some(Key::AltDown),
        (b'C', true) => Some(Key::AltRight),
        (b'D', true) => Some(Key::AltLeft),
        _ => None,
    }
}

/// Decode the common xterm cursor-key encodings. Alt+arrow is normally sent
/// as CSI `1;3A` through `1;3D`, while an unmodified arrow is `CSI A` through
/// `CSI D` (or the equivalent application-cursor `SS3` sequence).
pub(crate) fn decode_escape_key(b: &[u8]) -> Option<Key> {
    if b.len() < 2 {
        return None;
    }
    if b[1] != b'[' && b[1] != b'O' {
        return Some(Key::AltChar(first_char(&b[1..])));
    }
    if b.len() >= 3 {
        if let Some(key) = arrow_key(b[2], false) {
            return Some(key);
        }
    }
    if b[1] == b'[' && b.len() >= 6 && &b[2..5] == b"1;3" {
        return arrow_key(b[5], true);
    }
    None
}

/// Poll stdin for one key. Arrow keys arrive as 3-byte bursts (`ESC [ A`, or
/// `ESC O A` in application cursor mode); a lone ESC is either the Esc key
/// or a burst that came in fragmented, so give the terminal a few
/// milliseconds to finish it before deciding.
pub(crate) fn poll_key() -> Option<Key> {
    let mut b = [0u8; 8];
    let mut n = match std::io::stdin().read(&mut b) {
        Ok(0) | Err(_) => return None,
        Ok(n) => n,
    };
    if b[0] != 0x1b {
        return Some(Key::Char(first_char(&b[..n])));
    }

    // An escape sequence can be split across reads. Give it a few
    // milliseconds to arrive in full, which also keeps a lone Escape key
    // distinct from Alt and from a cursor-key sequence.
    for _ in 0..8 {
        if let Some(key) = decode_escape_key(&b[..n]) {
            return Some(key);
        }
        if n == b.len() {
            break;
        }
        thread::sleep(Duration::from_millis(1));
        n += std::io::stdin().read(&mut b[n..]).unwrap_or(0);
    }
    if n == 1 {
        Some(Key::Esc)
    } else {
        decode_escape_key(&b[..n])
    }
}
