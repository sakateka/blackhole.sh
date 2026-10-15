//! Command-line options and user-facing scene controls.

use std::env;

use crate::terminal::{cell_pixels, term_size};

/// Default camera elevation above the disk plane, in degrees.
pub(crate) const CAM_TILT: f64 = 0.100;
/// Text renderers reduce a 2x4 ray block into one terminal cell.
pub(crate) const SUB_X: usize = 2;
pub(crate) const SUB_Y: usize = 4;
/// Default upper bound for rays cast per frame.
pub(crate) const RAY_BUDGET: usize = 200_000;

#[derive(PartialEq, Clone, Copy)]
pub(crate) enum Mode {
    Ascii,
    Braille,
    Sixel,
    Kitty,
}

#[derive(PartialEq, Clone, Copy, Debug)]
pub(crate) enum FunnelMode {
    /// The geometry currently used before the selectable profiles were added.
    Current,
    /// A mostly radial tidal stream: broad at the donor and gently twisted.
    Tidal,
    /// A high-angular-momentum stream that wraps more tightly around the hole.
    Spiral,
}

impl FunnelMode {
    pub(crate) fn parse(value: &str) -> Option<FunnelMode> {
        match value {
            "current" | "default" | "0" => Some(FunnelMode::Current),
            "tidal" | "tidal-stream" | "1" => Some(FunnelMode::Tidal),
            "spiral" | "spiral-funnel" | "2" => Some(FunnelMode::Spiral),
            _ => None,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            FunnelMode::Current => "current",
            FunnelMode::Tidal => "tidal",
            FunnelMode::Spiral => "spiral",
        }
    }
}

#[derive(PartialEq, Clone, Copy)]
pub(crate) enum Origin {
    Left,
    Right,
    Top,
    Bottom,
    Front,
    Back,
}

pub(crate) struct Opt {
    pub(crate) mode: Mode,
    /// Shape of the funnel created by --super-star.
    pub(crate) funnel: FunnelMode,
    pub(crate) fps: f64,
    pub(crate) zoom: f64,
    pub(crate) speed: f64,
    pub(crate) orbit: f64,
    /// Current camera azimuth in radians. Accumulated by the animation loop
    /// (not recomputed as orbit*t) so that changing the orbit rate mid-flight
    /// never jumps the view.
    pub(crate) azi: f64,
    pub(crate) tilt: f64,
    pub(crate) shift: f64,
    pub(crate) color: bool,
    pub(crate) cols: usize,
    pub(crate) rows: usize,
    /// emit target in device pixels (sixel/kitty) or character sub-pixels (rest)
    pub(crate) tpw: usize,
    pub(crate) tph: usize,
    /// upper bound on rays cast per frame
    pub(crate) rays: usize,
    /// worker limit; zero means automatic, one is a fully serial render path
    pub(crate) threads: usize,
    pub(crate) one_shot: Option<f64>,
    /// start with a star spiralling into the hole
    pub(crate) star: bool,
    /// start with a massive star, 3x the size of the hole
    pub(crate) big_star: bool,
    /// start with a superstar bleeding onto the hole over a very long time
    pub(crate) super_star: bool,
    /// which side of the screen the infalling star dives in from; None =
    /// a random side per star (the first star enters from the left)
    pub(crate) origin: Option<Origin>,
    /// initial star speed as a fraction of the local circular speed;
    /// negative runs the orbit backwards; None = the usual random draw
    pub(crate) star_speed: Option<f64>,
    pub(crate) ramp: Vec<char>,
}

pub(crate) fn num(args: &[String], i: &mut usize) -> f64 {
    *i += 1;
    args.get(*i)
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(f64::NAN)
}

/// The scene before any argument is read. `cols`/`rows` of zero mean "ask the
/// terminal", which `parse_opt` resolves once the overrides are known.
impl Default for Opt {
    fn default() -> Opt {
        Opt {
            mode: Mode::Ascii,
            funnel: FunnelMode::Current,
            fps: 30.0,
            zoom: 1.0,
            speed: 1.0,
            orbit: 0.0,
            azi: 0.0,
            tilt: CAM_TILT,
            shift: 0.0,
            color: true,
            cols: 0,
            rows: 0,
            tpw: 0,
            tph: 0,
            rays: RAY_BUDGET,
            threads: 0,
            one_shot: None,
            star: false,
            big_star: false,
            super_star: false,
            origin: None,
            star_speed: None,
            ramp: " .·:;+=*xX#%@█".chars().collect(),
        }
    }
}

pub(crate) fn parse_opt() -> Opt {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut o = Opt::default();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--star" => o.star = true,
            "--big-star" | "--big-start" => o.big_star = true,
            "--super-star" | "--superstar" => o.super_star = true,
            "--funnel" => {
                i += 1;
                match args.get(i).and_then(|v| FunnelMode::parse(v)) {
                    Some(funnel) => o.funnel = funnel,
                    None => {
                        eprintln!(
                            "unknown funnel: {:?} (use current|tidal|spiral)",
                            args.get(i)
                        );
                        std::process::exit(2);
                    }
                }
            }
            "-m" | "--mode" => {
                i += 1;
                match args.get(i).map(|v| v.as_str()) {
                    Some("ascii") | Some("text") => o.mode = Mode::Ascii,
                    Some("braille") | Some("bra") => o.mode = Mode::Braille,
                    Some("sixel") => o.mode = Mode::Sixel,
                    Some("kitty") => o.mode = Mode::Kitty,
                    other => {
                        eprintln!("unknown mode: {other:?} (use ascii|braille|sixel|kitty)");
                        std::process::exit(2);
                    }
                }
            }
            "--origin" => {
                i += 1;
                match args.get(i).map(|v| v.as_str()) {
                    Some("left") => o.origin = Some(Origin::Left),
                    Some("right") => o.origin = Some(Origin::Right),
                    Some("top") => o.origin = Some(Origin::Top),
                    Some("bottom") => o.origin = Some(Origin::Bottom),
                    Some("front") => o.origin = Some(Origin::Front),
                    Some("back") => o.origin = Some(Origin::Back),
                    other => {
                        eprintln!(
                            "unknown origin: {other:?} (use left|right|top|bottom|front|back)"
                        );
                        std::process::exit(2);
                    }
                }
            }
            "-h" | "--help" => {
                print!("{HELP}");
                std::process::exit(0);
            }
            "--fps" => o.fps = num(&args, &mut i).clamp(1.0, 240.0),
            "--zoom" => o.zoom = num(&args, &mut i).clamp(0.25, 6.0),
            "--speed" => o.speed = num(&args, &mut i),
            "--orbit" => o.orbit = num(&args, &mut i),
            "--tilt" => o.tilt = num(&args, &mut i),
            "--shift" => o.shift = num(&args, &mut i),
            "--star-speed" => {
                let v = num(&args, &mut i);
                o.star_speed = if v.is_nan() { None } else { Some(v) };
            }
            "--cols" => o.cols = num(&args, &mut i) as usize,
            "--rows" => o.rows = num(&args, &mut i) as usize,
            "--rays" => o.rays = num(&args, &mut i).clamp(40_000.0, 4_000_000.0) as usize,
            "--threads" => o.threads = num(&args, &mut i).clamp(0.0, 32.0) as usize,
            "--frame" => o.one_shot = Some(num(&args, &mut i)),
            "--no-color" | "--ascii-only" => o.color = false,
            _ => {
                eprintln!("unknown argument: {a}\n\n{HELP}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    if o.speed.is_nan() {
        o.speed = 1.0;
    }
    if o.orbit.is_nan() {
        o.orbit = 0.0;
    }
    if o.tilt.is_nan() {
        o.tilt = CAM_TILT;
    }
    if o.shift.is_nan() {
        o.shift = 0.0;
    }
    if o.rays == 0 {
        o.rays = RAY_BUDGET;
    }
    let (c, r) = term_size();
    if o.cols == 0 {
        o.cols = c;
    }
    if o.rows == 0 {
        o.rows = r;
    }
    o.cols = o.cols.clamp(20, 600);
    o.rows = o.rows.clamp(10, 300);
    // Graphics renderers use device pixels; text renderers reduce SUB_X x
    // SUB_Y rays per cell. Kitty scales the ray grid into its placement, so
    // render at that placement's aspect ratio, excluding the status row.
    let (cw, ch) = if matches!(o.mode, Mode::Sixel | Mode::Kitty) {
        cell_pixels()
    } else {
        (SUB_X, SUB_Y)
    };
    o.tpw = o.cols * cw;
    o.tph = if o.mode == Mode::Kitty {
        (o.rows - 1) * ch
    } else {
        o.rows * ch
    };
    o
}

pub(crate) const HELP: &str = "\
blackhole - a relativistic black hole for your terminal

USAGE: blackhole [OPTIONS]

MODES
  -m, --mode ascii|braille|sixel|kitty   renderer (default: ascii)
      ascii   one character per block, truecolour ANSI
      braille higher apparent resolution via braille dots
      sixel   real graphics; the image is rendered at device-pixel size
              (the cell size is asked from the terminal via CSI 16 t)
      kitty   full-colour graphics via the Kitty graphics protocol
              (requires a compatible terminal; reserves a row for status)

OPTIONS
      --fps <n>         frame rate (default: 30)
      --speed <n>       flow speed of the disk (default: 1)
      --zoom <n>        zoom, >1 is closer (default: 1)
      --orbit <deg/s>   slow camera orbit rate (default: 0)
      --tilt <deg>      camera elevation above the disk plane
      --shift <n>       move the picture up (+) / down (-), half-frame units
      --cols <n>        override terminal width
      --rows <n>        override terminal height
      --rays <n>        ray budget per frame (default 200000); lower = faster
                        and coarser, higher = sharper and slower
      --threads <n>     worker limit; 0 = automatic, 1 = fully single-threaded
      --frame <n>       render a single frame at time n/fps and exit
      --no-color        no ANSI colours (pure ASCII output, good for pipes)
      --star            add a star that gets swallowed by the hole
      --big-star        start with a massive star, 3x the size of the hole
      --super-star     start with a superstar: a giant parked dead-still in the
                        frame, pouring one long luminous funnel into the hole -
                        the frame never rotates, only the flow moves, and the
                        drain takes tens of minutes (s/S add normal stars)
      --funnel <shape>  superstar funnel: current|tidal|spiral (default: current)
                        tidal = diffuse sheared debris; spiral = stronger wrap
      --origin <side>   side the star dives in from: left|right|top|bottom|front|back
                        (default: random per star; the first star dives in from the left)
      --star-speed <n>  initial star speed as a fraction of the local circular
                        speed: 1 = circular orbit, 0 = dropped from rest,
                        negative = the orbit run backwards (default: random)

KEYS        q/Esc quit    +/- zoom    up/down tilt    left/right orbit rate
            Alt+left/right reset orbit    space pause
            < / > simulation speed slower/faster; Alt+< / > reset to 1x
            (same physical keys in any keyboard layout)
            s spawn star    S spawn big star    b spawn super star    x clear stars
";
