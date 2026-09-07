//! ASCII, Braille and Sixel encoders plus incremental terminal output.

use std::thread;

use crate::options::{Mode, Opt, SUB_X, SUB_Y};
use crate::render::{lum, worker_count, Frame};

/// Text cells are independent while they are being reduced from the ray
/// grid. Keep small terminal windows single-threaded: the scoped-thread setup
/// costs more than the handful of cells in those frames.
pub(crate) const TEXT_PAR_MIN_CELLS: usize = 8_192;

/// Fill a text-cell buffer in row-aligned disjoint slices. The callback only
/// reads the frame/options and writes its own slice, so the result remains in
/// row-major order without locks or a second frame-sized buffer. Keeping the
/// terminal diff/output stage outside this helper preserves the existing
/// single-owner `Screen` architecture.
pub(crate) fn fill_text_cells<F>(cells: &mut [Cell], cw: usize, ch: usize, nthreads: usize, fill: F)
where
    F: Fn(usize, &mut [Cell]) + Sync,
{
    if cells.is_empty() || cw == 0 || ch == 0 {
        return;
    }
    debug_assert_eq!(cells.len(), cw * ch);

    let nthreads = nthreads.min(ch);
    if nthreads < 2 || cells.len() < TEXT_PAR_MIN_CELLS {
        fill(0, cells);
        return;
    }

    let rows_per = ch.div_ceil(nthreads);
    thread::scope(|scope| {
        for (band_no, band) in cells.chunks_mut(rows_per * cw).enumerate() {
            let fill = &fill;
            let y0 = band_no * rows_per;
            scope.spawn(move || fill(y0, band));
        }
    });
}

pub(crate) fn push_u32(out: &mut String, mut v: u32) {
    if v == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 10];
    let mut n = 0;
    while v > 0 {
        buf[n] = b'0' + (v % 10) as u8;
        v /= 10;
        n += 1;
    }
    for i in (0..n).rev() {
        out.push(buf[i] as char);
    }
}

// -------------------------------------------------------- incremental UI
//
// The classic fast-terminal recipe (see e.g. Andrew Kelley's `tcout` demo):
// never hand the terminal a whole screen per frame. Keep the previous frame's
// cells, send only what changed, in runs, with a colour set only when it
// actually changes, and push it all with a single write(). A naive full
// repaint with SGR + reset per cell costs ~25 bytes per cell and makes the
// terminal, not the renderer, the bottleneck.

#[derive(Clone, PartialEq)]
pub(crate) struct Cell {
    pub(crate) ch: char,
    pub(crate) rgb: [u8; 3],
}

#[derive(Default)]
pub(crate) struct Screen {
    pub(crate) prev: Vec<Cell>,
    pub(crate) w: usize,
    pub(crate) h: usize,
}

impl Screen {
    pub(crate) fn new() -> Screen {
        Screen::default()
    }

    /// Append the shortest byte sequence that turns the screen from `prev`
    /// into `cells` (a `cw` x `chh` grid, row major). With `o.color` off no SGR
    /// is emitted at all and colours take no part in the diff.
    pub(crate) fn emit(
        &mut self,
        o: &Opt,
        cells: &[Cell],
        cw: usize,
        chh: usize,
        out: &mut String,
    ) {
        let full = cw != self.w || chh != self.h || cells.len() != self.prev.len();
        let mut cur: Option<[u8; 3]> = None; // colour the terminal is in now
        if full {
            for y in 0..chh {
                for x in 0..cw {
                    let c = &cells[y * cw + x];
                    set_colour(o, out, &mut cur, c.rgb);
                    out.push(c.ch);
                }
                if y + 1 < chh {
                    out.push_str("\r\n");
                }
            }
        } else {
            for y in 0..chh {
                let row = y * cw;
                let mut x = 0;
                while x < cw {
                    if cells[row + x] == self.prev[row + x] {
                        x += 1;
                        continue;
                    }
                    // changed run start: extend it over gaps of a few equal
                    // cells - re-addressing the cursor costs about as much as
                    // rewriting three cells
                    let mut end = x + 1;
                    let mut gap = 0;
                    let mut j = x + 1;
                    while j < cw {
                        if cells[row + j] != self.prev[row + j] {
                            end = j + 1;
                            gap = 0;
                        } else {
                            gap += 1;
                            if gap > 3 {
                                break;
                            }
                        }
                        j += 1;
                    }
                    out.push_str("\x1b[");
                    push_u32(out, (y + 1) as u32);
                    out.push(';');
                    push_u32(out, (x + 1) as u32);
                    out.push('H');
                    for c in &cells[row + x..row + end] {
                        set_colour(o, out, &mut cur, c.rgb);
                        out.push(c.ch);
                    }
                    x = end;
                }
            }
        }
        if o.color {
            out.push_str("\x1b[0m");
        }
        self.prev = cells.to_vec();
        self.w = cw;
        self.h = chh;
    }
}

pub(crate) fn set_colour(o: &Opt, out: &mut String, cur: &mut Option<[u8; 3]>, rgb: [u8; 3]) {
    if !o.color || *cur == Some(rgb) {
        return;
    }
    out.push_str("\x1b[38;2;");
    push_u32(out, rgb[0] as u32);
    out.push(';');
    push_u32(out, rgb[1] as u32);
    out.push(';');
    push_u32(out, rgb[2] as u32);
    out.push('m');
    *cur = Some(rgb);
}

/// Cell colour, quantised to 32 levels per channel: fewer SGR switches, and
/// tiny float wobble between frames no longer counts as a change.
pub(crate) fn cell_rgb(o: &Opt, c: &[f64]) -> [u8; 3] {
    if !o.color {
        return [0, 0, 0];
    }
    let q = |x: f64| (((x.max(0.0) * 31.0).round() as u8).min(31)) * 8;
    [q(c[0]), q(c[1]), q(c[2])]
}

pub(crate) fn draw_ascii(o: &Opt, f: &Frame, out: &mut String, scr: &mut Screen) {
    let ramp = &o.ramp;
    let cw = f.w / SUB_X;
    // Keep the terminal's last row for the unobtrusive status line.
    let ch = (f.h / SUB_Y).min(o.rows.saturating_sub(1));
    let mut cells = vec![
        Cell {
            ch: ' ',
            rgb: [0; 3],
        };
        cw * ch
    ];
    fill_text_cells(&mut cells, cw, ch, worker_count(o.threads), |y0, band| {
        for (row_no, row) in band.chunks_mut(cw).enumerate() {
            let cy = y0 + row_no;
            for (cx, cell) in row.iter_mut().enumerate() {
                let mut acc = [0.0; 3];
                for sy in 0..SUB_Y {
                    for sx in 0..SUB_X {
                        let p = f.px[(cy * SUB_Y + sy) * f.w + cx * SUB_X + sx];
                        acc[0] += p[0];
                        acc[1] += p[1];
                        acc[2] += p[2];
                    }
                }
                let n = (SUB_X * SUB_Y) as f64;
                let c = [acc[0] / n, acc[1] / n, acc[2] / n];
                let l = lum(&c);
                let idx = ((ramp.len() - 1) as f64 * l).round() as usize;
                *cell = Cell {
                    ch: ramp[idx],
                    rgb: cell_rgb(o, &c),
                };
            }
        }
    });
    scr.emit(o, &cells, cw, ch, out);
}

pub(crate) fn dot_bit(sx: usize, sy: usize) -> u8 {
    match (sx, sy) {
        (0, 0) => 0x01,
        (0, 1) => 0x02,
        (0, 2) => 0x04,
        (0, 3) => 0x40,
        (1, 0) => 0x08,
        (1, 1) => 0x10,
        (1, 2) => 0x20,
        _ => 0x80,
    }
}

pub(crate) fn draw_braille(o: &Opt, f: &Frame, out: &mut String, scr: &mut Screen) {
    let cw = f.w / SUB_X;
    // Keep the terminal's last row for the unobtrusive status line.
    let ch = (f.h / SUB_Y).min(o.rows.saturating_sub(1));
    let mut cells = vec![
        Cell {
            ch: ' ',
            rgb: [0; 3],
        };
        cw * ch
    ];
    fill_text_cells(&mut cells, cw, ch, worker_count(o.threads), |y0, band| {
        for (row_no, row) in band.chunks_mut(cw).enumerate() {
            let cy = y0 + row_no;
            for (cx, cell) in row.iter_mut().enumerate() {
                let mut acc = [0.0; 3];
                let mut lums = [0.0f64; 8];
                for sy in 0..SUB_Y {
                    for sx in 0..SUB_X {
                        let p = f.px[(cy * SUB_Y + sy) * f.w + cx * SUB_X + sx];
                        acc[0] += p[0];
                        acc[1] += p[1];
                        acc[2] += p[2];
                        lums[sy * SUB_X + sx] = lum(&p);
                    }
                }
                let n = (SUB_X * SUB_Y) as f64;
                let c = [acc[0] / n, acc[1] / n, acc[2] / n];
                let l = lum(&c);
                // punch the brightest sub-cells first: grey level -> number of dots
                let dots = (l * 8.0).round() as usize;
                let mut bits = 0u8;
                for _ in 0..dots.min(8) {
                    let mut best = 0usize;
                    for k in 0..8 {
                        if lums[k] > lums[best] {
                            best = k;
                        }
                    }
                    lums[best] = -1.0;
                    bits |= dot_bit(best % SUB_X, best / SUB_X);
                }
                // faint stars still get a single dot
                if bits == 0 && l > 0.03 {
                    bits = dot_bit(0, 0);
                }
                let ch4 = char::from_u32(0x2800 + bits as u32).unwrap_or(' ');
                *cell = Cell {
                    ch: ch4,
                    rgb: cell_rgb(o, &c),
                };
            }
        }
    });
    scr.emit(o, &cells, cw, ch, out);
}

/// Draw a quiet one-line status bar in the last terminal row. It deliberately
/// has no background or inverse attribute, and uses a dim neutral grey so it
/// does not compete with the scene. The measured frame rate leads the line
/// in a lighter grey - the one number that changes every frame deserves the
/// one bit of emphasis the bar has. `render_ms` is the CPU time spent in
/// `render_frame`, excluding frame-pacing sleep and terminal output.
#[derive(Clone, Copy)]
pub(crate) struct StatusLine {
    pub(crate) t: f64,
    pub(crate) paused: bool,
    pub(crate) fps: f64,
    pub(crate) render_ms: f64,
}

/// Format a status number into an exact-width slot. Normal Rust formatting
/// treats `width` as a minimum, which lets a field push everything after it
/// sideways when it gains a digit. An out-of-range value gets an equally
/// wide overflow marker instead, preserving the status layout.
fn fixed_number(value: f64, width: usize, precision: usize, sign: bool) -> String {
    let number = if sign {
        format!("{value:+.precision$}")
    } else {
        format!("{value:.precision$}")
    };
    if number.len() > width {
        return "#".repeat(width);
    }
    format!("{number:>width$}")
}

#[cfg(test)]
mod status_tests {
    use super::fixed_number;

    #[test]
    fn status_numbers_keep_their_exact_slot_width() {
        assert_eq!(fixed_number(9.9, 5, 1, false), "  9.9");
        assert_eq!(fixed_number(100.0, 5, 1, false), "100.0");
        assert_eq!(fixed_number(-8.0, 6, 1, true), "  -8.0");
        assert_eq!(fixed_number(8.0, 6, 1, true), "  +8.0");
        assert_eq!(fixed_number(1_000.0, 5, 1, false), "#####");
    }
}

pub(crate) fn draw_status(o: &Opt, out: &mut String, status: StatusLine) {
    let state = if status.paused {
        " | paused"
    } else {
        "         "
    };
    let fps = fixed_number(status.fps, 5, 1, false);
    let render_ms = fixed_number(status.render_ms, 8, 2, false);
    let speed = fixed_number(o.speed, 7, 2, false);
    let zoom = fixed_number(o.zoom, 4, 2, false);
    let tilt = fixed_number(o.tilt, 6, 1, true);
    let orbit = fixed_number(o.orbit, 6, 1, true);
    let time = fixed_number(status.t, 10, 1, false);
    let head = format!(" fps:{fps} render:{render_ms}ms");
    let text = format!(
        " | funnel:{} | speed:{speed}x | zoom:{zoom} | tilt:{tilt}° | orbit:{orbit}°/s{state} | t:{time}",
        o.funnel.name(),
    );
    let width = o.cols.max(1);
    let head_vis: String = head.chars().take(width).collect();
    let tail_vis: String = text
        .chars()
        .take(width - head_vis.chars().count())
        .collect();
    out.push_str("\x1b[");
    push_u32(out, o.rows.max(1) as u32);
    out.push_str(";1H");
    if o.color {
        out.push_str("\x1b[38;2;168;168;168m");
    }
    out.push_str(&head_vis);
    if o.color {
        out.push_str("\x1b[38;2;72;72;72m");
    }
    out.push_str(&tail_vis);
    for _ in head_vis.chars().count() + tail_vis.chars().count()..width {
        out.push(' ');
    }
    if o.color {
        out.push_str("\x1b[0m");
    }
}

/// Sixel sky cutoff: pixels dimmer than this are dropped outright. The faint
/// specks it removes are near-invisible but each one costs a colour strip and
/// broken run-length compression in every band it touches.
pub(crate) const SIXEL_SKY_CUT: f64 = 0.17;

pub(crate) fn draw_sixel(o: &Opt, f: &Frame, out: &mut String, status: StatusLine) {
    // Sixel paints device pixels, so map the ray grid up to the target size
    // (nearest neighbour) instead of drawing the picture a fifth of the
    // window wide. Reserve the last terminal row for the status line.
    let tw = o.tpw;
    let cell_h = (o.tph / o.rows.max(1)).max(1);
    let th = o.tph.saturating_sub(cell_h).max(6);
    let mut col: Vec<usize> = vec![0; tw];
    (0..tw).for_each(|x| {
        col[x] = x * f.w / tw.max(1);
    });

    // Quantise every source pixel to its cube register once (255 = dropped =
    // sky). Two kinds of sky detail are pure waste and get cut here:
    //  - pixels that land in the black register anyway (level 0 in every
    //    channel) - they would paint black over the black underlay;
    //  - anything dimmer than SIXEL_SKY_CUT: specks that are barely visible
    //    yet each one opens a colour strip and shreds the RLE runs of the
    //    whole band.
    let mut idx_map = vec![255u8; f.w * f.h];
    for (p, q) in f.px.iter().zip(idx_map.iter_mut()) {
        if lum(p) >= SIXEL_SKY_CUT {
            let i = pixel_index(p);
            if i != 0 {
                *q = i as u8;
            }
        }
    }

    // register 0 = black, registers 16..231 = a 6x6x6 colour cube.
    //
    // Registers use the RGB form `#idx;2;r;g;b` with components in per cent
    // (0..=100).  The colourspace selector `2;` is mandatory: a bare
    // `#idx;r;g;b` makes a strict parser read r as the colourspace and throw the
    // whole image away, and components above 100 are rejected just as loudly.
    let mut used = [false; 216];
    for &q in &idx_map {
        if q != 255 {
            used[q as usize] = true;
        }
    }
    out.push_str("\x1bPq#0;2;0;0;0");
    for b in 0..6usize {
        for g in 0..6usize {
            for r in 0..6usize {
                if !used[36 * r + 6 * g + b] {
                    continue;
                }
                let idx = 16 + 36 * r + 6 * g + b;
                out.push('#');
                push_u32(out, idx as u32);
                out.push_str(";2");
                for c in [r, g, b] {
                    out.push(';');
                    push_u32(out, (c * 20) as u32);
                }
            }
        }
    }

    let bands = th.div_ceil(6);
    let mut row: Vec<u8> = vec![0; tw];
    // one reusable strip buffer per cube colour + the list of colours in use:
    // building a map per band (and allocating a mask per strip) costs more
    // than the encoding itself
    let mut strips: Vec<Vec<u8>> = (0..216).map(|_| Vec::new()).collect();
    let mut seen = [false; 216];
    let mut used_cols: Vec<usize> = Vec::new();
    for band in 0..bands {
        for &c in &used_cols {
            seen[c] = false;
        }
        used_cols.clear();
        for sy in 0..6usize {
            let ty = band * 6 + sy;
            if ty >= th {
                break;
            }
            let y = ty * f.h / th.max(1);
            let srow = &idx_map[y * f.w..(y + 1) * f.w];
            for x in 0..tw {
                let q = srow[col[x]];
                if q == 255 {
                    continue;
                }
                let idx = q as usize;
                if !seen[idx] {
                    seen[idx] = true;
                    used_cols.push(idx);
                    strips[idx].clear();
                    strips[idx].resize(tw, 0);
                }
                strips[idx][x] |= 1 << sy;
            }
        }
        // opaque black background first so nothing of the previous frame leaks
        row.fill(0x3f);
        out.push_str("#0");
        write_row(out, &row);
        out.push('$');
        for idx in used_cols.iter() {
            out.push('#');
            push_u32(out, (16 + idx) as u32);
            write_row(out, &strips[*idx]);
            // `$` rewinds to the left edge of the band: without it the next
            // colour strip would be drawn to the right of this one.
            out.push('$');
        }
        if band + 1 < bands {
            // `-` is the raster advance: next band, left margin.
            out.push('-');
        }
    }
    out.push_str("\x1b\\");
    draw_status(o, out, status);
}

/// 216-cube index of a colour (0..215)
pub(crate) fn pixel_index(p: &[f64; 3]) -> usize {
    let q = |x: f64| ((x * 5.0).round() as usize).clamp(0, 5);
    36 * q(p[0]) + 6 * q(p[1]) + q(p[2])
}

/// Emit one colour row of a sixel band. Runs longer than one pixel are
/// compressed with the `!` repeat introducer - a bare digit after a register
/// number or after data is not a count, it is a parameter and gets swallowed.
/// Transparent runs (all bits clear, `?`) must still be written out: dropping
/// them would slide everything after them to the left.
pub(crate) fn write_row(out: &mut String, row: &[u8]) {
    let mut x = 0;
    while x < row.len() {
        let v = row[x];
        let mut n = 1;
        while x + n < row.len() && row[x + n] == v {
            n += 1;
        }
        if n > 1 {
            out.push('!');
            push_u32(out, n as u32);
        }
        out.push((0x3f + v) as char);
        x += n;
    }
}

pub(crate) fn draw_into(
    o: &Opt,
    f: &Frame,
    out: &mut String,
    scr: &mut Screen,
    status: StatusLine,
) {
    match o.mode {
        Mode::Ascii => {
            draw_ascii(o, f, out, scr);
            draw_status(o, out, status);
        }
        Mode::Braille => {
            draw_braille(o, f, out, scr);
            draw_status(o, out, status);
        }
        Mode::Sixel => draw_sixel(o, f, out, status),
    }
}
