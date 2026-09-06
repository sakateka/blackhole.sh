//! Camera basis and screen-ray construction.

use crate::math::V3;

const CAM_D: f64 = 18.0;
pub(crate) const VIEW: f64 = 0.30;

#[derive(Copy, Clone)]
pub(crate) struct Camera {
    pub(crate) p: V3,
    pub(crate) f: V3,
    pub(crate) r: V3,
    pub(crate) u: V3,
}

impl Camera {
    /// Camera on a circle around the hole, slightly above the disk plane,
    /// always looking at the hole. `orbit` turns slowly with time.
    pub(crate) fn new(orbit: f64, tilt: f64) -> Camera {
        let st = tilt.sin();
        let ct = tilt.cos();
        let p = V3::new(ct * orbit.cos(), st, ct * orbit.sin()) * CAM_D;
        let f = (p * -1.0).norm();
        let up = V3::new(0.0, 1.0, 0.0);
        let r = f.cross(up).norm();
        let u = r.cross(f);
        Camera { p, f, r, u }
    }

    /// Screen-space ray through pixel `(x, y)`.
    pub(crate) fn ray(
        &self,
        x: usize,
        y: usize,
        width: usize,
        height: usize,
        zoom: f64,
        shift: f64,
    ) -> V3 {
        let nx = ((x as f64 + 0.5) / width as f64 - 0.5) * 2.0;
        let ny = (0.5 - (y as f64 + 0.5) / height as f64) * 2.0 + shift;
        let aspect = width as f64 / height as f64;
        let scale = VIEW / zoom;
        (self.f + self.r * (nx * scale * aspect) + self.u * (ny * scale)).norm()
    }
}
