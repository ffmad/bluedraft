//! Optional rest-pose evidence only. Never replace an artist's colour stream.
//! UV convention is glTF top-left. Ambiguous transforms / budgets abstain.
use super::*;
use gltf::texture::WrappingMode;
use image::{ImageReader, RgbaImage};
use std::io::Cursor;
#[derive(Default)]
pub(super) struct Palette {
    maps: HashMap<usize, Option<RgbaImage>>,
    bytes: usize,
}
fn address(u: f32, edge: WrappingMode, n: u32) -> u32 {
    let p = match edge {
        WrappingMode::ClampToEdge => u.clamp(0., 1.),
        WrappingMode::Repeat => u.rem_euclid(1.),
        WrappingMode::MirroredRepeat => 1. - (u.rem_euclid(2.) - 1.).abs(),
    };
    ((p * n as f32) as u32).min(n - 1)
}
impl Palette {
    fn load(&mut self, src: gltf::Image<'_>, bin: &[u8]) -> Option<RgbaImage> {
        use base64::Engine;
        let tmp;
        let raw = match src.source() {
            gltf::image::Source::View { view, .. } => {
                if view.buffer().index() != 0 {
                    return None;
                }
                bin.get(view.offset()..view.offset().checked_add(view.length())?)?
            }
            gltf::image::Source::Uri { uri, .. } => {
                let (kind, body) = uri.split_once(',')?;
                if !kind.starts_with("data:image/")
                    || !kind.ends_with(";base64")
                    || body.len() > 16 << 20
                {
                    return None;
                }
                tmp = base64::engine::general_purpose::STANDARD
                    .decode(body)
                    .ok()?;
                &tmp
            }
        };
        if raw.len() > 16 << 20 {
            return None;
        }
        let reader = || {
            ImageReader::new(Cursor::new(raw))
                .with_guessed_format()
                .ok()
        };
        let (w, h) = reader()?.into_dimensions().ok()?;
        if w == 0 || h == 0 || w > 4096 || h > 4096 {
            return None;
        }
        let bytes = w as usize * h as usize * 4;
        if self.bytes + bytes > 64 << 20 {
            return None;
        }
        self.bytes += bytes;
        let mut dec = reader()?;
        let mut lim = image::Limits::default();
        lim.max_image_width = Some(4096);
        lim.max_image_height = Some(4096);
        lim.max_alloc = Some(128 << 20);
        dec.limits(lim);
        Some(dec.decode().ok()?.into_rgba8())
    }
    pub(super) fn sample(
        &mut self,
        p: &gltf::Primitive<'_>,
        bin: &[u8],
        doc: &Value,
    ) -> Option<Vec<[f32; 3]>> {
        let mat = p.material();
        let pbr = mat.pbr_metallic_roughness();
        let info = pbr.base_color_texture()?;
        if !doc["materials"][mat.index()?]["pbrMetallicRoughness"]["baseColorTexture"]["extensions"]
            .is_null()
        {
            return None;
        }
        let sampler = info.texture().sampler();
        let src = info.texture().source();
        let key = src.index();
        if !self.maps.contains_key(&key) {
            let m = self.load(src, bin);
            self.maps.insert(key, m);
        }
        let im = self.maps.get(&key)?.as_ref()?;
        let uv = p
            .reader(|b| (b.index() == 0).then_some(bin))
            .read_tex_coords(info.tex_coord())?
            .into_f32();
        let factor = pbr.base_color_factor();
        let linear = |p: u8| {
            let x = p as f32 / 255.;
            if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            }
        };
        uv.map(|[u, v]| {
            if !(u.is_finite() && v.is_finite()) {
                return None;
            }
            let tex = im
                .get_pixel(
                    address(u, sampler.wrap_s(), im.width()),
                    address(v, sampler.wrap_t(), im.height()),
                )
                .0;
            if tex[3] < 128 && mat.alpha_mode() != gltf::material::AlphaMode::Opaque {
                return None;
            }
            Some(std::array::from_fn(|i| linear(tex[i]) * factor[i]))
        })
        .collect()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn uv_wrap_respects_sampler() {
        use WrappingMode::*;
        assert_eq!(address(-0.25, Repeat, 4), 3);
        assert_eq!(address(-0.25, MirroredRepeat, 4), 1);
        assert_eq!(address(1., ClampToEdge, 4), 3);
    }
}
