//! Camera-registered, visible-only surfaces. With no depth map we keep an
//! explicit planar reference instead of inferring room boundaries from RGB.
use super::*;
use register::Match;
pub(super) struct Assembly {
    pub room: Mesh,
    pub placement: Option<(Vec3, f32)>,
}
pub(super) fn assemble(
    img: &RgbImage,
    field: Option<&Field>,
    obj: Option<&Mesh>,
    mask: Option<&GrayImage>,
    hit: Option<Match>,
    op: &Options,
    rep: &mut Value,
) -> Result<Assembly> {
    let (w, h) = img.dimensions();
    let ar = w as f32 / h as f32;
    let vertical = 2. * (op.fov.to_radians() * 0.5).tan() / ar.max(1.);
    let horizontal = vertical * ar;
    // Inverse depth is affine up to unknown shift and scale. Keep a bounded
    // depth ratio and never interpret this range as calibrated metres.
    let fit = match (field, op.sparse_depth.as_deref()) {
        (Some(f), Some(p)) => calibration::fit(f, p)?,
        _ => None,
    };
    if let Some(fit) = &fit {
        rep["alignment"] = json!({"method":"sparse_inverse_depth","support":fit.support,"median_relative_error":fit.median_error,
           "slope":fit.slope,"intercept":fit.intercept});
    } else if op.sparse_depth.is_some() {
        rep["notes"].as_array_mut().unwrap().push(json!(
            "Insufficient matching depth samples. The reference view keeps its own relative scale."
        ));
    }
    let depth = |x: f32, y: f32| {
        if let Some(f) = field {
            if let Some(cal) = &fit {
                // Limit extrapolation into textureless areas and toward infinity.
                let inv = cal.slope * f.at(x, y) + cal.intercept;
                let near = (cal.slope * f.high + cal.intercept).max(1e-4);
                return 1.0 / inv.clamp(near / 24., near * 2.);
            }
            let t = ((f.at(x, y) - f.low) / (f.high - f.low)).clamp(0., 1.15);
            4. / (1. + 4.1 * t)
        } else {
            3.
        }
    };
    let point = |x: f32, y: f32, z: f32| {
        Vec3::new((x - 0.5) * horizontal * z, (0.5 - y) * vertical * z, -z)
    };
    let proposal = hit.as_ref().map(|m| m.rect);
    let good = hit
        .as_ref()
        .is_some_and(|m| m.score >= 0.72 && m.margin >= 0.07);
    let mut texture = img.clone();
    let mut relative_scale = 1.;
    let mut anchor = None;
    if let (Some(subject), Some(mask)) = (obj, mask) {
        let [l, t, r, b] = volume::bounds(mask)?;
        let ratio = (b - t) as f32 / (r - l) as f32 * ar;
        let auto = good && op.place.is_none();
        let rect = if let Some([x, y]) = op.place {
            let dx = proposal
                .filter(|_| good)
                .map(|p| p[2] - p[0])
                .unwrap_or(0.10)
                * 0.5;
            Some([x - dx, y - dx * ratio, x + dx, y + dx * ratio])
        } else {
            proposal.filter(|_| good)
        };
        rep["match"] = json!({"proposal":proposal,"score":hit.as_ref().map(|m|m.score),"margin":hit.as_ref().map(|m|m.margin),"rect":rect,"automatic":auto,"accepted":rect.is_some()});
        if let Some([u, v, s, k]) = rect {
            let (x, y) = ((u + s) * 0.5, (k + v) * 0.5);
            let mut d = vec![];
            for j in -2..=2 {
                for i in -2..=2 {
                    d.push(depth(
                        x + (s - u) * i as f32 * 0.1,
                        y + (k - v) * j as f32 * 0.1,
                    ));
                }
            }
            d.sort_by(f32::total_cmp);
            let z = d[d.len() / 2];
            let span = (s - u) * horizontal * z;
            if let Some(mm) = op.width_mm {
                relative_scale = mm * 0.001 / span
            }
            let offset = subject
                .xyz
                .iter()
                .fold(f32::NEG_INFINITY, |a, v| a.max(-v.z));
            let center_z = (z - (offset + 0.02) * span).max(0.3 * z);
            let placed = point(x, y, center_z) * relative_scale;
            anchor = Some((placed, span * relative_scale));
            rep["position"] = json!(placed.to_array());
            rep["placed_width"] = json!(span * relative_scale);
            // Reconstruct only the occluded patch of a confident match. A user
            // placement over a new background must never erase visible content.
            if auto {
                let px0 = (u * w as f32).floor() as i32;
                let py0 = (v * h as f32).floor() as i32;
                let dx = ((s - u) * w as f32).round().max(1.) as i32;
                let dy = ((k - v) * h as f32).round().max(1.) as i32;
                let target = |x: i32, y: i32| {
                    if !(0..dx).contains(&x) || !(0..dy).contains(&y) {
                        return false;
                    }
                    mask.get_pixel(
                        l + (x as u32 * (r - l)) / dx as u32,
                        t + (y as u32 * (b - t)) / dy as u32,
                    )[0] >= 128
                };
                let mut cols = vec![None; dx as usize];
                let mut rows = vec![None; dy as usize];
                for yy in 0..dy {
                    for xx in 0..dx {
                        if target(xx, yy) {
                            let a = &mut cols[xx as usize];
                            let b = &mut rows[yy as usize];
                            let e = a.get_or_insert((yy, yy));
                            e.1 = yy;
                            let e = b.get_or_insert((xx, xx));
                            e.1 = xx;
                        }
                    }
                }
                for (yy, row) in rows.into_iter().enumerate() {
                    if let Some((a, b)) = row {
                        for xx in a..=b {
                            let x = px0 + xx;
                            let y = py0 + yy as i32;
                            if x < 0
                                || y < 0
                                || x >= w as i32
                                || y >= h as i32
                                || !target(xx, yy as i32)
                            {
                                continue;
                            }
                            let (mut p, mut q) = (
                                if xx - a < b - xx {
                                    px0 + a - 1
                                } else {
                                    px0 + b + 1
                                },
                                y,
                            );
                            if let Some((t, bt)) = cols[xx as usize] {
                                let c = if yy as i32 - t < bt - yy as i32 {
                                    py0 + t - 1
                                } else {
                                    py0 + bt + 1
                                };
                                if (c - y).abs() < (p - x).abs() {
                                    p = x;
                                    q = c
                                }
                            }
                            texture.put_pixel(
                                x as u32,
                                y as u32,
                                *img.get_pixel(
                                    p.clamp(0, w as i32 - 1) as u32,
                                    q.clamp(0, h as i32 - 1) as u32,
                                ),
                            );
                        }
                    }
                }
                rep["notes"].as_array_mut().unwrap().push(json!(
                    "Pixels hidden behind the matched object use neighbouring colours."
                ));
            }
        } else {
            rep["notes"].as_array_mut().unwrap().push(json!(
                "No unique match. Select a location before placing the object."
            ));
            rep["scale"] = json!("relative");
            rep["units"] = json!("relative");
        }
    }
    let mut mesh = Mesh {
        name: "Visible room",
        fabric: texture,
        double_sided: true,
        ..Default::default()
    };
    let longest = if field.is_some() { 384. } else { 8. };
    let nx = (longest * ar.min(1.)).round().max(2.) as u32;
    let ny = (longest / ar.max(1.)).round().max(2.) as u32;
    for j in 0..=ny {
        for i in 0..=nx {
            let x = i as f32 / nx as f32;
            let y = j as f32 / ny as f32;
            mesh.point(point(x, y, depth(x, y)) * relative_scale, [x, y]);
        }
    }
    for j in 0..ny {
        for i in 0..nx {
            let a = j * (nx + 1) + i;
            let b = a + 1;
            let c = a + nx + 1;
            let d = c + 1;
            let jump = |i: u32, j: u32| (mesh.xyz[i as usize].z - mesh.xyz[j as usize].z).abs();
            if jump(a, d) < jump(b, c) {
                mesh.idx.extend([a, c, d, a, d, b])
            } else {
                mesh.idx.extend([a, c, b, b, c, d])
            }
        }
    }
    rep["room"] = json!({"file":"room.glb","scene":"scene.glb","triangles":mesh.idx.len()/3,"size":[w,h],
        "type":if field.is_some(){"inferred_visible_surface"}else{"flat_reference"},
        "aspect":ar,"vfov":2.*(vertical/2.).atan().to_degrees(),"center_depth":relative_scale*depth(0.5,0.5),"relative_scale":relative_scale});
    rep["notes"]
        .as_array_mut()
        .unwrap()
        .push(json!(if field.is_some() {
            "Single-view depth is estimated. Unseen space and real distances are unknown."
        } else {
            "No depth input. The photo is a flat placement reference."
        }));
    Ok(Assembly {
        room: mesh,
        placement: anchor,
    })
}
