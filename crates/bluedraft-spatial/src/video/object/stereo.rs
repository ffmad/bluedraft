//! Local calibrated multi-view stereo for object fusion.
//!
//! Uses multi-view aggregated inverse-depth plane sweeping over tight-baseline
//! calibrated sources, bounded PatchMatch spatial propagation, and pixel-level
//! photometric + detail + cross-view geometric verification. Every delivered
//! depth must have real local texture and pass multi-view photometric checks at
//! its own pixel. Repetitions and reflections can still create false matches.

use super::{Region, Sample};
use glam::{DMat3, DVec3, Mat3, Vec2, Vec3};
use image::{GrayImage, RgbImage};

pub(super) fn estimate(
    samples: &[&Sample],
    all: &[Sample],
    bounds: &Region,
) -> Vec<Option<Vec<f32>>> {
    estimate_inner(samples, all, bounds, true)
}

fn estimate_inner(
    samples: &[&Sample],
    all: &[Sample],
    bounds: &Region,
    allow_gpu: bool,
) -> Vec<Option<Vec<f32>>> {
    let prof = std::env::var_os("BD_PROFILE_GPU").is_some();
    let t_total = std::time::Instant::now();
    let mut out = vec![None; samples.len()];
    if samples.is_empty() || all.len() < 3 || !(bounds.radius > 0. && bounds.radius.is_finite()) {
        return out;
    }

    // Track which frame indices belong to the refined `samples` set.
    // Non-selected frames in `all` may retain stale/unlocalized masks (e.g. after
    // reacquire/anchor/feedback), so we validate source masks before letting them
    // veto photometric evidence.
    let mut refined_ids: Vec<usize> = samples.iter().map(|s| s.i).collect();
    refined_ids.sort_unstable();

    // Pre-plan neighbors first so we only compute 2-byte chroma buffers for frames
    // actually referenced as targets or stereo neighbors (and build them in parallel).
    let planned: Vec<Option<Vec<&Sample>>> = samples
        .iter()
        .map(|&target| neighbors(target, all, bounds, &refined_ids))
        .collect();
    let mut needed = vec![false; all.len()];
    let mut any_work = false;
    for (target, sources_opt) in samples.iter().zip(&planned) {
        let Some(sources) = sources_opt else {
            continue;
        };
        any_work = true;
        if let Some(pos) = all.iter().position(|s| s.i == target.i) {
            needed[pos] = true;
        }
        for s in sources {
            if let Some(pos) = all.iter().position(|a| a.i == s.i) {
                needed[pos] = true;
            }
        }
    }
    if !any_work {
        return out;
    }

    let threads = super::super::workers(8);
    let mut chroma_all: Vec<Vec<[i8; 2]>> = vec![Vec::new(); all.len()];
    let needed_positions: Vec<usize> = needed
        .iter()
        .enumerate()
        .filter_map(|(pos, &yes)| yes.then_some(pos))
        .collect();
    if threads > 1 && needed_positions.len() >= 4 {
        let chunk = needed_positions.len().div_ceil(threads);
        let built: Vec<(usize, Vec<[i8; 2]>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = needed_positions
                .chunks(chunk)
                .map(|batch| {
                    scope.spawn(move || {
                        batch
                            .iter()
                            .map(|&pos| (pos, build_chroma(&all[pos].fr.gray, Some(&all[pos].fr.rgb))))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        for (pos, ch) in built {
            chroma_all[pos] = ch;
        }
    } else {
        for &pos in &needed_positions {
            chroma_all[pos] = build_chroma(&all[pos].fr.gray, Some(&all[pos].fr.rgb));
        }
    }

    let find_chroma_pos = |frame_idx: usize| -> Option<usize> {
        all.iter().position(|s| s.i == frame_idx)
    };

    // Build target images and warps once (parallel across threads).
    struct PreparedTarget<'a> {
        sample_idx: usize,
        target_frame_i: usize,
        ref_img: Image<'a>,
        warps: Vec<(usize, bool, Warp<'a>)>, // (frame_i, masked, warp)
        d: f32,
        near: f32,
        far: f32,
        stride: usize,
        nx: usize,
        ny: usize,
        i_lo: usize,
        i_hi: usize,
        j_lo: usize,
        j_hi: usize,
    }

    let radius = bounds.radius as f32;
    let build_one = |sample_idx: usize| {
        let target = samples[sample_idx];
        let sources = planned[sample_idx].as_deref()?;
        let inv = inverse_projection(target.projection)?;
        let origin = target.eye;
        let d = target.project(bounds.center).1 as f32;
        if !(d > 0. && radius > 0.) {
            return None;
        }
        let ref_ch = find_chroma_pos(target.i)
            .map(|pos| chroma_all[pos].as_slice())
            .filter(|c| !c.is_empty());
        let ref_img = Image::new_chroma(&target.fr.gray, ref_ch, target.mask);
        let (w, h) = (ref_img.width, ref_img.height);
        if w <= 2 * SIDE
            || h <= 2 * SIDE
            || ref_img.bbox[0] >= ref_img.bbox[2]
            || ref_img.bbox[1] >= ref_img.bbox[3]
        {
            return None;
        }
        let warps: Vec<(usize, bool, Warp<'_>)> = sources
            .iter()
            .map(|&s| {
                let b = axes(s.projection);
                let is_refined = refined_ids.binary_search(&s.i).is_ok();
                let use_mask = is_refined && mask_agrees(target, s, d);
                let ch = find_chroma_pos(s.i)
                    .map(|pos| chroma_all[pos].as_slice())
                    .filter(|c| !c.is_empty());
                let image = if use_mask {
                    Image::new_chroma(&s.fr.gray, ch, s.mask)
                } else {
                    Image::unmasked_chroma(&s.fr.gray, ch)
                };
                (
                    s.i,
                    use_mask,
                    Warp {
                        image,
                        h: (b * inv).as_mat3(),
                        t: (b * (origin - s.eye)).as_vec3(),
                    },
                )
            })
            .collect();
        if !(2..=6).contains(&warps.len()) {
            return None;
        }
        let near = (d - 1.15 * radius).max(d * 0.25);
        let far = d + 1.15 * radius;
        let stride = ((w.max(h) + 80) / 160).clamp(2, 4);
        let (nx, ny) = (w.div_ceil(stride), h.div_ceil(stride));
        let j_lo = ref_img.bbox[1] / stride;
        let j_hi = ref_img.bbox[3].div_ceil(stride).min(ny);
        let i_lo = ref_img.bbox[0] / stride;
        let i_hi = ref_img.bbox[2].div_ceil(stride).min(nx);
        Some(PreparedTarget {
            sample_idx,
            target_frame_i: target.i,
            ref_img,
            warps,
            d,
            near,
            far,
            stride,
            nx,
            ny,
            i_lo,
            i_hi,
            j_lo,
            j_hi,
        })
    };
    let mut prepared: Vec<PreparedTarget<'_>> = {
        let indexed: Vec<usize> = planned
            .iter()
            .enumerate()
            .filter_map(|(si, p)| p.is_some().then_some(si))
            .collect();
        if threads > 1 && indexed.len() >= 2 {
            let chunk = indexed.len().div_ceil(threads);
            let build_ref = &build_one;
            std::thread::scope(|scope| {
                let handles: Vec<_> = indexed
                    .chunks(chunk)
                    .map(|batch| {
                        scope.spawn(move || {
                            batch
                                .iter()
                                .filter_map(|&si| build_ref(si))
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
            })
        } else {
            indexed.into_iter().filter_map(build_one).collect()
        }
    };

    if prepared.is_empty() {
        return out;
    }

    // Try batched Apple Metal GPU path for Stage A (56-step sweep) + Stage C (dense verify),
    // keeping CPU parallel Stage B (2-pass PatchMatch) and Stage D (speckle filter).
    let mut gpu_done = false;
    if allow_gpu && super::super::metal::gpu_enabled() {
        use super::super::metal::{
            StereoExpandJob, StereoImageDesc, StereoMetalSession, StereoSweepJob, StereoTargetDesc,
            StereoWarpDesc,
        };
        use std::collections::HashMap;

        let mut img_map: HashMap<(usize, bool), u32> = HashMap::new();
        let mut images_desc: Vec<StereoImageDesc> = Vec::new();
        let mut gray_pool: Vec<u8> = Vec::new();
        let mut inside_pool: Vec<u8> = Vec::new();
        let mut chroma_pool: Vec<[i8; 2]> = Vec::new();
        // Also deduplicate raw gray & chroma uploads per frame_idx across masked/unmasked variants.
        let mut raw_offsets: HashMap<usize, (u32, u32)> = HashMap::new();

        let mut intern_image = |frame_i: usize, masked: bool, im: &Image<'_>| -> u32 {
            if let Some(&id) = img_map.get(&(frame_i, masked)) {
                return id;
            }
            let (gray_offset, chroma_offset) = *raw_offsets.entry(frame_i).or_insert_with(|| {
                let g_off = gray_pool.len() as u32;
                gray_pool.extend_from_slice(im.data);
                let c_off = if let Some(ch) = im.chroma {
                    let off = chroma_pool.len() as u32;
                    chroma_pool.extend_from_slice(ch);
                    off
                } else {
                    u32::MAX
                };
                (g_off, c_off)
            });
            let inside_offset = inside_pool.len() as u32;
            inside_pool.extend_from_slice(&im.inside);
            let id = images_desc.len() as u32;
            images_desc.push(StereoImageDesc {
                width: im.width as u32,
                height: im.height as u32,
                gray_offset,
                inside_offset,
                chroma_offset,
                _pad0: 0,
            });
            img_map.insert((frame_i, masked), id);
            id
        };

        let mut targets_desc: Vec<StereoTargetDesc> = Vec::with_capacity(prepared.len());
        let mut warps_desc: Vec<StereoWarpDesc> = Vec::new();
        let mut sweep_jobs: Vec<StereoSweepJob> = Vec::new();
        let mut total_seeds = 0usize;
        let mut total_depth = 0usize;

        for (ti, pt) in prepared.iter().enumerate() {
            let ref_img_idx = intern_image(pt.target_frame_i, true, &pt.ref_img);
            let warp_offset = warps_desc.len() as u32;
            for (fi, masked, w) in &pt.warps {
                let img_idx = intern_image(*fi, *masked, &w.image);
                let h = w.h;
                warps_desc.push(StereoWarpDesc {
                    h0: [h.x_axis.x, h.y_axis.x, h.z_axis.x, 0.0],
                    h1: [h.x_axis.y, h.y_axis.y, h.z_axis.y, 0.0],
                    h2: [h.x_axis.z, h.y_axis.z, h.z_axis.z, 0.0],
                    t_vec: [w.t.x, w.t.y, w.t.z, 0.0],
                    img_idx,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                });
            }
            let seed_offset = total_seeds as u32;
            total_seeds += pt.nx * pt.ny;
            let depth_offset = total_depth as u32;
            total_depth += pt.ref_img.width * pt.ref_img.height;
            targets_desc.push(StereoTargetDesc {
                ref_img_idx,
                warp_offset,
                n_warps: pt.warps.len() as u32,
                stride: pt.stride as u32,
                nx: pt.nx as u32,
                ny: pt.ny as u32,
                i_lo: pt.i_lo as u32,
                i_hi: pt.i_hi as u32,
                j_lo: pt.j_lo as u32,
                j_hi: pt.j_hi as u32,
                seed_offset,
                depth_offset,
                near_z: pt.near,
                far_z: pt.far,
                _pad0: 0,
                _pad1: 0,
            });
            let (rw, rh) = (pt.ref_img.width, pt.ref_img.height);
            for sj in pt.j_lo..pt.j_hi {
                let y = (sj * pt.stride).min(rh - 1);
                let row = y * rw;
                for si in pt.i_lo..pt.i_hi {
                    let x = (si * pt.stride).min(rw - 1);
                    if pt.ref_img.inside[row + x] != 0 {
                        sweep_jobs.push(StereoSweepJob {
                            target_idx: ti as u32,
                            si: si as u16,
                            sj: sj as u16,
                        });
                    }
                }
            }
        }

        if sweep_jobs.len() >= 128 {
            let t_up = std::time::Instant::now();
            if let Some(mut sess) = StereoMetalSession::new(
                &targets_desc,
                &warps_desc,
                &images_desc,
                &gray_pool,
                &inside_pool,
                &chroma_pool,
            ) {
                let up_ms = t_up.elapsed().as_secs_f64() * 1000.0;
                let t_a = std::time::Instant::now();
                let mut all_seeds = vec![0.0f32; total_seeds];
                let mut all_scores = vec![0.0f32; total_seeds];
                if sess.sweep(&sweep_jobs, &mut all_seeds, &mut all_scores) {
                    let a_ms = t_a.elapsed().as_secs_f64() * 1000.0;
                    let t_b = std::time::Instant::now();
                    // Stage B (parallel CPU PatchMatch propagation) + build Stage C expand jobs.
                    let prep_ref = &prepared;
                    let td_ref = &targets_desc;
                    // Split seeds/scores per target into owned slices for clean parallel mutation.
                    let seed_slices: Vec<(Vec<f32>, Vec<f32>)> = prepared
                        .iter()
                        .zip(&targets_desc)
                        .map(|(pt, td)| {
                            let s0 = td.seed_offset as usize;
                            let s1 = s0 + pt.nx * pt.ny;
                            (all_seeds[s0..s1].to_vec(), all_scores[s0..s1].to_vec())
                        })
                        .collect();

                    let next_ti = std::sync::atomic::AtomicUsize::new(0);
                    let n_t = prep_ref.len();
                    let n_workers = threads.max(1).min(n_t);
                    let slots: Vec<std::sync::Mutex<Option<(Vec<f32>, Vec<f32>)>>> = seed_slices
                        .into_iter()
                        .map(|pair| std::sync::Mutex::new(Some(pair)))
                        .collect();
                    let slots_ref = &slots;
                    let next_ref = &next_ti;
                    let expand_chunks: Vec<Vec<StereoExpandJob>> = std::thread::scope(|scope| {
                        let mut handles = Vec::with_capacity(n_workers);
                        for _ in 0..n_workers {
                            handles.push(scope.spawn(move || {
                                let mut jobs = Vec::new();
                                loop {
                                    let ti = next_ref
                                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    if ti >= n_t {
                                        break;
                                    }
                                    let pt = &prep_ref[ti];
                                    let (mut seeds, mut scores) =
                                        slots_ref[ti].lock().unwrap().take().unwrap();
                                    let warp_refs: Vec<&Warp<'_>> =
                                        pt.warps.iter().map(|(_, _, w)| w).collect();
                                    propagate_seeds(
                                        &pt.ref_img,
                                        &warp_refs,
                                        pt.near,
                                        pt.far,
                                        radius,
                                        pt.stride,
                                        pt.nx,
                                        pt.ny,
                                        pt.i_lo,
                                        pt.i_hi,
                                        pt.j_lo,
                                        pt.j_hi,
                                        &mut seeds,
                                        &mut scores,
                                    );
                                    let (w, h) = (pt.ref_img.width, pt.ref_img.height);
                                    let stride = pt.stride;
                                    for j in pt.j_lo.max(1)..pt.j_hi.min(pt.ny.saturating_sub(1)) {
                                        for i in
                                            pt.i_lo.max(1)..pt.i_hi.min(pt.nx.saturating_sub(1))
                                        {
                                            let idx = j * pt.nx + i;
                                            let (z, slope) = if let Some((zp, sp)) =
                                                local_plane(&seeds, idx, pt.nx, radius)
                                            {
                                                (zp, sp / stride as f32)
                                            } else if seeds[idx] > 0.0 {
                                                (seeds[idx], Vec2::ZERO)
                                            } else {
                                                continue;
                                            };
                                            let y0 = (j * stride).saturating_sub(stride / 2);
                                            let y1 = (j * stride + stride.div_ceil(2)).min(h);
                                            let x0 = (i * stride).saturating_sub(stride / 2);
                                            let x1 = (i * stride + stride.div_ceil(2)).min(w);
                                            let cx = (i * stride) as f32;
                                            let cy = (j * stride) as f32;
                                            for y in y0..y1 {
                                                let row = y * w;
                                                for x in x0..x1 {
                                                    if pt.ref_img.inside[row + x] == 0 {
                                                        continue;
                                                    }
                                                    let obs = z
                                                        + slope.dot(Vec2::new(
                                                            x as f32 - cx,
                                                            y as f32 - cy,
                                                        ));
                                                    if obs >= pt.near && obs <= pt.far {
                                                        jobs.push(StereoExpandJob {
                                                            target_idx: ti as u32,
                                                            x: x as u16,
                                                            y: y as u16,
                                                            obs_z: obs,
                                                        });
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                jobs
                            }));
                        }
                        handles.into_iter().map(|h| h.join().unwrap()).collect()
                    });
                    let total_expand: usize = expand_chunks.iter().map(Vec::len).sum();
                    let mut expand_jobs = Vec::with_capacity(total_expand);
                    for mut part in expand_chunks {
                        expand_jobs.append(&mut part);
                    }

                    let b_ms = t_b.elapsed().as_secs_f64() * 1000.0;
                    let t_c = std::time::Instant::now();
                    let mut all_depth = vec![0.0f32; total_depth];
                    if sess.expand(&expand_jobs, &mut all_depth) {
                        let c_ms = t_c.elapsed().as_secs_f64() * 1000.0;
                        let t_d = std::time::Instant::now();
                        // Stage D (parallel CPU bilateral coherence & speckle filter).
                        let filtered: Vec<(usize, Option<Vec<f32>>)> =
                            std::thread::scope(|scope| {
                                let chunk = prep_ref.len().div_ceil(threads.max(1));
                                let depth_ref = &all_depth;
                                let mut handles = Vec::new();
                                for (pt_slice, td_slice) in
                                    prep_ref.chunks(chunk).zip(td_ref.chunks(chunk))
                                {
                                    handles.push(scope.spawn(move || {
                                        pt_slice
                                            .iter()
                                            .zip(td_slice)
                                            .map(|(pt, td)| {
                                                let d0 = td.depth_offset as usize;
                                                let len = pt.ref_img.width * pt.ref_img.height;
                                                let slice = &depth_ref[d0..d0 + len];
                                                let support =
                                                    slice.iter().filter(|&&z| z > 0.0).count();
                                                let res = if support < 9 {
                                                    None
                                                } else {
                                                    filter_depth_stage_d(
                                                        pt.ref_img.width,
                                                        pt.ref_img.height,
                                                        radius,
                                                        slice.to_vec(),
                                                    )
                                                };
                                                (pt.sample_idx, res)
                                            })
                                            .collect::<Vec<_>>()
                                    }));
                                }
                                handles
                                    .into_iter()
                                    .flat_map(|h| h.join().unwrap())
                                    .collect()
                            });
                        for (si, depth_opt) in filtered {
                            out[si] = depth_opt;
                        }
                        if prof {
                            let d_ms = t_d.elapsed().as_secs_f64() * 1000.0;
                            eprintln!(
                                "[BD_PROFILE_GPU stereo] targets={} sweep_jobs={} expand_jobs={} | prep={:.2}ms up={:.2}ms gpuA={:.2}ms cpuB={:.2}ms gpuC={:.2}ms cpuD={:.2}ms",
                                prepared.len(),
                                sweep_jobs.len(),
                                expand_jobs.len(),
                                t_up.duration_since(t_total).as_secs_f64() * 1000.0,
                                up_ms,
                                a_ms,
                                b_ms,
                                c_ms,
                                d_ms,
                            );
                        }
                        gpu_done = true;
                    }
                }
            }
        }
    }

    if !gpu_done {
        let solved: Vec<(usize, Option<Vec<f32>>)> = if threads > 1 && prepared.len() >= 2 {
            let chunk = prepared.len().div_ceil(threads);
            let prep_ref = &prepared;
            std::thread::scope(|scope| {
                let handles: Vec<_> = prep_ref
                    .chunks(chunk)
                    .map(|batch| {
                        scope.spawn(move || {
                            batch
                                .iter()
                                .map(|pt| {
                                    let warps: Vec<&Warp<'_>> =
                                        pt.warps.iter().map(|(_, _, w)| w).collect();
                                    (pt.sample_idx, solve_refs(&pt.ref_img, &warps, pt.d, radius))
                                })
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
            })
        } else {
            prepared
                .iter_mut()
                .map(|pt| {
                    let warps: Vec<&Warp<'_>> = pt.warps.iter().map(|(_, _, w)| w).collect();
                    (pt.sample_idx, solve_refs(&pt.ref_img, &warps, pt.d, radius))
                })
                .collect()
        };
        for (si, depth_opt) in solved {
            out[si] = depth_opt;
        }
    }

    // Cross-view geometric consistency pruning across the estimated target maps.
    // Never creates new depth; only removes isolated inconsistent/conflicting measurements
    // where multiple other target views measure a closer or contradictory surface.
    cross_view_filter(samples, &mut out, bounds.radius as f32);

    out
}

/// Fast check that a refined source's mask actually covers the target's projected foreground.
fn mask_agrees(target: &Sample, src: &Sample, d_center: f32) -> bool {
    if !(d_center > 0.0 && d_center.is_finite()) {
        return false;
    }
    let Some(inv) = inverse_projection(target.projection) else {
        return false;
    };
    let b = axes(src.projection);
    let h = (b * inv).as_mat3();
    let t = (b * (target.eye - src.eye)).as_vec3();
    let [x0, y0, x1, y1] = target.rect;
    let sx = ((x1 - x0) / 5).max(1);
    let sy = ((y1 - y0) / 5).max(1);
    let (tw, sw, sh) = (
        target.mask.width() as usize,
        src.mask.width() as usize,
        src.mask.height() as usize,
    );
    let tmask = target.mask.as_raw();
    let smask = src.mask.as_raw();
    let mut tested = 0usize;
    let mut hit = 0usize;
    let mut y = y0;
    while y < y1 {
        let mut x = x0;
        while x < x1 {
            if tmask[y as usize * tw + x as usize] >= 128 {
                let ray = h * Vec3::new(x as f32 + 0.5, y as f32 + 0.5, 1.0);
                let q = ray * d_center + t;
                if q.z > 0.0 {
                    let u = q.x / q.z;
                    let v = q.y / q.z;
                    if u >= 0.0 && v >= 0.0 && u < sw as f32 && v < sh as f32 {
                        tested += 1;
                        if smask[v as usize * sw + u as usize] >= 128 {
                            hit += 1;
                        }
                    }
                }
            }
            x += sx;
        }
        y += sy;
    }
    tested >= 4 && hit * 2 >= tested
}

fn axes(p: [[f64; 4]; 3]) -> DMat3 {
    let [a, b, c] = p.map(|r| DVec3::new(r[0], r[1], r[2]));
    DMat3::from_cols(a, b, c).transpose()
}

fn inverse_projection(p: [[f64; 4]; 3]) -> Option<DMat3> {
    let m = axes(p);
    if m.determinant().abs() < 1e-8 {
        return None;
    }
    let inv = m.inverse();
    inv.is_finite().then_some(inv)
}

/// Select up to 6 diverse calibrated neighbors spanning tight-to-medium baselines on
/// both sides of `target`, preferring sharp frames and opposite parallax directions.
fn neighbors<'a, 'f>(
    target: &Sample,
    all: &'a [Sample<'f>],
    bounds: &Region,
    refined_ids: &[usize],
) -> Option<Vec<&'a Sample<'f>>> {
    let v = (target.eye - bounds.center).try_normalize()?;
    let mut candidates = Vec::new();
    for s in all {
        if s.i == target.i {
            continue;
        }
        let Some(u) = (s.eye - bounds.center).try_normalize() else {
            continue;
        };
        let a = v.distance(u);
        // Tight-to-medium angular baselines (~2.0° to ~20°): close frames handle
        // foreshortening and low-span arcs cleanly; medium frames sharpen triangulation.
        if !(0.035..0.36).contains(&a) {
            continue;
        }
        let refined_bonus = if refined_ids.binary_search(&s.i).is_ok() {
            1.12
        } else {
            1.0
        };
        let score = s.weight.sqrt() * refined_bonus / (1. + ((a - 0.115) / 0.085).powi(2));
        candidates.push((s, u, score, a));
    }
    if candidates.len() < 2 {
        return None;
    }
    let &(first, u, _, _) = candidates.iter().max_by(|a, b| a.2.total_cmp(&b.2))?;
    // Second neighbor: prefer opposite side of `target` with distinct baseline.
    let second = candidates
        .iter()
        .filter(|(s, w, _, _)| s.i != first.i && u.distance(*w) > 0.038)
        .max_by(|a, b| {
            let dir_u = (u - v).normalize_or_zero();
            let score = |w: DVec3, q: f64| q * (1. - 0.55 * (w - v).normalize_or_zero().dot(dir_u));
            score(a.1, a.2).total_cmp(&score(b.1, b.2))
        })?
        .0;

    let mut selected = vec![first, second];
    let target_angles = [0.065, 0.165, 0.095, 0.235];
    for &ideal in &target_angles {
        if selected.len() >= 6 {
            break;
        }
        let next = candidates
            .iter()
            .filter(|(s, w, _, _)| {
                selected.iter().all(|q| {
                    s.i != q.i && w.distance((q.eye - bounds.center).normalize_or_zero()) > 0.032
                })
            })
            .max_by(|a, b| {
                let score = |s: &Sample, w: DVec3, ang: f64, qscore: f64| {
                    let sep = selected
                        .iter()
                        .map(|q| w.distance((q.eye - bounds.center).normalize_or_zero()))
                        .fold(0.18, f64::min);
                    let _ = s;
                    qscore * sep / (1. + ((ang - ideal) / 0.075).powi(2))
                };
                score(a.0, a.1, a.3, a.2).total_cmp(&score(b.0, b.1, b.3, b.2))
            });
        if let Some(&(s, _, _, _)) = next {
            selected.push(s);
        } else {
            break;
        }
    }
    Some(selected)
}

const R: usize = 2; // 5x5 patch: 2x faster than 7x7, preserves thin structures & slanted surfaces
const SIDE: usize = 2 * R + 1;
const N: usize = SIDE * SIDE;
const SWEEP_STEPS: usize = 56;
const SIGMA: f32 = 2.2;

/// Precompute compact 2-byte chromaticity `[(R-G)/2, (B-G)/2]` per pixel for L1-friendly gathers.
fn build_chroma(gray: &GrayImage, rgb: Option<&RgbImage>) -> Vec<[i8; 2]> {
    let Some(rgb) = rgb.filter(|im| im.dimensions() == gray.dimensions()) else {
        return Vec::new();
    };
    let raw = rgb.as_raw();
    let n = (gray.width() as usize) * (gray.height() as usize);
    let mut out = Vec::with_capacity(n);
    for px in raw.chunks_exact(3) {
        let g = px[1] as i16;
        let rg = ((px[0] as i16 - g) >> 1).clamp(-128, 127) as i8;
        let bg = ((px[2] as i16 - g) >> 1).clamp(-128, 127) as i8;
        out.push([rg, bg]);
    }
    out
}

struct Image<'a> {
    data: &'a [u8],
    chroma: Option<&'a [[i8; 2]]>,
    inside: Vec<u8>,
    width: usize,
    height: usize,
    bbox: [usize; 4], // [x0, y0, x1, y1] of inside == 1
}

impl<'a> Image<'a> {
    #[cfg(test)]
    fn new(gray: &'a GrayImage, mask: &GrayImage) -> Self {
        Self::new_chroma(gray, None, mask)
    }

    fn new_chroma(gray: &'a GrayImage, chroma: Option<&'a [[i8; 2]]>, mask: &GrayImage) -> Self {
        let w = mask.width() as usize;
        let h = mask.height() as usize;
        let mut inside = vec![0u8; w * h];
        let mut bbox = [w, h, 0usize, 0usize];
        if gray.dimensions() == mask.dimensions() && w > SIDE && h > SIDE {
            let mut run = vec![0usize; w];
            for y in 0..h {
                let mut row = 0;
                for x in 0..w {
                    let i = y * w + x;
                    row = if mask.as_raw()[i] >= 128 { row + 1 } else { 0 };
                    if x >= R {
                        let k = x - R;
                        run[k] = if row >= SIDE { run[k] + 1 } else { 0 };
                        if run[k] >= SIDE {
                            let cy = y - R;
                            inside[cy * w + k] = 1;
                            bbox[0] = bbox[0].min(k);
                            bbox[1] = bbox[1].min(cy);
                            bbox[2] = bbox[2].max(k + 1);
                            bbox[3] = bbox[3].max(cy + 1);
                        }
                    }
                }
            }
        }
        Self {
            data: gray.as_raw(),
            chroma: chroma.filter(|c| c.len() == w * h),
            inside,
            width: w,
            height: h,
            bbox,
        }
    }

    /// Full interior frame valid for photometric matching (used for unrefined source views
    /// whose stale masks must not veto valid calibrated video pixels).
    fn unmasked_chroma(gray: &'a GrayImage, chroma: Option<&'a [[i8; 2]]>) -> Self {
        let w = gray.width() as usize;
        let h = gray.height() as usize;
        let mut inside = vec![0u8; w * h];
        let mut bbox = [w, h, 0usize, 0usize];
        if w > SIDE && h > SIDE {
            for y in R..h - R {
                let row = y * w;
                inside[row + R..row + w - R].fill(1);
            }
            bbox = [R, R, w - R, h - R];
        }
        Self {
            data: gray.as_raw(),
            chroma: chroma.filter(|c| c.len() == w * h),
            inside,
            width: w,
            height: h,
            bbox,
        }
    }

    #[inline(always)]
    fn pixel(&self, p: Vec2) -> Option<usize> {
        if !(p.x >= 0. && p.y >= 0. && p.x < self.width as f32 && p.y < self.height as f32) {
            return None;
        }
        let i = (p.y as usize) * self.width + p.x as usize;
        (self.inside[i] != 0).then_some(i)
    }
}

struct Warp<'a> {
    image: Image<'a>,
    h: Mat3,
    t: Vec3,
}

impl Warp<'_> {
    #[inline(always)]
    fn project(&self, ray: Vec3, z: f32) -> Option<Vec2> {
        let p = ray * z + self.t;
        if p.z <= 1e-5 {
            return None;
        }
        Some(p.truncate() / p.z)
    }
}

struct Patch {
    data: [u8; N],
    /// 8-byte-padded rows `[r0..r4, 0, 0, 0]` for branchless NEON `uint8x8_t` loads.
    rows8: [[u8; 8]; SIDE],
    center_rg: [i16; 2], // half-scaled chromaticity [(R-G)/2, (B-G)/2] of center pixel
    has_rgb: bool,
    sum: f32,
    inv: f32,
    sigma: f32,
    /// Structure tensor components for epipolar-directional observability.
    gxx: f32,
    gxy: f32,
    gyy: f32,
}

impl Patch {
    #[inline]
    fn read(image: &Image, i: usize) -> Option<Self> {
        if image.inside[i] == 0 {
            return None;
        }
        let mut data = [0u8; N];
        let mut a = 0u32;
        let mut b = 0u32;
        let mut j = i - R * (image.width + 1);
        for row in data.as_chunks_mut::<SIDE>().0 {
            row.copy_from_slice(&image.data[j..j + SIDE]);
            for &v in row.iter() {
                let v = v as u32;
                a += v;
                b += v * v;
            }
            j += image.width;
        }
        let var = (b as f32) * (N as f32) - (a * a) as f32;
        if var < (N * N) as f32 * SIGMA * SIGMA {
            return None;
        }
        // Require real local variation in the central 3x3 and reject saturated specular cores.
        let mut lo = 255u8;
        let mut hi = 0u8;
        for dy in 0..3 {
            for dx in 0..3 {
                let v = data[N / 2 + dy * SIDE + dx - SIDE - 1];
                hi = hi.max(v);
                lo = lo.min(v);
            }
        }
        if hi - lo < 4 || data[N / 2] >= 253 {
            return None;
        }

        // Compute 3x3 inner structure tensor for directional epipolar observability.
        let (mut xx, mut xy, mut yy) = (0i32, 0i32, 0i32);
        for y in 1..SIDE - 1 {
            for x in 1..SIDE - 1 {
                let k = y * SIDE + x;
                let dx = data[k + 1] as i32 - data[k - 1] as i32;
                let dy = data[k + SIDE] as i32 - data[k - SIDE] as i32;
                xx += dx * dx;
                yy += dy * dy;
                xy += dx * dy;
            }
        }
        if xx + yy < 36 {
            return None;
        }

        let (center_rg, has_rgb) = if let Some(ch) = image.chroma {
            let c = ch[i];
            ([c[0] as i16, c[1] as i16], true)
        } else {
            ([0, 0], false)
        };

        let mut rows8 = [[0u8; 8]; SIDE];
        for (r, dst) in rows8.iter_mut().enumerate() {
            dst[..SIDE].copy_from_slice(&data[r * SIDE..r * SIDE + SIDE]);
        }

        let std_n = var.sqrt();
        Some(Self {
            data,
            rows8,
            center_rg,
            has_rgb,
            sum: a as f32,
            inv: std_n.recip(),
            sigma: std_n / N as f32,
            gxx: xx as f32,
            gxy: xy as f32,
            gyy: yy as f32,
        })
    }

    /// Check whether this patch has genuine gradient energy along epipolar direction `edir`
    /// (allows sharp 1D object edges/letters perpendicular to the epipolar line while
    /// rejecting edges parallel to the epipolar line).
    #[inline]
    fn observable_along(&self, edir: Vec2) -> bool {
        let len2 = edir.length_squared();
        if len2 < 1e-6 {
            return false;
        }
        let inv_l = len2.sqrt().recip();
        let ex = edir.x * inv_l;
        let ey = edir.y * inv_l;
        let dir_energy = self.gxx * ex * ex + 2.0 * self.gxy * ex * ey + self.gyy * ey * ey;
        let trace = self.gxx + self.gyy;
        dir_energy > 28.0 && dir_energy > 0.08 * trace
    }

    /// Reject periodic/repeating textures along the epipolar line (e.g. vertical stripes,
    /// blinds, corrugated ridges) by checking reference self-correlation at lags 4..=10 px.
    /// Keeps genuine non-periodic 1D object edges (book edges, chair legs, letter strokes).
    #[inline]
    fn is_periodic_along(&self, im: &Image, x: f32, y: f32, edir: Vec2) -> bool {
        let len = edir.length();
        if len < 1e-4 {
            return false;
        }
        let step = edir / len;
        for lag in 4..=10 {
            let d = step * lag as f32;
            for sgn in [-1.0f32, 1.0] {
                let q = Vec2::new(x + d.x * sgn, y + d.y * sgn);
                if let Some(j) = im.pixel(q) {
                    if self.nearest(im, j) >= 0.78 {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Reject smooth moving specular highlights via mean-free Laplacian residual check.
    /// Smooth ramps and broad Gaussians have tiny/uncorrelated high-frequency energy
    /// relative to their low-frequency patch variance, whereas real surface texture correlates.
    #[inline]
    fn detail(&self, sample: &[u8; N], sample_sigma: f32) -> bool {
        const LEN: i32 = ((SIDE - 2) * (SIDE - 2)) as i32;
        let (mut a, mut b, mut aa, mut bb, mut ab) = (0i32, 0i32, 0i32, 0i32, 0i32);
        for y in 1..SIDE - 1 {
            for x in 1..SIDE - 1 {
                let i = y * SIDE + x;
                let r = 4 * self.data[i] as i32
                    - self.data[i - 1] as i32
                    - self.data[i + 1] as i32
                    - self.data[i - SIDE] as i32
                    - self.data[i + SIDE] as i32;
                let v = 4 * sample[i] as i32
                    - sample[i - 1] as i32
                    - sample[i + 1] as i32
                    - sample[i - SIDE] as i32
                    - sample[i + SIDE] as i32;
                a += r;
                b += v;
                aa += r * r;
                bb += v * v;
                ab += r * v;
            }
        }
        let aa = (LEN * aa - a * a) as f32;
        let bb = (LEN * bb - b * b) as f32;
        let ab = (LEN * ab - a * b) as f32;
        let n = LEN as f32;
        // Reject smooth highlights whose Laplacian std is tiny relative to overall patch std.
        aa > (n * (0.20 * self.sigma).max(2.0)).powi(2)
            && bb > (n * (0.16 * sample_sigma).max(1.8)).powi(2)
            && ab > 0.14 * (aa * bb).sqrt()
    }

    #[inline(always)]
    fn score(&self, a: u32, b: u32, c: u32) -> f32 {
        let var = b as f32 * N as f32 - (a * a) as f32;
        if var < (N * N) as f32 * SIGMA * SIGMA * 0.55 {
            return -1.;
        }
        ((c as f32 * N as f32) - (a as f32) * self.sum) * self.inv / var.sqrt()
    }

    #[inline(always)]
    fn chroma_ok(&self, im: &Image, i: usize, max_half_diff: i16) -> bool {
        if !self.has_rgb {
            return true;
        }
        let Some(ch) = im.chroma else {
            return true;
        };
        let c = ch[i];
        (c[0] as i16 - self.center_rg[0])
            .abs()
            .max((c[1] as i16 - self.center_rg[1]).abs())
            <= max_half_diff
    }

    #[inline(always)]
    fn nearest_sums_scalar(&self, data: &[u8], width: usize, start: usize) -> (u32, u32, u32) {
        let mut j = start;
        let (mut a, mut b, mut c) = (0u32, 0u32, 0u32);
        for row in self.data.as_chunks::<SIDE>().0 {
            let src = &data[j..j + SIDE];
            for k in 0..SIDE {
                let v = src[k] as u32;
                a += v;
                b += v * v;
                c += v * (row[k] as u32);
            }
            j += width;
        }
        (a, b, c)
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn nearest_sums(&self, data: &[u8], width: usize, start: usize) -> (u32, u32, u32) {
        // Fast NEON path when the final 8-byte load stays strictly inside `data`.
        let last_row = start + (SIDE - 1) * width;
        if last_row + 8 > data.len() {
            return self.nearest_sums_scalar(data, width, start);
        }
        use std::arch::aarch64::*;
        unsafe {
            let mask_arr: [u8; 8] = [0xff, 0xff, 0xff, 0xff, 0xff, 0, 0, 0];
            let mask = vld1_u8(mask_arr.as_ptr());
            let mut acc_a = vdupq_n_u16(0);
            let mut acc_b = vdupq_n_u32(0);
            let mut acc_c = vdupq_n_u32(0);
            let base = data.as_ptr();
            let mut j = start;
            for r in 0..SIDE {
                let sv = vand_u8(vld1_u8(base.add(j)), mask);
                let pv = vld1_u8(self.rows8[r].as_ptr());
                acc_a = vaddw_u8(acc_a, sv);
                acc_b = vpadalq_u16(acc_b, vmull_u8(sv, sv));
                acc_c = vpadalq_u16(acc_c, vmull_u8(sv, pv));
                j += width;
            }
            (
                vaddvq_u16(acc_a) as u32,
                vaddvq_u32(acc_b),
                vaddvq_u32(acc_c),
            )
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    #[inline(always)]
    fn nearest_sums(&self, data: &[u8], width: usize, start: usize) -> (u32, u32, u32) {
        self.nearest_sums_scalar(data, width, start)
    }

    #[inline(always)]
    fn nearest(&self, im: &Image, i: usize) -> f32 {
        if !self.chroma_ok(im, i, 13) {
            return -1.;
        }
        let start = i - R * (im.width + 1);
        let (a, b, c) = self.nearest_sums(im.data, im.width, start);
        self.score(a, b, c)
    }

    #[inline(always)]
    fn subpixel_sums_scalar<const CHECK: bool>(
        &self,
        data: &[u8],
        width: usize,
        start: usize,
        u: u32,
        v: u32,
        sample: &mut [u8; N],
    ) -> (u32, u32, u32) {
        let (w0, w1, w2, w3) = ((64 - u) * (64 - v), u * (64 - v), (64 - u) * v, u * v);
        let mut j = start;
        let (mut a, mut b, mut c) = (0u32, 0u32, 0u32);
        for (r, row) in self.data.as_chunks::<SIDE>().0.iter().enumerate() {
            let s = &data[j..j + SIDE + 1];
            let t = &data[j + width..j + width + SIDE + 1];
            for k in 0..SIDE {
                let val = (w0 * s[k] as u32
                    + w1 * s[k + 1] as u32
                    + w2 * t[k] as u32
                    + w3 * t[k + 1] as u32
                    + 2048)
                    >> 12;
                if CHECK {
                    sample[r * SIDE + k] = val as u8;
                }
                a += val;
                b += val * val;
                c += val * row[k] as u32;
            }
            j += width;
        }
        (a, b, c)
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn subpixel_sums<const CHECK: bool>(
        &self,
        data: &[u8],
        width: usize,
        start: usize,
        u: u32,
        v: u32,
        sample: &mut [u8; N],
    ) -> (u32, u32, u32) {
        let last_bot = start + SIDE * width;
        if last_bot + 9 > data.len() {
            return self.subpixel_sums_scalar::<CHECK>(data, width, start, u, v, sample);
        }
        use std::arch::aarch64::*;
        unsafe {
            let wu0 = vdupq_n_u16((64 - u) as u16);
            let wu1 = vdupq_n_u16(u as u16);
            let wv0 = vdupq_n_u32(64 - v);
            let wv1 = vdupq_n_u32(v);
            let round = vdupq_n_u32(2048);
            let mut acc_a = vdupq_n_u32(0);
            let mut acc_b = vdupq_n_u32(0);
            let mut acc_c = vdupq_n_u32(0);
            let mut tail_a = 0u32;
            let mut tail_b = 0u32;
            let mut tail_c = 0u32;
            let base = data.as_ptr();
            let mut j = start;
            for r in 0..SIDE {
                let p_top = base.add(j);
                let p_bot = base.add(j + width);
                let s0 = vmovl_u8(vld1_u8(p_top));
                let s1 = vmovl_u8(vld1_u8(p_top.add(1)));
                let t0 = vmovl_u8(vld1_u8(p_bot));
                let t1 = vmovl_u8(vld1_u8(p_bot.add(1)));
                // Separable horizontal blend in u16 (max 64 * 255 = 16320, exact!)
                let htop = vmlaq_u16(vmulq_u16(s0, wu0), s1, wu1);
                let hbot = vmlaq_u16(vmulq_u16(t0, wu0), t1, wu1);
                // Lanes 0..4 vertical blend in u32 (exact match to (w0*s0+w1*s1+w2*t0+w3*t1+2048)>>12)
                let top_lo = vmovl_u16(vget_low_u16(htop));
                let bot_lo = vmovl_u16(vget_low_u16(hbot));
                let val4 = vshrq_n_u32::<12>(vaddq_u32(
                    vmlaq_u32(vmulq_u32(top_lo, wv0), bot_lo, wv1),
                    round,
                ));
                let pat_row = self.rows8[r];
                let pat4 = vmovl_u16(vget_low_u16(vmovl_u8(vld1_u8(pat_row.as_ptr()))));
                acc_a = vaddq_u32(acc_a, val4);
                acc_b = vmlaq_u32(acc_b, val4, val4);
                acc_c = vmlaq_u32(acc_c, val4, pat4);
                // Lane 4 scalar (exact!)
                let top4 = vgetq_lane_u16::<4>(htop) as u32;
                let bot4 = vgetq_lane_u16::<4>(hbot) as u32;
                let val_last = ((64 - v) * top4 + v * bot4 + 2048) >> 12;
                tail_a += val_last;
                tail_b += val_last * val_last;
                tail_c += val_last * (pat_row[4] as u32);
                if CHECK {
                    let mut tmp = [0u32; 4];
                    vst1q_u32(tmp.as_mut_ptr(), val4);
                    let dst = r * SIDE;
                    sample[dst] = tmp[0] as u8;
                    sample[dst + 1] = tmp[1] as u8;
                    sample[dst + 2] = tmp[2] as u8;
                    sample[dst + 3] = tmp[3] as u8;
                    sample[dst + 4] = val_last as u8;
                }
                j += width;
            }
            (
                vaddvq_u32(acc_a) + tail_a,
                vaddvq_u32(acc_b) + tail_b,
                vaddvq_u32(acc_c) + tail_c,
            )
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    #[inline(always)]
    fn subpixel_sums<const CHECK: bool>(
        &self,
        data: &[u8],
        width: usize,
        start: usize,
        u: u32,
        v: u32,
        sample: &mut [u8; N],
    ) -> (u32, u32, u32) {
        self.subpixel_sums_scalar::<CHECK>(data, width, start, u, v, sample)
    }

    #[inline]
    fn subpixel<const CHECK: bool>(&self, im: &Image, p: Vec2) -> f32 {
        let uv = p - Vec2::splat(0.5);
        if !(uv.x >= 0.
            && uv.y >= 0.
            && uv.x < (im.width - 1) as f32
            && uv.y < (im.height - 1) as f32)
        {
            return -1.;
        }
        let (x, y) = (uv.x as usize, uv.y as usize);
        let i = y * im.width + x;
        if im.inside[i] & im.inside[i + 1] & im.inside[i + im.width] & im.inside[i + im.width + 1]
            == 0
        {
            return -1.;
        }
        if CHECK && !self.chroma_ok(im, i, 14) {
            return -1.;
        }
        let (u, v) = (
            ((uv.x - x as f32) * 64.).round() as u32,
            ((uv.y - y as f32) * 64.).round() as u32,
        );
        let start = i - R * (im.width + 1);
        let mut sample = [0u8; N];
        let (a, b, c) = self.subpixel_sums::<CHECK>(im.data, im.width, start, u, v, &mut sample);
        let score = self.score(a, b, c);
        if CHECK && score > 0.60 {
            let q = (b as f32 * N as f32 - (a * a) as f32).sqrt();
            let gain = q * self.inv;
            let offset = (a as f32 - gain * self.sum) / N as f32;
            let sigma = q / N as f32;
            let mut error = 0.;
            for dy in 0..3 {
                for dx in 0..3 {
                    let k = N / 2 + dy * SIDE + dx - SIDE - 1;
                    let diff = sample[k] as f32 - (gain * self.data[k] as f32 + offset);
                    if dx == 1 && dy == 1 && diff.abs() > 4.5 + 0.9 * sigma {
                        return -1.;
                    }
                    error += diff * diff;
                }
            }
            if error > 9. * (18. + 0.25 * sigma * sigma) || !self.detail(&sample, sigma) {
                return -1.;
            }
        }
        score
    }
}

/// Evaluate multi-view aggregated subpixel score at depth `z` across `sources`.
/// Returns `Some((agg_score, agreeing_count))` only when at least 2 distinct views
/// independently pass the verified photometric check (`CHECK = true`).
#[inline]
fn verify_depth(
    patch: &Patch,
    rays: &[Vec3],
    sources: &[&Warp],
    z: f32,
    min_view_score: f32,
    min_agg_score: f32,
) -> Option<(f32, usize)> {
    let mut best1 = -1.0f32;
    let mut best2 = -1.0f32;
    let mut best3 = -1.0f32;
    let mut good = 0usize;
    for (src, &ray) in sources.iter().zip(rays) {
        let Some(uv) = src.project(ray, z) else {
            continue;
        };
        let s = patch.subpixel::<true>(&src.image, uv);
        if s >= min_view_score {
            good += 1;
            if s > best1 {
                best3 = best2;
                best2 = best1;
                best1 = s;
            } else if s > best2 {
                best3 = best2;
                best2 = s;
            } else if s > best3 {
                best3 = s;
            }
        }
    }
    if good < 2 {
        return None;
    }
    let agg = if good >= 3 {
        (best1 + best2 + best3) / 3.0
    } else {
        0.5 * (best1 + best2)
    };
    (agg >= min_agg_score).then_some((agg, good))
}

/// Multi-view aggregated inverse-depth plane sweep for a single seed pixel `p`.
/// Pools photometric evidence across all observable source views simultaneously so
/// 1-2 occluded/glinting views never kill a true surface, while still enforcing
/// >= 2 agreeing witnesses, non-local peak uniqueness, and high-frequency texture detail.
fn sweep_seed(
    reference: &Image,
    patch: &Patch,
    sources: &[&Warp],
    p: Vec3,
    near: f32,
    far: f32,
) -> Option<(f32, f32)> {
    let k_max = sources.len().min(6);
    let mut rays = [Vec3::ZERO; 6];
    let mut active = [false; 6];
    let mut n_active = 0usize;

    let mut max_span = 0.0f32;
    let mut checked_periodic = false;
    for k in 0..k_max {
        let src = &sources[k];
        let ray = src.h * p;
        rays[k] = ray;
        let a = ray * near + src.t;
        let b = ray * far + src.t;
        if a.z <= 1e-4 || b.z <= 1e-4 {
            continue;
        }
        let span = b.truncate() / b.z - a.truncate() / a.z;
        let len = span.length();
        if len >= 4.5 && len < 260.0 && patch.observable_along(span) {
            if !checked_periodic {
                checked_periodic = true;
                if patch.is_periodic_along(reference, p.x, p.y, span) {
                    return None;
                }
            }
            active[k] = true;
            n_active += 1;
            max_span = max_span.max(len);
        }
    }
    if n_active < 2 {
        return None;
    }

    // Choose inverse-depth step count so the longest epipolar line advances ~0.85-1.0 px/step
    // (avoids nearest-neighbor flat plateaus while keeping narrow-baseline sweeps fast).
    let steps = ((max_span * 1.15).ceil() as usize).clamp(16, SWEEP_STEPS);
    let inv_near = 1.0 / near;
    let inv_far = 1.0 / far;
    let inv_step = (inv_far - inv_near) / (steps - 1) as f32;

    // Precompute linear homogeneous epipolar start `q0 = ray + t * inv_near` and step `dq = t * inv_step`
    // per active source so `q(di) = q0 + dq * di` eliminates `1.0 / inv_z` and batches 4 depth steps in SIMD.
    let mut active_list = [0usize; 6];
    let mut act_len = 0usize;
    let mut q0_list = [Vec3::ZERO; 6];
    let mut dq_list = [Vec3::ZERO; 6];
    for k in 0..k_max {
        if active[k] {
            active_list[act_len] = k;
            q0_list[act_len] = rays[k] + sources[k].t * inv_near;
            dq_list[act_len] = sources[k].t * inv_step;
            act_len += 1;
        }
    }

    let mut agg_scores = [-1.0f32; SWEEP_STEPS];
    let mut best_i = 0usize;
    let mut best_s = -1.0f32;

    let mut di = 0usize;
    while di < steps {
        let batch = (steps - di).min(4);
        let mut s1 = [-1.0f32; 4];
        let mut s2 = [-1.0f32; 4];
        let mut s3 = [-1.0f32; 4];
        let mut cnt = [0usize; 4];
        let di_f = di as f32;

        for a_idx in 0..act_len {
            let k = active_list[a_idx];
            let q_base = q0_list[a_idx] + dq_list[a_idx] * di_f;
            let dq = dq_list[a_idx];
            let (u4, v4, qz4) = project_depth4(q_base, dq);
            let im = &sources[k].image;
            for b in 0..batch {
                if qz4[b] <= 1e-5 * (inv_near + inv_step * (di + b) as f32) {
                    continue;
                }
                let Some(j) = im.pixel(Vec2::new(u4[b], v4[b])) else {
                    continue;
                };
                let s = patch.nearest(im, j);
                if s > 0.30 {
                    cnt[b] += 1;
                    if s > s1[b] {
                        s3[b] = s2[b];
                        s2[b] = s1[b];
                        s1[b] = s;
                    } else if s > s2[b] {
                        s3[b] = s2[b];
                        s2[b] = s;
                    } else if s > s3[b] {
                        s3[b] = s;
                    }
                }
            }
        }

        for b in 0..batch {
            let idx = di + b;
            // Require at least 2 witnesses matching at the same depth (rejects single-view hits
            // and contradictory disparities).
            if cnt[b] >= 2 && s2[b] >= 0.45 {
                let agg = if cnt[b] >= 3 && s3[b] >= 0.48 {
                    0.40 * s1[b] + 0.35 * s2[b] + 0.25 * s3[b]
                } else {
                    0.52 * s1[b] + 0.48 * s2[b]
                };
                agg_scores[idx] = agg;
                if agg > best_s {
                    best_s = agg;
                    best_i = idx;
                }
            }
        }
        di += batch;
    }

    if best_i == 0 || best_i + 1 >= steps || best_s < 0.58 {
        return None;
    }

    // Non-local peak uniqueness (rejects periodic stripes and repetitive patterns).
    // Also evaluate the runner-up peak with subpixel interpolation so integer rounding
    // during the coarse sweep cannot fabricate a false margin on periodic textures.
    let mut other = -1.0f32;
    let mut other_i = usize::MAX;
    for (di, &s) in agg_scores[..steps].iter().enumerate() {
        if di.abs_diff(best_i) >= 3 && s > other {
            other = s;
            other_i = di;
        }
    }
    if best_s - other < 0.038 {
        return None;
    }

    // Sub-step parabolic refinement in inverse depth using exact bilinear ZNCC.
    let eval_sub = |inv_z: f32| -> f32 {
        if inv_z <= 1e-6 {
            return -1.0;
        }
        let z = 1.0 / inv_z;
        let mut s1 = -1.0f32;
        let mut s2 = -1.0f32;
        let mut s3 = -1.0f32;
        let mut cnt = 0usize;
        for k in 0..k_max {
            if !active[k] {
                continue;
            }
            let Some(uv) = sources[k].project(rays[k], z) else {
                continue;
            };
            let s = patch.subpixel::<false>(&sources[k].image, uv);
            if s > 0.35 {
                cnt += 1;
                if s > s1 {
                    s3 = s2;
                    s2 = s1;
                    s1 = s;
                } else if s > s2 {
                    s3 = s2;
                    s2 = s;
                } else if s > s3 {
                    s3 = s;
                }
            }
        }
        if cnt < 2 {
            -1.0
        } else if cnt >= 3 && s3 > 0.50 {
            0.40 * s1 + 0.35 * s2 + 0.25 * s3
        } else {
            0.52 * s1 + 0.48 * s2
        }
    };

    if other_i < steps {
        let inv_o = inv_near + inv_step * other_i as f32;
        other = other
            .max(eval_sub(inv_o - 0.5 * inv_step))
            .max(eval_sub(inv_o))
            .max(eval_sub(inv_o + 0.5 * inv_step));
    }

    let inv_center = inv_near + inv_step * best_i as f32;
    let s0 = eval_sub(inv_center - inv_step);
    let s1 = eval_sub(inv_center);
    let s2 = eval_sub(inv_center + inv_step);
    let denom = 2.0 * (s0 + s2 - 2.0 * s1);
    let delta = if denom < -0.004 && s0 > 0.0 && s2 > 0.0 {
        ((s0 - s2) / denom).clamp(-0.65, 0.65)
    } else {
        0.0
    };
    let z_ref = 1.0 / (inv_center + delta * inv_step);
    if !(z_ref >= near && z_ref <= far) {
        return None;
    }

    // Strict verified multi-view check (detail + center residual + chroma + >= 2 witnesses).
    let (agg_ver, _good) =
        verify_depth(patch, &rays[..k_max], &sources[..k_max], z_ref, 0.66, 0.72)?;
    if agg_ver - other < 0.045 {
        return None;
    }
    Some((z_ref, agg_ver))
}

/// Fit a local depth plane to coherent, independently measured neighbors.
/// An unmeasured center needs support on both sides and is still required to
/// pass full photometric verification at its own pixel.
fn local_plane(seeds: &[f32], idx: usize, nx: usize, radius: f32) -> Option<(f32, Vec2)> {
    let mut pivot = seeds[idx];
    let direct = pivot > 0.;
    if !direct {
        let mut ring = [0f32; 8];
        let mut n = 0;
        for y in 0..3 {
            for x in 0..3 {
                let z = seeds[idx + y * nx + x - nx - 1];
                if z > 0. {
                    ring[n] = z;
                    n += 1;
                }
            }
        }
        if n < 5 {
            return None;
        }
        pivot = *ring[..n].select_nth_unstable_by(n / 2, f32::total_cmp).1;
    }
    let mut a = Mat3::ZERO;
    let mut b = Vec3::ZERO;
    let mut count = 0;
    let mut sides = 0u8;
    for y in 0..3 {
        for x in 0..3 {
            let z = seeds[idx + y * nx + x - nx - 1];
            if z <= 0. || (z - pivot).abs() > 0.065 * radius {
                continue;
            }
            let v = Vec3::new(x as f32 - 1., y as f32 - 1., 1.);
            a += Mat3::from_cols(v * v.x, v * v.y, v);
            b += v * (z - pivot);
            sides |= (1 << x) | (8 << y);
            count += 1;
        }
    }
    if count < 3 || (!direct && (count < 5 || sides & 0b101_101 != 0b101_101)) {
        return None;
    }
    if a.determinant() < 0.45 {
        return None;
    }
    let fit = a.inverse() * b;
    if fit.z.abs() > 0.022 * radius {
        return None;
    }
    Some((pivot + fit.z, fit.truncate()))
}

#[allow(clippy::too_many_arguments)]
fn propagate_seeds(
    reference: &Image,
    sources: &[&Warp],
    near: f32,
    far: f32,
    radius: f32,
    stride: usize,
    nx: usize,
    ny: usize,
    i_lo: usize,
    i_hi: usize,
    j_lo: usize,
    j_hi: usize,
    seeds: &mut [f32],
    seed_scores: &mut [f32],
) {
    let (w, h) = (reference.width, reference.height);
    let k_max = sources.len().min(6);
    for pass in 0..2 {
        let forward = pass == 0;
        let y_iter: Box<dyn Iterator<Item = usize>> = if forward {
            Box::new(j_lo.max(1)..j_hi.min(ny.saturating_sub(1)))
        } else {
            Box::new((j_lo.max(1)..j_hi.min(ny.saturating_sub(1))).rev())
        };
        for j in y_iter {
            let y = (j * stride).min(h - 1);
            let x_range = i_lo.max(1)..i_hi.min(nx.saturating_sub(1));
            let x_iter: Box<dyn Iterator<Item = usize>> = if forward {
                Box::new(x_range)
            } else {
                Box::new(x_range.rev())
            };
            for i in x_iter {
                let idx = j * nx + i;
                let (n1, n2, n1_prev, n2_prev) = if forward {
                    (
                        idx - 1,
                        idx - nx,
                        idx.saturating_sub(2),
                        idx.saturating_sub(2 * nx),
                    )
                } else {
                    (
                        idx + 1,
                        idx + nx,
                        (idx + 2).min(nx * ny - 1),
                        (idx + 2 * nx).min(nx * ny - 1),
                    )
                };
                // Gather up to 4 candidate depths (neighbor values + linear slant extrapolations).
                let mut cands = [0.0f32; 4];
                let mut nc = 0usize;
                for &(na, nb) in &[(n1, n1_prev), (n2, n2_prev)] {
                    let za = seeds[na];
                    if za > 0.0 {
                        cands[nc] = za;
                        nc += 1;
                        let zb = seeds[nb];
                        if zb > 0.0 && (za - zb).abs() <= 0.08 * radius {
                            let z_ext = 2.0 * za - zb;
                            if z_ext >= near && z_ext <= far {
                                cands[nc] = z_ext;
                                nc += 1;
                            }
                        }
                    }
                }
                if nc == 0 {
                    continue;
                }
                // Skip Patch::read + 6× observable_along when every candidate is already within
                // `0.004 * radius` of `seeds[idx]` (mathematically guaranteed no-op).
                let cur_z = seeds[idx];
                if cur_z > 0.0
                    && cands[..nc]
                        .iter()
                        .all(|&zc| (zc - cur_z).abs() < 0.004 * radius)
                {
                    continue;
                }
                let x = (i * stride).min(w - 1);
                let Some(patch) = Patch::read(reference, y * w + x) else {
                    continue;
                };
                let p = Vec3::new(x as f32 + 0.5, y as f32 + 0.5, 1.0);
                let mut rays = [Vec3::ZERO; 6];
                for k in 0..k_max {
                    rays[k] = sources[k].h * p;
                }
                // Check directional observability on at least 2 sources.
                let mut obs_cnt = 0usize;
                for k in 0..k_max {
                    let a = rays[k] * near + sources[k].t;
                    let b = rays[k] * far + sources[k].t;
                    if a.z > 1e-4 && b.z > 1e-4 {
                        let span = b.truncate() / b.z - a.truncate() / a.z;
                        if span.length() >= 4.5 && patch.observable_along(span) {
                            obs_cnt += 1;
                        }
                    }
                }
                if obs_cnt < 2 {
                    continue;
                }

                let mut best_z = seeds[idx];
                let mut best_sc = seed_scores[idx];
                for &zc in &cands[..nc] {
                    if best_z > 0.0 && (zc - best_z).abs() < 0.004 * radius {
                        continue;
                    }
                    if let Some((sc, _)) =
                        verify_depth(&patch, &rays[..k_max], &sources[..k_max], zc, 0.68, 0.74)
                    {
                        if sc > best_sc + 0.008 {
                            best_z = zc;
                            best_sc = sc;
                        }
                    }
                }
                // Local sub-step jitter refinement on accepted propagation.
                if best_z > 0.0 && best_z != seeds[idx] {
                    let dz = 0.009 * radius;
                    for &zt in &[best_z - dz, best_z + dz] {
                        if zt >= near && zt <= far {
                            if let Some((sc, _)) = verify_depth(
                                &patch,
                                &rays[..k_max],
                                &sources[..k_max],
                                zt,
                                0.68,
                                0.74,
                            ) {
                                if sc > best_sc {
                                    best_z = zt;
                                    best_sc = sc;
                                }
                            }
                        }
                    }
                    seeds[idx] = best_z;
                    seed_scores[idx] = best_sc;
                }
            }
        }
    }
}

fn filter_depth_stage_d(w: usize, h: usize, radius: f32, mut depth: Vec<f32>) -> Option<Vec<f32>> {
    // Stage D: Thin-structure-safe bilateral coherence & speckle filter.
    let limit = 0.045 * radius;
    let mut keep = vec![0u8; w * h];
    for y in 1..h - 1 {
        let row = y * w;
        for x in 1..w - 1 {
            let k = row + x;
            let z0 = depth[k];
            if z0 <= 0.0 {
                continue;
            }
            let mut agree = 0u8;
            for &ni in &[
                k - w - 1,
                k - w,
                k - w + 1,
                k - 1,
                k + 1,
                k + w - 1,
                k + w,
                k + w + 1,
            ] {
                let zn = depth[ni];
                if zn > 0.0 && (zn - z0).abs() <= limit {
                    agree += 1;
                }
            }
            if agree >= 4 {
                keep[k] = 1;
            }
        }
    }

    let mut visited = vec![0u8; w * h];
    let mut queue = Vec::new();
    let mut kept_total = 0usize;
    for start in 0..(w * h) {
        if keep[start] == 0 || visited[start] != 0 {
            continue;
        }
        queue.clear();
        queue.push(start);
        visited[start] = 1;
        let mut head = 0usize;
        while head < queue.len() {
            let cur = queue[head];
            head += 1;
            let cx = cur % w;
            let cy = cur / w;
            let zc = depth[cur];
            for &(dx, dy) in &[(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                let nx = cx as isize + dx;
                let ny = cy as isize + dy;
                if nx >= 1 && nx < (w as isize - 1) && ny >= 1 && ny < (h as isize - 1) {
                    let ni = ny as usize * w + nx as usize;
                    if keep[ni] != 0 && visited[ni] == 0 && (depth[ni] - zc).abs() <= limit {
                        visited[ni] = 1;
                        queue.push(ni);
                    }
                }
            }
        }
        if queue.len() < 10 {
            for &p in &queue {
                keep[p] = 0;
            }
        } else {
            kept_total += queue.len();
        }
    }

    if kept_total < 10 {
        return None;
    }
    for (d_px, &k) in depth.iter_mut().zip(&keep) {
        if k == 0 {
            *d_px = 0.0;
        }
    }
    Some(depth)
}

#[cfg(test)]
fn solve(reference: &Image, sources: &[Warp], d: f32, radius: f32) -> Option<Vec<f32>> {
    let refs: Vec<&Warp> = sources.iter().collect();
    solve_refs(reference, &refs, d, radius)
}

fn solve_refs(reference: &Image, sources: &[&Warp], d: f32, radius: f32) -> Option<Vec<f32>> {
    let (w, h) = (reference.width, reference.height);
    if !(d > 0. && radius > 0.)
        || w <= 2 * SIDE
        || h <= 2 * SIDE
        || !(2..=6).contains(&sources.len())
        || reference.bbox[0] >= reference.bbox[2]
        || reference.bbox[1] >= reference.bbox[3]
    {
        return None;
    }
    let near = (d - 1.15 * radius).max(d * 0.25);
    let far = d + 1.15 * radius;
    let stride = ((w.max(h) + 80) / 160).clamp(2, 4);
    let (nx, ny) = (w.div_ceil(stride), h.div_ceil(stride));
    let mut seeds = vec![0f32; nx * ny];
    let mut seed_scores = vec![0f32; nx * ny];

    let j_lo = reference.bbox[1] / stride;
    let j_hi = reference.bbox[3].div_ceil(stride).min(ny);
    let i_lo = reference.bbox[0] / stride;
    let i_hi = reference.bbox[2].div_ceil(stride).min(nx);

    // Stage A: Multi-view aggregated inverse-depth plane sweep on stride grid.
    for j in j_lo..j_hi {
        let y = (j * stride).min(h - 1);
        for i in i_lo..i_hi {
            let x = (i * stride).min(w - 1);
            let Some(patch) = Patch::read(reference, y * w + x) else {
                continue;
            };
            let p = Vec3::new(x as f32 + 0.5, y as f32 + 0.5, 1.0);
            if let Some((z, sc)) = sweep_seed(reference, &patch, sources, p, near, far) {
                let idx = j * nx + i;
                seeds[idx] = z;
                seed_scores[idx] = sc;
            }
        }
    }

    // Stage B: Bounded 2-pass PatchMatch spatial propagation on the seed grid.
    propagate_seeds(
        reference,
        sources,
        near,
        far,
        radius,
        stride,
        nx,
        ny,
        i_lo,
        i_hi,
        j_lo,
        j_hi,
        &mut seeds,
        &mut seed_scores,
    );

    // Stage C: Full-resolution slanted-plane expansion with strict per-pixel verification.
    let k_max = sources.len().min(6);
    let mut depth = vec![0f32; w * h];
    let mut support = 0usize;
    for j in j_lo.max(1)..j_hi.min(ny.saturating_sub(1)) {
        for i in i_lo.max(1)..i_hi.min(nx.saturating_sub(1)) {
            let idx = j * nx + i;
            let (z, slope, needed) = if let Some((zp, sp)) = local_plane(&seeds, idx, nx, radius) {
                (zp, sp / stride as f32, 2usize)
            } else if seeds[idx] > 0.0 {
                (seeds[idx], Vec2::ZERO, 2usize)
            } else {
                continue;
            };

            let y0 = (j * stride).saturating_sub(stride / 2);
            let y1 = (j * stride + stride.div_ceil(2)).min(h);
            let x0 = (i * stride).saturating_sub(stride / 2);
            let x1 = (i * stride + stride.div_ceil(2)).min(w);
            let cx = (i * stride) as f32;
            let cy = (j * stride) as f32;

            for y in y0..y1 {
                for x in x0..x1 {
                    let q = y * w + x;
                    let Some(patch) = Patch::read(reference, q) else {
                        continue;
                    };
                    let v = Vec2::new(x as f32, y as f32);
                    let p = (v + Vec2::splat(0.5)).extend(1.0);
                    let obs = z + slope.dot(v - Vec2::new(cx, cy));
                    if !(obs >= near && obs <= far) {
                        continue;
                    }
                    let mut passed = 0usize;
                    let mut sum_s = 0.0f32;
                    for src in &sources[..k_max] {
                        let Some(uv) = src.project(src.h * p, obs) else {
                            continue;
                        };
                        let s = patch.subpixel::<true>(&src.image, uv);
                        if s >= 0.65 {
                            passed += 1;
                            sum_s += s;
                            if passed >= needed && sum_s >= (needed as f32) * 0.70 {
                                depth[q] = obs;
                                support += 1;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    if support < 9 {
        return None;
    }
    filter_depth_stage_d(w, h, radius, depth)
}

/// Fast cross-view geometric consistency check across estimated target depth maps.
/// Projects measured 3D points into other target views that have depth; removes pixels
/// strongly contradicted by >= 2 other target depth maps (protects against foreground
/// lip hallucination and gross outliers without dropping occluded valid surfaces).
fn cross_view_filter(samples: &[&Sample], maps: &mut [Option<Vec<f32>>], radius: f32) {
    let m = samples.len();
    if m < 3 {
        return;
    }
    let invs: Vec<Option<Mat3>> = samples
        .iter()
        .map(|s| inverse_projection(s.projection).map(|m| m.as_mat3()))
        .collect();
    let projs: Vec<(Mat3, Vec3, usize, usize)> = samples
        .iter()
        .map(|s| {
            let a = axes(s.projection);
            let t = Vec3::new(
                s.projection[0][3] as f32,
                s.projection[1][3] as f32,
                s.projection[2][3] as f32,
            );
            (
                a.as_mat3(),
                t,
                s.mask.width() as usize,
                s.mask.height() as usize,
            )
        })
        .collect();

    let tol = 0.065 * radius;
    let neg_tol = -1.4 * tol;
    let threads = super::super::workers(8);

    // Parallel across target views + nearest-neighbor view ordering + immediate early-break on
    // first agreeing view (bit-identical to checking all views since `conflict >= 2 && agree == 0`).
    let check_view = |i: usize| -> Vec<usize> {
        let mut rej = Vec::new();
        let Some(ref d_i) = maps[i] else {
            return rej;
        };
        let Some(inv_i) = invs[i] else {
            return rej;
        };
        // Order other valid views by proximity to `i` so `agree > 0` breaks on the 1st check.
        let mut others: Vec<usize> = (0..m)
            .filter(|&j| j != i && maps[j].is_some())
            .collect();
        if others.len() < 2 {
            return rej;
        }
        others.sort_unstable_by_key(|&j| j.abs_diff(i));

        let eye_i = samples[i].eye.as_vec3();
        let (wi, hi) = (
            samples[i].mask.width() as usize,
            samples[i].mask.height() as usize,
        );
        let [x0, y0, x1, y1] = samples[i].rect;

        for y in (y0 as usize)..(y1 as usize).min(hi) {
            let row = y * wi;
            for x in (x0 as usize)..(x1 as usize).min(wi) {
                let idx = row + x;
                let z = d_i[idx];
                if z <= 0.0 {
                    continue;
                }
                let world = eye_i + (inv_i * Vec3::new(x as f32 + 0.5, y as f32 + 0.5, 1.0)) * z;
                let mut agreed = false;
                let mut conflict = 0usize;
                for &j in &others {
                    let d_j = maps[j].as_deref().unwrap();
                    let (ref aj, tj, wj, hj) = projs[j];
                    let q = *aj * world + tj;
                    if q.z <= 1e-4 {
                        continue;
                    }
                    let u = q.x / q.z;
                    let v = q.y / q.z;
                    if u < 0.0 || v < 0.0 || u >= wj as f32 || v >= hj as f32 {
                        continue;
                    }
                    let zj = d_j[v as usize * wj + u as usize];
                    if zj <= 0.0 {
                        continue;
                    }
                    let dz = q.z - zj;
                    if dz.abs() <= tol {
                        agreed = true;
                        break;
                    } else if dz < neg_tol {
                        conflict += 1;
                    }
                }
                if !agreed && conflict >= 2 {
                    rej.push(idx);
                }
            }
        }
        rej
    };

    let rejects: Vec<Vec<usize>> = if threads > 1 && m >= 2 {
        let check_ref = &check_view;
        let next_i = std::sync::atomic::AtomicUsize::new(0);
        let next_ref = &next_i;
        let out_slots: Vec<std::sync::Mutex<Vec<usize>>> =
            (0..m).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        let slots_ref = &out_slots;
        std::thread::scope(|scope| {
            let n_w = threads.min(m);
            let mut handles = Vec::with_capacity(n_w);
            for _ in 0..n_w {
                handles.push(scope.spawn(move || loop {
                    let i = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= m {
                        break;
                    }
                    *slots_ref[i].lock().unwrap() = check_ref(i);
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
        });
        out_slots
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect()
    } else {
        (0..m).map(check_view).collect()
    };

    for (map, rej) in maps.iter_mut().zip(rejects) {
        if let Some(d) = map.as_mut() {
            for idx in rej {
                d[idx] = 0.0;
            }
        }
    }
}

/// Project 4 consecutive linear inverse-depth steps `q(k) = q_base + dq * k` (`k = 0..4`).
#[cfg(any(not(target_arch = "aarch64"), test))]
#[inline(always)]
fn project_depth4_scalar(q_base: Vec3, dq: Vec3) -> ([f32; 4], [f32; 4], [f32; 4]) {
    let mut u = [0.0f32; 4];
    let mut v = [0.0f32; 4];
    let mut qz = [0.0f32; 4];
    let mut q = q_base;
    for k in 0..4 {
        qz[k] = q.z;
        if q.z > 0.0 {
            let inv = 1.0 / q.z;
            u[k] = q.x * inv;
            v[k] = q.y * inv;
        }
        q += dq;
    }
    (u, v, qz)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn project_depth4(q_base: Vec3, dq: Vec3) -> ([f32; 4], [f32; 4], [f32; 4]) {
    use std::arch::aarch64::*;
    unsafe {
        let step_arr: [f32; 4] = [0.0, 1.0, 2.0, 3.0];
        let k = vld1q_f32(step_arr.as_ptr());
        let qx = vfmaq_f32(vdupq_n_f32(q_base.x), vdupq_n_f32(dq.x), k);
        let qy = vfmaq_f32(vdupq_n_f32(q_base.y), vdupq_n_f32(dq.y), k);
        let qzv = vfmaq_f32(vdupq_n_f32(q_base.z), vdupq_n_f32(dq.z), k);
        let inv = vdivq_f32(vdupq_n_f32(1.0), qzv);
        let uv_u = vmulq_f32(qx, inv);
        let uv_v = vmulq_f32(qy, inv);
        let mut u = [0.0f32; 4];
        let mut v = [0.0f32; 4];
        let mut qz = [0.0f32; 4];
        vst1q_f32(u.as_mut_ptr(), uv_u);
        vst1q_f32(v.as_mut_ptr(), uv_v);
        vst1q_f32(qz.as_mut_ptr(), qzv);
        (u, v, qz)
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn project_depth4(q_base: Vec3, dq: Vec3) -> ([f32; 4], [f32; 4], [f32; 4]) {
    project_depth4_scalar(q_base, dq)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    // Rectified plane z=2, 12 px shifts in opposite directions. The missing
    // strip in the second witness must remain unsupported in the target.
    fn test_plane(pattern: u8, occluded: bool) -> Option<Vec<f32>> {
        const W: u32 = 120;
        let frame = |shift: i32| {
            GrayImage::from_fn(W, W, |x, y| {
                let u = (x as i32 - shift).rem_euclid(W as i32) as u32;
                let n = (u.wrapping_mul(0x27d4eb2d) ^ y.wrapping_mul(0xa24baebd))
                    .wrapping_mul(0x9e3779b9);
                Luma([match pattern {
                    1 => 90,
                    4 => {
                        // A smooth specular spot may move consistently even
                        // on a surface that has no trackable texture.
                        let r2 = (u as f32 - 60.).powi(2) + (y as f32 - 60.).powi(2);
                        (90. + 136. * (-r2 / 100.).exp()) as u8
                    }
                    2 => ((u % 6) * 45) as u8,
                    _ => (n >> 24) as u8,
                }])
            })
        };
        let ref_image = frame(0);
        let left = frame(-12);
        let right = frame(if pattern == 3 { 15 } else { 12 });
        let m = GrayImage::from_pixel(W, W, Luma([255]));
        let veto = GrayImage::from_fn(W, W, |x, _| {
            Luma([if occluded && (50..80).contains(&x) {
                0
            } else {
                255
            }])
        });
        let views = [
            Warp {
                image: Image::new(&left, &m),
                h: Mat3::IDENTITY,
                t: Vec3::new(-24., 0., 0.),
            },
            Warp {
                image: Image::new(&right, &veto),
                h: Mat3::IDENTITY,
                t: Vec3::new(24., 0., 0.),
            },
        ];
        solve(&Image::new(&ref_image, &m), &views, 2., 0.8)
    }

    #[test]
    fn measured_depth_is_axial_and_requires_both_witnesses() {
        let full = test_plane(0, false).unwrap();
        let masks = test_plane(0, true).unwrap();
        assert!(full.iter().filter(|&&z| z > 0.).count() > 6000);
        for (i, z) in masks.iter().enumerate() {
            assert!(*z == 0. || (*z - 2.).abs() < 0.055);
            if (39..67).contains(&(i % 120)) {
                assert_eq!(*z, 0.);
            }
        }
        assert!(masks.iter().filter(|&&z| z > 0.).count() > 2600);
    }

    #[test]
    fn contradictory_stereo_disparities_abstain() {
        assert!(test_plane(3, false).is_none());
    }
    #[test]
    fn centre_plane_needs_surrounding_agreement() {
        let mut ring = [1f32; 9];
        ring[4] = 0.;
        assert!(local_plane(&ring, 4, 3, 0.9).is_some());
        ring[..3].fill(0.);
        assert!(local_plane(&ring, 4, 3, 0.9).is_none());
        ring[..3].fill(1.35);
        assert!(local_plane(&ring, 4, 3, 0.9).is_none());
    }
    #[test]
    fn smooth_moving_highlight_is_not_a_surface() {
        assert!(test_plane(4, false).is_none());
    }
    #[test]
    fn uniform_or_periodic_stripes_are_not_measured() {
        for pattern in [1, 2] {
            assert!(test_plane(pattern, false).is_none());
        }
    }

    #[test]
    fn neon_and_scalar_zncc_and_depth4_match_bit_exact() {
        let (w, h) = (32u32, 32u32);
        let gray = GrayImage::from_fn(w, h, |x, y| {
            image::Luma([(((x * 17 + y * 31 + (x * y) / 3) ^ (x * 7)) % 251) as u8])
        });
        let mask = GrayImage::from_pixel(w, h, image::Luma([255]));
        let im = Image::new(&gray, &mask);
        let patch = Patch::read(&im, 14 * w as usize + 14).unwrap();
        let start = 10 * w as usize + 10;
        assert_eq!(
            patch.nearest_sums(im.data, im.width, start),
            patch.nearest_sums_scalar(im.data, im.width, start),
            "nearest ZNCC sums must be bit-exact"
        );
        let mut s_simd = [0u8; N];
        let mut s_scal = [0u8; N];
        assert_eq!(
            patch.subpixel_sums::<true>(im.data, im.width, start, 23, 41, &mut s_simd),
            patch.subpixel_sums_scalar::<true>(im.data, im.width, start, 23, 41, &mut s_scal),
            "subpixel ZNCC sums must be bit-exact"
        );
        assert_eq!(s_simd, s_scal, "subpixel interpolated patch must be bit-exact");

        let (ua, va, za) = project_depth4(Vec3::new(100.0, 80.0, 2.5), Vec3::new(-3.2, 1.1, 0.05));
        let (ub, vb, zb) =
            project_depth4_scalar(Vec3::new(100.0, 80.0, 2.5), Vec3::new(-3.2, 1.1, 0.05));
        for k in 0..4 {
            assert!((ua[k] - ub[k]).abs() < 1e-5);
            assert!((va[k] - vb[k]).abs() < 1e-5);
            assert!((za[k] - zb[k]).abs() < 1e-6);
        }
    }

    #[test]
    fn metal_gpu_matches_cpu_neon_stereo_sweep_and_expand() {
        use super::super::super::metal::{
            StereoExpandJob, StereoImageDesc, StereoMetalSession, StereoSweepJob, StereoTargetDesc,
            StereoWarpDesc,
        };
        if !super::super::super::metal::gpu_enabled() {
            return;
        }
        const W: u32 = 120;
        let make_frame = |shift: i32| {
            GrayImage::from_fn(W, W, |x, y| {
                let u = (x as i32 - shift).rem_euclid(W as i32) as u32;
                let n = (u.wrapping_mul(0x27d4eb2d) ^ y.wrapping_mul(0xa24baebd))
                    .wrapping_mul(0x9e3779b9);
                Luma([(n >> 24) as u8])
            })
        };
        let m = GrayImage::from_pixel(W, W, Luma([255]));
        let ref_image = make_frame(0);
        let left = make_frame(-12);
        let right = make_frame(12);
        let ref_im = Image::new(&ref_image, &m);
        let w_left = Warp {
            image: Image::new(&left, &m),
            h: Mat3::IDENTITY,
            t: Vec3::new(-24., 0., 0.),
        };
        let w_right = Warp {
            image: Image::new(&right, &m),
            h: Mat3::IDENTITY,
            t: Vec3::new(24., 0., 0.),
        };
        let warps_owned = [w_left, w_right];
        let cpu = solve(&ref_im, &warps_owned, 2., 0.8).expect("cpu solve");

        // Run GPU Stage A + CPU Stage B + GPU Stage C + CPU Stage D on the exact same inputs.
        let (w, h) = (ref_im.width, ref_im.height);
        let d = 2.0f32;
        let radius = 0.8f32;
        let near = (d - 1.15 * radius).max(d * 0.25);
        let far = d + 1.15 * radius;
        let stride = ((w.max(h) + 80) / 160).clamp(2, 4);
        let (nx, ny) = (w.div_ceil(stride), h.div_ceil(stride));
        let j_lo = ref_im.bbox[1] / stride;
        let j_hi = ref_im.bbox[3].div_ceil(stride).min(ny);
        let i_lo = ref_im.bbox[0] / stride;
        let i_hi = ref_im.bbox[2].div_ceil(stride).min(nx);

        let mut gray_pool = Vec::new();
        let mut inside_pool = Vec::new();
        let mut imgs = Vec::new();
        for im in [&ref_im, &warps_owned[0].image, &warps_owned[1].image] {
            let g_off = gray_pool.len() as u32;
            gray_pool.extend_from_slice(im.data);
            let i_off = inside_pool.len() as u32;
            inside_pool.extend_from_slice(&im.inside);
            imgs.push(StereoImageDesc {
                width: im.width as u32,
                height: im.height as u32,
                gray_offset: g_off,
                inside_offset: i_off,
                chroma_offset: u32::MAX,
                _pad0: 0,
            });
        }
        let warps_desc: Vec<StereoWarpDesc> = warps_owned
            .iter()
            .enumerate()
            .map(|(k, wr)| {
                let hm = wr.h;
                StereoWarpDesc {
                    h0: [hm.x_axis.x, hm.y_axis.x, hm.z_axis.x, 0.0],
                    h1: [hm.x_axis.y, hm.y_axis.y, hm.z_axis.y, 0.0],
                    h2: [hm.x_axis.z, hm.y_axis.z, hm.z_axis.z, 0.0],
                    t_vec: [wr.t.x, wr.t.y, wr.t.z, 0.0],
                    img_idx: (k + 1) as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                }
            })
            .collect();
        let target_desc = [StereoTargetDesc {
            ref_img_idx: 0,
            warp_offset: 0,
            n_warps: 2,
            stride: stride as u32,
            nx: nx as u32,
            ny: ny as u32,
            i_lo: i_lo as u32,
            i_hi: i_hi as u32,
            j_lo: j_lo as u32,
            j_hi: j_hi as u32,
            seed_offset: 0,
            depth_offset: 0,
            near_z: near,
            far_z: far,
            _pad0: 0,
            _pad1: 0,
        }];
        let mut sweep_jobs = Vec::new();
        for sj in j_lo..j_hi {
            let y = (sj * stride).min(h - 1);
            for si in i_lo..i_hi {
                let x = (si * stride).min(w - 1);
                if ref_im.inside[y * w + x] != 0 {
                    sweep_jobs.push(StereoSweepJob {
                        target_idx: 0,
                        si: si as u16,
                        sj: sj as u16,
                    });
                }
            }
        }
        let mut sess = StereoMetalSession::new(
            &target_desc,
            &warps_desc,
            &imgs,
            &gray_pool,
            &inside_pool,
            &[],
        )
        .expect("metal stereo session");
        let mut seeds = vec![0.0f32; nx * ny];
        let mut scores = vec![0.0f32; nx * ny];
        assert!(sess.sweep(&sweep_jobs, &mut seeds, &mut scores));
        let warp_refs: Vec<&Warp<'_>> = warps_owned.iter().collect();
        propagate_seeds(
            &ref_im,
            &warp_refs,
            near,
            far,
            radius,
            stride,
            nx,
            ny,
            i_lo,
            i_hi,
            j_lo,
            j_hi,
            &mut seeds,
            &mut scores,
        );
        let mut expand_jobs = Vec::new();
        for j in j_lo.max(1)..j_hi.min(ny.saturating_sub(1)) {
            for i in i_lo.max(1)..i_hi.min(nx.saturating_sub(1)) {
                let idx = j * nx + i;
                let (z, slope) = if let Some((zp, sp)) = local_plane(&seeds, idx, nx, radius) {
                    (zp, sp / stride as f32)
                } else if seeds[idx] > 0.0 {
                    (seeds[idx], Vec2::ZERO)
                } else {
                    continue;
                };
                let y0 = (j * stride).saturating_sub(stride / 2);
                let y1 = (j * stride + stride.div_ceil(2)).min(h);
                let x0 = (i * stride).saturating_sub(stride / 2);
                let x1 = (i * stride + stride.div_ceil(2)).min(w);
                let cx = (i * stride) as f32;
                let cy = (j * stride) as f32;
                for y in y0..y1 {
                    for x in x0..x1 {
                        if ref_im.inside[y * w + x] == 0 {
                            continue;
                        }
                        let obs = z + slope.dot(Vec2::new(x as f32 - cx, y as f32 - cy));
                        if obs >= near && obs <= far {
                            expand_jobs.push(StereoExpandJob {
                                target_idx: 0,
                                x: x as u16,
                                y: y as u16,
                                obs_z: obs,
                            });
                        }
                    }
                }
            }
        }
        let mut raw_depth = vec![0.0f32; w * h];
        assert!(sess.expand(&expand_jobs, &mut raw_depth));
        let gpu = filter_depth_stage_d(w, h, radius, raw_depth).expect("gpu filter");

        assert_eq!(cpu.len(), gpu.len());
        let mut both_valid = 0usize;
        let mut only_one = 0usize;
        let mut max_diff = 0.0f32;
        for (&a, &b) in cpu.iter().zip(&gpu) {
            if a > 0.0 && b > 0.0 {
                both_valid += 1;
                max_diff = max_diff.max((a - b).abs());
            } else if (a > 0.0) != (b > 0.0) {
                only_one += 1;
            }
        }
        assert!(both_valid > 6000, "expected >6000 valid depth pixels, got {both_valid}");
        assert!(
            max_diff < 5e-4,
            "Metal GPU vs CPU stereo max_diff={max_diff} (only_one={only_one}, both={both_valid})"
        );
        assert!(
            only_one * 100 <= both_valid,
            "Metal GPU vs CPU stereo mask mismatch too high: {only_one}/{both_valid}"
        );
    }
}
