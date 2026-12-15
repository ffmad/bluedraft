use super::*;
/// Fit a robust 2D similarity transform from point correspondences `(p -> q)`.
pub(super) fn fit_similarity(pairs: &[(DVec2, DVec2)], scale_px: f64) -> Sim2 {
    if pairs.len() < 4 {
        return Sim2::invalid();
    }
    let mut dxs: Vec<f64> = pairs.iter().map(|(p, q)| q.x - p.x).collect();
    let mut dys: Vec<f64> = pairs.iter().map(|(p, q)| q.y - p.y).collect();
    let mdx = median_f64(&mut dxs);
    let mdy = median_f64(&mut dys);

    let mut sim = Sim2 {
        a: 1.0,
        b: 0.0,
        tx: mdx,
        ty: mdy,
        valid: true,
        inlier_err: 0.0,
        inliers: pairs.len(),
    };

    let inlier_thresh = (4.5 * scale_px).max(3.5);
    let mut errs = Vec::with_capacity(pairs.len());
    for _iter in 0..2 {
        errs.clear();
        for &(p, q) in pairs {
            errs.push(sim.apply_vec(p).distance(q));
        }
        let med_e = median_f64(&mut errs.clone());
        let cut = (med_e * 2.5).clamp(2.0 * scale_px, inlier_thresh * 2.0);

        let mut w_sum = 0.0;
        let mut mx = 0.0;
        let mut my = 0.0;
        let mut nx = 0.0;
        let mut ny = 0.0;
        let mut count = 0usize;
        for (&(p, q), &e) in pairs.iter().zip(&errs) {
            if e <= cut {
                let w = 1.0 / (1.0 + (e / (1.5 * scale_px).max(1.0)).powi(2));
                w_sum += w;
                mx += w * p.x;
                my += w * p.y;
                nx += w * q.x;
                ny += w * q.y;
                count += 1;
            }
        }
        if count < 4 || w_sum < 1e-6 {
            break;
        }
        mx /= w_sum;
        my /= w_sum;
        nx /= w_sum;
        ny /= w_sum;

        if count >= 8 {
            let mut denom = 0.0;
            let mut num_a = 0.0;
            let mut num_b = 0.0;
            for (&(p, q), &e) in pairs.iter().zip(&errs) {
                if e <= cut {
                    let w = 1.0 / (1.0 + (e / (1.5 * scale_px).max(1.0)).powi(2));
                    let px = p.x - mx;
                    let py = p.y - my;
                    let qx = q.x - nx;
                    let qy = q.y - ny;
                    denom += w * (px * px + py * py);
                    num_a += w * (px * qx + py * qy);
                    num_b += w * (px * qy - py * qx);
                }
            }
            if denom > 250.0 * w_sum {
                let a = num_a / denom;
                let b = num_b / denom;
                let sc = (a * a + b * b).sqrt();
                let angle = b.atan2(a).abs();
                if (0.90..=1.12).contains(&sc) && angle <= 0.22 {
                    let tx = nx - (a * mx - b * my);
                    let ty = ny - (b * mx + a * my);
                    sim = Sim2 {
                        a,
                        b,
                        tx,
                        ty,
                        valid: true,
                        inlier_err: med_e,
                        inliers: count,
                    };
                    continue;
                }
            }
        }
        sim = Sim2 {
            a: 1.0,
            b: 0.0,
            tx: nx - mx,
            ty: ny - my,
            valid: true,
            inlier_err: med_e,
            inliers: count,
        };
    }

    errs.clear();
    let mut inliers = 0usize;
    for &(p, q) in pairs {
        let e = sim.apply_vec(p).distance(q);
        errs.push(e);
        if e <= inlier_thresh {
            inliers += 1;
        }
    }
    sim.inlier_err = median_f64(&mut errs);
    sim.inliers = inliers;
    sim.valid = inliers >= 4 && sim.inlier_err <= (4.0 * scale_px).max(3.5);
    sim
}

/// Compose pairwise step warps from frame `src` to `dst` within the same segment.
pub(super) fn compose_warp(step_fwd: &[Sim2], step_bwd: &[Sim2], src: usize, dst: usize) -> Sim2 {
    if src == dst {
        return Sim2::identity();
    }
    let mut acc = Sim2::identity();
    if dst > src {
        for warp in &step_fwd[src..dst] {
            acc = warp.compose(acc);
            if !acc.valid {
                return Sim2::invalid();
            }
        }
    } else {
        for warp in step_bwd[dst..src].iter().rev() {
            acc = warp.compose(acc);
            if !acc.valid {
                return Sim2::invalid();
            }
        }
    }
    acc
}

pub(super) fn fit(
    tracks: &[FeatureTrack],
    masks: &[GrayImage],
    stats: &[FrameStats],
    connected: &[bool],
) -> Motion {
    let n = stats.len();
    // --- Stage 1: Pairwise robust FG and BG motion models per step ---
    let mut fg_pairs: Vec<Vec<(DVec2, DVec2)>> = vec![Vec::new(); n];
    let mut fg_core_pairs: Vec<Vec<(DVec2, DVec2)>> = vec![Vec::new(); n];
    let mut bg_pairs: Vec<Vec<(DVec2, DVec2)>> = vec![Vec::new(); n];

    for tr in tracks {
        for win in tr.obs.windows(2) {
            let (a, pa) = win[0];
            let (b, pb) = win[1];
            if b >= n || a + 1 != b || !connected[a] || !pa.is_finite() || !pb.is_finite() {
                continue;
            }
            let sa = mask_side(&masks[a], pa, 2);
            let sb = mask_side(&masks[b], pb, 2);
            if sa > 0 && sb > 0 {
                fg_pairs[a].push((pa, pb));
                let dc = ((pa.x - stats[a].cx).powi(2) + (pa.y - stats[a].cy).powi(2)).sqrt();
                if dc <= 0.72 * stats[a].radius {
                    fg_core_pairs[a].push((pa, pb));
                }
            } else if sa < 0 && sb < 0 {
                bg_pairs[a].push((pa, pb));
            }
        }
    }

    let mut step_fg_fwd = vec![Sim2::invalid(); n];
    let mut step_fg_bwd = vec![Sim2::invalid(); n];
    let mut step_bg_fwd = vec![Sim2::invalid(); n];
    let mut step_bg_bwd = vec![Sim2::invalid(); n];

    for f in 0..(n - 1) {
        if !connected[f] {
            continue;
        }
        let scale_px = (stats[f].w.max(stats[f].h) as f64 / 480.0).clamp(0.5, 4.0);
        let fg_src = if fg_core_pairs[f].len() >= 10 {
            &fg_core_pairs[f]
        } else {
            &fg_pairs[f]
        };
        let mut fg = fit_similarity(fg_src, scale_px);
        if !fg.valid && fg_src.len() != fg_pairs[f].len() {
            fg = fit_similarity(&fg_pairs[f], scale_px);
        }
        if !fg.valid {
            let dx = stats[f + 1].cx - stats[f].cx;
            let dy = stats[f + 1].cy - stats[f].cy;
            let shift = (dx * dx + dy * dy).sqrt();
            let iou = mask_iou(&masks[f], &masks[f + 1]);
            if iou >= 0.75 && shift <= 0.20 * stats[f].radius {
                fg = Sim2 {
                    a: 1.0,
                    b: 0.0,
                    tx: dx,
                    ty: dy,
                    valid: true,
                    inlier_err: 2.0 * scale_px,
                    inliers: 4,
                };
            }
        }
        step_fg_fwd[f] = fg;
        step_fg_bwd[f] = fg.invert();

        let bg = fit_similarity(&bg_pairs[f], scale_px);
        step_bg_fwd[f] = bg;
        step_bg_bwd[f] = bg.invert();
    }

    Motion {
        step_fg_fwd,
        step_fg_bwd,
        step_bg_fwd,
        step_bg_bwd,
    }
}
pub(super) fn classify(
    tracks: &[FeatureTrack],
    masks: &[GrayImage],
    stats: &[FrameStats],
    frame_seg: &[usize],
    coarse: &[Option<CoarseFrame>],
    motion: &Motion,
) -> Pins {
    let n = stats.len();
    let Motion {
        step_fg_fwd,
        step_fg_bwd,
        step_bg_fwd,
        step_bg_bwd,
    } = motion;
    // --- Stage 2: Track-level temporal-persistence & parallax classification ---
    let mut fg_track_pts: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    let mut bg_track_pts: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];

    for tr in tracks {
        if tr.obs.len() < 3 {
            continue;
        }
        let mut run_start = 0usize;
        while run_start < tr.obs.len() {
            let f0 = tr.obs[run_start].0;
            if f0 >= n || frame_seg[f0] == usize::MAX {
                run_start += 1;
                continue;
            }
            let seg = frame_seg[f0];
            let mut run_end = run_start + 1;
            while run_end < tr.obs.len() {
                let fp = tr.obs[run_end - 1].0;
                let fc = tr.obs[run_end].0;
                if fc < n && frame_seg[fc] == seg && fc == fp + 1 {
                    run_end += 1;
                } else {
                    break;
                }
            }
            let run = &tr.obs[run_start..run_end];
            run_start = run_end;
            if run.len() < 3 {
                continue;
            }

            let scale_px = (stats[f0].w.max(stats[f0].h) as f64 / 480.0).clamp(0.5, 4.0);
            let mut n_fg = 0usize;
            let mut n_bg = 0usize;
            let mut bg_color_sum = 0.0f32;
            let mut bg_color_cnt = 0usize;
            for &(f, p) in run {
                let sd = mask_side(&masks[f], p, 1);
                if sd > 0 {
                    n_fg += 1;
                } else if sd < 0 {
                    n_bg += 1;
                }
                if let Some(cf) = coarse[f].as_ref() {
                    if cf.has_color_model {
                        let cx = ((p.x / cf.step as f64).floor() as isize)
                            .clamp(0, cf.cw as isize - 1) as usize;
                        let cy = ((p.y / cf.step as f64).floor() as isize)
                            .clamp(0, cf.ch as isize - 1) as usize;
                        bg_color_sum += cf.log_odds[color_bin(cf.rgb[cy * cf.cw + cx])];
                        bg_color_cnt += 1;
                    }
                }
            }
            let mean_log_odds = if bg_color_cnt > 0 {
                bg_color_sum / bg_color_cnt as f32
            } else {
                0.0
            };

            let lag = 3usize.min(run.len() - 1);
            let mut sep_steps = 0usize;
            let mut err_fg_sum = 0.0;
            let mut err_bg_sum = 0.0;
            let mut bg_move_sum = 0.0;
            if lag >= 2 {
                for k in 0..=(run.len() - 1 - lag) {
                    let (fa, pa) = run[k];
                    let (fb, pb) = run[k + lag];
                    if !pa.is_finite() || !pb.is_finite() {
                        continue;
                    }
                    let wfg = compose_warp(step_fg_fwd, step_fg_bwd, fa, fb);
                    let wbg = compose_warp(step_bg_fwd, step_bg_bwd, fa, fb);
                    if !wfg.valid || !wbg.valid {
                        continue;
                    }
                    let p_fg = wfg.apply_vec(pa);
                    let p_bg = wbg.apply_vec(pa);
                    let sep = p_fg.distance(p_bg);
                    if sep >= 2.5 * scale_px {
                        sep_steps += 1;
                        err_fg_sum += pb.distance(p_fg);
                        err_bg_sum += pb.distance(p_bg);
                        bg_move_sum += p_bg.distance(pa);
                    }
                }
            }

            let mean_fg = if sep_steps > 0 {
                err_fg_sum / sep_steps as f64
            } else {
                f64::INFINITY
            };
            let mean_bg = if sep_steps > 0 {
                err_bg_sum / sep_steps as f64
            } else {
                f64::INFINITY
            };
            let mean_bg_move = if sep_steps > 0 {
                bg_move_sum / sep_steps as f64
            } else {
                0.0
            };

            let total_labeled = n_fg + n_bg;
            // Strict parallax BG confirmation:
            // - Requires genuinely moving background (safe on turntable axis).
            // - When a track is never observed outside the mask (`n_bg == 0`), require BOTH tight
            //   background motion lock AND clear exterior-background appearance (`mean_log_odds < -0.35`)
            //   so protruding 3D object limbs/shoulders/toes are NEVER misclassified as background.
            let strong_parallax_bg = sep_steps >= 2
                && mean_bg_move >= 2.0 * scale_px
                && mean_bg <= 1.5 * scale_px
                && mean_bg < 0.35 * mean_fg
                && mean_fg >= 3.4 * scale_px
                && mean_log_odds < -0.35;

            let strong_parallax_fg = sep_steps >= 2
                && mean_fg <= 1.6 * scale_px
                && mean_fg < 0.42 * mean_bg
                && mean_bg >= 2.8 * scale_px
                && (n_fg >= 1 || mean_log_odds > -0.15);

            let mut cls = TrackClass::Neutral;
            if strong_parallax_bg {
                cls = TrackClass::ConfirmedBg;
            } else if strong_parallax_fg {
                cls = TrackClass::ConfirmedFg;
            } else if total_labeled >= 5 {
                if n_bg >= 4 && n_bg * 10 >= total_labeled * 7 && mean_log_odds < -0.25 {
                    cls = TrackClass::ConfirmedBg;
                } else if n_fg >= 4 && n_fg * 10 >= total_labeled * 7 && mean_log_odds > -0.40 {
                    cls = TrackClass::ConfirmedFg;
                }
            }

            match cls {
                TrackClass::ConfirmedFg => {
                    for &(f, p) in run {
                        if let Some(cf) = coarse[f].as_ref() {
                            let cx = ((p.x / cf.step as f64).floor() as isize)
                                .clamp(0, cf.cw as isize - 1)
                                as usize;
                            let cy = ((p.y / cf.step as f64).floor() as isize)
                                .clamp(0, cf.ch as isize - 1)
                                as usize;
                            fg_track_pts[f].push((cx, cy));
                        }
                    }
                }
                TrackClass::ConfirmedBg => {
                    for &(f, p) in run {
                        if let Some(cf) = coarse[f].as_ref() {
                            let cx = ((p.x / cf.step as f64).floor() as isize)
                                .clamp(0, cf.cw as isize - 1)
                                as usize;
                            let cy = ((p.y / cf.step as f64).floor() as isize)
                                .clamp(0, cf.ch as isize - 1)
                                as usize;
                            bg_track_pts[f].push((cx, cy));
                        }
                    }
                }
                TrackClass::Neutral => {}
            }
        }
    }

    Pins {
        fg_track_pts,
        bg_track_pts,
    }
}
