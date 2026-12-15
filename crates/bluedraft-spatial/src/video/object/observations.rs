//! The observation sidecar stays local, separate from the shareable GLB.
//! Each face record follows the geometry's triangle order, little endian.
use super::orbit_surface::Surface;
use super::*;
pub(super) fn save(
    cap: &Capture,
    samples: &[&Sample],
    rec: &SfmResult,
    atlas: &texture::Atlas,
    mesh: &Surface,
    output: (&ReconstructVideoOptions, &[Option<Vec<f32>>]),
    profile: Option<&orbit_surface::radial::Profile>,
) -> Result<()> {
    let (opts, maps) = output;
    let dir = cap.dir.join("observations");
    fs::create_dir(&dir)?;
    // Encoding each selected photograph and its depth is independent. Keep
    // the manifest in camera order and publish the index only after every
    // file and digest succeeded. No worker can change a face's bit index.
    let record = |j: usize| -> Result<serde_json::Value> {
        let s = samples[j];
        let id = s.i;
        let mask_path = format!("mask_{id:04}.png");
        s.mask.save(dir.join(&mask_path))?;
        let rgb = if opts.emit_keyframe_rgb {
            let name = format!("source_{id:04}.png");
            s.fr.rgb.save(dir.join(&name))?;
            Some(name)
        } else {
            None
        };
        // A digest of the exact retained file links a material observation to this sample.
        // Do not substitute decoded RGB for a file digest or infer a new view from a crop.
        let file_hash = rgb
            .as_ref()
            .map(|name| fs::read(dir.join(name)).map(|bytes| (cap.hash)(&bytes)))
            .transpose()?;
        let k = rec.intrinsics;
        let depth = if opts.emit_depth {
            if let Some(map) = &maps[j] {
                let max = map
                    .iter()
                    .copied()
                    .filter(|z| z.is_finite())
                    .fold(0f32, f32::max);
                if max > 0. {
                    // A reconstruction unit is relative. Record the conversion explicitly.
                    let step = max / 65535.;
                    let pixels = map
                        .iter()
                        .map(|z| {
                            if z.is_finite() && *z > 0. {
                                (z / step).round().clamp(1., 65535.) as u16
                            } else {
                                0
                            }
                        })
                        .collect();
                    let im = image::ImageBuffer::<image::Luma<u16>, Vec<u16>>::from_raw(
                        k.width, k.height, pixels,
                    )
                    .context("stereo map size")?;
                    let name = format!("stereo_{id:04}.png");
                    im.save(dir.join(&name))?;
                    Some(
                        json!({"file":name,"depth_per_unit":step,"invalid":0,"axis":"camera_z_forward",
                        "encoding":"png_u16","sha256":(cap.hash)(&fs::read(dir.join(&name))?)}),
                    )
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let projection = s.projection;
        let [x, y, r, b] = s.rect;
        let p = if rec.recovery.recovered_frames.contains(&id) {
            "recovered"
        } else {
            "direct"
        };
        let mask_hash = (cap.hash)(s.mask.as_raw());
        let rgb_hash = (cap.hash)(s.fr.rgb.as_raw());
        let pose_revision = (cap.hash)(&serde_json::to_vec(&(
            k.width, k.height, projection, &mask_hash, &rgb_hash,
        ))?);
        let q = foreground::quality::measure(&s.fr.rgb, s.mask);
        Ok(json!({
            "mask_diagnostics":q,"mask_review_score":q.risk(),
            "sample_id":format!("frame-{id}"),"source_sha256":file_hash,"frame_index":id,"time_ms":s.fr.time_ms,"source":"local_video","sample_grid":"upright_decoded",
            "rgb_file":rgb,"depth":depth,"mask_file":mask_path,"rgb8_sha256":rgb_hash,"mask8_sha256":mask_hash,
            "size":[k.width,k.height],"lens_px":[k.fx,k.fy,k.cx,k.cy],
            "pose_revision":pose_revision,"projection":projection,"pose_status":p,
            "solver":s.pose.pose_source,"inliers":s.pose.inliers,"reprojection_px":s.pose.reproj_err_px,
            "crop":[x,y,r-x,b-y],"crop_to_decoded":[[1,0,x],[0,1,y],[0,0,1]],
            "sharpness":s.sharpness,"clipped_fraction":s.clipped,"exposure_gain":atlas.gains[j],"selection_weight":s.weight
        }))
    };
    let mut records = vec![serde_json::Value::Null; samples.len()];
    let chunk = records.len().div_ceil(super::super::workers(5)).max(1);
    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::new();
        for (i, slice) in records.chunks_mut(chunk).enumerate() {
            let record = &record;
            handles.push(scope.spawn(move || -> Result<()> {
                for (offset, entry) in slice.iter_mut().enumerate() {
                    *entry = record(i * chunk + offset)?;
                }
                Ok(())
            }));
        }
        for handle in handles {
            handle
                .join()
                .map_err(|_| anyhow::anyhow!("observation worker panicked"))??;
        }
        Ok(())
    })?;
    let mut faces = Vec::with_capacity(mesh.triangles.len() * 7);
    for i in 0..mesh.triangles.len() {
        faces.extend(mesh.support[i].to_le_bytes());
        faces.extend(atlas.depths[i].to_le_bytes());
        faces.extend(atlas.conflicts[i].to_le_bytes());
        faces.push(atlas.primary[i]);
    }
    let mesh_hash = (cap.hash)(&fs::read(cap.dir.join("object.glb"))?);
    write(&dir.join("faces.bin"), &faces)?;
    let face_hash = (cap.hash)(&faces);
    let revision = (cap.hash)(&serde_json::to_vec(&(&mesh_hash, &records, &face_hash))?);
    let index = json!({
        "schema":"bluedraft.observations.v1","revision":revision,"glb_sha256":mesh_hash,"scale":"relative",
        "coordinate_frame":"right_handed_y_up","projection_convention":"row-major, axial z forward, pixels right/down centered at i+0.5,j+0.5",
        "colour":{"source":"primary","seam_balance":"shared_vertex_low_frequency","balanced_pixels":atlas.balanced_pixels},
        "inferred_profile":profile,"mode":cap.report.mode,"seed_normalized":cap.seed,"frames":records,
        "faces":{"path":"faces.bin","sha256":face_hash,"count":mesh.triangles.len(),"stride":7,
            "order":"GLB triangles","bits":"zero-based index into frames",
            "fields":["visible_views_u16le","stereo_supported_views_u16le","depth_conflict_views_u16le","source_index_u8"],
            "no_source":255,"visibility_is_not_depth":true},
    });
    write(&dir.join("index.json"), &serde_json::to_vec_pretty(&index)?)
}
