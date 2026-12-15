//! Shared Apple Metal compute runtime for `bluedraft-spatial` (`field.rs` voxel fusion and
//! `stereo.rs` multi-view plane sweep). Precompiles `.metallib` at build time with zero
//! external Cargo dependencies; honors `BLUEDRAFT_GPU=0` to force CPU NEON fallback/oracle.

/// Returns true if GPU compute is allowed by `BLUEDRAFT_GPU` (default: enabled on macOS Metal).
pub(crate) fn gpu_enabled() -> bool {
    if !gpu_allowed_by_env() {
        return false;
    }
    #[cfg(all(target_os = "macos", bd_has_metal_kernels))]
    {
        macos::ensure_ready()
    }
    #[cfg(not(all(target_os = "macos", bd_has_metal_kernels)))]
    {
        false
    }
}

fn gpu_allowed_by_env() -> bool {
    if let Ok(v) = std::env::var("BLUEDRAFT_GPU") {
        let low = v.trim().to_ascii_lowercase();
        if matches!(low.as_str(), "0" | "false" | "off" | "no" | "cpu") {
            return false;
        }
    }
    true
}

/// Pre-initialize the shared Apple Metal device, precompiled library, and compute PSOs on a
/// background thread so the ~25-35ms one-time Metal startup overlaps with video decode + KLT.
pub(crate) fn warm_up_async() {
    #[cfg(all(target_os = "macos", bd_has_metal_kernels))]
    {
        if !gpu_allowed_by_env() {
            return;
        }
        static STARTED: std::sync::Once = std::sync::Once::new();
        STARTED.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("bd-metal-init".to_string())
                .spawn(|| {
                    let _ = macos::ensure_ready();
                });
        });
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct FieldViewParam {
    pub p0: [f32; 4],
    pub p1: [f32; 4],
    pub p2: [f32; 4],
    pub width: u32,
    pub height: u32,
    pub sdf_offset: u32,
    pub unexp_offset: u32,
    pub depth_offset: u32,
    pub border_mask: u32,
    pub inv_f_px: f32,
    pub weight: f32,
    pub thin_ref_px: f32,
    pub inv_r2: f32,
    pub has_depth: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct FieldVolumeParam {
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub n_views: u32,
    pub n_bricks: u32,
    pub mode: u32,
    pub has_unexp: u32,
    pub use_depth: u32,
    pub voxel_size: f32,
    pub trunc: f32,
    pub origin_x: f32,
    pub origin_y: f32,
    pub origin_z: f32,
    pub max_solid_pts: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct BrickCoord {
    pub x0: u16,
    pub y0: u16,
    pub z0: u16,
    pub _pad: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct StereoImageDesc {
    pub width: u32,
    pub height: u32,
    pub gray_offset: u32,
    pub inside_offset: u32,
    pub chroma_offset: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct StereoWarpDesc {
    pub h0: [f32; 4],
    pub h1: [f32; 4],
    pub h2: [f32; 4],
    pub t_vec: [f32; 4],
    pub img_idx: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct StereoTargetDesc {
    pub ref_img_idx: u32,
    pub warp_offset: u32,
    pub n_warps: u32,
    pub stride: u32,
    pub nx: u32,
    pub ny: u32,
    pub i_lo: u32,
    pub i_hi: u32,
    pub j_lo: u32,
    pub j_hi: u32,
    pub seed_offset: u32,
    pub depth_offset: u32,
    pub near_z: f32,
    pub far_z: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct StereoSweepJob {
    pub target_idx: u32,
    pub si: u16,
    pub sj: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct StereoExpandJob {
    pub target_idx: u32,
    pub x: u16,
    pub y: u16,
    pub obs_z: f32,
}

// Compile-time ABI size assertions matching Metal & C structs byte-for-byte.
const _: () = assert!(std::mem::size_of::<FieldViewParam>() == 96);
const _: () = assert!(std::mem::size_of::<FieldVolumeParam>() == 64);
const _: () = assert!(std::mem::size_of::<BrickCoord>() == 8);
const _: () = assert!(std::mem::size_of::<StereoImageDesc>() == 24);
const _: () = assert!(std::mem::size_of::<StereoWarpDesc>() == 80);
const _: () = assert!(std::mem::size_of::<StereoTargetDesc>() == 64);
const _: () = assert!(std::mem::size_of::<StereoSweepJob>() == 8);
const _: () = assert!(std::mem::size_of::<StereoExpandJob>() == 12);

#[cfg(all(target_os = "macos", bd_has_metal_kernels))]
mod macos {
    use super::*;
    use std::ffi::c_void;

    static METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spatial_kernels.metallib"));

    unsafe extern "C" {
        fn bd_metal_init(metallib_bytes: *const u8, metallib_len: usize) -> i32;

        fn bd_metal_field_create(
            views: *const FieldViewParam,
            n_views: u32,
            bricks: *const BrickCoord,
            n_bricks: u32,
            sdf_buf: *const f32,
            sdf_len: usize,
            depth_buf: *const f32,
            depth_min_buf: *const f32,
            depth_jump_buf: *const f32,
            depth_len: usize,
        ) -> *mut c_void;
        fn bd_metal_field_destroy(session: *mut c_void);
        fn bd_metal_field_stage1(
            session: *mut c_void,
            vol: *const FieldVolumeParam,
            out_solid_pts: *mut f32,
            max_solid_pts: u32,
            out_count: *mut u32,
        ) -> i32;
        fn bd_metal_field_stage2(
            session: *mut c_void,
            vol: *const FieldVolumeParam,
            updated_views: *const FieldViewParam,
            n_views: u32,
            unexp_buf: *const f32,
            unexp_len: usize,
            in_out_values: *mut f32,
            values_len: usize,
        ) -> i32;

        fn bd_metal_stereo_create(
            targets: *const StereoTargetDesc,
            n_targets: u32,
            warps: *const StereoWarpDesc,
            n_warps: u32,
            images: *const StereoImageDesc,
            n_images: u32,
            gray_pool: *const u8,
            gray_len: usize,
            inside_pool: *const u8,
            inside_len: usize,
            chroma_pool: *const i8,
            chroma_len_pairs: usize,
        ) -> *mut c_void;
        fn bd_metal_stereo_destroy(session: *mut c_void);
        fn bd_metal_stereo_sweep(
            session: *mut c_void,
            jobs: *const StereoSweepJob,
            n_jobs: u32,
            out_seeds: *mut f32,
            out_scores: *mut f32,
            total_seeds: usize,
        ) -> i32;
        fn bd_metal_stereo_expand(
            session: *mut c_void,
            jobs: *const StereoExpandJob,
            n_jobs: u32,
            out_depth: *mut f32,
            total_depth: usize,
        ) -> i32;
    }

    pub(super) fn ensure_ready() -> bool {
        unsafe { bd_metal_init(METALLIB.as_ptr(), METALLIB.len()) != 0 }
    }

    pub(crate) struct FieldMetalSession {
        raw: *mut c_void,
    }

    impl FieldMetalSession {
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn new(
            views: &[FieldViewParam],
            bricks: &[BrickCoord],
            sdf_buf: &[f32],
            depth_buf: &[f32],
            depth_min_buf: &[f32],
            depth_jump_buf: &[f32],
        ) -> Option<Self> {
            if !gpu_enabled() || views.is_empty() || bricks.is_empty() || sdf_buf.is_empty() {
                return None;
            }
            let (d_ptr, dm_ptr, dj_ptr, d_len) = if !depth_buf.is_empty() {
                (
                    depth_buf.as_ptr(),
                    depth_min_buf.as_ptr(),
                    depth_jump_buf.as_ptr(),
                    depth_buf.len(),
                )
            } else {
                (std::ptr::null(), std::ptr::null(), std::ptr::null(), 0)
            };
            let raw = unsafe {
                bd_metal_field_create(
                    views.as_ptr(),
                    views.len() as u32,
                    bricks.as_ptr(),
                    bricks.len() as u32,
                    sdf_buf.as_ptr(),
                    sdf_buf.len(),
                    d_ptr,
                    dm_ptr,
                    dj_ptr,
                    d_len,
                )
            };
            if raw.is_null() {
                None
            } else {
                Some(Self { raw })
            }
        }

        pub(crate) fn stage1_solid(
            &mut self,
            vol: &FieldVolumeParam,
            max_solid_pts: usize,
        ) -> Option<Vec<[f32; 3]>> {
            let mut buf = vec![[0.0f32; 3]; max_solid_pts];
            let mut count = 0u32;
            let rc = unsafe {
                bd_metal_field_stage1(
                    self.raw,
                    vol as *const FieldVolumeParam,
                    buf.as_mut_ptr() as *mut f32,
                    max_solid_pts as u32,
                    &mut count as *mut u32,
                )
            };
            if rc != 0 {
                return None;
            }
            let n = (count as usize).min(max_solid_pts);
            buf.truncate(n);
            Some(buf)
        }

        pub(crate) fn stage2_fuse(
            &mut self,
            vol: &FieldVolumeParam,
            updated_views: &[FieldViewParam],
            unexp_buf: &[f32],
            values: &mut [f32],
        ) -> bool {
            let (u_ptr, u_len) = if unexp_buf.is_empty() {
                (std::ptr::null(), 0)
            } else {
                (unexp_buf.as_ptr(), unexp_buf.len())
            };
            let rc = unsafe {
                bd_metal_field_stage2(
                    self.raw,
                    vol as *const FieldVolumeParam,
                    updated_views.as_ptr(),
                    updated_views.len() as u32,
                    u_ptr,
                    u_len,
                    values.as_mut_ptr(),
                    values.len(),
                )
            };
            rc == 0
        }
    }

    impl Drop for FieldMetalSession {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe { bd_metal_field_destroy(self.raw) };
                self.raw = std::ptr::null_mut();
            }
        }
    }

    pub(crate) struct StereoMetalSession {
        raw: *mut c_void,
    }

    impl StereoMetalSession {
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn new(
            targets: &[StereoTargetDesc],
            warps: &[StereoWarpDesc],
            images: &[StereoImageDesc],
            gray_pool: &[u8],
            inside_pool: &[u8],
            chroma_pool: &[[i8; 2]],
        ) -> Option<Self> {
            if !gpu_enabled()
                || targets.is_empty()
                || warps.is_empty()
                || images.is_empty()
                || gray_pool.is_empty()
            {
                return None;
            }
            let (ch_ptr, ch_len) = if chroma_pool.is_empty() {
                (std::ptr::null(), 0)
            } else {
                (chroma_pool.as_ptr() as *const i8, chroma_pool.len())
            };
            let raw = unsafe {
                bd_metal_stereo_create(
                    targets.as_ptr(),
                    targets.len() as u32,
                    warps.as_ptr(),
                    warps.len() as u32,
                    images.as_ptr(),
                    images.len() as u32,
                    gray_pool.as_ptr(),
                    gray_pool.len(),
                    inside_pool.as_ptr(),
                    inside_pool.len(),
                    ch_ptr,
                    ch_len,
                )
            };
            if raw.is_null() {
                None
            } else {
                Some(Self { raw })
            }
        }

        pub(crate) fn sweep(
            &mut self,
            jobs: &[StereoSweepJob],
            out_seeds: &mut [f32],
            out_scores: &mut [f32],
        ) -> bool {
            debug_assert_eq!(out_seeds.len(), out_scores.len());
            let rc = unsafe {
                bd_metal_stereo_sweep(
                    self.raw,
                    jobs.as_ptr(),
                    jobs.len() as u32,
                    out_seeds.as_mut_ptr(),
                    out_scores.as_mut_ptr(),
                    out_seeds.len(),
                )
            };
            rc == 0
        }

        pub(crate) fn expand(
            &mut self,
            jobs: &[StereoExpandJob],
            out_depth: &mut [f32],
        ) -> bool {
            let rc = unsafe {
                bd_metal_stereo_expand(
                    self.raw,
                    jobs.as_ptr(),
                    jobs.len() as u32,
                    out_depth.as_mut_ptr(),
                    out_depth.len(),
                )
            };
            rc == 0
        }
    }

    impl Drop for StereoMetalSession {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe { bd_metal_stereo_destroy(self.raw) };
                self.raw = std::ptr::null_mut();
            }
        }
    }
}

#[cfg(not(all(target_os = "macos", bd_has_metal_kernels)))]
mod macos {
    use super::*;

    pub(crate) struct FieldMetalSession;
    impl FieldMetalSession {
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn new(
            _: &[FieldViewParam],
            _: &[BrickCoord],
            _: &[f32],
            _: &[f32],
            _: &[f32],
            _: &[f32],
        ) -> Option<Self> {
            None
        }
        pub(crate) fn stage1_solid(
            &mut self,
            _: &FieldVolumeParam,
            _: usize,
        ) -> Option<Vec<[f32; 3]>> {
            None
        }
        pub(crate) fn stage2_fuse(
            &mut self,
            _: &FieldVolumeParam,
            _: &[FieldViewParam],
            _: &[f32],
            _: &mut [f32],
        ) -> bool {
            false
        }
    }

    pub(crate) struct StereoMetalSession;
    impl StereoMetalSession {
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn new(
            _: &[StereoTargetDesc],
            _: &[StereoWarpDesc],
            _: &[StereoImageDesc],
            _: &[u8],
            _: &[u8],
            _: &[[i8; 2]],
        ) -> Option<Self> {
            None
        }
        pub(crate) fn sweep(&mut self, _: &[StereoSweepJob], _: &mut [f32], _: &mut [f32]) -> bool {
            false
        }
        pub(crate) fn expand(&mut self, _: &[StereoExpandJob], _: &mut [f32]) -> bool {
            false
        }
    }
}

pub(crate) use macos::{FieldMetalSession, StereoMetalSession};
