//! Safe Rust bridge to the native macOS Apple Media Engine video decoder
//! (`AVAssetReader` compressed demux + async `VTDecompressionSession` + `Accelerate` vImage + NEON).

use super::DecodedVideoFrame;
use anyhow::{anyhow, bail, Result};
use image::{GrayImage, RgbImage};
use std::{
    ffi::{c_char, c_int, c_void, CStr, CString},
    os::unix::ffi::OsStrExt,
    path::Path,
};

const BD_MAC_OK: c_int = 0;
const BD_MAC_UNSUPPORTED: c_int = 1;
const BD_MAC_ABORTED: c_int = -2;

#[repr(C)]
struct BdMacFrame {
    index: u32,
    time_ms: u64,
    width: u32,
    height: u32,
    rgb: *const u8,
    gray: *const u8,
    sharpness: f64,
}

type BdMacFrameCallback = extern "C" fn(*const BdMacFrame, *mut c_void) -> c_int;

extern "C" {
    fn bd_macos_decode_video(
        path: *const c_char,
        sample_fps: f64,
        max_dim: u32,
        max_frames: usize,
        max_workers: u32,
        cb: BdMacFrameCallback,
        ctx: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;
}

pub(super) enum Outcome {
    Decoded,
    Unsupported,
}

struct TrampolineState<'a, F> {
    consume: &'a mut F,
    err: Option<anyhow::Error>,
    panicked: bool,
    emitted: usize,
}

extern "C" fn frame_trampoline<F>(fr: *const BdMacFrame, ctx: *mut c_void) -> c_int
where
    F: FnMut(DecodedVideoFrame) -> Result<()>,
{
    let state = unsafe { &mut *(ctx as *mut TrampolineState<'_, F>) };
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let f = unsafe { &*fr };
        let w = f.width;
        let h = f.height;
        let npx = (w as usize).saturating_mul(h as usize);
        let rgb_slice = unsafe { std::slice::from_raw_parts(f.rgb, npx * 3) };
        let gray_slice = unsafe { std::slice::from_raw_parts(f.gray, npx) };
        let rgb = RgbImage::from_raw(w, h, rgb_slice.to_vec())
            .ok_or_else(|| anyhow!("invalid native RGB buffer ({w}x{h})"))?;
        let gray = GrayImage::from_raw(w, h, gray_slice.to_vec())
            .ok_or_else(|| anyhow!("invalid native gray buffer ({w}x{h})"))?;
        let frame = DecodedVideoFrame {
            index: f.index as usize,
            time_ms: f.time_ms,
            width: w,
            height: h,
            rgb,
            gray,
            sharpness: f.sharpness,
        };
        state.emitted += 1;
        (state.consume)(frame)
    }));
    match res {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            state.err = Some(e);
            1
        }
        Err(_) => {
            state.panicked = true;
            1
        }
    }
}

pub(super) fn try_visit<F>(
    canonical: &Path,
    sample_fps: f64,
    max_dim: u32,
    max_frames: usize,
    max_workers: u32,
    consume: &mut F,
) -> Result<Outcome>
where
    F: FnMut(DecodedVideoFrame) -> Result<()>,
{
    let c_path = match CString::new(canonical.as_os_str().as_bytes()) {
        Ok(p) => p,
        Err(_) => return Ok(Outcome::Unsupported),
    };
    let mut state = TrampolineState {
        consume,
        err: None,
        panicked: false,
        emitted: 0,
    };
    let mut err_buf = [0 as c_char; 256];
    let rc = unsafe {
        bd_macos_decode_video(
            c_path.as_ptr(),
            sample_fps,
            max_dim,
            max_frames,
            max_workers,
            frame_trampoline::<F>,
            (&mut state as *mut TrampolineState<'_, F>).cast::<c_void>(),
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    if state.panicked {
        bail!("frame consumer panicked during native macOS video decode");
    }
    if let Some(e) = state.err {
        return Err(e);
    }
    match rc {
        BD_MAC_OK => Ok(Outcome::Decoded),
        BD_MAC_UNSUPPORTED if state.emitted == 0 => Ok(Outcome::Unsupported),
        BD_MAC_ABORTED => bail!("video decode aborted by consumer"),
        _ => {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            if state.emitted == 0 {
                // Safe to let ffmpeg attempt decoding unusual containers/bitstreams
                Ok(Outcome::Unsupported)
            } else {
                bail!("native macOS decode failed for {}: {msg}", canonical.display())
            }
        }
    }
}
