//! cargo build --release --target wasm32-unknown-unknown -p bluedraft-spatial --example capture_preview
//! Single-owner buffer. Copy host input after reserve_rgba / reserve_pair and read the
//! borrowed output, report, and masks immediately after solve / solve_pair.
//! Neither pointer survives a subsequent reserve_* or solve* call.
#[cfg(target_arch = "wasm32")]
mod api {
    use bluedraft_spatial::photo::draft::{self, checked_pair_bytes, DraftOutput, MASK_BYTES};
    use std::cell::RefCell;

    struct State {
        buffer: Vec<u8>,
        pending: Option<[u32; 4]>,
        report: Vec<u8>,
        front_matte: Vec<u8>,
        front_mask: Option<[u8; MASK_BYTES]>,
        side_mask: Option<[u8; MASK_BYTES]>,
    }

    impl State {
        const fn new() -> Self {
            Self {
                buffer: Vec::new(),
                pending: None,
                report: Vec::new(),
                front_matte: Vec::new(),
                front_mask: None,
                side_mask: None,
            }
        }
        fn clear_outputs(&mut self) {
            self.pending = None;
            self.report.clear();
            self.front_matte.clear();
            self.front_mask = None;
            self.side_mask = None;
        }
        fn clear_all(&mut self) {
            self.buffer.clear();
            self.clear_outputs();
        }
        fn store_output(&mut self, out: DraftOutput) -> *const u8 {
            self.buffer = out.mesh;
            self.report = out.report;
            self.front_matte = out.front_matte;
            self.front_mask = Some(out.front_mask);
            self.side_mask = out.side_mask;
            self.buffer.as_ptr()
        }
    }

    thread_local! {
        static STATE: RefCell<State> = const { RefCell::new(State::new()) };
    }

    #[no_mangle]
    pub extern "C" fn reserve_rgba(width: u32, height: u32) -> *mut u8 {
        reserve_pair(width, height, 0, 0)
    }

    #[no_mangle]
    pub extern "C" fn reserve_pair(
        width: u32,
        height: u32,
        side_width: u32,
        side_height: u32,
    ) -> *mut u8 {
        STATE.with(|cell| {
            let mut st = cell.borrow_mut();
            st.clear_outputs();
            let Some((front_bytes, side_bytes)) =
                checked_pair_bytes(width, height, side_width, side_height)
            else {
                st.clear_all();
                return std::ptr::null_mut();
            };
            let Some(total) = front_bytes.checked_add(side_bytes) else {
                st.clear_all();
                return std::ptr::null_mut();
            };
            st.buffer.clear();
            st.buffer.resize(total, 0);
            st.pending = Some([width, height, side_width, side_height]);
            st.buffer.as_mut_ptr()
        })
    }

    #[no_mangle]
    pub extern "C" fn solve(width: u32, height: u32, x: f32, y: f32) -> *const u8 {
        let tap = if x.is_finite() && y.is_finite() {
            Some([x.clamp(0., 1.), y.clamp(0., 1.)])
        } else {
            None
        };
        STATE.with(|cell| {
            let mut st = cell.borrow_mut();
            // Equal byte counts can still describe different images. Consume a
            // matching reservation once, before touching the previous response.
            if st.pending.take() != Some([width, height, 0, 0]) {
                st.clear_all();
                return std::ptr::null();
            }
            match draft::solve_single(&st.buffer, width, height, tap) {
                Ok(out) => st.store_output(out),
                Err(_) => {
                    st.clear_all();
                    std::ptr::null()
                }
            }
        })
    }

    #[no_mangle]
    pub extern "C" fn solve_pair(
        width: u32,
        height: u32,
        side_width: u32,
        side_height: u32,
    ) -> *const u8 {
        STATE.with(|cell| {
            let mut st = cell.borrow_mut();
            // Equal byte counts can still describe different images. Consume a
            // matching reservation once, before touching the previous response.
            if st.pending.take() != Some([width, height, side_width, side_height]) {
                st.clear_all();
                return std::ptr::null();
            }
            match draft::solve_pair(&st.buffer, width, height, side_width, side_height) {
                Ok(out) => st.store_output(out),
                Err(_) => {
                    st.clear_all();
                    std::ptr::null()
                }
            }
        })
    }

    #[no_mangle]
    pub extern "C" fn report_ptr() -> *const u8 {
        STATE.with(|cell| {
            let st = cell.borrow();
            if st.report.is_empty() {
                std::ptr::null()
            } else {
                st.report.as_ptr()
            }
        })
    }

    #[no_mangle]
    pub extern "C" fn report_len() -> u32 {
        STATE.with(|cell| cell.borrow().report.len() as u32)
    }

    /// Full input-resolution alpha, one byte per front pixel. This lets a
    /// caller compare an optional edit without resampling the outer boundary.
    #[no_mangle]
    pub extern "C" fn front_matte() -> *const u8 {
        STATE.with(|cell| {
            let st = cell.borrow();
            if st.front_matte.is_empty() {
                std::ptr::null()
            } else {
                st.front_matte.as_ptr()
            }
        })
    }

    #[no_mangle]
    pub extern "C" fn front_mask() -> *const u8 {
        STATE.with(|cell| {
            cell.borrow()
                .front_mask
                .as_ref()
                .map_or(std::ptr::null(), |m| m.as_ptr())
        })
    }

    #[no_mangle]
    pub extern "C" fn side_mask() -> *const u8 {
        STATE.with(|cell| {
            cell.borrow()
                .side_mask
                .as_ref()
                .map_or(std::ptr::null(), |m| m.as_ptr())
        })
    }
}
