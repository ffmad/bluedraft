use crate::{build, Field, Recipe};
// BDE1. All offsets are counts of f32 or u32 words after the eight-word
// header. No host pointers or struct padding cross the worker boundary.
pub fn encode(f: &Field) -> Vec<u8> {
    let words = 8
        + f.n * f.n * 12
        + f.routes.iter().map(|p| 1 + 7 * p.len()).sum::<usize>()
        + f.dressing.len() * 8;
    let mut b = Vec::with_capacity(words * 4);
    b.extend_from_slice(b"BDE1");
    for n in [
        f.n as u32,
        f.routes.len() as u32,
        f.dressing.len() as u32,
        f.span.to_bits(),
        12,
        8,
        0,
    ] {
        b.extend_from_slice(&n.to_le_bytes());
    }
    let put = |v: f32, b: &mut Vec<u8>| b.extend_from_slice(&v.to_le_bytes());
    for i in 0..f.n * f.n {
        put(f.y[i], &mut b);
        for &v in &f.path[i] {
            put(v, &mut b)
        }
        for &v in &f.paint[i] {
            put(v, &mut b)
        }
        put(f.mask[i], &mut b);
        put(f.block[i], &mut b);
        put(f.ao[i], &mut b);
    }
    for line in &f.routes {
        b.extend_from_slice(&(line.len() as u32).to_le_bytes());
        for t in line {
            for v in [t.x, t.y, t.z, t.s, t.tx, t.tz, t.grade] {
                put(v, &mut b)
            }
        }
    }
    for r in &f.dressing {
        for &v in r {
            put(v, &mut b)
        }
    }
    debug_assert_eq!(b.len(), 4 * words);
    b
}
pub fn compile(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let r = Recipe::read(bytes)?;
    build(&r).map(|f| encode(&f))
}

#[cfg(target_arch = "wasm32")]
mod wasm {
    use std::cell::RefCell;
    // Every web worker owns its WebAssembly instance, input and last result.
    // The caller copies the bytes out before requesting the next build.
    thread_local! {
       static INPUT:RefCell<Vec<u8>>=const{RefCell::new(Vec::new())};
       static OUTPUT:RefCell<Vec<u8>>=const{RefCell::new(Vec::new())};
    }
    #[no_mangle]
    pub extern "C" fn reserve_input(n: usize) -> *mut u8 {
        if n > 8 * 1024 * 1024 {
            return std::ptr::null_mut();
        }
        INPUT.with(|v| {
            let mut a = v.borrow_mut();
            a.resize(n, 0);
            a.as_mut_ptr()
        })
    }
    #[no_mangle]
    pub extern "C" fn generate() -> i32 {
        let res = INPUT.with(|v| super::compile(&v.borrow()));
        let (sign, data) = match res {
            Ok(b) => (1, b),
            Err(e) => (-1, e.into_bytes()),
        };
        let n = data.len();
        OUTPUT.with(|v| *v.borrow_mut() = data);
        sign * (n as i32)
    }
    #[no_mangle]
    pub extern "C" fn output() -> *const u8 {
        OUTPUT.with(|v| v.borrow().as_ptr())
    }
}
