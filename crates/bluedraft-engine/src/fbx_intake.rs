//! Phase 2A Pure-Rust Binary FBX 7.4 / 7.5 Static & Skinned Intake (`bluedraft.intake-report.v1`).
//!
//! Clean-room implementation built strictly from the public Kaydara binary FBX container format,
//! RFC 1950/1951 DEFLATE/zlib specification, and glTF 2.0 specification (zero external crates added).
//!
//! Guarantees:
//! - Preserves exact SHA-256 of raw original `.fbx` bytes and emitted `.glb` bytes.
//! - Decodes raw (`encoding=0`) and zlib-compressed (`encoding=1`) typed arrays with strict
//!   allocation and Adler-32 integrity guards.
//! - Extracts GlobalSettings units & axis frame (converting cleanly to glTF right-handed `+Y up`,
//!   SI metres), scene hierarchy, multi-material geometry, normals, V-flipped UVs, embedded
//!   PNG/JPEG textures, skeletal skins (inverse bind matrices + top-4 normalized weights), and
//!   keyframed animation clips (FBX ticks -> seconds, XYZ Euler -> unit quaternions).
//! - Emits a standards-compliant binary `.glb` validated via `gltf::Gltf::from_slice`, paired
//!   with a structured `FbxIntakeReport` explicitly listing EVERY lossy or unsupported feature
//!   (never silently dropping weights > 4, n-gons, external textures, or unsupported deformers).

use anyhow::{bail, ensure, Context, Result};
use glam::{DMat4, DQuat, DVec3};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

pub const INTAKE_REPORT_SCHEMA: &str = "bluedraft.intake-report.v1";

const FBX_MAGIC: &[u8; 23] = b"Kaydara FBX Binary  \x00\x1a\x00";
const FBX_TICKS_PER_SEC: f64 = 46_186_158_000.0;
const MAX_FBX_BYTES: usize = 128 * 1024 * 1024;
const MAX_INFLATE_BYTES: usize = 64 * 1024 * 1024;
const MAX_TOTAL_INFLATE_BYTES: usize = 128 * 1024 * 1024;
const MAX_NODE_DEPTH: usize = 64;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntakeLossItem {
    pub kind: String,
    pub severity: String, // "info" | "warning" | "error"
    pub target: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntakeCounts {
    pub nodes: usize,
    pub meshes: usize,
    pub primitives: usize,
    pub vertices: usize,
    pub triangles: usize,
    pub materials: usize,
    pub embedded_textures: usize,
    pub skins: usize,
    pub joints: usize,
    pub animation_clips: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FbxIntakeReport {
    pub schema: String,
    pub format: String,
    pub fbx_version: u32,
    pub source_sha256: String,
    pub output_glb_sha256: String,
    pub source_units: String,
    pub unit_scale_to_m: f64,
    pub source_up_axis: String,
    pub axis_converted: bool,
    pub lossless: bool,
    pub counts: IntakeCounts,
    pub losses: Vec<IntakeLossItem>,
}

// ============================================================================
// Pure-Rust RFC 1950 (zlib) + RFC 1951 (DEFLATE) Inflater (zero external deps)
// ============================================================================

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u32,
    bit_count: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    fn ensure_bits(&mut self, n: u8) -> Result<()> {
        while self.bit_count < n {
            ensure!(self.byte_pos < self.data.len(), "truncated deflate stream");
            self.bit_buf |= (self.data[self.byte_pos] as u32) << self.bit_count;
            self.byte_pos += 1;
            self.bit_count += 8;
        }
        Ok(())
    }

    fn read_bits(&mut self, n: u8) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure_bits(n)?;
        let val = self.bit_buf & ((1u32 << n) - 1);
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop = self.bit_count % 8;
        self.bit_buf >>= drop;
        self.bit_count -= drop;
    }

    fn read_u16_aligned(&mut self) -> Result<u16> {
        self.align_byte();
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }

    fn remaining_aligned_bytes(&self) -> &'a [u8] {
        let buffered_bytes = (self.bit_count / 8) as usize;
        &self.data[(self.byte_pos - buffered_bytes)..]
    }
}

struct HuffTable {
    max_bits: u8,
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn build(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0u16; 16];
        let mut max_bits = 0u8;
        for &len in lengths {
            ensure!(len <= 15, "invalid huffman code length");
            if len > 0 {
                counts[len as usize] += 1;
                max_bits = max_bits.max(len);
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for bits in 1..=15 {
            offsets[bits] = total;
            total += counts[bits];
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = offsets[len as usize] as usize;
                offsets[len as usize] += 1;
                symbols[idx] = sym as u16;
            }
        }
        Ok(Self {
            max_bits,
            counts,
            symbols,
        })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16> {
        let mut code = 0u32;
        let mut first = 0u32;
        let mut index = 0usize;
        for len in 1..=(self.max_bits as usize) {
            code |= br.read_bits(1)?;
            let count = self.counts[len] as u32;
            if code < first + count {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        bail!("invalid huffman symbol in deflate stream")
    }
}

fn adler32(bytes: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in bytes {
        s1 = (s1 + b as u32) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

fn inflate_zlib(input: &[u8], expected_len: usize, budget_remaining: usize) -> Result<Vec<u8>> {
    ensure!(input.len() >= 6, "zlib stream too short");
    ensure!(expected_len <= MAX_INFLATE_BYTES, "zlib uncompressed size exceeds per-array limit");
    ensure!(
        expected_len <= budget_remaining,
        "aggregate_inflate_budget_exceeded: requested {expected_len} bytes with {budget_remaining} bytes remaining"
    );
    let hard_limit = MAX_INFLATE_BYTES.min(budget_remaining);
    let cmf = input[0];
    let flg = input[1];
    ensure!((cmf & 0x0f) == 8, "unsupported zlib compression method");
    ensure!((((cmf as u16) << 8) | (flg as u16)) % 31 == 0, "invalid zlib header checksum");
    ensure!((flg & 0x20) == 0, "preset zlib dictionary unsupported");

    let mut br = BitReader::new(&input[2..]);
    let mut out = Vec::with_capacity(expected_len.min(4 * 1024 * 1024));

    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let len = br.read_u16_aligned()? as usize;
                let nlen = br.read_u16_aligned()?;
                ensure!((len as u16) ^ nlen == 0xffff, "corrupt stored deflate block length");
                ensure!(out.len() + len <= hard_limit, "aggregate_inflate_budget_exceeded: deflate output limit exceeded");
                for _ in 0..len {
                    out.push(br.read_bits(8)? as u8);
                }
            }
            1 | 2 => {
                let (lit_table, dist_table) = if btype == 1 {
                    let mut ll = [0u8; 288];
                    for x in &mut ll[0..=143] {
                        *x = 8;
                    }
                    for x in &mut ll[144..=255] {
                        *x = 9;
                    }
                    for x in &mut ll[256..=279] {
                        *x = 7;
                    }
                    for x in &mut ll[280..=287] {
                        *x = 8;
                    }
                    let dl = [5u8; 32];
                    (HuffTable::build(&ll)?, HuffTable::build(&dl)?)
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    ensure!(hlit <= 286 && hdist <= 30, "invalid dynamic huffman header");
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_table = HuffTable::build(&cl_lens)?;
                    let total_lens = hlit + hdist;
                    let mut lengths = Vec::with_capacity(total_lens);
                    while lengths.len() < total_lens {
                        let sym = cl_table.decode(&mut br)?;
                        match sym {
                            0..=15 => lengths.push(sym as u8),
                            16 => {
                                let prev = *lengths.last().context("invalid repeat code 16")?;
                                let rep = br.read_bits(2)? as usize + 3;
                                ensure!(lengths.len() + rep <= total_lens, "repeat 16 overflow");
                                lengths.resize(lengths.len() + rep, prev);
                            }
                            17 => {
                                let rep = br.read_bits(3)? as usize + 3;
                                ensure!(lengths.len() + rep <= total_lens, "repeat 17 overflow");
                                lengths.resize(lengths.len() + rep, 0);
                            }
                            18 => {
                                let rep = br.read_bits(7)? as usize + 11;
                                ensure!(lengths.len() + rep <= total_lens, "repeat 18 overflow");
                                lengths.resize(lengths.len() + rep, 0);
                            }
                            _ => bail!("invalid code length symbol {sym}"),
                        }
                    }
                    (
                        HuffTable::build(&lengths[..hlit])?,
                        HuffTable::build(&lengths[hlit..])?,
                    )
                };

                loop {
                    let sym = lit_table.decode(&mut br)?;
                    if sym < 256 {
                        ensure!(out.len() < hard_limit, "aggregate_inflate_budget_exceeded: deflate output limit exceeded");
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let li = (sym - 257) as usize;
                        ensure!(li < 29, "invalid deflate length symbol {sym}");
                        let length = LEN_BASE[li] as usize + br.read_bits(LEN_EXTRA[li])? as usize;
                        let di = dist_table.decode(&mut br)? as usize;
                        ensure!(di < 30, "invalid deflate distance symbol {di}");
                        let dist = DIST_BASE[di] as usize + br.read_bits(DIST_EXTRA[di])? as usize;
                        ensure!(dist > 0 && dist <= out.len(), "deflate back-reference out of range");
                        ensure!(out.len() + length <= hard_limit, "aggregate_inflate_budget_exceeded: deflate output limit exceeded");
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    }
                }
            }
            _ => bail!("invalid deflate block type {btype}"),
        }
        if bfinal != 0 {
            break;
        }
    }

    br.align_byte();
    let tail = br.remaining_aligned_bytes();
    ensure!(tail.len() >= 4, "missing zlib adler32 trailer");
    let expected_adler = u32::from_be_bytes([tail[0], tail[1], tail[2], tail[3]]);
    let actual_adler = adler32(&out);
    ensure!(
        expected_adler == actual_adler,
        "zlib adler32 mismatch (expected {expected_adler:#010x}, got {actual_adler:#010x})"
    );
    ensure!(
        out.len() == expected_len,
        "zlib uncompressed length mismatch (expected {expected_len}, got {})",
        out.len()
    );
    Ok(out)
}

// ============================================================================
// Binary FBX 7.4 / 7.5 AST Parser
// ============================================================================

#[derive(Debug, Clone)]
enum FbxProp {
    #[allow(dead_code)]
    Bool(bool),
    I16(i16),
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
    String(String),
    Bytes(Vec<u8>),
    F32Arr(Vec<f32>),
    F64Arr(Vec<f64>),
    I32Arr(Vec<i32>),
    I64Arr(Vec<i64>),
    #[allow(dead_code)]
    BoolArr(Vec<bool>),
}

impl FbxProp {
    fn as_i64(&self) -> Option<i64> {
        match *self {
            FbxProp::I64(v) => Some(v),
            FbxProp::I32(v) => Some(v as i64),
            FbxProp::I16(v) => Some(v as i64),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match *self {
            FbxProp::F64(v) => Some(v),
            FbxProp::F32(v) => Some(v as f64),
            FbxProp::I64(v) => Some(v as f64),
            FbxProp::I32(v) => Some(v as f64),
            FbxProp::I16(v) => Some(v as f64),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            FbxProp::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_f64_slice(&self) -> Option<Vec<f64>> {
        match self {
            FbxProp::F64Arr(v) => Some(v.clone()),
            FbxProp::F32Arr(v) => Some(v.iter().map(|&x| x as f64).collect()),
            _ => None,
        }
    }

    fn as_i32_slice(&self) -> Option<&[i32]> {
        match self {
            FbxProp::I32Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn as_i64_slice(&self) -> Option<&[i64]> {
        match self {
            FbxProp::I64Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
struct FbxNode {
    name: String,
    props: Vec<FbxProp>,
    children: Vec<FbxNode>,
}

impl FbxNode {
    fn child(&self, name: &str) -> Option<&FbxNode> {
        self.children.iter().find(|c| c.name == name)
    }

    fn children_named<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a FbxNode> {
        self.children.iter().filter(move |c| c.name == name)
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
    total_inflated: usize,
    max_total_inflated: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8], max_total_inflated: usize) -> Self {
        Self {
            data,
            pos: 0,
            total_inflated: 0,
            max_total_inflated,
        }
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(
            self.pos.checked_add(n).is_some_and(|e| e <= self.data.len()),
            "truncated FBX binary stream at offset {}",
            self.pos
        );
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_exact(8)?.try_into().unwrap()))
    }

    fn read_i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.read_exact(2)?.try_into().unwrap()))
    }

    fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }

    fn read_i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.read_exact(8)?.try_into().unwrap()))
    }

    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }

    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.read_exact(8)?.try_into().unwrap()))
    }
}

fn read_array_bytes(cur: &mut Cursor<'_>, elem_size: usize) -> Result<(usize, Vec<u8>)> {
    let count = cur.read_u32()? as usize;
    let encoding = cur.read_u32()?;
    let comp_len = cur.read_u32()? as usize;
    let raw_len = count
        .checked_mul(elem_size)
        .context("FBX array byte size overflow")?;
    ensure!(raw_len <= MAX_INFLATE_BYTES, "FBX array exceeds 64 MiB per-array limit");
    let raw = cur.read_exact(comp_len)?;
    let decoded = match encoding {
        0 => {
            ensure!(comp_len == raw_len, "uncompressed FBX array length mismatch");
            raw.to_vec()
        }
        1 => {
            let remaining = cur.max_total_inflated.saturating_sub(cur.total_inflated);
            ensure!(
                raw_len <= remaining,
                "aggregate_inflate_budget_exceeded: total inflated array bytes would exceed {} bytes (used={}, next={})",
                cur.max_total_inflated,
                cur.total_inflated,
                raw_len
            );
            let out = inflate_zlib(raw, raw_len, remaining)?;
            cur.total_inflated = cur
                .total_inflated
                .checked_add(out.len())
                .context("aggregate inflated byte count overflow")?;
            out
        }
        other => bail!("unsupported FBX array encoding {other}"),
    };
    Ok((count, decoded))
}

fn read_prop(cur: &mut Cursor<'_>) -> Result<FbxProp> {
    let tag = cur.read_u8()?;
    match tag {
        b'Y' => Ok(FbxProp::I16(cur.read_i16()?)),
        b'C' => Ok(FbxProp::Bool((cur.read_u8()? & 1) != 0)),
        b'I' => Ok(FbxProp::I32(cur.read_i32()?)),
        b'F' => Ok(FbxProp::F32(cur.read_f32()?)),
        b'D' => Ok(FbxProp::F64(cur.read_f64()?)),
        b'L' => Ok(FbxProp::I64(cur.read_i64()?)),
        b'S' => {
            let len = cur.read_u32()? as usize;
            let bytes = cur.read_exact(len)?;
            Ok(FbxProp::String(String::from_utf8_lossy(bytes).into_owned()))
        }
        b'R' => {
            let len = cur.read_u32()? as usize;
            let bytes = cur.read_exact(len)?;
            Ok(FbxProp::Bytes(bytes.to_vec()))
        }
        b'f' => {
            let (n, bytes) = read_array_bytes(cur, 4)?;
            let mut out = Vec::with_capacity(n);
            for chunk in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
            }
            Ok(FbxProp::F32Arr(out))
        }
        b'd' => {
            let (n, bytes) = read_array_bytes(cur, 8)?;
            let mut out = Vec::with_capacity(n);
            for chunk in bytes.chunks_exact(8) {
                out.push(f64::from_le_bytes(chunk.try_into().unwrap()));
            }
            Ok(FbxProp::F64Arr(out))
        }
        b'i' => {
            let (n, bytes) = read_array_bytes(cur, 4)?;
            let mut out = Vec::with_capacity(n);
            for chunk in bytes.chunks_exact(4) {
                out.push(i32::from_le_bytes(chunk.try_into().unwrap()));
            }
            Ok(FbxProp::I32Arr(out))
        }
        b'l' => {
            let (n, bytes) = read_array_bytes(cur, 8)?;
            let mut out = Vec::with_capacity(n);
            for chunk in bytes.chunks_exact(8) {
                out.push(i64::from_le_bytes(chunk.try_into().unwrap()));
            }
            Ok(FbxProp::I64Arr(out))
        }
        b'b' => {
            let (n, bytes) = read_array_bytes(cur, 1)?;
            let mut out = Vec::with_capacity(n);
            for b in bytes {
                out.push((b & 1) != 0);
            }
            Ok(FbxProp::BoolArr(out))
        }
        other => bail!("unsupported FBX property type tag 0x{other:02x}"),
    }
}

fn read_node(cur: &mut Cursor<'_>, version: u32, depth: usize) -> Result<Option<FbxNode>> {
    ensure!(depth <= MAX_NODE_DEPTH, "FBX node nesting depth exceeded");
    let is_64 = version >= 7500;
    let (end_offset, num_props, prop_list_len) = if is_64 {
        (cur.read_u64()? as usize, cur.read_u64()? as usize, cur.read_u64()? as usize)
    } else {
        (cur.read_u32()? as usize, cur.read_u32()? as usize, cur.read_u32()? as usize)
    };
    let name_len = cur.read_u8()? as usize;
    if end_offset == 0 && num_props == 0 && prop_list_len == 0 && name_len == 0 {
        return Ok(None);
    }
    ensure!(
        end_offset > cur.pos && end_offset <= cur.data.len(),
        "invalid FBX node end_offset {end_offset}"
    );
    let name = String::from_utf8_lossy(cur.read_exact(name_len)?).into_owned();
    let props_start = cur.pos;
    let mut props = Vec::with_capacity(num_props.min(256));
    for _ in 0..num_props {
        props.push(read_prop(cur)?);
    }
    ensure!(
        cur.pos == props_start + prop_list_len,
        "FBX node '{name}' property list length mismatch"
    );
    let sentinel_len = if is_64 { 25 } else { 13 };
    let mut children = Vec::new();
    while cur.pos < end_offset {
        if end_offset - cur.pos == sentinel_len
            && cur.data[cur.pos..end_offset].iter().all(|&b| b == 0)
        {
            cur.pos = end_offset;
            break;
        }
        match read_node(cur, version, depth + 1)? {
            Some(ch) => children.push(ch),
            None => {
                cur.pos = end_offset;
                break;
            }
        }
    }
    ensure!(cur.pos == end_offset, "FBX node '{name}' did not end at end_offset");
    Ok(Some(FbxNode {
        name,
        props,
        children,
    }))
}

fn parse_fbx_binary(bytes: &[u8], max_total_inflated: usize) -> Result<(u32, Vec<FbxNode>)> {
    ensure!(bytes.len() <= MAX_FBX_BYTES, "FBX file exceeds 128 MiB limit");
    ensure!(bytes.len() >= 27, "FBX file too small (< 27 bytes)");
    if &bytes[..23] != FBX_MAGIC {
        if bytes.starts_with(b"; FBX") || bytes.starts_with(b"FBXHeaderExtension") {
            bail!("ascii_fbx_unsupported: ASCII FBX is not supported; supply binary FBX 7.4/7.5");
        }
        bail!("invalid_fbx_magic: input is not a binary Kaydara FBX file");
    }
    let version = u32::from_le_bytes(bytes[23..27].try_into().unwrap());
    ensure!(
        (7100..=7700).contains(&version),
        "unsupported FBX binary version {version} (expected 7100..=7700)"
    );
    let mut cur = Cursor::new(bytes, max_total_inflated);
    cur.pos = 27;
    let mut roots = Vec::new();
    let sentinel_len = if version >= 7500 { 25 } else { 13 };
    while cur.pos + sentinel_len <= bytes.len() {
        match read_node(&mut cur, version, 0)? {
            Some(n) => roots.push(n),
            None => break,
        }
    }
    Ok((version, roots))
}

// ============================================================================
// FBX Scene Extraction & glTF 2.0 GLB Assembly
// ============================================================================

fn clean_fbx_name(raw: &str) -> String {
    let base = raw.split('\x00').next().unwrap_or(raw).trim();
    if let Some((_, tail)) = base.rsplit_once("::") {
        tail.trim().to_string()
    } else {
        base.to_string()
    }
}

fn read_properties70(node: &FbxNode) -> BTreeMap<String, Vec<FbxProp>> {
    let mut map = BTreeMap::new();
    if let Some(p70) = node.child("Properties70") {
        for p in p70.children_named("P") {
            if let Some(key) = p.props.first().and_then(FbxProp::as_str) {
                map.insert(key.to_string(), p.props.iter().skip(4).cloned().collect());
            }
        }
    }
    map
}

fn prop_vec3(props: &BTreeMap<String, Vec<FbxProp>>, key: &str, default: DVec3) -> DVec3 {
    props
        .get(key)
        .and_then(|v| {
            if v.len() >= 3 {
                Some(DVec3::new(
                    v[0].as_f64()?,
                    v[1].as_f64()?,
                    v[2].as_f64()?,
                ))
            } else {
                None
            }
        })
        .unwrap_or(default)
}

fn prop_f64(props: &BTreeMap<String, Vec<FbxProp>>, key: &str, default: f64) -> f64 {
    props
        .get(key)
        .and_then(|v| v.first()?.as_f64())
        .unwrap_or(default)
}

fn prop_exact_int(props: &BTreeMap<String, Vec<FbxProp>>, key: &str, default: i64) -> Result<i64> {
    let Some(vals) = props.get(key) else {
        return Ok(default);
    };
    let Some(first) = vals.first() else {
        bail!("invalid_global_axis_value: FBX property '{key}' is empty");
    };
    match *first {
        FbxProp::I64(v) => Ok(v),
        FbxProp::I32(v) => Ok(v as i64),
        FbxProp::I16(v) => Ok(v as i64),
        FbxProp::F64(v) => {
            ensure!(
                v.is_finite() && v.abs() <= 1e9 && (v - v.round()).abs() <= 1e-9,
                "invalid_global_axis_value: FBX property '{key}' has non-integer or non-finite value {v}"
            );
            Ok(v.round() as i64)
        }
        FbxProp::F32(v) => {
            let vf = v as f64;
            ensure!(
                vf.is_finite() && vf.abs() <= 1e9 && (vf - vf.round()).abs() <= 1e-6,
                "invalid_global_axis_value: FBX property '{key}' has non-integer or non-finite value {v}"
            );
            Ok(vf.round() as i64)
        }
        _ => bail!("invalid_global_axis_value: FBX property '{key}' has non-numeric type"),
    }
}

fn axis_unit_vec(axis: i64, sign: i64) -> DVec3 {
    let s = if sign >= 0 { 1.0 } else { -1.0 };
    match axis {
        0 => DVec3::new(s, 0.0, 0.0),
        1 => DVec3::new(0.0, s, 0.0),
        _ => DVec3::new(0.0, 0.0, s),
    }
}

fn prop_i64(props: &BTreeMap<String, Vec<FbxProp>>, key: &str, default: i64) -> i64 {
    props
        .get(key)
        .and_then(|v| match v.first()? {
            FbxProp::I64(n) => Some(*n),
            FbxProp::I32(n) => Some(*n as i64),
            FbxProp::I16(n) => Some(*n as i64),
            FbxProp::F64(f) if f.is_finite() && (*f - f.round()).abs() <= 1e-9 => Some(f.round() as i64),
            FbxProp::F32(f) if f.is_finite() && (*f - f.round()).abs() <= 1e-6 => Some(f.round() as i64),
            _ => None,
        })
        .unwrap_or(default)
}

fn euler_ordered_deg_to_quat(deg: DVec3, order: i64) -> DQuat {
    let rx = DQuat::from_rotation_x(deg.x.to_radians());
    let ry = DQuat::from_rotation_y(deg.y.to_radians());
    let rz = DQuat::from_rotation_z(deg.z.to_radians());
    let q = match order {
        0 => rz * ry * rx, // eOrderXYZ
        1 => ry * rz * rx, // eOrderXZY
        2 => rx * rz * ry, // eOrderYZX
        3 => rz * rx * ry, // eOrderYXZ
        4 => ry * rx * rz, // eOrderZXY
        5 => rx * ry * rz, // eOrderZYX
        _ => rz * ry * rx,
    };
    q.normalize()
}

fn mat4_from_fbx_col_major(vals: &[f64]) -> Option<DMat4> {
    if vals.len() != 16 || !vals.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut arr = [0.0f64; 16];
    arr.copy_from_slice(vals);
    Some(DMat4::from_cols_array(&arr))
}

#[derive(Debug, Clone)]
struct FbxModel {
    name: String,
    lcl_translation: DVec3,
    lcl_rotation_deg: DVec3,
    lcl_scaling: DVec3,
    pre_rotation_deg: DVec3,
    post_rotation_deg: DVec3,
    rotation_offset: DVec3,
    rotation_pivot: DVec3,
    scaling_offset: DVec3,
    scaling_pivot: DVec3,
    geom_translation: DVec3,
    geom_rotation_deg: DVec3,
    geom_scaling: DVec3,
    rotation_order: i64,
    inherit_type: i64,
}

impl FbxModel {
    fn has_pivots_or_post_rot(&self) -> bool {
        self.post_rotation_deg.length_squared() > 1e-12
            || self.rotation_offset.length_squared() > 1e-12
            || self.rotation_pivot.length_squared() > 1e-12
            || self.scaling_offset.length_squared() > 1e-12
            || self.scaling_pivot.length_squared() > 1e-12
    }

    fn full_local_matrix(&self) -> DMat4 {
        let t = DMat4::from_translation(self.lcl_translation);
        let roff = DMat4::from_translation(self.rotation_offset);
        let rp = DMat4::from_translation(self.rotation_pivot);
        let rp_inv = DMat4::from_translation(-self.rotation_pivot);
        let rpre = DMat4::from_quat(euler_ordered_deg_to_quat(self.pre_rotation_deg, 0));
        let r = DMat4::from_quat(euler_ordered_deg_to_quat(self.lcl_rotation_deg, self.rotation_order));
        let rpost_inv = DMat4::from_quat(euler_ordered_deg_to_quat(self.post_rotation_deg, 0).inverse());
        let soff = DMat4::from_translation(self.scaling_offset);
        let sp = DMat4::from_translation(self.scaling_pivot);
        let sp_inv = DMat4::from_translation(-self.scaling_pivot);
        let s = DMat4::from_scale(self.lcl_scaling);
        t * roff * rp * rpre * r * rpost_inv * rp_inv * soff * sp * s * sp_inv
    }
}

#[derive(Debug, Clone)]
struct FbxMaterial {
    name: String,
    base_color: [f32; 4],
    metallic: f32,
    roughness: f32,
    emissive: [f32; 3],
}

#[derive(Debug, Clone)]
struct FbxTexture {
    name: String,
    filename: String,
}

#[derive(Debug, Clone)]
struct FbxVideo {
    filename: String,
    content: Option<Vec<u8>>,
}

#[derive(Debug, Clone)]
struct FbxGeometry {
    vertices: Vec<DVec3>,
    poly_indices: Vec<i32>,
    normals: Option<(String, String, Vec<f64>, Vec<i32>)>,
    uvs: Option<(String, String, Vec<f64>, Vec<i32>)>,
    mat_mapping: Option<(String, Vec<i32>)>,
}

#[derive(Debug, Clone)]
struct FbxCluster {
    name: String,
    indexes: Vec<i32>,
    weights: Vec<f64>,
    transform: DMat4,
    transform_link: DMat4,
    has_transform: bool,
    has_transform_link: bool,
}

#[derive(Debug, Clone)]
struct FbxAnimCurve {
    times_s: Vec<f32>,
    values: Vec<f64>,
}

fn pad_bin_4(bin: &mut Vec<u8>) {
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
}

fn push_buffer_view(
    views: &mut Vec<Value>,
    bin: &mut Vec<u8>,
    data: &[u8],
    target: Option<u32>,
) -> usize {
    pad_bin_4(bin);
    let offset = bin.len();
    bin.extend_from_slice(data);
    let idx = views.len();
    let mut v = json!({
        "buffer": 0,
        "byteOffset": offset,
        "byteLength": data.len(),
    });
    if let Some(t) = target {
        v["target"] = json!(t);
    }
    views.push(v);
    idx
}

fn detect_image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        Some("image/jpeg")
    } else {
        None
    }
}

fn encode_glb(root_json: &Value, bin: &[u8]) -> Result<Vec<u8>> {
    let mut json_bytes = serde_json::to_vec(root_json)?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let mut bin_bytes = bin.to_vec();
    while bin_bytes.len() % 4 != 0 {
        bin_bytes.push(0);
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin_bytes.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes()); // JSON
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes()); // BIN
    out.extend_from_slice(&bin_bytes);
    Ok(out)
}

/// Import a binary `.fbx` file into a validated right-handed `+Y up` metre `.glb`
/// plus an explicit structured `FbxIntakeReport` detailing provenance, transforms,
/// counts, and any lossy/unsupported features.
pub fn import_fbx_bytes(fbx_bytes: &[u8]) -> Result<(Vec<u8>, FbxIntakeReport)> {
    import_fbx_bytes_with_budget(fbx_bytes, MAX_TOTAL_INFLATE_BYTES)
}

fn import_fbx_bytes_with_budget(
    fbx_bytes: &[u8],
    max_total_inflated: usize,
) -> Result<(Vec<u8>, FbxIntakeReport)> {
    let source_sha256 = crate::digest::sha256_hex(fbx_bytes);
    let (version, roots) = parse_fbx_binary(fbx_bytes, max_total_inflated)?;

    let mut losses: Vec<IntakeLossItem> = Vec::new();

    // 1. Parse GlobalSettings (units & coordinate axis frame with strict integer/range/handedness validation)
    let mut unit_scale_cm = 1.0f64; // FBX default = 1.0 cm per unit
    let mut up_axis = 1i64; // 0=X, 1=Y, 2=Z
    let mut up_sign = 1i64;
    let mut explicit_front: Option<(i64, i64)> = None;
    let mut explicit_coord: Option<(i64, i64)> = None;
    if let Some(gs) = roots.iter().find(|n| n.name == "GlobalSettings") {
        let p = read_properties70(gs);
        unit_scale_cm = prop_f64(&p, "UnitScaleFactor", 1.0);
        ensure!(
            unit_scale_cm.is_finite() && unit_scale_cm > 0.0 && unit_scale_cm <= 1e6,
            "invalid FBX UnitScaleFactor {unit_scale_cm}"
        );
        up_axis = prop_exact_int(&p, "UpAxis", 1)?;
        up_sign = prop_exact_int(&p, "UpAxisSign", 1)?;
        ensure!(
            (0..=2).contains(&up_axis),
            "invalid_global_axis_value: UpAxis={up_axis} out of range 0..=2"
        );
        ensure!(
            up_sign == 1 || up_sign == -1,
            "invalid_global_axis_value: UpAxisSign={up_sign} must be -1 or 1"
        );
        if p.contains_key("FrontAxis") || p.contains_key("FrontAxisSign") {
            let fa = prop_exact_int(&p, "FrontAxis", if up_axis == 2 { 1 } else { 2 })?;
            let fs = prop_exact_int(&p, "FrontAxisSign", if up_axis == 2 { -1 } else { 1 })?;
            ensure!(
                (0..=2).contains(&fa),
                "invalid_global_axis_value: FrontAxis={fa} out of range 0..=2"
            );
            ensure!(
                fs == 1 || fs == -1,
                "invalid_global_axis_value: FrontAxisSign={fs} must be -1 or 1"
            );
            explicit_front = Some((fa, fs));
        }
        if p.contains_key("CoordAxis") || p.contains_key("CoordAxisSign") {
            let ca = prop_exact_int(&p, "CoordAxis", if up_axis == 0 { 1 } else { 0 })?;
            let cs = prop_exact_int(&p, "CoordAxisSign", 1)?;
            ensure!(
                (0..=2).contains(&ca),
                "invalid_global_axis_value: CoordAxis={ca} out of range 0..=2"
            );
            ensure!(
                cs == 1 || cs == -1,
                "invalid_global_axis_value: CoordAxisSign={cs} must be -1 or 1"
            );
            explicit_coord = Some((ca, cs));
        }
    } else {
        losses.push(IntakeLossItem {
            kind: "missing_global_settings".into(),
            severity: "warning".into(),
            target: "GlobalSettings".into(),
            detail: "FBX lacks GlobalSettings; defaulted to cm (+Y up)".into(),
        });
    }
    let unit_scale_to_m = unit_scale_cm * 0.01;
    let source_units = if (unit_scale_cm - 1.0).abs() < 1e-4 {
        "cm".to_string()
    } else if (unit_scale_cm - 0.1).abs() < 1e-4 {
        "mm".to_string()
    } else if (unit_scale_cm - 100.0).abs() < 1e-3 {
        "m".to_string()
    } else if (unit_scale_cm - 2.54).abs() < 1e-3 {
        "in".to_string()
    } else {
        format!("custom({unit_scale_cm:.4}cm)")
    };

    let (source_up_axis, default_rot, default_converted, def_coord, def_front) = match (up_axis, up_sign) {
        (1, 1) => ("+Y".to_string(), DQuat::IDENTITY, false, (0, 1), (2, 1)),
        (1, _) => ("-Y".to_string(), DQuat::from_rotation_x(std::f64::consts::PI), true, (0, 1), (2, -1)),
        (2, 1) => ("+Z".to_string(), DQuat::from_rotation_x(-std::f64::consts::FRAC_PI_2), true, (0, 1), (1, -1)),
        (2, _) => ("-Z".to_string(), DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2), true, (0, 1), (1, 1)),
        (0, 1) => ("+X".to_string(), DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2), true, (1, -1), (2, 1)),
        _ => ("-X".to_string(), DQuat::from_rotation_z(-std::f64::consts::FRAC_PI_2), true, (1, 1), (2, 1)),
    };
    let (axis_rot, axis_converted) = if explicit_front.is_some() || explicit_coord.is_some() {
        let (fa, fs) = explicit_front.unwrap_or(def_front);
        let (ca, cs) = explicit_coord.unwrap_or(def_coord);
        ensure!(
            fa != up_axis && ca != up_axis && ca != fa,
            "invalid_global_axis_frame: UpAxis({up_axis}), FrontAxis({fa}), CoordAxis({ca}) are not mutually orthogonal"
        );
        let src_r = axis_unit_vec(ca, cs);
        let src_u = axis_unit_vec(up_axis, up_sign);
        let src_f = axis_unit_vec(fa, fs);
        let det = src_r.cross(src_u).dot(src_f);
        if det > 0.5 {
            // Exact right-handed orthonormal rotation mapping (src_r, src_u, src_f) -> (+X, +Y, +Z)
            let rot_mat = glam::DMat3::from_cols(src_r, src_u, src_f).transpose();
            let q = DQuat::from_mat3(&rot_mat).normalize();
            let conv = (1.0 - q.w.abs()) > 1e-6;
            (q, conv)
        } else {
            // Left-handed or mismatched Front/Coord handedness: cannot be represented by rigid rotation without mirroring winding!
            losses.push(IntakeLossItem {
                kind: "unsupported_coord_front_handedness".into(),
                severity: "warning".into(),
                target: "GlobalSettings".into(),
                detail: format!(
                    "FBX GlobalSettings axis frame (Up={up_axis}*{up_sign}, Front={fa}*{fs}, Coord={ca}*{cs}) is left-handed (det={det:.1}); aligned UpAxis rigidly without mirroring"
                ),
            });
            (default_rot, default_converted)
        }
    } else {
        (default_rot, default_converted)
    };
    let root_conv_mat = DMat4::from_scale_rotation_translation(
        DVec3::splat(unit_scale_to_m),
        axis_rot,
        DVec3::ZERO,
    );

    // 2. Parse Objects
    let mut models: BTreeMap<i64, FbxModel> = BTreeMap::new();
    let mut model_order: Vec<i64> = Vec::new();
    let mut geometries: BTreeMap<i64, FbxGeometry> = BTreeMap::new();
    let mut materials: BTreeMap<i64, FbxMaterial> = BTreeMap::new();
    let mut textures: BTreeMap<i64, FbxTexture> = BTreeMap::new();
    let mut videos: BTreeMap<i64, FbxVideo> = BTreeMap::new();
    let mut skins: BTreeSet<i64> = BTreeSet::new();
    let mut clusters: BTreeMap<i64, FbxCluster> = BTreeMap::new();
    let mut anim_stacks: BTreeMap<i64, String> = BTreeMap::new();
    let mut anim_layers: BTreeSet<i64> = BTreeSet::new();
    let mut anim_curve_nodes: BTreeMap<i64, String> = BTreeMap::new();
    let mut anim_curves: BTreeMap<i64, FbxAnimCurve> = BTreeMap::new();

    if let Some(objs) = roots.iter().find(|n| n.name == "Objects") {
        for obj in &objs.children {
            let id = obj.props.first().and_then(FbxProp::as_i64).unwrap_or(0);
            let raw_name = obj.props.get(1).and_then(FbxProp::as_str).unwrap_or("");
            let subtype = obj.props.get(2).and_then(FbxProp::as_str).unwrap_or("");
            let name = clean_fbx_name(raw_name);

            match obj.name.as_str() {
                "Model" => {
                    let p = read_properties70(obj);
                    let rot_order = prop_i64(&p, "RotationOrder", 0);
                    if !(0..=5).contains(&rot_order) {
                        losses.push(IntakeLossItem {
                            kind: "custom_rotation_order".into(),
                            severity: "warning".into(),
                            target: name.clone(),
                            detail: format!("Non-standard FBX RotationOrder ({rot_order}) approximated as XYZ"),
                        });
                    }
                    models.insert(
                        id,
                        FbxModel {
                            name: if name.is_empty() { format!("node_{id}") } else { name },
                            lcl_translation: prop_vec3(&p, "Lcl Translation", DVec3::ZERO),
                            lcl_rotation_deg: prop_vec3(&p, "Lcl Rotation", DVec3::ZERO),
                            lcl_scaling: prop_vec3(&p, "Lcl Scaling", DVec3::ONE),
                            pre_rotation_deg: prop_vec3(&p, "PreRotation", DVec3::ZERO),
                            post_rotation_deg: prop_vec3(&p, "PostRotation", DVec3::ZERO),
                            rotation_offset: prop_vec3(&p, "RotationOffset", DVec3::ZERO),
                            rotation_pivot: prop_vec3(&p, "RotationPivot", DVec3::ZERO),
                            scaling_offset: prop_vec3(&p, "ScalingOffset", DVec3::ZERO),
                            scaling_pivot: prop_vec3(&p, "ScalingPivot", DVec3::ZERO),
                            geom_translation: prop_vec3(&p, "GeometricTranslation", DVec3::ZERO),
                            geom_rotation_deg: prop_vec3(&p, "GeometricRotation", DVec3::ZERO),
                            geom_scaling: prop_vec3(&p, "GeometricScaling", DVec3::ONE),
                            rotation_order: rot_order,
                            inherit_type: prop_i64(&p, "InheritType", 1),
                        },
                    );
                    model_order.push(id);
                }
                "Geometry" if subtype == "Mesh" => {
                    let verts_raw = obj
                        .child("Vertices")
                        .and_then(|n| n.props.first()?.as_f64_slice())
                        .unwrap_or_default();
                    ensure!(verts_raw.len() % 3 == 0, "FBX Geometry '{name}' Vertices not divisible by 3");
                    let mut vertices = Vec::with_capacity(verts_raw.len() / 3);
                    for ch in verts_raw.chunks_exact(3) {
                        let v = DVec3::new(ch[0], ch[1], ch[2]);
                        ensure!(v.is_finite(), "non-finite vertex in FBX Geometry '{name}'");
                        vertices.push(v);
                    }
                    let poly_indices = obj
                        .child("PolygonVertexIndex")
                        .and_then(|n| n.props.first()?.as_i32_slice())
                        .map(|s| s.to_vec())
                        .unwrap_or_default();

                    let normals = obj.child("LayerElementNormal").and_then(|le| {
                        let map_type = le.child("MappingInformationType")?.props.first()?.as_str()?.to_string();
                        let ref_type = le.child("ReferenceInformationType")?.props.first()?.as_str()?.to_string();
                        let arr = le.child("Normals")?.props.first()?.as_f64_slice()?;
                        let idx = le
                            .child("NormalsIndex")
                            .and_then(|n| n.props.first()?.as_i32_slice())
                            .map(|s| s.to_vec())
                            .unwrap_or_default();
                        Some((map_type, ref_type, arr, idx))
                    });

                    let uvs = obj.child("LayerElementUV").and_then(|le| {
                        let map_type = le.child("MappingInformationType")?.props.first()?.as_str()?.to_string();
                        let ref_type = le.child("ReferenceInformationType")?.props.first()?.as_str()?.to_string();
                        let arr = le.child("UV")?.props.first()?.as_f64_slice()?;
                        let idx = le
                            .child("UVIndex")
                            .and_then(|n| n.props.first()?.as_i32_slice())
                            .map(|s| s.to_vec())
                            .unwrap_or_default();
                        Some((map_type, ref_type, arr, idx))
                    });

                    let mat_mapping = obj.child("LayerElementMaterial").and_then(|le| {
                        let map_type = le.child("MappingInformationType")?.props.first()?.as_str()?.to_string();
                        let idx = le
                            .child("Materials")
                            .and_then(|n| n.props.first()?.as_i32_slice())
                            .map(|s| s.to_vec())
                            .unwrap_or_default();
                        Some((map_type, idx))
                    });

                    geometries.insert(
                        id,
                        FbxGeometry {
                            vertices,
                            poly_indices,
                            normals,
                            uvs,
                            mat_mapping,
                        },
                    );
                }
                "Material" => {
                    let p = read_properties70(obj);
                    let diff = prop_vec3(&p, "DiffuseColor", prop_vec3(&p, "BaseColor", DVec3::splat(0.8)));
                    let opacity = prop_f64(&p, "Opacity", 1.0 - prop_f64(&p, "TransparencyFactor", 0.0)).clamp(0.0, 1.0);
                    let metallic = prop_f64(&p, "Metallic", prop_f64(&p, "Reflectivity", 0.0)).clamp(0.0, 1.0);
                    let roughness = if p.contains_key("Roughness") {
                        prop_f64(&p, "Roughness", 0.5).clamp(0.04, 1.0)
                    } else {
                        let shininess = prop_f64(&p, "Shininess", 20.0).max(0.0);
                        (2.0 / (shininess + 2.0)).sqrt().clamp(0.08, 1.0)
                    };
                    let em = prop_vec3(&p, "EmissiveColor", DVec3::ZERO);
                    let em_f = prop_f64(&p, "EmissiveFactor", 1.0).max(0.0);
                    materials.insert(
                        id,
                        FbxMaterial {
                            name: if name.is_empty() { format!("mat_{id}") } else { name },
                            base_color: [diff.x as f32, diff.y as f32, diff.z as f32, opacity as f32],
                            metallic: metallic as f32,
                            roughness: roughness as f32,
                            emissive: [(em.x * em_f) as f32, (em.y * em_f) as f32, (em.z * em_f) as f32],
                        },
                    );
                }
                "Texture" => {
                    let filename = obj
                        .child("RelativeFilename")
                        .or_else(|| obj.child("FileName"))
                        .and_then(|n| n.props.first()?.as_str())
                        .unwrap_or("")
                        .to_string();
                    textures.insert(id, FbxTexture { name, filename });
                }
                "Video" => {
                    let filename = obj
                        .child("RelativeFilename")
                        .or_else(|| obj.child("FileName"))
                        .and_then(|n| n.props.first()?.as_str())
                        .unwrap_or("")
                        .to_string();
                    let content = obj.child("Content").and_then(|n| match n.props.first()? {
                        FbxProp::Bytes(b) if !b.is_empty() => Some(b.clone()),
                        _ => None,
                    });
                    videos.insert(id, FbxVideo { filename, content });
                }
                "Deformer" => match subtype {
                    "Skin" => {
                        skins.insert(id);
                    }
                    "Cluster" => {
                        let indexes = obj
                            .child("Indexes")
                            .and_then(|n| n.props.first()?.as_i32_slice())
                            .map(|s| s.to_vec())
                            .unwrap_or_default();
                        let weights = obj
                            .child("Weights")
                            .and_then(|n| n.props.first()?.as_f64_slice())
                            .unwrap_or_default();
                        let transform_opt = obj
                            .child("Transform")
                            .and_then(|n| n.props.first()?.as_f64_slice())
                            .and_then(|s| mat4_from_fbx_col_major(&s));
                        let transform_link_opt = obj
                            .child("TransformLink")
                            .and_then(|n| n.props.first()?.as_f64_slice())
                            .and_then(|s| mat4_from_fbx_col_major(&s));
                        clusters.insert(
                            id,
                            FbxCluster {
                                name: if name.is_empty() { format!("cluster_{id}") } else { name },
                                indexes,
                                weights,
                                has_transform: transform_opt.is_some(),
                                has_transform_link: transform_link_opt.is_some(),
                                transform: transform_opt.unwrap_or(DMat4::IDENTITY),
                                transform_link: transform_link_opt.unwrap_or(DMat4::IDENTITY),
                            },
                        );
                    }
                    other => {
                        losses.push(IntakeLossItem {
                            kind: "unsupported_deformer".into(),
                            severity: "warning".into(),
                            target: name,
                            detail: format!("Deformer subtype '{other}' is not converted to glTF"),
                        });
                    }
                },
                "AnimationStack" => {
                    anim_stacks.insert(id, if name.is_empty() { format!("clip_{id}") } else { name });
                }
                "AnimationLayer" => {
                    anim_layers.insert(id);
                }
                "AnimationCurveNode" => {
                    anim_curve_nodes.insert(id, name);
                }
                "AnimationCurve" => {
                    let times_raw = obj
                        .child("KeyTime")
                        .and_then(|n| n.props.first()?.as_i64_slice())
                        .map(|s| s.to_vec())
                        .unwrap_or_default();
                    let vals_raw = obj
                        .child("KeyValueFloat")
                        .and_then(|n| n.props.first()?.as_f64_slice())
                        .unwrap_or_default();
                    if times_raw.len() == vals_raw.len() && !times_raw.is_empty() {
                        let times_s: Vec<f32> = times_raw
                            .iter()
                            .map(|&tk| (tk as f64 / FBX_TICKS_PER_SEC) as f32)
                            .collect();
                        anim_curves.insert(
                            id,
                            FbxAnimCurve {
                                times_s,
                                values: vals_raw,
                            },
                        );
                    }
                }
                "NodeAttribute" => {
                    if !matches!(subtype, "" | "Null" | "LimbNode" | "Root" | "Skeleton") {
                        losses.push(IntakeLossItem {
                            kind: "unsupported_node_attribute".into(),
                            severity: "info".into(),
                            target: name,
                            detail: format!("FBX NodeAttribute subtype '{subtype}' omitted from glTF"),
                        });
                    }
                }
                _ => {}
            }
        }
    }

    ensure!(!models.is_empty() && !geometries.is_empty(), "FBX contains no meshes");

    // 3. Parse Connections (OO and OP)
    let mut model_parent: BTreeMap<i64, i64> = BTreeMap::new();
    let mut model_geoms: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    let mut model_mats: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    let mut mat_textures: BTreeMap<i64, Vec<(String, i64)>> = BTreeMap::new();
    let mut tex_video: BTreeMap<i64, i64> = BTreeMap::new();
    let mut geom_skins: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    let mut skin_clusters: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    let mut cluster_bone: BTreeMap<i64, i64> = BTreeMap::new();
    let mut stack_layers: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    let mut layer_cnodes: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    let mut cnode_target: BTreeMap<i64, (i64, String)> = BTreeMap::new();
    let mut cnode_curves: BTreeMap<i64, BTreeMap<String, i64>> = BTreeMap::new();

    if let Some(conns) = roots.iter().find(|n| n.name == "Connections") {
        for c in conns.children_named("C") {
            let kind = c.props.first().and_then(FbxProp::as_str).unwrap_or("");
            let child = c.props.get(1).and_then(FbxProp::as_i64).unwrap_or(0);
            let parent = c.props.get(2).and_then(FbxProp::as_i64).unwrap_or(0);
            let prop_name = c.props.get(3).and_then(FbxProp::as_str).unwrap_or("").to_string();

            if kind == "OO" {
                if models.contains_key(&child) && models.contains_key(&parent) {
                    model_parent.insert(child, parent);
                } else if models.contains_key(&child)
                    && parent != 0
                    && !clusters.contains_key(&parent)
                    && !skins.contains(&parent)
                {
                    losses.push(IntakeLossItem {
                        kind: "missing_parent_node".into(),
                        severity: "warning".into(),
                        target: models[&child].name.clone(),
                        detail: format!("Model references missing parent object id {parent}; promoted to root"),
                    });
                } else if geometries.contains_key(&child) && models.contains_key(&parent) {
                    model_geoms.entry(parent).or_default().push(child);
                } else if materials.contains_key(&child) && models.contains_key(&parent) {
                    model_mats.entry(parent).or_default().push(child);
                } else if videos.contains_key(&child) && textures.contains_key(&parent) {
                    tex_video.insert(parent, child);
                } else if skins.contains(&child) && geometries.contains_key(&parent) {
                    geom_skins.entry(parent).or_default().push(child);
                } else if clusters.contains_key(&child) && skins.contains(&parent) {
                    skin_clusters.entry(parent).or_default().push(child);
                } else if models.contains_key(&child) && clusters.contains_key(&parent) {
                    cluster_bone.insert(parent, child);
                } else if anim_layers.contains(&child) && anim_stacks.contains_key(&parent) {
                    stack_layers.entry(parent).or_default().push(child);
                } else if anim_curve_nodes.contains_key(&child) && anim_layers.contains(&parent) {
                    layer_cnodes.entry(parent).or_default().push(child);
                }
            } else if kind == "OP" {
                if textures.contains_key(&child) && materials.contains_key(&parent) {
                    mat_textures.entry(parent).or_default().push((prop_name, child));
                } else if anim_curve_nodes.contains_key(&child) && models.contains_key(&parent) {
                    cnode_target.insert(child, (parent, prop_name));
                } else if anim_curves.contains_key(&child) && anim_curve_nodes.contains_key(&parent) {
                    cnode_curves.entry(parent).or_default().insert(prop_name, child);
                }
            }
        }
    }

    // Guard cyclic Model -> Model parent hierarchies (glTF node graph MUST be an acyclic forest!)
    for &start_mid in &model_order {
        let mut seen_chain: BTreeSet<i64> = BTreeSet::new();
        let mut cur_id = start_mid;
        while let Some(&pid) = model_parent.get(&cur_id) {
            if !seen_chain.insert(cur_id) || pid == cur_id {
                bail!(
                    "cyclic_fbx_hierarchy: cyclic Model parent chain detected involving '{}' (id={})",
                    models[&cur_id].name,
                    cur_id
                );
            }
            cur_id = pid;
        }
    }

    // Track which models are animated so pivot/offset loss guards distinguish static vs animated nodes
    let mut animated_models: BTreeSet<i64> = BTreeSet::new();
    for &(target_mid, _) in cnode_target.values() {
        animated_models.insert(target_mid);
    }

    // 4. Build glTF 2.0 buffers, images, textures, materials, nodes, meshes, skins, animations
    let mut bin: Vec<u8> = Vec::new();
    let mut buffer_views: Vec<Value> = Vec::new();
    let mut accessors: Vec<Value> = Vec::new();
    let mut gltf_images: Vec<Value> = Vec::new();
    let mut gltf_textures: Vec<Value> = Vec::new();
    let mut gltf_materials: Vec<Value> = Vec::new();
    let mut gltf_meshes: Vec<Value> = Vec::new();
    let mut gltf_skins: Vec<Value> = Vec::new();
    let mut gltf_anims: Vec<Value> = Vec::new();

    // Embed supported PNG/JPEG textures and report unembedded external textures cleanly
    let mut fbx_tex_to_gltf: BTreeMap<i64, usize> = BTreeMap::new();
    for (&tid, tex) in &textures {
        let vid = tex_video.get(&tid).and_then(|id| videos.get(id));
        if let Some(v) = vid {
            if let Some(bytes) = &v.content {
                if let Some(mime) = detect_image_mime(bytes) {
                    let bv = push_buffer_view(&mut buffer_views, &mut bin, bytes, None);
                    let img_idx = gltf_images.len();
                    gltf_images.push(json!({
                        "bufferView": bv,
                        "mimeType": mime,
                    }));
                    let tex_idx = gltf_textures.len();
                    gltf_textures.push(json!({ "source": img_idx }));
                    fbx_tex_to_gltf.insert(tid, tex_idx);
                } else {
                    losses.push(IntakeLossItem {
                        kind: "unsupported_texture_format".into(),
                        severity: "warning".into(),
                        target: tex.name.clone(),
                        detail: format!("Embedded video '{}' is not PNG/JPEG", v.filename),
                    });
                }
            } else {
                losses.push(IntakeLossItem {
                    kind: "external_texture_unembedded".into(),
                    severity: "warning".into(),
                    target: tex.name.clone(),
                    detail: format!("External texture '{}' not embedded in FBX", v.filename),
                });
            }
        } else if !tex.filename.is_empty() {
            losses.push(IntakeLossItem {
                kind: "external_texture_unembedded".into(),
                severity: "warning".into(),
                target: tex.name.clone(),
                detail: format!("External texture '{}' has no embedded Video Content", tex.filename),
            });
        }
    }

    let mut fbx_mat_to_gltf: BTreeMap<i64, usize> = BTreeMap::new();
    for (&mid, mat) in &materials {
        let mut pbr = json!({
            "baseColorFactor": mat.base_color,
            "metallicFactor": mat.metallic,
            "roughnessFactor": mat.roughness,
        });
        let mut mat_obj = json!({
            "name": mat.name,
            "pbrMetallicRoughness": pbr,
        });
        if mat.base_color[3] < 0.999 {
            mat_obj["alphaMode"] = json!("BLEND");
        }
        if mat.emissive.iter().any(|&x| x > 1e-4) {
            mat_obj["emissiveFactor"] = json!(mat.emissive);
        }
        if let Some(tlinks) = mat_textures.get(&mid) {
            for (prop, tid) in tlinks {
                if let Some(&gt) = fbx_tex_to_gltf.get(tid) {
                    if prop.contains("Diffuse") || prop.contains("BaseColor") {
                        mat_obj["pbrMetallicRoughness"]["baseColorTexture"] = json!({ "index": gt });
                    } else if prop.contains("Normal") || prop.contains("Bump") {
                        mat_obj["normalTexture"] = json!({ "index": gt });
                    } else if prop.contains("Emissive") {
                        mat_obj["emissiveTexture"] = json!({ "index": gt });
                    } else {
                        losses.push(IntakeLossItem {
                            kind: "unsupported_texture_slot".into(),
                            severity: "info".into(),
                            target: mat.name.clone(),
                            detail: format!("FBX texture slot '{prop}' not mapped to core glTF PBR"),
                        });
                    }
                }
            }
        }
        let _ = &mut pbr;
        let idx = gltf_materials.len();
        gltf_materials.push(mat_obj);
        fbx_mat_to_gltf.insert(mid, idx);
    }

    // Reserve node index 0 as a canonical conversion root if axis or unit scaling is needed
    let mut gltf_nodes: Vec<Value> = Vec::new();
    let needs_root_wrapper = axis_converted || (unit_scale_to_m - 1.0).abs() > 1e-9;
    let wrapper_idx = if needs_root_wrapper {
        gltf_nodes.push(json!({
            "name": "fbx_unit_axis_root",
            "rotation": [axis_rot.x, axis_rot.y, axis_rot.z, axis_rot.w],
            "scale": [unit_scale_to_m, unit_scale_to_m, unit_scale_to_m],
            "children": [],
        }));
        Some(0usize)
    } else {
        None
    };

    let mut fbx_model_to_node: BTreeMap<i64, usize> = BTreeMap::new();
    let mut model_children: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    let mut top_nodes: Vec<usize> = Vec::new();

    for &mid in &model_order {
        let m = &models[&mid];
        let ni = gltf_nodes.len();
        fbx_model_to_node.insert(mid, ni);

        let (t_out, q_out, s_out) = if m.has_pivots_or_post_rot() {
            if animated_models.contains(&mid) {
                losses.push(IntakeLossItem {
                    kind: "animated_pivot_offset_unsupported".into(),
                    severity: "warning".into(),
                    target: m.name.clone(),
                    detail: "Animated FBX node has non-zero Rotation/ScalingPivot, Offset, or PostRotation not directly representable in glTF TRS channels".into(),
                });
            }
            let full = m.full_local_matrix();
            let (s_dec, q_dec, t_dec) = full.to_scale_rotation_translation();
            let rebuilt = DMat4::from_scale_rotation_translation(s_dec, q_dec, t_dec);
            let max_diff = full
                .to_cols_array()
                .iter()
                .zip(rebuilt.to_cols_array().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            if !s_dec.is_finite() || !q_dec.is_finite() || !t_dec.is_finite() || max_diff > 1e-4 {
                losses.push(IntakeLossItem {
                    kind: "pivot_shear_approximated".into(),
                    severity: "warning".into(),
                    target: m.name.clone(),
                    detail: format!("Static FBX pivot/offset transform has non-TRS shear residual ({max_diff:.3e})"),
                });
                let q = (euler_ordered_deg_to_quat(m.pre_rotation_deg, 0)
                    * euler_ordered_deg_to_quat(m.lcl_rotation_deg, m.rotation_order))
                .normalize();
                (m.lcl_translation, q, m.lcl_scaling)
            } else {
                (t_dec, q_dec.normalize(), s_dec)
            }
        } else {
            let q = (euler_ordered_deg_to_quat(m.pre_rotation_deg, 0)
                * euler_ordered_deg_to_quat(m.lcl_rotation_deg, m.rotation_order))
            .normalize();
            (m.lcl_translation, q, m.lcl_scaling)
        };

        if m.inherit_type != 1 {
            // Check whether any ancestor has non-unit scale (glTF always uses TRS inheritance = eInheritRSrs)
            let mut ancestor = model_parent.get(&mid).copied();
            let mut non_unit_parent = false;
            while let Some(aid) = ancestor {
                if let Some(am) = models.get(&aid) {
                    if (am.lcl_scaling - DVec3::ONE).length_squared() > 1e-8 {
                        non_unit_parent = true;
                        break;
                    }
                }
                ancestor = model_parent.get(&aid).copied();
            }
            if non_unit_parent {
                losses.push(IntakeLossItem {
                    kind: "non_standard_inherit_type".into(),
                    severity: "warning".into(),
                    target: m.name.clone(),
                    detail: format!("FBX InheritType={} with scaled ancestor approximated using glTF standard TRS inheritance", m.inherit_type),
                });
            }
        }

        gltf_nodes.push(json!({
            "name": m.name,
            "translation": [t_out.x, t_out.y, t_out.z],
            "rotation": [q_out.x, q_out.y, q_out.z, q_out.w],
            "scale": [s_out.x, s_out.y, s_out.z],
        }));
    }
    for &mid in &model_order {
        let ni = fbx_model_to_node[&mid];
        if let Some(&pid) = model_parent.get(&mid) {
            model_children.entry(pid).or_default().push(ni);
        } else {
            top_nodes.push(ni);
        }
    }
    for (pid, ch) in model_children {
        if let Some(&pni) = fbx_model_to_node.get(&pid) {
            gltf_nodes[pni]["children"] = json!(ch);
        }
    }
    if let Some(wi) = wrapper_idx {
        gltf_nodes[wi]["children"] = json!(top_nodes.clone());
    }

    // Extract geometry + skinning per Model
    let mut skinned_root_carriers: Vec<usize> = Vec::new();
    let mut total_primitives = 0usize;
    let mut total_vertices = 0usize;
    let mut total_triangles = 0usize;
    let mut total_joints = 0usize;

    for &mid in &model_order {
        let Some(gids) = model_geoms.get(&mid) else {
            continue;
        };
        let Some(&gid) = gids.first() else {
            continue;
        };
        let geom = &geometries[&gid];
        let fbx_model = &models[&mid];
        let model_name = &fbx_model.name;
        let geom_rot = euler_ordered_deg_to_quat(fbx_model.geom_rotation_deg, 0);
        let geom_mat = DMat4::from_scale_rotation_translation(
            fbx_model.geom_scaling,
            geom_rot,
            fbx_model.geom_translation,
        );
        let has_geom_offset = fbx_model.geom_translation.length_squared() > 1e-12
            || fbx_model.geom_rotation_deg.length_squared() > 1e-12
            || (fbx_model.geom_scaling - DVec3::ONE).length_squared() > 1e-12;
        // For skinned meshes (detached to identity scene-root carrier per glTF 2.0 NODE_SKINNED_MESH_NON_ROOT),
        // bake `root_conv_mat` (units -> metres & up-axis -> +Y) into the mesh buffer AND cancel it on the
        // right of each IBM so BOTH skinned runtime poses AND static rest-pose bounding boxes/accessors are exact SI metres!
        let will_be_skinned = geom_skins
            .get(&gid)
            .and_then(|sids| sids.first())
            .and_then(|sid| skin_clusters.get(sid))
            .is_some_and(|cids| cids.iter().any(|cid| cluster_bone.get(cid).is_some_and(|bm| fbx_model_to_node.contains_key(bm))));
        let mesh_bake_mat = if will_be_skinned && needs_root_wrapper {
            root_conv_mat * geom_mat
        } else {
            geom_mat
        };
        let mesh_bake_rot = if will_be_skinned && needs_root_wrapper {
            (axis_rot * geom_rot).normalize()
        } else {
            geom_rot
        };
        let has_mesh_bake = has_geom_offset || (will_be_skinned && needs_root_wrapper);

        // Build per-vertex skin weights if a Skin deformer is bound to this Geometry
        let mut skin_idx_for_node: Option<usize> = None;
        let mut vert_influences: Vec<Vec<(u16, f64)>> = vec![Vec::new(); geom.vertices.len()];
        let mut has_skin = false;

        if let Some(sids) = geom_skins.get(&gid) {
            if let Some(&sid) = sids.first() {
                if let Some(cids) = skin_clusters.get(&sid) {
                    let mut joints: Vec<usize> = Vec::new();
                    let mut inv_bind_bytes: Vec<u8> = Vec::new();
                    for &cid in cids {
                        let cl = &clusters[&cid];
                        let Some(&bone_mid) = cluster_bone.get(&cid) else {
                            losses.push(IntakeLossItem {
                                kind: "missing_cluster_bone".into(),
                                severity: "warning".into(),
                                target: cl.name.clone(),
                                detail: format!("Skin cluster '{}' on '{}' has no connected bone Model", cl.name, model_name),
                            });
                            continue;
                        };
                        let Some(&bone_ni) = fbx_model_to_node.get(&bone_mid) else {
                            losses.push(IntakeLossItem {
                                kind: "missing_cluster_bone".into(),
                                severity: "warning".into(),
                                target: cl.name.clone(),
                                detail: format!("Skin cluster '{}' references missing bone node id {bone_mid}", cl.name),
                            });
                            continue;
                        };
                        if !cl.has_transform || !cl.has_transform_link {
                            losses.push(IntakeLossItem {
                                kind: "missing_cluster_pivot_matrix".into(),
                                severity: "warning".into(),
                                target: cl.name.clone(),
                                detail: format!(
                                    "Skin cluster '{}' missing bind matrix (has_transform={}, has_transform_link={}); defaulted to identity",
                                    cl.name, cl.has_transform, cl.has_transform_link
                                ),
                            });
                        } else if cl.transform_link.determinant().abs() < 1e-12 {
                            losses.push(IntakeLossItem {
                                kind: "singular_cluster_pivot_matrix".into(),
                                severity: "warning".into(),
                                target: cl.name.clone(),
                                detail: format!("Skin cluster '{}' has singular TransformLink matrix", cl.name),
                            });
                        }
                        let j_local = joints.len() as u16;
                        joints.push(bone_ni);
                        // Inverse bind matrix in baked mesh-local space: inv(TransformLink) * Transform * inv(MeshBake)
                        // Since joints live under `fbx_unit_axis_root` (`root_conv_mat`), at bind pose:
                        //   M_joint_world * IBM * v_baked = (root_conv * TransformLink) * (inv(TransformLink) * Transform * inv(root_conv * Geom)) * (root_conv * Geom * v_raw)
                        //                                 = root_conv * Transform * v_raw  (exact!)
                        let link_inv = if cl.transform_link.determinant().abs() >= 1e-12 {
                            cl.transform_link.inverse()
                        } else {
                            DMat4::IDENTITY
                        };
                        let bake_inv = if has_mesh_bake && mesh_bake_mat.determinant().abs() >= 1e-12 {
                            mesh_bake_mat.inverse()
                        } else {
                            DMat4::IDENTITY
                        };
                        let ibm = link_inv * cl.transform * bake_inv;
                        for v in ibm.to_cols_array() {
                            inv_bind_bytes.extend_from_slice(&(v as f32).to_le_bytes());
                        }
                        for (&vi, &wt) in cl.indexes.iter().zip(cl.weights.iter()) {
                            if vi >= 0 && (vi as usize) < vert_influences.len() && wt.is_finite() && wt > 0.0 {
                                vert_influences[vi as usize].push((j_local, wt));
                            }
                        }
                    }
                    if !joints.is_empty() {
                        has_skin = true;
                        total_joints += joints.len();
                        let bv = push_buffer_view(&mut buffer_views, &mut bin, &inv_bind_bytes, None);
                        let acc_idx = accessors.len();
                        accessors.push(json!({
                            "bufferView": bv,
                            "componentType": 5126,
                            "count": joints.len(),
                            "type": "MAT4",
                        }));
                        let s_idx = gltf_skins.len();
                        gltf_skins.push(json!({
                            "joints": joints,
                            "inverseBindMatrices": acc_idx,
                        }));
                        skin_idx_for_node = Some(s_idx);
                    }
                }
            }
        }

        // Normalize top-4 skin weights per control vertex and record any >4 truncation in losses!
        let mut vert_j4: Vec<[u16; 4]> = vec![[0; 4]; geom.vertices.len()];
        let mut vert_w4: Vec<[f32; 4]> = vec![[1.0, 0.0, 0.0, 0.0]; geom.vertices.len()];
        if has_skin {
            let mut truncated_count = 0usize;
            let mut max_dropped_weight = 0.0f64;
            for (vi, infs) in vert_influences.iter_mut().enumerate() {
                infs.sort_by(|a, b| b.1.total_cmp(&a.1));
                if infs.len() > 4 {
                    truncated_count += 1;
                    let dropped: f64 = infs[4..].iter().map(|x| x.1).sum();
                    max_dropped_weight = max_dropped_weight.max(dropped);
                    infs.truncate(4);
                }
                let sum: f64 = infs.iter().map(|x| x.1).sum();
                if sum > 1e-9 {
                    let mut j4 = [0u16; 4];
                    let mut w4 = [0.0f32; 4];
                    for (k, &(ji, wt)) in infs.iter().enumerate() {
                        j4[k] = ji;
                        w4[k] = (wt / sum) as f32;
                    }
                    vert_j4[vi] = j4;
                    vert_w4[vi] = w4;
                }
            }
            if truncated_count > 0 {
                losses.push(IntakeLossItem {
                    kind: "weights_truncated_gt4".into(),
                    severity: "warning".into(),
                    target: model_name.clone(),
                    detail: format!(
                        "{truncated_count} vertices had >4 skin influences truncated (max dropped weight {max_dropped_weight:.4})"
                    ),
                });
            }
        }

        // Unpack FBX polygons into per-material triangle streams
        let m_slots = model_mats.get(&mid).cloned().unwrap_or_default();
        struct PrimBuf {
            pos: Vec<[f32; 3]>,
            norm: Vec<[f32; 3]>,
            uv: Vec<[f32; 2]>,
            j4: Vec<[u16; 4]>,
            w4: Vec<[f32; 4]>,
            idx: Vec<u32>,
        }
        let mut by_mat_slot: BTreeMap<i32, PrimBuf> = BTreeMap::new();
        let mut poly_verts: Vec<(usize, usize)> = Vec::new(); // (ctrl_vert_idx, poly_vert_cursor)
        let mut poly_idx = 0usize;
        let mut ngon_count = 0usize;

        let lookup_normal = |ctrl_v: usize, pv_i: usize| -> Option<[f32; 3]> {
            let (map_t, ref_t, arr, idxs) = geom.normals.as_ref()?;
            let elem_i = match map_t.as_str() {
                "ByPolygonVertex" => pv_i,
                "ByVertice" => ctrl_v,
                _ => return None,
            };
            let direct_i = if ref_t == "IndexToDirect" {
                *idxs.get(elem_i)? as usize
            } else {
                elem_i
            };
            let base = direct_i * 3;
            let n = DVec3::new(*arr.get(base)?, *arr.get(base + 1)?, *arr.get(base + 2)?).normalize_or_zero();
            if n.length_squared() < 0.25 {
                None
            } else {
                Some([n.x as f32, n.y as f32, n.z as f32])
            }
        };

        let lookup_uv = |ctrl_v: usize, pv_i: usize| -> Option<[f32; 2]> {
            let (map_t, ref_t, arr, idxs) = geom.uvs.as_ref()?;
            let elem_i = match map_t.as_str() {
                "ByPolygonVertex" => pv_i,
                "ByVertice" => ctrl_v,
                _ => return None,
            };
            let direct_i = if ref_t == "IndexToDirect" {
                *idxs.get(elem_i)? as usize
            } else {
                elem_i
            };
            let base = direct_i * 2;
            let u = *arr.get(base)?;
            let v = *arr.get(base + 1)?;
            // Flip FBX V-up to glTF V-down!
            Some([u as f32, (1.0 - v) as f32])
        };

        for (pv_cursor, &raw_vi) in geom.poly_indices.iter().enumerate() {
            let is_end = raw_vi < 0;
            let ctrl_v = if is_end { (raw_vi ^ -1) as usize } else { raw_vi as usize };
            ensure!(
                ctrl_v < geom.vertices.len(),
                "FBX PolygonVertexIndex {ctrl_v} out of range in '{model_name}'"
            );
            poly_verts.push((ctrl_v, pv_cursor));
            if is_end {
                if poly_verts.len() >= 3 {
                    if poly_verts.len() > 3 {
                        ngon_count += 1;
                    }
                    let mat_slot = geom
                        .mat_mapping
                        .as_ref()
                        .and_then(|(mt, arr)| match mt.as_str() {
                            "AllSame" => arr.first().copied(),
                            "ByPolygon" => arr.get(poly_idx).copied(),
                            _ => None,
                        })
                        .unwrap_or(0);
                    let pbuf = by_mat_slot.entry(mat_slot).or_insert_with(|| PrimBuf {
                        pos: Vec::new(),
                        norm: Vec::new(),
                        uv: Vec::new(),
                        j4: Vec::new(),
                        w4: Vec::new(),
                        idx: Vec::new(),
                    });
                    for k in 1..(poly_verts.len() - 1) {
                        let tri = [poly_verts[0], poly_verts[k], poly_verts[k + 1]];
                        let p0 = if has_mesh_bake { mesh_bake_mat.transform_point3(geom.vertices[tri[0].0]) } else { geom.vertices[tri[0].0] };
                        let p1 = if has_mesh_bake { mesh_bake_mat.transform_point3(geom.vertices[tri[1].0]) } else { geom.vertices[tri[1].0] };
                        let p2 = if has_mesh_bake { mesh_bake_mat.transform_point3(geom.vertices[tri[2].0]) } else { geom.vertices[tri[2].0] };
                        let face_n = (p1 - p0).cross(p2 - p0).normalize_or(DVec3::Y);
                        for (cv, pv_i) in tri {
                            let v_idx = pbuf.pos.len() as u32;
                            let vp = if has_mesh_bake { mesh_bake_mat.transform_point3(geom.vertices[cv]) } else { geom.vertices[cv] };
                            pbuf.pos.push([vp.x as f32, vp.y as f32, vp.z as f32]);
                            let n = lookup_normal(cv, pv_i)
                                .map(|nn| {
                                    if has_mesh_bake {
                                        let v = (mesh_bake_rot * DVec3::new(nn[0] as f64, nn[1] as f64, nn[2] as f64)).normalize_or(face_n);
                                        [v.x as f32, v.y as f32, v.z as f32]
                                    } else {
                                        nn
                                    }
                                })
                                .unwrap_or([face_n.x as f32, face_n.y as f32, face_n.z as f32]);
                            pbuf.norm.push(n);
                            if geom.uvs.is_some() {
                                pbuf.uv.push(lookup_uv(cv, pv_i).unwrap_or([0.0, 0.0]));
                            }
                            if has_skin {
                                pbuf.j4.push(vert_j4[cv]);
                                pbuf.w4.push(vert_w4[cv]);
                            }
                            pbuf.idx.push(v_idx);
                        }
                        total_triangles += 1;
                    }
                }
                poly_verts.clear();
                poly_idx += 1;
            }
        }
        if ngon_count > 0 {
            losses.push(IntakeLossItem {
                kind: "ngon_triangulated".into(),
                severity: "info".into(),
                target: model_name.clone(),
                detail: format!("{ngon_count} non-triangular polygons fan-triangulated for glTF"),
            });
        }

        let mut gltf_prims: Vec<Value> = Vec::new();
        for (slot, pbuf) in by_mat_slot {
            if pbuf.idx.is_empty() {
                continue;
            }
            total_primitives += 1;
            total_vertices += pbuf.pos.len();

            let mut pmin = [f32::INFINITY; 3];
            let mut pmax = [f32::NEG_INFINITY; 3];
            let mut pos_bytes = Vec::with_capacity(pbuf.pos.len() * 12);
            for p in &pbuf.pos {
                for c in 0..3 {
                    pmin[c] = pmin[c].min(p[c]);
                    pmax[c] = pmax[c].max(p[c]);
                    pos_bytes.extend_from_slice(&p[c].to_le_bytes());
                }
            }
            let pos_bv = push_buffer_view(&mut buffer_views, &mut bin, &pos_bytes, Some(34962));
            let pos_acc = accessors.len();
            accessors.push(json!({
                "bufferView": pos_bv,
                "componentType": 5126,
                "count": pbuf.pos.len(),
                "type": "VEC3",
                "min": pmin,
                "max": pmax,
            }));

            let mut norm_bytes = Vec::with_capacity(pbuf.norm.len() * 12);
            for n in &pbuf.norm {
                for c in 0..3 {
                    norm_bytes.extend_from_slice(&n[c].to_le_bytes());
                }
            }
            let norm_bv = push_buffer_view(&mut buffer_views, &mut bin, &norm_bytes, Some(34962));
            let norm_acc = accessors.len();
            accessors.push(json!({
                "bufferView": norm_bv,
                "componentType": 5126,
                "count": pbuf.norm.len(),
                "type": "VEC3",
            }));

            let mut attrs = json!({
                "POSITION": pos_acc,
                "NORMAL": norm_acc,
            });

            if !pbuf.uv.is_empty() {
                let mut uv_bytes = Vec::with_capacity(pbuf.uv.len() * 8);
                for uv in &pbuf.uv {
                    uv_bytes.extend_from_slice(&uv[0].to_le_bytes());
                    uv_bytes.extend_from_slice(&uv[1].to_le_bytes());
                }
                let uv_bv = push_buffer_view(&mut buffer_views, &mut bin, &uv_bytes, Some(34962));
                let uv_acc = accessors.len();
                accessors.push(json!({
                    "bufferView": uv_bv,
                    "componentType": 5126,
                    "count": pbuf.uv.len(),
                    "type": "VEC2",
                }));
                attrs["TEXCOORD_0"] = json!(uv_acc);
            }

            if has_skin {
                let mut j_bytes = Vec::with_capacity(pbuf.j4.len() * 8);
                for j in &pbuf.j4 {
                    for c in 0..4 {
                        j_bytes.extend_from_slice(&j[c].to_le_bytes());
                    }
                }
                let j_bv = push_buffer_view(&mut buffer_views, &mut bin, &j_bytes, Some(34962));
                let j_acc = accessors.len();
                accessors.push(json!({
                    "bufferView": j_bv,
                    "componentType": 5123, // UNSIGNED_SHORT
                    "count": pbuf.j4.len(),
                    "type": "VEC4",
                }));

                let mut w_bytes = Vec::with_capacity(pbuf.w4.len() * 16);
                for w in &pbuf.w4 {
                    for c in 0..4 {
                        w_bytes.extend_from_slice(&w[c].to_le_bytes());
                    }
                }
                let w_bv = push_buffer_view(&mut buffer_views, &mut bin, &w_bytes, Some(34962));
                let w_acc = accessors.len();
                accessors.push(json!({
                    "bufferView": w_bv,
                    "componentType": 5126,
                    "count": pbuf.w4.len(),
                    "type": "VEC4",
                }));
                attrs["JOINTS_0"] = json!(j_acc);
                attrs["WEIGHTS_0"] = json!(w_acc);
            }

            let mut idx_bytes = Vec::with_capacity(pbuf.idx.len() * 4);
            for &i in &pbuf.idx {
                idx_bytes.extend_from_slice(&i.to_le_bytes());
            }
            let idx_bv = push_buffer_view(&mut buffer_views, &mut bin, &idx_bytes, Some(34963));
            let idx_acc = accessors.len();
            accessors.push(json!({
                "bufferView": idx_bv,
                "componentType": 5125, // UNSIGNED_INT
                "count": pbuf.idx.len(),
                "type": "SCALAR",
            }));

            let mut prim = json!({
                "attributes": attrs,
                "indices": idx_acc,
            });
            if slot >= 0 {
                if let Some(&mat_id) = m_slots.get(slot as usize) {
                    if let Some(&gm) = fbx_mat_to_gltf.get(&mat_id) {
                        prim["material"] = json!(gm);
                    }
                }
            }
            gltf_prims.push(prim);
        }

        if !gltf_prims.is_empty() {
            let mesh_idx = gltf_meshes.len();
            gltf_meshes.push(json!({
                "name": model_name,
                "primitives": gltf_prims,
            }));
            let ni = fbx_model_to_node[&mid];
            if let Some(si) = skin_idx_for_node {
                // glTF 2.0 spec (NODE_SKINNED_MESH_NON_ROOT): skinned mesh carrier nodes MUST live
                // at scene root with identity transform, cleanly separated from the bone/unit hierarchy!
                // The original FBX Model node remains in the hierarchy preserving all children, pivots,
                // bones, and animation targets; IBMs already include world/root conversion via joint hierarchy.
                let skin_joint_nodes: BTreeSet<usize> = gltf_skins[si]["joints"]
                    .as_array()
                    .map(|arr| arr.iter().filter_map(|v| v.as_u64().map(|u| u as usize)).collect())
                    .unwrap_or_default();

                // Collect ancestors of all joints (shared root motion moves skin via joints automatically)
                let mut joint_ancestors: BTreeSet<i64> = BTreeSet::new();
                for (&jm_id, &jni) in &fbx_model_to_node {
                    if skin_joint_nodes.contains(&jni) {
                        let mut cur = Some(jm_id);
                        while let Some(id) = cur {
                            joint_ancestors.insert(id);
                            cur = model_parent.get(&id).copied();
                        }
                    }
                }
                // Warn if the skinned mesh node itself (or an ancestor NOT driving the skin joints) is animated
                let mut cur_anc = Some(mid);
                let mut unshared_anim_anc: Option<String> = None;
                while let Some(aid) = cur_anc {
                    if animated_models.contains(&aid) && !joint_ancestors.contains(&aid) {
                        unshared_anim_anc = Some(models[&aid].name.clone());
                        break;
                    }
                    cur_anc = model_parent.get(&aid).copied();
                }
                if let Some(anim_src) = unshared_anim_anc {
                    losses.push(IntakeLossItem {
                        kind: "skinned_mesh_node_motion_ignored".into(),
                        severity: "warning".into(),
                        target: model_name.clone(),
                        detail: format!(
                            "glTF 2.0 ignores transforms on skinned mesh carriers; detached '{}' to scene root (non-joint animation on '{}' is not applied to skin)",
                            model_name, anim_src
                        ),
                    });
                }

                let carrier_idx = gltf_nodes.len();
                gltf_nodes.push(json!({
                    "name": format!("{model_name}_skin_carrier"),
                    "mesh": mesh_idx,
                    "skin": si,
                }));
                skinned_root_carriers.push(carrier_idx);
            } else {
                gltf_nodes[ni]["mesh"] = json!(mesh_idx);
            }
        }
    }

    // 5. Extract AnimationStacks into glTF 2.0 animation clips
    for (&stack_id, stack_name) in &anim_stacks {
        let mut channels: Vec<Value> = Vec::new();
        let mut samplers: Vec<Value> = Vec::new();
        let layers = stack_layers.get(&stack_id).cloned().unwrap_or_default();
        for lid in layers {
            for &cnid in layer_cnodes.get(&lid).unwrap_or(&Vec::new()) {
                let Some((target_mid, target_prop)) = cnode_target.get(&cnid) else {
                    continue;
                };
                let Some(&target_ni) = fbx_model_to_node.get(target_mid) else {
                    continue;
                };
                let Some(axis_curves) = cnode_curves.get(&cnid) else {
                    continue;
                };
                let model = &models[target_mid];
                let path_str = match target_prop.as_str() {
                    "Lcl Translation" => "translation",
                    "Lcl Rotation" => "rotation",
                    "Lcl Scaling" => "scale",
                    other => {
                        losses.push(IntakeLossItem {
                            kind: "unsupported_animation_channel".into(),
                            severity: "warning".into(),
                            target: model.name.clone(),
                            detail: format!("Animated FBX property '{other}' in clip '{stack_name}' is not representable as glTF TRS"),
                        });
                        continue;
                    }
                };

                // Merge unique keyframe timestamps across X/Y/Z curves
                let mut key_times: Vec<f32> = Vec::new();
                for &cid in axis_curves.values() {
                    if let Some(c) = anim_curves.get(&cid) {
                        key_times.extend_from_slice(&c.times_s);
                    }
                }
                if key_times.is_empty() {
                    continue;
                }
                key_times.sort_by(f32::total_cmp);
                key_times.dedup();

                let eval_curve = |axis_key: &str, t: f32, default: f64| -> f64 {
                    let Some(&cid) = axis_curves.get(axis_key) else {
                        return default;
                    };
                    let Some(c) = anim_curves.get(&cid) else {
                        return default;
                    };
                    if c.times_s.len() == 1 || t <= c.times_s[0] {
                        return c.values[0];
                    }
                    let last = c.times_s.len() - 1;
                    if t >= c.times_s[last] {
                        return c.values[last];
                    }
                    for i in 0..last {
                        if t >= c.times_s[i] && t <= c.times_s[i + 1] {
                            let span = (c.times_s[i + 1] - c.times_s[i]).max(1e-9);
                            let u = ((t - c.times_s[i]) / span) as f64;
                            return c.values[i] + (c.values[i + 1] - c.values[i]) * u;
                        }
                    }
                    c.values[last]
                };

                let t_min = *key_times.first().unwrap();
                let t_max = *key_times.last().unwrap();
                let mut t_bytes = Vec::with_capacity(key_times.len() * 4);
                for &t in &key_times {
                    t_bytes.extend_from_slice(&t.to_le_bytes());
                }
                let t_bv = push_buffer_view(&mut buffer_views, &mut bin, &t_bytes, None);
                let t_acc = accessors.len();
                accessors.push(json!({
                    "bufferView": t_bv,
                    "componentType": 5126,
                    "count": key_times.len(),
                    "type": "SCALAR",
                    "min": [t_min],
                    "max": [t_max],
                }));

                let (val_type, mut v_bytes) = if path_str == "rotation" {
                    let mut buf = Vec::with_capacity(key_times.len() * 16);
                    let mut prev_q: Option<DQuat> = None;
                    for &t in &key_times {
                        let rx = eval_curve("d|X", t, model.lcl_rotation_deg.x);
                        let ry = eval_curve("d|Y", t, model.lcl_rotation_deg.y);
                        let rz = eval_curve("d|Z", t, model.lcl_rotation_deg.z);
                        let mut q = (euler_ordered_deg_to_quat(model.pre_rotation_deg, 0)
                            * euler_ordered_deg_to_quat(DVec3::new(rx, ry, rz), model.rotation_order))
                        .normalize();
                        if let Some(pq) = prev_q {
                            if pq.dot(q) < 0.0 {
                                q = -q;
                            }
                        }
                        prev_q = Some(q);
                        for comp in [q.x as f32, q.y as f32, q.z as f32, q.w as f32] {
                            buf.extend_from_slice(&comp.to_le_bytes());
                        }
                    }
                    ("VEC4", buf)
                } else {
                    let def = if path_str == "translation" {
                        model.lcl_translation
                    } else {
                        model.lcl_scaling
                    };
                    let mut buf = Vec::with_capacity(key_times.len() * 12);
                    for &t in &key_times {
                        let vx = eval_curve("d|X", t, def.x) as f32;
                        let vy = eval_curve("d|Y", t, def.y) as f32;
                        let vz = eval_curve("d|Z", t, def.z) as f32;
                        buf.extend_from_slice(&vx.to_le_bytes());
                        buf.extend_from_slice(&vy.to_le_bytes());
                        buf.extend_from_slice(&vz.to_le_bytes());
                    }
                    ("VEC3", buf)
                };
                let _ = &mut v_bytes;
                let v_bv = push_buffer_view(&mut buffer_views, &mut bin, &v_bytes, None);
                let v_acc = accessors.len();
                accessors.push(json!({
                    "bufferView": v_bv,
                    "componentType": 5126,
                    "count": key_times.len(),
                    "type": val_type,
                }));
                let s_idx = samplers.len();
                samplers.push(json!({
                    "input": t_acc,
                    "output": v_acc,
                    "interpolation": "LINEAR",
                }));
                channels.push(json!({
                    "sampler": s_idx,
                    "target": {
                        "node": target_ni,
                        "path": path_str,
                    },
                }));
            }
        }
        if !channels.is_empty() {
            gltf_anims.push(json!({
                "name": stack_name,
                "samplers": samplers,
                "channels": channels,
            }));
        }
    }

    let mut scene_nodes = match wrapper_idx {
        Some(wi) => vec![wi],
        None => top_nodes,
    };
    scene_nodes.extend(skinned_root_carriers);

    // Self-check glTF 2.0 NODE_SKINNED_MESH_NON_ROOT invariant: every node with `skin` must be a
    // direct root node in `scenes[0].nodes` with zero parent in the node tree!
    let mut child_nodes_set: BTreeSet<usize> = BTreeSet::new();
    for node in &gltf_nodes {
        if let Some(ch) = node.get("children").and_then(|v| v.as_array()) {
            for c in ch {
                if let Some(ci) = c.as_u64() {
                    child_nodes_set.insert(ci as usize);
                }
            }
        }
    }
    for (ni, node) in gltf_nodes.iter().enumerate() {
        if node.get("skin").is_some() {
            ensure!(
                !child_nodes_set.contains(&ni) && scene_nodes.contains(&ni),
                "internal glTF invariant violated: skinned mesh node {ni} is not a scene root"
            );
        }
    }

    let mut gltf_root = json!({
        "asset": {
            "version": "2.0",
            "generator": "bluedraft-engine fbx_intake (clean-room pure Rust)",
            "extras": {
                "bluedraft_intake_source_sha256": source_sha256,
                "bluedraft_intake_source_format": "fbx_binary",
                "bluedraft_intake_fbx_version": version,
                "bluedraft_intake_source_units": source_units,
                "bluedraft_intake_source_up_axis": source_up_axis,
                "bluedraft_intake_unit_scale_to_m": unit_scale_to_m,
                "bluedraft_intake_source_to_runtime": root_conv_mat.to_cols_array(),
            }
        },
        "scene": 0,
        "scenes": [{ "nodes": scene_nodes }],
        "nodes": gltf_nodes,
        "meshes": gltf_meshes,
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": buffer_views,
        "accessors": accessors,
    });
    if !gltf_materials.is_empty() {
        gltf_root["materials"] = json!(gltf_materials);
    }
    if !gltf_textures.is_empty() {
        gltf_root["textures"] = json!(gltf_textures);
    }
    if !gltf_images.is_empty() {
        gltf_root["images"] = json!(gltf_images);
    }
    if !gltf_skins.is_empty() {
        gltf_root["skins"] = json!(gltf_skins);
    }
    if !gltf_anims.is_empty() {
        gltf_root["animations"] = json!(gltf_anims);
    }

    let glb_bytes = encode_glb(&gltf_root, &bin)?;
    // Immediately self-verify emitted GLB with strict gltf-rs document validation!
    let _validated = gltf::Gltf::from_slice(&glb_bytes)
        .context("emitted GLB failed strict glTF 2.0 validation")?;
    let output_glb_sha256 = crate::digest::sha256_hex(&glb_bytes);

    let report = FbxIntakeReport {
        schema: INTAKE_REPORT_SCHEMA.to_string(),
        format: "fbx_binary".to_string(),
        fbx_version: version,
        source_sha256,
        output_glb_sha256,
        source_units,
        unit_scale_to_m,
        source_up_axis,
        axis_converted,
        lossless: losses.is_empty(),
        counts: IntakeCounts {
            nodes: gltf_root["nodes"].as_array().map_or(0, Vec::len),
            meshes: gltf_root["meshes"].as_array().map_or(0, Vec::len),
            primitives: total_primitives,
            vertices: total_vertices,
            triangles: total_triangles,
            materials: gltf_materials.len(),
            embedded_textures: gltf_textures.len(),
            skins: gltf_skins.len(),
            joints: total_joints,
            animation_clips: gltf_anims.len(),
        },
        losses,
    };

    Ok((glb_bytes, report))
}

/// Convenience file-to-file FBX intake: reads raw `.fbx`, writes validated `.glb`,
/// and returns the structured `FbxIntakeReport` (preserving source & output SHA-256).
pub fn import_fbx_file(fbx_path: &std::path::Path, out_glb: &std::path::Path) -> Result<FbxIntakeReport> {
    let bytes = std::fs::read(fbx_path)
        .with_context(|| format!("failed to read FBX file {}", fbx_path.display()))?;
    let (glb, report) = import_fbx_bytes(&bytes)?;
    if let Some(parent) = out_glb.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(out_glb, &glb)
        .with_context(|| format!("failed to write GLB file {}", out_glb.display()))?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal spec-compliant binary FBX 7.4 encoder strictly for unit tests (stored zlib + raw arrays).
    fn zlib_store(data: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78, 0x01]; // zlib header (CMF=0x78, FLG=0x01)
        let mut pos = 0;
        while pos < data.len() || (data.is_empty() && pos == 0) {
            let chunk_len = (data.len() - pos).min(65535);
            let is_final = pos + chunk_len >= data.len();
            out.push(if is_final { 1 } else { 0 });
            let l = chunk_len as u16;
            out.extend_from_slice(&l.to_le_bytes());
            out.extend_from_slice(&(!l).to_le_bytes());
            out.extend_from_slice(&data[pos..pos + chunk_len]);
            pos += chunk_len;
            if data.is_empty() {
                break;
            }
        }
        out.extend_from_slice(&adler32(data).to_be_bytes());
        out
    }

    enum TestProp {
        I32(i32),
        I64(i64),
        F64(f64),
        Str(&'static str),
        Bytes(Vec<u8>),
        F64Arr(Vec<f64>, bool),
        I32Arr(Vec<i32>, bool),
        I64Arr(Vec<i64>, bool),
        F32Arr(Vec<f32>, bool),
    }

    struct TestNode {
        name: &'static str,
        props: Vec<TestProp>,
        children: Vec<TestNode>,
    }

    impl TestNode {
        fn new(name: &'static str, props: Vec<TestProp>, children: Vec<TestNode>) -> Self {
            Self { name, props, children }
        }
    }

    fn write_test_prop(out: &mut Vec<u8>, p: &TestProp) {
        match p {
            TestProp::I32(v) => {
                out.push(b'I');
                out.extend_from_slice(&v.to_le_bytes());
            }
            TestProp::I64(v) => {
                out.push(b'L');
                out.extend_from_slice(&v.to_le_bytes());
            }
            TestProp::F64(v) => {
                out.push(b'D');
                out.extend_from_slice(&v.to_le_bytes());
            }
            TestProp::Str(s) => {
                out.push(b'S');
                out.extend_from_slice(&(s.len() as u32).to_le_bytes());
                out.extend_from_slice(s.as_bytes());
            }
            TestProp::Bytes(b) => {
                out.push(b'R');
                out.extend_from_slice(&(b.len() as u32).to_le_bytes());
                out.extend_from_slice(b);
            }
            TestProp::F64Arr(arr, compress) => {
                out.push(b'd');
                let mut raw = Vec::with_capacity(arr.len() * 8);
                for &v in arr {
                    raw.extend_from_slice(&v.to_le_bytes());
                }
                let payload = if *compress { zlib_store(&raw) } else { raw };
                out.extend_from_slice(&(arr.len() as u32).to_le_bytes());
                out.extend_from_slice(&(if *compress { 1u32 } else { 0u32 }).to_le_bytes());
                out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                out.extend_from_slice(&payload);
            }
            TestProp::I32Arr(arr, compress) => {
                out.push(b'i');
                let mut raw = Vec::with_capacity(arr.len() * 4);
                for &v in arr {
                    raw.extend_from_slice(&v.to_le_bytes());
                }
                let payload = if *compress { zlib_store(&raw) } else { raw };
                out.extend_from_slice(&(arr.len() as u32).to_le_bytes());
                out.extend_from_slice(&(if *compress { 1u32 } else { 0u32 }).to_le_bytes());
                out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                out.extend_from_slice(&payload);
            }
            TestProp::I64Arr(arr, compress) => {
                out.push(b'l');
                let mut raw = Vec::with_capacity(arr.len() * 8);
                for &v in arr {
                    raw.extend_from_slice(&v.to_le_bytes());
                }
                let payload = if *compress { zlib_store(&raw) } else { raw };
                out.extend_from_slice(&(arr.len() as u32).to_le_bytes());
                out.extend_from_slice(&(if *compress { 1u32 } else { 0u32 }).to_le_bytes());
                out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                out.extend_from_slice(&payload);
            }
            TestProp::F32Arr(arr, compress) => {
                out.push(b'f');
                let mut raw = Vec::with_capacity(arr.len() * 4);
                for &v in arr {
                    raw.extend_from_slice(&v.to_le_bytes());
                }
                let payload = if *compress { zlib_store(&raw) } else { raw };
                out.extend_from_slice(&(arr.len() as u32).to_le_bytes());
                out.extend_from_slice(&(if *compress { 1u32 } else { 0u32 }).to_le_bytes());
                out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                out.extend_from_slice(&payload);
            }
        }
    }

    fn write_test_node(out: &mut Vec<u8>, node: &TestNode) {
        let header_pos = out.len();
        out.extend_from_slice(&[0u8; 12]); // end_offset, num_props, prop_list_len
        out.push(node.name.len() as u8);
        out.extend_from_slice(node.name.as_bytes());
        let props_start = out.len();
        for p in &node.props {
            write_test_prop(out, p);
        }
        let prop_list_len = (out.len() - props_start) as u32;
        if !node.children.is_empty() {
            for ch in &node.children {
                write_test_node(out, ch);
            }
            out.extend_from_slice(&[0u8; 13]); // null record sentinel
        }
        let end_offset = out.len() as u32;
        out[header_pos..header_pos + 4].copy_from_slice(&end_offset.to_le_bytes());
        out[header_pos + 4..header_pos + 8].copy_from_slice(&(node.props.len() as u32).to_le_bytes());
        out[header_pos + 8..header_pos + 12].copy_from_slice(&prop_list_len.to_le_bytes());
    }

    fn build_test_fbx(nodes: &[TestNode]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(FBX_MAGIC);
        out.extend_from_slice(&7400u32.to_le_bytes());
        for n in nodes {
            write_test_node(&mut out, n);
        }
        out.extend_from_slice(&[0u8; 13]);
        out
    }

    #[test]
    fn fbx_intake_skinned_animated_textured_zup_cm_converts_to_valid_glb_with_loss_report() {
        // Real 1x1 PNG bytes embedded inside FBX Video::Content
        let png_1x1: Vec<u8> = vec![
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00,
            0x00, 0x90, 0x77, 0x53, 0xDE, 0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41, 0x54, 0x08,
            0xD7, 0x63, 0xF8, 0xCF, 0xC0, 0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xDD, 0x8D,
            0xB0, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
        ];

        let identity_mat = vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];

        let fbx = build_test_fbx(&[
            TestNode::new(
                "GlobalSettings",
                vec![],
                vec![TestNode::new(
                    "Properties70",
                    vec![],
                    vec![
                        TestNode::new("P", vec![TestProp::Str("UnitScaleFactor"), TestProp::Str("double"), TestProp::Str("Number"), TestProp::Str(""), TestProp::F64(1.0)], vec![]),
                        TestNode::new("P", vec![TestProp::Str("UpAxis"), TestProp::Str("int"), TestProp::Str("Integer"), TestProp::Str(""), TestProp::I32(2)], vec![]),
                        TestNode::new("P", vec![TestProp::Str("UpAxisSign"), TestProp::Str("int"), TestProp::Str("Integer"), TestProp::Str(""), TestProp::I32(1)], vec![]),
                    ],
                )],
            ),
            TestNode::new(
                "Objects",
                vec![],
                vec![
                    // Mesh Model (id=100), Root Bone (id=101), Child Bone (id=102)
                    TestNode::new("Model", vec![TestProp::I64(100), TestProp::Str("Model::HeroQuad"), TestProp::Str("Mesh")], vec![]),
                    TestNode::new("Model", vec![TestProp::I64(101), TestProp::Str("Model::RootBone"), TestProp::Str("LimbNode")], vec![]),
                    TestNode::new("Model", vec![TestProp::I64(102), TestProp::Str("Model::TipBone"), TestProp::Str("LimbNode")], vec![
                        TestNode::new("Properties70", vec![], vec![
                            TestNode::new("P", vec![TestProp::Str("Lcl Translation"), TestProp::Str("Lcl Translation"), TestProp::Str(""), TestProp::Str("A"), TestProp::F64(0.0), TestProp::F64(0.0), TestProp::F64(50.0)], vec![]),
                        ]),
                    ]),
                    // Geometry (id=200) — quad (4-gon -> reports ngon_triangulated!) using zlib-compressed arrays!
                    TestNode::new(
                        "Geometry",
                        vec![TestProp::I64(200), TestProp::Str("Geometry::QuadGeo"), TestProp::Str("Mesh")],
                        vec![
                            TestNode::new("Vertices", vec![TestProp::F64Arr(vec![
                                0.0, 0.0, 0.0,
                                100.0, 0.0, 0.0,
                                100.0, 0.0, 100.0,
                                0.0, 0.0, 100.0,
                            ], true)], vec![]),
                            TestNode::new("PolygonVertexIndex", vec![TestProp::I32Arr(vec![0, 1, 2, -4], true)], vec![]),
                            TestNode::new("LayerElementUV", vec![TestProp::I32(0)], vec![
                                TestNode::new("MappingInformationType", vec![TestProp::Str("ByPolygonVertex")], vec![]),
                                TestNode::new("ReferenceInformationType", vec![TestProp::Str("Direct")], vec![]),
                                TestNode::new("UV", vec![TestProp::F64Arr(vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0], false)], vec![]),
                            ]),
                            TestNode::new("LayerElementMaterial", vec![TestProp::I32(0)], vec![
                                TestNode::new("MappingInformationType", vec![TestProp::Str("AllSame")], vec![]),
                                TestNode::new("Materials", vec![TestProp::I32Arr(vec![0], false)], vec![]),
                            ]),
                        ],
                    ),
                    // Material (id=300), Texture (id=310), Embedded Video (id=320)
                    TestNode::new("Material", vec![TestProp::I64(300), TestProp::Str("Material::Armor"), TestProp::Str("")], vec![
                        TestNode::new("Properties70", vec![], vec![
                            TestNode::new("P", vec![TestProp::Str("DiffuseColor"), TestProp::Str("Color"), TestProp::Str(""), TestProp::Str("A"), TestProp::F64(0.9), TestProp::F64(0.3), TestProp::F64(0.2)], vec![]),
                            TestNode::new("P", vec![TestProp::Str("Roughness"), TestProp::Str("double"), TestProp::Str(""), TestProp::Str(""), TestProp::F64(0.42)], vec![]),
                        ]),
                    ]),
                    TestNode::new("Texture", vec![TestProp::I64(310), TestProp::Str("Texture::AlbedoTex"), TestProp::Str("")], vec![
                        TestNode::new("RelativeFilename", vec![TestProp::Str("albedo.png")], vec![]),
                    ]),
                    TestNode::new("Video", vec![TestProp::I64(320), TestProp::Str("Video::AlbedoVid"), TestProp::Str("Clip")], vec![
                        TestNode::new("RelativeFilename", vec![TestProp::Str("albedo.png")], vec![]),
                        TestNode::new("Content", vec![TestProp::Bytes(png_1x1)], vec![]),
                    ]),
                    // Skin (id=400) + 2 Clusters (id=401, 402)
                    TestNode::new("Deformer", vec![TestProp::I64(400), TestProp::Str("Deformer::Skin"), TestProp::Str("Skin")], vec![]),
                    TestNode::new("Deformer", vec![TestProp::I64(401), TestProp::Str("SubDeformer::C0"), TestProp::Str("Cluster")], vec![
                        TestNode::new("Indexes", vec![TestProp::I32Arr(vec![0, 1, 2, 3], false)], vec![]),
                        TestNode::new("Weights", vec![TestProp::F64Arr(vec![1.0, 1.0, 0.3, 0.3], false)], vec![]),
                        TestNode::new("Transform", vec![TestProp::F64Arr(identity_mat.clone(), false)], vec![]),
                        TestNode::new("TransformLink", vec![TestProp::F64Arr(identity_mat.clone(), false)], vec![]),
                    ]),
                    TestNode::new("Deformer", vec![TestProp::I64(402), TestProp::Str("SubDeformer::C1"), TestProp::Str("Cluster")], vec![
                        TestNode::new("Indexes", vec![TestProp::I32Arr(vec![2, 3], false)], vec![]),
                        TestNode::new("Weights", vec![TestProp::F64Arr(vec![0.7, 0.7], false)], vec![]),
                        TestNode::new("Transform", vec![TestProp::F64Arr(identity_mat.clone(), false)], vec![]),
                        TestNode::new("TransformLink", vec![TestProp::F64Arr(identity_mat, false)], vec![]),
                    ]),
                    // Animation Stack (500) -> Layer (501) -> CurveNode (502) -> Curve X (503)
                    TestNode::new("AnimationStack", vec![TestProp::I64(500), TestProp::Str("AnimStack::Wave"), TestProp::Str("")], vec![]),
                    TestNode::new("AnimationLayer", vec![TestProp::I64(501), TestProp::Str("AnimLayer::Base"), TestProp::Str("")], vec![]),
                    TestNode::new("AnimationCurveNode", vec![TestProp::I64(502), TestProp::Str("AnimCurveNode::R"), TestProp::Str("")], vec![]),
                    TestNode::new("AnimationCurve", vec![TestProp::I64(503), TestProp::Str("AnimCurve::RX"), TestProp::Str("")], vec![
                        TestNode::new("KeyTime", vec![TestProp::I64Arr(vec![0, 46_186_158_000], false)], vec![]),
                        TestNode::new("KeyValueFloat", vec![TestProp::F32Arr(vec![0.0, 45.0], false)], vec![]),
                    ]),
                ],
            ),
            TestNode::new(
                "Connections",
                vec![],
                vec![
                    TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(102), TestProp::I64(101)], vec![]),
                    TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(200), TestProp::I64(100)], vec![]),
                    TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(300), TestProp::I64(100)], vec![]),
                    TestNode::new("C", vec![TestProp::Str("OP"), TestProp::I64(310), TestProp::I64(300), TestProp::Str("DiffuseColor")], vec![]),
                    TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(320), TestProp::I64(310)], vec![]),
                    TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(400), TestProp::I64(200)], vec![]),
                    TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(401), TestProp::I64(400)], vec![]),
                    TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(402), TestProp::I64(400)], vec![]),
                    TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(101), TestProp::I64(401)], vec![]),
                    TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(102), TestProp::I64(402)], vec![]),
                    TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(501), TestProp::I64(500)], vec![]),
                    TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(502), TestProp::I64(501)], vec![]),
                    TestNode::new("C", vec![TestProp::Str("OP"), TestProp::I64(502), TestProp::I64(102), TestProp::Str("Lcl Rotation")], vec![]),
                    TestNode::new("C", vec![TestProp::Str("OP"), TestProp::I64(503), TestProp::I64(502), TestProp::Str("d|X")], vec![]),
                ],
            ),
        ]);

        let (glb, report) = import_fbx_bytes(&fbx).expect("binary FBX intake should succeed");
        assert_eq!(report.schema, INTAKE_REPORT_SCHEMA);
        assert_eq!(report.fbx_version, 7400);
        assert_eq!(report.source_units, "cm");
        assert!((report.unit_scale_to_m - 0.01).abs() < 1e-12);
        assert_eq!(report.source_up_axis, "+Z");
        assert!(report.axis_converted);
        assert_eq!(report.counts.meshes, 1);
        assert_eq!(report.counts.triangles, 2);
        assert_eq!(report.counts.materials, 1);
        assert_eq!(report.counts.embedded_textures, 1);
        assert_eq!(report.counts.skins, 1);
        assert_eq!(report.counts.joints, 2);
        assert_eq!(report.counts.animation_clips, 1);
        // Must explicitly report quad fan-triangulation in losses
        assert!(report.losses.iter().any(|l| l.kind == "ngon_triangulated"));
        assert!(!report.lossless);

        // Re-parse emitted GLB via gltf-rs and confirm full structural validity AND zero NODE_SKINNED_MESH_NON_ROOT!
        let doc = gltf::Gltf::from_slice(&glb).expect("emitted GLB must parse cleanly");
        assert_eq!(doc.meshes().count(), 1);
        assert_eq!(doc.skins().count(), 1);
        assert_eq!(doc.animations().count(), 1);
        assert_eq!(doc.textures().count(), 1);
        let root_ids: BTreeSet<usize> = doc
            .default_scene()
            .unwrap()
            .nodes()
            .map(|n| n.index())
            .collect();
        let mut child_ids: BTreeSet<usize> = BTreeSet::new();
        for n in doc.nodes() {
            for ch in n.children() {
                child_ids.insert(ch.index());
            }
        }
        for n in doc.nodes() {
            if n.skin().is_some() {
                assert!(
                    root_ids.contains(&n.index()) && !child_ids.contains(&n.index()),
                    "skinned mesh node {} must be at scene root (prevents glTF NODE_SKINNED_MESH_NON_ROOT)",
                    n.index()
                );
                assert_eq!(n.transform().matrix(), [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]);
            }
        }

        // Negative checks: ASCII FBX and bogus magic must fail closed
        assert!(import_fbx_bytes(b"; FBX 7.4.0 project file\nFBXHeaderExtension: {}").unwrap_err().to_string().contains("ascii_fbx_unsupported"));
        assert!(import_fbx_bytes(b"NOT_AN_FBX_FILE_AT_ALL_00000000").unwrap_err().to_string().contains("invalid_fbx_magic"));
    }

    fn decode_hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn fbx_intake_inflate_fixed_and_dynamic_huffman_plus_multimat_gt4_weights_and_external_tex_losses() {
        // 1. Verify BTYPE=1 (fixed Huffman) and BTYPE=2 (dynamic Huffman) real zlib decompression
        let z1 = decode_hex("789c73ca294d75294a4c2b5170738a50f0cc2b49cc4e5570cbac484d51f0284d4bcb4dcc5308492d2e510848acccc94f4c5130343236313533b7b034701a009d009cb03844");
        let exp1 = "BlueDraft FBX Intake Fixed Huffman Test Payload 1234567890".repeat(3);
        let dec1 = inflate_zlib(&z1, exp1.len(), MAX_TOTAL_INFLATE_BYTES).expect("fixed Huffman BTYPE=1 inflate failed");
        assert_eq!(dec1, exp1.as_bytes());

        let z2 = decode_hex("78dac5d007a242000000d0aba8a4a5613468c82c5ad24e4b4b43d1d6e4e8ff18ff1de101fc8e98789547761f6ffbca879ce6efbc0a47b407552c6a19ec7fe9537218aa5f183da2badc3533869b777e179b784b8fec2cde7e960f88e6975e8505dafb542c7c19ac7de97572e8d42f693d22bbdc3633f634efe42ed6f2968cec0c6c3ff307a4eb97ccc222d0fb142d7c10ac9de97578e8b097f42822dfb86d74ec11eee434d6b24b4662068acffc1ce9be25135b04aa9fe20a1ffc6ae7d43adc70d84d7a04c837621b553cc29e9cfa5a76ce487440f1989f43dd376562fd40f5545c85063fe69c52c38d2bbb8147007f232651e521ece3535fd9ce6989ce4b3ca273a8f2a69658ff5b3d2557a1fa8fd153aadbb866367013f8efa23f8e648317");
        let exp2: Vec<u8> = (0..420usize)
            .map(|i| (((i * 37 + (i / 3) * 11) % 97) + 32) as u8)
            .collect();
        let dec2 = inflate_zlib(&z2, exp2.len(), MAX_TOTAL_INFLATE_BYTES).expect("dynamic Huffman BTYPE=2 inflate failed");
        assert_eq!(dec2, exp2);

        // Corrupt adler32 MUST fail closed
        let mut bad_z1 = z1.clone();
        *bad_z1.last_mut().unwrap() ^= 0xff;
        assert!(inflate_zlib(&bad_z1, exp1.len(), MAX_TOTAL_INFLATE_BYTES).is_err());

        // 2. Test multi-material ByPolygon split, 5-bone weight truncation (>4), and external texture warning
        let id_mat = vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let mut objs = vec![
            TestNode::new("Model", vec![TestProp::I64(10), TestProp::Str("Model::TwinMat"), TestProp::Str("Mesh")], vec![]),
            TestNode::new(
                "Geometry",
                vec![TestProp::I64(20), TestProp::Str("Geometry::TwinGeo"), TestProp::Str("Mesh")],
                vec![
                    TestNode::new("Vertices", vec![TestProp::F64Arr(vec![
                        0.0, 0.0, 0.0,
                        100.0, 0.0, 0.0,
                        100.0, 100.0, 0.0,
                        0.0, 100.0, 0.0,
                    ], false)], vec![]),
                    // Pure triangles (no n-gon loss!), 2 triangles with materials 0 and 1
                    TestNode::new("PolygonVertexIndex", vec![TestProp::I32Arr(vec![0, 1, -3, 0, 2, -4], false)], vec![]),
                    TestNode::new("LayerElementMaterial", vec![TestProp::I32(0)], vec![
                        TestNode::new("MappingInformationType", vec![TestProp::Str("ByPolygon")], vec![]),
                        TestNode::new("Materials", vec![TestProp::I32Arr(vec![0, 1], false)], vec![]),
                    ]),
                ],
            ),
            TestNode::new("Material", vec![TestProp::I64(30), TestProp::Str("Material::MatA"), TestProp::Str("")], vec![]),
            TestNode::new("Material", vec![TestProp::I64(31), TestProp::Str("Material::MatB"), TestProp::Str("")], vec![]),
            TestNode::new("Texture", vec![TestProp::I64(40), TestProp::Str("Texture::ExtTex"), TestProp::Str("")], vec![
                TestNode::new("RelativeFilename", vec![TestProp::Str("missing_ext.png")], vec![]),
            ]),
            TestNode::new("Deformer", vec![TestProp::I64(50), TestProp::Str("Deformer::Skin"), TestProp::Str("Skin")], vec![]),
        ];
        let mut conns = vec![
            TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(20), TestProp::I64(10)], vec![]),
            TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(30), TestProp::I64(10)], vec![]),
            TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(31), TestProp::I64(10)], vec![]),
            TestNode::new("C", vec![TestProp::Str("OP"), TestProp::I64(40), TestProp::I64(30), TestProp::Str("DiffuseColor")], vec![]),
            TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(50), TestProp::I64(20)], vec![]),
        ];
        // Attach 5 bone clusters to vertex 0 to trigger explicit weights_truncated_gt4 loss report!
        for b in 0..5i64 {
            let bid = 100 + b;
            let cid = 200 + b;
            objs.push(TestNode::new("Model", vec![TestProp::I64(bid), TestProp::Str("Model::B"), TestProp::Str("LimbNode")], vec![]));
            objs.push(TestNode::new("Deformer", vec![TestProp::I64(cid), TestProp::Str("SubDeformer::C"), TestProp::Str("Cluster")], vec![
                TestNode::new("Indexes", vec![TestProp::I32Arr(vec![0, 1, 2, 3], false)], vec![]),
                TestNode::new("Weights", vec![TestProp::F64Arr(vec![0.20, 0.20, 0.20, 0.20], false)], vec![]),
                TestNode::new("Transform", vec![TestProp::F64Arr(id_mat.clone(), false)], vec![]),
                TestNode::new("TransformLink", vec![TestProp::F64Arr(id_mat.clone(), false)], vec![]),
            ]));
            conns.push(TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(cid), TestProp::I64(50)], vec![]));
            conns.push(TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(bid), TestProp::I64(cid)], vec![]));
        }

        let fbx = build_test_fbx(&[
            TestNode::new("Objects", vec![], objs),
            TestNode::new("Connections", vec![], conns),
        ]);
        let (glb, report) = import_fbx_bytes(&fbx).expect("multi-mat 5-bone FBX should import");
        assert_eq!(report.counts.primitives, 2, "ByPolygon 2 materials must split into 2 primitives");
        assert_eq!(report.counts.materials, 2);
        assert_eq!(report.counts.joints, 5);
        assert!(report.losses.iter().any(|l| l.kind == "weights_truncated_gt4"));
        assert!(report.losses.iter().any(|l| l.kind == "external_texture_unembedded"));

        // Confirm emitted GLB loads cleanly into BlueDraft's own TriMesh scene reader with exact metre bounds (100cm -> 1.0m)!
        let parsed = gltf::Gltf::from_slice(&glb).unwrap();
        let buffers = gltf::import_buffers(&parsed.document, None, parsed.blob).unwrap();
        let meshes = crate::mesh::meshes_from_scene(&parsed.document, &buffers, 1.0);
        assert_eq!(meshes.len(), 2);
        let max_x = meshes.iter().flat_map(|m| m.verts.iter()).map(|v| v.x).fold(f64::NEG_INFINITY, f64::max);
        assert!((max_x - 1.0).abs() < 1e-5, "expected 100cm converted to 1.0m, got {max_x}");
    }

    #[test]
    fn fbx_intake_guards_aggregate_inflate_budget_cyclic_hierarchy_missing_pivots_and_true_lossless() {
        let gs = TestNode::new(
            "GlobalSettings",
            vec![],
            vec![TestNode::new(
                "Properties70",
                vec![],
                vec![
                    TestNode::new("P", vec![TestProp::Str("UnitScaleFactor"), TestProp::Str("double"), TestProp::Str("Number"), TestProp::Str(""), TestProp::F64(100.0)], vec![]),
                    TestNode::new("P", vec![TestProp::Str("UpAxis"), TestProp::Str("int"), TestProp::Str("Integer"), TestProp::Str(""), TestProp::I32(1)], vec![]),
                    TestNode::new("P", vec![TestProp::Str("UpAxisSign"), TestProp::Str("int"), TestProp::Str("Integer"), TestProp::Str(""), TestProp::I32(1)], vec![]),
                ],
            )],
        );

        // 1. Aggregate decompression budget across multiple compressed arrays:
        //    3 arrays of 96 + 12 + 48 = 156 bytes total; each < 100 bytes, but aggregate exceeds 120 bytes!
        let multi_comp_fbx = build_test_fbx(&[
            TestNode::new("GlobalSettings", vec![], vec![
                TestNode::new("Properties70", vec![], vec![
                    TestNode::new("P", vec![TestProp::Str("UnitScaleFactor"), TestProp::Str("double"), TestProp::Str("Number"), TestProp::Str(""), TestProp::F64(100.0)], vec![]),
                ]),
            ]),
            TestNode::new("Objects", vec![], vec![
                TestNode::new("Model", vec![TestProp::I64(1), TestProp::Str("Model::Tri"), TestProp::Str("Mesh")], vec![]),
                TestNode::new("Geometry", vec![TestProp::I64(2), TestProp::Str("Geometry::TriGeo"), TestProp::Str("Mesh")], vec![
                    TestNode::new("Vertices", vec![TestProp::F64Arr(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0], true)], vec![]), // 96 B
                    TestNode::new("PolygonVertexIndex", vec![TestProp::I32Arr(vec![0, 1, -3], true)], vec![]), // 12 B
                    TestNode::new("LayerElementUV", vec![TestProp::I32(0)], vec![
                        TestNode::new("MappingInformationType", vec![TestProp::Str("ByPolygonVertex")], vec![]),
                        TestNode::new("ReferenceInformationType", vec![TestProp::Str("Direct")], vec![]),
                        TestNode::new("UV", vec![TestProp::F64Arr(vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0], true)], vec![]), // 48 B
                    ]),
                ]),
            ]),
            TestNode::new("Connections", vec![], vec![
                TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(2), TestProp::I64(1)], vec![]),
            ]),
        ]);
        let err_budget = import_fbx_bytes_with_budget(&multi_comp_fbx, 120).unwrap_err();
        assert!(
            err_budget.to_string().contains("aggregate_inflate_budget_exceeded"),
            "expected aggregate_inflate_budget_exceeded, got: {err_budget}"
        );
        // Same FBX with sufficient budget succeeds cleanly and is 100% lossless!
        let (_, rep_lossless) = import_fbx_bytes_with_budget(&multi_comp_fbx, 1024).unwrap();
        assert!(
            rep_lossless.lossless,
            "clean triangle FBX with GlobalSettings must be lossless, losses={:?}",
            rep_lossless.losses
        );

        // 2. Cyclic hierarchy (Model 10 -> Model 11 -> Model 10) MUST fail closed (never infinite loop or lossless!)
        let cyclic_fbx = build_test_fbx(&[
            gs,
            TestNode::new("Objects", vec![], vec![
                TestNode::new("Model", vec![TestProp::I64(10), TestProp::Str("Model::A"), TestProp::Str("Mesh")], vec![]),
                TestNode::new("Model", vec![TestProp::I64(11), TestProp::Str("Model::B"), TestProp::Str("Null")], vec![]),
                TestNode::new("Geometry", vec![TestProp::I64(20), TestProp::Str("Geometry::G"), TestProp::Str("Mesh")], vec![
                    TestNode::new("Vertices", vec![TestProp::F64Arr(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], false)], vec![]),
                    TestNode::new("PolygonVertexIndex", vec![TestProp::I32Arr(vec![0, 1, -3], false)], vec![]),
                ]),
            ]),
            TestNode::new("Connections", vec![], vec![
                TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(10), TestProp::I64(11)], vec![]),
                TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(11), TestProp::I64(10)], vec![]),
                TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(20), TestProp::I64(10)], vec![]),
            ]),
        ]);
        let err_cyc = import_fbx_bytes(&cyclic_fbx).unwrap_err();
        assert!(
            err_cyc.to_string().contains("cyclic_fbx_hierarchy"),
            "expected cyclic_fbx_hierarchy, got: {err_cyc}"
        );

        // 3. Missing cluster TransformLink + animated RotationPivot MUST mark lossless=false with explicit loss entries!
        let pivot_missing_fbx = build_test_fbx(&[
            TestNode::new("GlobalSettings", vec![], vec![
                TestNode::new("Properties70", vec![], vec![
                    TestNode::new("P", vec![TestProp::Str("UnitScaleFactor"), TestProp::Str("double"), TestProp::Str("Number"), TestProp::Str(""), TestProp::F64(100.0)], vec![]),
                ]),
            ]),
            TestNode::new("Objects", vec![], vec![
                TestNode::new("Model", vec![TestProp::I64(10), TestProp::Str("Model::MeshN"), TestProp::Str("Mesh")], vec![]),
                TestNode::new("Model", vec![TestProp::I64(11), TestProp::Str("Model::PivotBone"), TestProp::Str("LimbNode")], vec![
                    TestNode::new("Properties70", vec![], vec![
                        TestNode::new("P", vec![TestProp::Str("RotationPivot"), TestProp::Str("Vector3D"), TestProp::Str("Vector"), TestProp::Str(""), TestProp::F64(0.0), TestProp::F64(10.0), TestProp::F64(0.0)], vec![]),
                    ]),
                ]),
                TestNode::new("Geometry", vec![TestProp::I64(20), TestProp::Str("Geometry::G"), TestProp::Str("Mesh")], vec![
                    TestNode::new("Vertices", vec![TestProp::F64Arr(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], false)], vec![]),
                    TestNode::new("PolygonVertexIndex", vec![TestProp::I32Arr(vec![0, 1, -3], false)], vec![]),
                ]),
                TestNode::new("Deformer", vec![TestProp::I64(30), TestProp::Str("Deformer::Skin"), TestProp::Str("Skin")], vec![]),
                // Deliberately omit TransformLink to test missing cluster pivot detection!
                TestNode::new("Deformer", vec![TestProp::I64(31), TestProp::Str("SubDeformer::NoPivot"), TestProp::Str("Cluster")], vec![
                    TestNode::new("Indexes", vec![TestProp::I32Arr(vec![0, 1, 2], false)], vec![]),
                    TestNode::new("Weights", vec![TestProp::F64Arr(vec![1.0, 1.0, 1.0], false)], vec![]),
                ]),
                TestNode::new("AnimationStack", vec![TestProp::I64(40), TestProp::Str("AnimStack::Spin"), TestProp::Str("")], vec![]),
                TestNode::new("AnimationLayer", vec![TestProp::I64(41), TestProp::Str("AnimLayer::Base"), TestProp::Str("")], vec![]),
                TestNode::new("AnimationCurveNode", vec![TestProp::I64(42), TestProp::Str("AnimCurveNode::R"), TestProp::Str("")], vec![]),
                TestNode::new("AnimationCurve", vec![TestProp::I64(43), TestProp::Str("AnimCurve::RY"), TestProp::Str("")], vec![
                    TestNode::new("KeyTime", vec![TestProp::I64Arr(vec![0, 46_186_158_000], false)], vec![]),
                    TestNode::new("KeyValueFloat", vec![TestProp::F32Arr(vec![0.0, 90.0], false)], vec![]),
                ]),
            ]),
            TestNode::new("Connections", vec![], vec![
                TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(20), TestProp::I64(10)], vec![]),
                TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(30), TestProp::I64(20)], vec![]),
                TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(31), TestProp::I64(30)], vec![]),
                TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(11), TestProp::I64(31)], vec![]),
                TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(41), TestProp::I64(40)], vec![]),
                TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(42), TestProp::I64(41)], vec![]),
                TestNode::new("C", vec![TestProp::Str("OP"), TestProp::I64(42), TestProp::I64(11), TestProp::Str("Lcl Rotation")], vec![]),
                TestNode::new("C", vec![TestProp::Str("OP"), TestProp::I64(43), TestProp::I64(42), TestProp::Str("d|Y")], vec![]),
            ]),
        ]);
        let (_, rep_pivot) = import_fbx_bytes(&pivot_missing_fbx).expect("should import with explicit loss report");
        assert!(!rep_pivot.lossless, "missing pivots & animated RotationPivot MUST NOT be marked lossless");
        assert!(
            rep_pivot.losses.iter().any(|l| l.kind == "missing_cluster_pivot_matrix"),
            "missing_cluster_pivot_matrix expected, got {:?}",
            rep_pivot.losses
        );
        assert!(
            rep_pivot.losses.iter().any(|l| l.kind == "animated_pivot_offset_unsupported"),
            "animated_pivot_offset_unsupported expected, got {:?}",
            rep_pivot.losses
        );

        // 4. Regression for NODE_SKINNED_MESH_NON_ROOT: skinned mesh parented INSIDE bone hierarchy
        //    with unit conversion (cm -> m) AND child attachment + unshared animated parent warning!
        let id_mat = vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let nested_skin_fbx = build_test_fbx(&[
            TestNode::new("GlobalSettings", vec![], vec![
                TestNode::new("Properties70", vec![], vec![
                    TestNode::new("P", vec![TestProp::Str("UnitScaleFactor"), TestProp::Str("double"), TestProp::Str("Number"), TestProp::Str(""), TestProp::F64(1.0)], vec![]),
                ]),
            ]),
            TestNode::new("Objects", vec![], vec![
                TestNode::new("Model", vec![TestProp::I64(1), TestProp::Str("Model::RigGroup"), TestProp::Str("Null")], vec![]),
                TestNode::new("Model", vec![TestProp::I64(2), TestProp::Str("Model::Bone0"), TestProp::Str("LimbNode")], vec![]),
                // Skinned mesh parented under Bone0 AND having a rigid child FlagTip (id=4)!
                TestNode::new("Model", vec![TestProp::I64(3), TestProp::Str("Model::SailMesh"), TestProp::Str("Mesh")], vec![]),
                TestNode::new("Model", vec![TestProp::I64(4), TestProp::Str("Model::FlagTip"), TestProp::Str("Null")], vec![]),
                TestNode::new("Geometry", vec![TestProp::I64(20), TestProp::Str("Geometry::SailGeo"), TestProp::Str("Mesh")], vec![
                    TestNode::new("Vertices", vec![TestProp::F64Arr(vec![0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 100.0, 0.0], false)], vec![]),
                    TestNode::new("PolygonVertexIndex", vec![TestProp::I32Arr(vec![0, 1, -3], false)], vec![]),
                ]),
                TestNode::new("Deformer", vec![TestProp::I64(30), TestProp::Str("Deformer::Skin"), TestProp::Str("Skin")], vec![]),
                TestNode::new("Deformer", vec![TestProp::I64(31), TestProp::Str("SubDeformer::C0"), TestProp::Str("Cluster")], vec![
                    TestNode::new("Indexes", vec![TestProp::I32Arr(vec![0, 1, 2], false)], vec![]),
                    TestNode::new("Weights", vec![TestProp::F64Arr(vec![1.0, 1.0, 1.0], false)], vec![]),
                    TestNode::new("Transform", vec![TestProp::F64Arr(id_mat.clone(), false)], vec![]),
                    TestNode::new("TransformLink", vec![TestProp::F64Arr(id_mat, false)], vec![]),
                ]),
                // Animate SailMesh directly (unshared with Bone0!) -> MUST warn skinned_mesh_node_motion_ignored!
                TestNode::new("AnimationStack", vec![TestProp::I64(40), TestProp::Str("AnimStack::Sway"), TestProp::Str("")], vec![]),
                TestNode::new("AnimationLayer", vec![TestProp::I64(41), TestProp::Str("AnimLayer::Base"), TestProp::Str("")], vec![]),
                TestNode::new("AnimationCurveNode", vec![TestProp::I64(42), TestProp::Str("AnimCurveNode::T"), TestProp::Str("")], vec![]),
                TestNode::new("AnimationCurve", vec![TestProp::I64(43), TestProp::Str("AnimCurve::TX"), TestProp::Str("")], vec![
                    TestNode::new("KeyTime", vec![TestProp::I64Arr(vec![0, 46_186_158_000], false)], vec![]),
                    TestNode::new("KeyValueFloat", vec![TestProp::F32Arr(vec![0.0, 10.0], false)], vec![]),
                ]),
            ]),
            TestNode::new("Connections", vec![], vec![
                TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(2), TestProp::I64(1)], vec![]),
                TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(3), TestProp::I64(2)], vec![]),
                TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(4), TestProp::I64(3)], vec![]),
                TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(20), TestProp::I64(3)], vec![]),
                TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(30), TestProp::I64(20)], vec![]),
                TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(31), TestProp::I64(30)], vec![]),
                TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(2), TestProp::I64(31)], vec![]),
                TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(41), TestProp::I64(40)], vec![]),
                TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(42), TestProp::I64(41)], vec![]),
                TestNode::new("C", vec![TestProp::Str("OP"), TestProp::I64(42), TestProp::I64(3), TestProp::Str("Lcl Translation")], vec![]),
                TestNode::new("C", vec![TestProp::Str("OP"), TestProp::I64(43), TestProp::I64(42), TestProp::Str("d|X")], vec![]),
            ]),
        ]);
        let (nested_glb, nested_rep) = import_fbx_bytes(&nested_skin_fbx).expect("nested skinned FBX must import cleanly");
        assert!(
            nested_rep.losses.iter().any(|l| l.kind == "skinned_mesh_node_motion_ignored"),
            "direct animation on detached skinned carrier must warn skinned_mesh_node_motion_ignored, losses={:?}",
            nested_rep.losses
        );
        let ndoc = gltf::Gltf::from_slice(&nested_glb).unwrap();
        let n_roots: BTreeSet<usize> = ndoc.default_scene().unwrap().nodes().map(|n| n.index()).collect();
        let mut n_children: BTreeSet<usize> = BTreeSet::new();
        let mut sail_orig_has_flag_child = false;
        for n in ndoc.nodes() {
            for ch in n.children() {
                n_children.insert(ch.index());
                if n.name() == Some("SailMesh") && ch.name() == Some("FlagTip") {
                    sail_orig_has_flag_child = true;
                }
            }
        }
        assert!(sail_orig_has_flag_child, "original SailMesh hierarchy node must preserve child FlagTip");
        let skinned_nodes: Vec<_> = ndoc.nodes().filter(|n| n.skin().is_some()).collect();
        assert_eq!(skinned_nodes.len(), 1);
        assert!(n_roots.contains(&skinned_nodes[0].index()));
        assert!(!n_children.contains(&skinned_nodes[0].index()));

        // 5. Regression for Beacon.fbx: UpAxis=2 encoded as F64 ('Number') MUST convert +Z -> +Y (not silently fall back to +Y!),
        //    non-integer/out-of-range/non-orthogonal axis declarations MUST fail closed, and left-handed frames MUST warn!
        let make_axis_fbx = |props: Vec<TestNode>| {
            build_test_fbx(&[
                TestNode::new("GlobalSettings", vec![], vec![TestNode::new("Properties70", vec![], props)]),
                TestNode::new("Objects", vec![], vec![
                    TestNode::new("Model", vec![TestProp::I64(1), TestProp::Str("Model::Beacon"), TestProp::Str("Mesh")], vec![]),
                    TestNode::new("Geometry", vec![TestProp::I64(2), TestProp::Str("Geometry::BGeo"), TestProp::Str("Mesh")], vec![
                        TestNode::new("Vertices", vec![TestProp::F64Arr(vec![0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 0.0, 200.0], false)], vec![]),
                        TestNode::new("PolygonVertexIndex", vec![TestProp::I32Arr(vec![0, 1, -3], false)], vec![]),
                    ]),
                ]),
                TestNode::new("Connections", vec![], vec![
                    TestNode::new("C", vec![TestProp::Str("OO"), TestProp::I64(2), TestProp::I64(1)], vec![]),
                ]),
            ])
        };

        // 5A: F64 exact integer UpAxis=2.0, UpAxisSign=1.0 -> converts +Z (200cm) to +Y (2.0m), lossless!
        let beacon_f64 = make_axis_fbx(vec![
            TestNode::new("P", vec![TestProp::Str("UnitScaleFactor"), TestProp::Str("double"), TestProp::Str("Number"), TestProp::Str(""), TestProp::F64(1.0)], vec![]),
            TestNode::new("P", vec![TestProp::Str("UpAxis"), TestProp::Str("double"), TestProp::Str("Number"), TestProp::Str(""), TestProp::F64(2.0)], vec![]),
            TestNode::new("P", vec![TestProp::Str("UpAxisSign"), TestProp::Str("double"), TestProp::Str("Number"), TestProp::Str(""), TestProp::F64(1.0)], vec![]),
        ]);
        let (b_glb, b_rep) = import_fbx_bytes(&beacon_f64).expect("F64 exact-int UpAxis=2 must succeed");
        assert_eq!(b_rep.source_up_axis, "+Z");
        assert!(b_rep.axis_converted);
        assert!(b_rep.lossless, "clean F64 UpAxis=2 must stay lossless, losses={:?}", b_rep.losses);
        let bp = gltf::Gltf::from_slice(&b_glb).unwrap();
        let bbuf = gltf::import_buffers(&bp.document, None, bp.blob).unwrap();
        let bmeshes = crate::mesh::meshes_from_scene(&bp.document, &bbuf, 1.0);
        let max_y = bmeshes.iter().flat_map(|m| m.verts.iter()).map(|v| v.y).fold(f64::NEG_INFINITY, f64::max);
        assert!((max_y - 2.0).abs() < 1e-5, "Z=200cm must rotate to +Y=2.0m, got max_y={max_y}");

        // 5B: Non-integer F64 UpAxis=1.5 and out-of-range UpAxis=4 MUST fail closed!
        let bad_frac = make_axis_fbx(vec![
            TestNode::new("P", vec![TestProp::Str("UpAxis"), TestProp::Str("double"), TestProp::Str("Number"), TestProp::Str(""), TestProp::F64(1.5)], vec![]),
        ]);
        assert!(import_fbx_bytes(&bad_frac).unwrap_err().to_string().contains("invalid_global_axis_value"));
        let bad_range = make_axis_fbx(vec![
            TestNode::new("P", vec![TestProp::Str("UpAxis"), TestProp::Str("int"), TestProp::Str("Integer"), TestProp::Str(""), TestProp::I32(4)], vec![]),
        ]);
        assert!(import_fbx_bytes(&bad_range).unwrap_err().to_string().contains("invalid_global_axis_value"));

        // 5C: Non-orthogonal UpAxis=2 + FrontAxis=2 MUST fail closed!
        let bad_ortho = make_axis_fbx(vec![
            TestNode::new("P", vec![TestProp::Str("UpAxis"), TestProp::Str("int"), TestProp::Str("Integer"), TestProp::Str(""), TestProp::I32(2)], vec![]),
            TestNode::new("P", vec![TestProp::Str("FrontAxis"), TestProp::Str("int"), TestProp::Str("Integer"), TestProp::Str(""), TestProp::I32(2)], vec![]),
        ]);
        assert!(import_fbx_bytes(&bad_ortho).unwrap_err().to_string().contains("invalid_global_axis_frame"));

        // 5D: Left-handed UpAxis=2 (+Z), FrontAxis=1 (+Y), CoordAxis=0 (+X) MUST report unsupported_coord_front_handedness & lossless=false!
        let left_handed = make_axis_fbx(vec![
            TestNode::new("P", vec![TestProp::Str("UpAxis"), TestProp::Str("double"), TestProp::Str("Number"), TestProp::Str(""), TestProp::F64(2.0)], vec![]),
            TestNode::new("P", vec![TestProp::Str("UpAxisSign"), TestProp::Str("double"), TestProp::Str("Number"), TestProp::Str(""), TestProp::F64(1.0)], vec![]),
            TestNode::new("P", vec![TestProp::Str("FrontAxis"), TestProp::Str("double"), TestProp::Str("Number"), TestProp::Str(""), TestProp::F64(1.0)], vec![]),
            TestNode::new("P", vec![TestProp::Str("FrontAxisSign"), TestProp::Str("double"), TestProp::Str("Number"), TestProp::Str(""), TestProp::F64(1.0)], vec![]),
            TestNode::new("P", vec![TestProp::Str("CoordAxis"), TestProp::Str("double"), TestProp::Str("Number"), TestProp::Str(""), TestProp::F64(0.0)], vec![]),
            TestNode::new("P", vec![TestProp::Str("CoordAxisSign"), TestProp::Str("double"), TestProp::Str("Number"), TestProp::Str(""), TestProp::F64(1.0)], vec![]),
        ]);
        let (_, lh_rep) = import_fbx_bytes(&left_handed).expect("left-handed frame imports with explicit warning");
        assert!(!lh_rep.lossless);
        assert!(lh_rep.losses.iter().any(|l| l.kind == "unsupported_coord_front_handedness"));
    }
}
