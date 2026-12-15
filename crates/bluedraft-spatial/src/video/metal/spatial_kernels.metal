#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Shared C/Metal ABI structs (zero float3 fields; explicit 4/16-byte alignment)
// ============================================================================

struct FieldViewParam {
    // Grid-index projection rows: P_grid * [gx, gy, gz, 1]^T
    // Pre-shifted in f64 on CPU so origin subtraction has zero f32 cancellation.
    float4 p0;
    float4 p1;
    float4 p2;
    uint width;
    uint height;
    uint sdf_offset;      // offset in float elements into sdf_buf
    uint unexp_offset;    // offset in float elements into unexp_buf (UINT_MAX if none)
    uint depth_offset;    // offset in float elements into depth_buf (UINT_MAX if none)
    uint border_mask;     // bit0=L, bit1=R, bit2=T, bit3=B
    float inv_f_px;
    float weight;
    float thin_ref_px;
    float inv_r2;
    uint has_depth;
    uint _pad0;
};

struct FieldVolumeParam {
    uint nx;
    uint ny;
    uint nz;
    uint n_views;
    uint n_bricks;
    uint mode;            // 0 = Calibrated, 1 = Tracked, 2 = TrackedWithCuts
    uint has_unexp;
    uint use_depth;
    float voxel_size;
    float trunc;
    float origin_x;
    float origin_y;
    float origin_z;
    uint max_solid_pts;
    uint _pad0;
    uint _pad1;
};

struct BrickCoord {
    ushort x0;
    ushort y0;
    ushort z0;
    ushort _pad;
};

struct VoteKey {
    float s_world;
    uint vi;
};

inline float bilinear_sdf(
    device const float* sdf_buf,
    uint offset,
    uint w,
    uint h,
    float u,
    float v
) {
    float fx = clamp(u - 0.5f, 0.0f, float(w - 1));
    float fy = clamp(v - 0.5f, 0.0f, float(h - 1));
    uint x0 = uint(fx);
    uint y0 = uint(fy);
    uint x1 = min(x0 + 1u, w - 1u);
    uint y1 = min(y0 + 1u, h - 1u);
    float tx = fx - float(x0);
    float ty = fy - float(y0);
    uint r0 = offset + y0 * w;
    uint r1 = offset + y1 * w;
    float s00 = sdf_buf[r0 + x0];
    float s10 = sdf_buf[r0 + x1];
    float s01 = sdf_buf[r1 + x0];
    float s11 = sdf_buf[r1 + x1];
    float top = s00 + (s10 - s00) * tx;
    float bot = s01 + (s11 - s01) * tx;
    return top + (bot - top) * ty;
}

inline bool sample_sdf_px(
    device const float* sdf_buf,
    constant FieldViewParam& vp,
    float u,
    float v,
    thread float& out_s
) {
    float w = float(vp.width);
    float h = float(vp.height);
    bool out_l = u < 0.0f;
    bool out_r = u >= w;
    bool out_t = v < 0.0f;
    bool out_b = v >= h;
    if (out_l || out_r || out_t || out_b) {
        if ((out_l && ((vp.border_mask & 1u) != 0u)) ||
            (out_r && ((vp.border_mask & 2u) != 0u)) ||
            (out_t && ((vp.border_mask & 4u) != 0u)) ||
            (out_b && ((vp.border_mask & 8u) != 0u))) {
            return false;
        }
        float cx = clamp(u, 0.5f, w - 0.5f);
        float cy = clamp(v, 0.5f, h - 0.5f);
        float du = u - cx;
        float dv = v - cy;
        float extra = sqrt(du * du + dv * dv);
        float border_sdf = min(bilinear_sdf(sdf_buf, vp.sdf_offset, vp.width, vp.height, cx, cy), 0.0f);
        out_s = border_sdf - extra;
        return true;
    }
    out_s = bilinear_sdf(sdf_buf, vp.sdf_offset, vp.width, vp.height, u, v);
    return true;
}

inline float sample_unexp(
    device const float* unexp_buf,
    uint offset,
    uint w,
    uint h,
    float u,
    float v
) {
    if (u < 0.0f || v < 0.0f || u >= float(w) || v >= float(h)) {
        return 0.0f;
    }
    float fx = clamp(u - 0.5f, 0.0f, float(w - 1));
    float fy = clamp(v - 0.5f, 0.0f, float(h - 1));
    uint x0 = uint(fx);
    uint y0 = uint(fy);
    uint x1 = min(x0 + 1u, w - 1u);
    uint y1 = min(y0 + 1u, h - 1u);
    float tx = fx - float(x0);
    float ty = fy - float(y0);
    uint r0 = offset + y0 * w;
    uint r1 = offset + y1 * w;
    float a00 = unexp_buf[r0 + x0];
    float a10 = unexp_buf[r0 + x1];
    float a01 = unexp_buf[r1 + x0];
    float a11 = unexp_buf[r1 + x1];
    float top = a00 + (a10 - a00) * tx;
    float bot = a01 + (a11 - a01) * tx;
    return top + (bot - top) * ty;
}

// ============================================================================
// Kernel 1: Stage 1 early-exit strict visual-hull solid voxel collection
// One threadgroup of 64 threads per active 4x4x4 brick.
// ============================================================================
kernel void field_stage1_solid(
    constant FieldVolumeParam& vol          [[buffer(0)]],
    constant FieldViewParam* views          [[buffer(1)]],
    device const BrickCoord* bricks         [[buffer(2)]],
    device const float* sdf_buf             [[buffer(3)]],
    device packed_float3* solid_pts         [[buffer(4)]],
    device atomic_uint* solid_count         [[buffer(5)]],
    uint tg_id                              [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]]
) {
    if (tg_id >= vol.n_bricks) return;
    BrickCoord bc = bricks[tg_id];
    uint lx = tid & 3u;
    uint ly = (tid >> 2u) & 3u;
    uint lz = (tid >> 4u) & 3u;
    uint x = uint(bc.x0) + lx;
    uint y = uint(bc.y0) + ly;
    uint z = uint(bc.z0) + lz;
    if (x == 0u || y == 0u || z == 0u || x + 1u >= vol.nx || y + 1u >= vol.ny || z + 1u >= vol.nz) {
        return;
    }

    float4 g = float4(float(x), float(y), float(z), 1.0f);
    uint m = 0u;
    for (uint vi = 0u; vi < vol.n_views; ++vi) {
        constant FieldViewParam& vp = views[vi];
        float p2 = dot(vp.p2, g);
        if (p2 <= 1e-6f) continue;
        float inv = 1.0f / p2;
        float u = dot(vp.p0, g) * inv;
        float v = dot(vp.p1, g) * inv;
        float s_px;
        if (!sample_sdf_px(sdf_buf, vp, u, v, s_px)) continue;
        if (s_px <= 0.0f) return;
        m += 1u;
    }

    uint min_views = (vol.n_views >= 3u) ? 2u : 1u;
    if (m >= min_views) {
        uint slot = atomic_fetch_add_explicit(solid_count, 1u, memory_order_relaxed);
        if (slot < vol.max_solid_pts) {
            float wx = vol.origin_x + (float(x) + 0.5f) * vol.voxel_size;
            float wy = vol.origin_y + (float(y) + 0.5f) * vol.voxel_size;
            float wz = vol.origin_z + (float(z) + 0.5f) * vol.voxel_size;
            solid_pts[slot] = packed_float3(wx, wy, wz);
        }
    }
}

// ============================================================================
// Kernel 1b: Fill volume buffer with background constant (-4 * voxel_size) on GPU
// ============================================================================
kernel void field_fill_values(
    device float* values                    [[buffer(0)]],
    constant float& fill_val                [[buffer(1)]],
    constant uint& n_vals                   [[buffer(2)]],
    uint gid                                [[thread_position_in_grid]]
) {
    if (gid < n_vals) {
        values[gid] = fill_val;
    }
}

// ============================================================================
// Kernel 2: Stage 2 full fused multi-view SDF evaluation
// Exact match to CPU `eval_row4_full`: silhouette, Soft-RMS residual rescue,
// cut recovery, thin-tip slack, zero-dead-zone depth TSDF + rim-guarded carving.
// ============================================================================
kernel void field_stage2_fuse(
    constant FieldVolumeParam& vol          [[buffer(0)]],
    constant FieldViewParam* views          [[buffer(1)]],
    device const BrickCoord* bricks         [[buffer(2)]],
    device const float* sdf_buf             [[buffer(3)]],
    device const float* unexp_buf           [[buffer(4)]],
    device const float* depth_buf           [[buffer(5)]],
    device const float* depth_min_buf       [[buffer(6)]],
    device const float* depth_jump_buf      [[buffer(7)]],
    device float* values                    [[buffer(8)]],
    uint tg_id                              [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]]
) {
    if (tg_id >= vol.n_bricks) return;
    BrickCoord bc = bricks[tg_id];
    uint lx = tid & 3u;
    uint ly = (tid >> 2u) & 3u;
    uint lz = (tid >> 4u) & 3u;
    uint x = uint(bc.x0) + lx;
    uint y = uint(bc.y0) + ly;
    uint z = uint(bc.z0) + lz;
    if (x == 0u || y == 0u || z == 0u || x + 1u >= vol.nx || y + 1u >= vol.ny || z + 1u >= vol.nz) {
        return;
    }

    uint out_idx = (z * vol.ny + y) * vol.nx + x;
    float4 g = float4(float(x), float(y), float(z), 1.0f);

    VoteKey kv[16];
    float s_px_tab[16];
    float u_tab[16];
    float v_tab[16];
    float p2_tab[16];

    uint mk = 0u;
    float w_total = 0.0f;
    float u_weight = 0.0f;
    float mp_sum = 0.0f;
    float neg2_sum = 0.0f;
    float worst_s_px = INFINITY;
    float second_s_px = INFINITY;
    float worst_s_w = INFINITY;
    float thin_ref_sum = 0.0f;
    float px_scale_sum = 0.0f;

    bool has_unexp = (vol.has_unexp != 0u);
    bool use_depth = (vol.use_depth != 0u);

    for (uint vi = 0u; vi < vol.n_views; ++vi) {
        constant FieldViewParam& vp = views[vi];
        float p2 = dot(vp.p2, g);
        if (p2 <= 1e-6f) continue;
        float inv = 1.0f / p2;
        float u = dot(vp.p0, g) * inv;
        float v = dot(vp.p1, g) * inv;
        float s_px;
        if (!sample_sdf_px(sdf_buf, vp, u, v, s_px)) continue;
        float px_to_world = p2 * vp.inv_f_px;
        float s_world = s_px * px_to_world;
        if (s_world < worst_s_w) worst_s_w = s_world;
        if (s_px < worst_s_px) {
            second_s_px = worst_s_px;
            worst_s_px = s_px;
        } else if (s_px < second_s_px) {
            second_s_px = s_px;
        }
        float w_k = vp.weight;
        mp_sum += w_k * clamp(s_px, 0.0f, 3.0f);
        if (s_px < 0.0f) {
            float neg_c = min(-s_px, 5.0f);
            neg2_sum += w_k * neg_c * neg_c;
        }
        thin_ref_sum += w_k * vp.thin_ref_px;
        px_scale_sum += w_k * px_to_world;
        if (has_unexp && vp.unexp_offset != 0xFFFFFFFFu) {
            u_weight += w_k * sample_unexp(unexp_buf, vp.unexp_offset, vp.width, vp.height, u, v);
        }
        kv[mk].s_world = s_world;
        kv[mk].vi = vi;
        s_px_tab[vi] = s_px;
        if (use_depth) {
            u_tab[vi] = u;
            v_tab[vi] = v;
            p2_tab[vi] = p2;
        }
        w_total += w_k;
        mk += 1u;
    }

    float band = 3.0f * vol.voxel_size;
    uint min_views = (vol.n_views >= 3u) ? 2u : 1u;
    if (mk < min_views) {
        values[out_idx] = -4.0f * vol.voxel_size;
        return;
    }
    if (worst_s_w <= -band && worst_s_px <= -4.5f && second_s_px <= -5.0f) {
        values[out_idx] = -band;
        return;
    }

    for (uint i = 1u; i < mk; ++i) {
        VoteKey key = kv[i];
        uint j = i;
        while (j > 0u && kv[j - 1u].s_world > key.s_world) {
            kv[j] = kv[j - 1u];
            j -= 1u;
        }
        kv[j] = key;
    }

    float s_base = clamp(kv[0].s_world, -band, band);
    float v0_px = s_px_tab[kv[0].vi];
    float second_worst_s_px = (mk >= 2u) ? s_px_tab[kv[1].vi] : worst_s_px;
    bool rescue_margin_ok = (worst_s_px > -4.5f) || (mk >= 6u && second_worst_s_px > -3.5f);
    float med_px = s_px_tab[kv[mk / 2u].vi];
    float rescue_active = 0.0f;

    float s_sil = s_base;
    if (mk >= 4u && has_unexp && rescue_margin_ok) {
        float u_frac = u_weight / w_total;
        if (u_frac > 0.12f) {
            float thin_ref = thin_ref_sum / w_total;
            float thin = clamp((thin_ref - med_px) / (0.60f * thin_ref), 0.0f, 1.0f);
            float g_broad = clamp((u_frac - 0.25f) / 0.15f, 0.0f, 1.0f);
            float g_thin = clamp((u_frac - 0.12f) / 0.16f, 0.0f, 1.0f) * thin;
            float g_rescue = max(g_broad, g_thin);
            if (g_rescue > 0.0f) {
                float mp = mp_sum / w_total;
                float rms_neg = sqrt(neg2_sum / w_total);
                float cap_ref = (mk >= 6u && (u_frac >= 0.30f || second_worst_s_px > 0.0f))
                    ? second_worst_s_px
                    : worst_s_px;
                float s_rms_px = min(mp - 1.55f * rms_neg, cap_ref + 4.2f);
                float px_scale = px_scale_sum / w_total;
                float s_rms_world = clamp(s_rms_px * px_scale, -band, band);
                if (s_rms_world > s_base) {
                    rescue_active = g_rescue;
                    s_sil = s_base + g_rescue * (s_rms_world - s_base);
                }
            }
        }
    }

    if (vol.mode == 2u && mk >= 7u && v0_px < 0.0f && second_worst_s_px > -1.0f &&
        s_px_tab[kv[2].vi] >= 1.0f && u_weight > 0.14f * w_total) {
        float alpha = clamp((u_weight / w_total - 0.14f) / 0.13f, 0.0f, 1.0f);
        float cap = min(kv[1].s_world, band);
        s_sil = s_sil + alpha * max(cap - s_sil, 0.0f);
    }

    if (vol.mode != 0u && mk >= 10u && med_px < 4.0f &&
        s_px_tab[kv[(mk * 2u) / 3u].vi] < 6.0f && second_worst_s_px > -5.0f) {
        float anchor = kv[mk / 4u].s_world;
        float margin = min(px_scale_sum / w_total, vol.voxel_size * 0.5f);
        float slack = clamp((4.0f - med_px) / 1.5f, 0.0f, 1.0f);
        float candidate = min(anchor + 0.85f * margin, kv[1].s_world + 3.0f * margin);
        s_sil = s_sil + slack * max(candidate - s_sil, 0.0f);
    }

    float thin_depth_att = clamp((med_px - 1.5f) / 2.5f, 0.0f, 1.0f);
    float depth_gate = (1.0f - rescue_active) * thin_depth_att;
    if (!use_depth || s_sil <= -band || depth_gate <= 0.05f) {
        values[out_idx] = s_sil;
        return;
    }

    float surf_sum = 0.0f;
    float surf_w = 0.0f;
    float carve_sum = 0.0f;
    float carve_w = 0.0f;
    uint carve_count = 0u;
    uint surf_count = 0u;
    uint coherent_cnt = 0u;
    float trunc = vol.trunc;

    for (uint i = 0u; i < mk; ++i) {
        uint vi = kv[i].vi;
        float s_px = s_px_tab[vi];
        constant FieldViewParam& vp = views[vi];
        if (s_px <= 0.5f || vp.has_depth == 0u || vp.depth_offset == 0xFFFFFFFFu) continue;
        float u = u_tab[vi];
        float v = v_tab[vi];
        if (u < 0.0f || v < 0.0f || u >= float(vp.width) || v >= float(vp.height)) continue;
        uint ix = min(uint(u), vp.width - 1u);
        uint iy = min(uint(v), vp.height - 1u);
        uint didx = vp.depth_offset + iy * vp.width + ix;
        float d0 = depth_buf[didx];
        if (!isfinite(d0) || d0 <= 1e-6f) continue;
        float dmin_r = depth_min_buf[didx];
        float djump3 = depth_jump_buf[didx];

        float inv_r2 = vp.inv_r2;
        float p2 = p2_tab[vi];
        float phi = (p2 - d0) * inv_r2;
        if (phi > trunc) continue;
        float jump_w = djump3 * inv_r2;
        float w_k = vp.weight;

        if (phi >= -trunc) {
            if (jump_w < 3.0f * trunc) {
                float rim_w = clamp((s_px - 0.5f) / 2.0f, 0.0f, 1.0f);
                float back_w = (phi > 0.5f * trunc)
                    ? clamp((trunc - phi) / (0.5f * trunc), 0.0f, 1.0f)
                    : 1.0f;
                float w = w_k * rim_w * back_w;
                if (w > 1e-4f) {
                    surf_sum += w * phi;
                    surf_w += w;
                    surf_count += 1u;
                }
            }
        } else {
            float rim_start = (jump_w < 3.0f * trunc) ? 0.5f : 1.5f;
            float carve_rim_w = clamp((s_px - rim_start) / 1.5f, 0.0f, 1.0f);
            if (carve_rim_w > 0.0f) {
                float phi_min = (p2 - dmin_r) * inv_r2;
                if (phi_min < -0.15f * trunc) {
                    float w = w_k * carve_rim_w;
                    carve_sum += w * max(phi_min, -band);
                    carve_w += w;
                    carve_count += 1u;
                    coherent_cnt += (jump_w < 3.0f * trunc) ? 1u : 0u;
                }
            }
        }
    }

    if (vol.mode != 0u) {
        if (carve_count < 2u || (carve_count == 2u && coherent_cnt == 0u)) {
            carve_w = 0.0f;
        }
        if (surf_count + carve_count < 2u) {
            values[out_idx] = s_sil;
            return;
        }
    }

    if (surf_w > 0.0f) {
        if (carve_w > surf_w * 1.5f) {
            float alpha = clamp(carve_w / (carve_w + 0.15f), 0.0f, 1.0f) * depth_gate;
            float target = min(s_sil, carve_sum / carve_w);
            values[out_idx] = s_sil + alpha * (target - s_sil);
        } else {
            float d_surf = surf_sum / surf_w;
            float alpha = clamp(surf_w / (surf_w + 0.25f), 0.0f, 1.0f) * depth_gate;
            float target = min(s_sil, d_surf);
            values[out_idx] = s_sil + alpha * (target - s_sil);
        }
    } else if (carve_w > 0.0f) {
        float alpha = clamp(carve_w / (carve_w + 0.15f), 0.0f, 1.0f) * depth_gate;
        float target = min(s_sil, carve_sum / carve_w);
        values[out_idx] = s_sil + alpha * (target - s_sil);
    } else {
        values[out_idx] = s_sil;
    }
}

// ============================================================================
// Stereo Compute Kernels (Stage A 56-step Sweep + Stage C Dense Verification)
// Exact match to CPU `Patch::read`, `nearest`, `subpixel<CHECK>`, `detail`,
// `sweep_seed`, `verify_depth`, and Stage C dense expansion.
// ============================================================================

constant int ST_R = 2;
constant int ST_SIDE = 5;
constant int ST_N = 25;
constant int ST_SWEEP_STEPS = 56;
constant float ST_SIGMA = 2.2f;

struct StereoImageDesc {
    uint width;
    uint height;
    uint gray_offset;    // byte offset into gray_pool
    uint inside_offset;  // byte offset into inside_pool
    uint chroma_offset;  // element offset (char2) into chroma_pool (UINT_MAX if none)
    uint _pad0;
};

struct StereoWarpDesc {
    // 3x3 homography H stored row-major in xyz of h0, h1, h2; translation t in t_vec.xyz
    float4 h0;
    float4 h1;
    float4 h2;
    float4 t_vec;
    uint img_idx;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct StereoTargetDesc {
    uint ref_img_idx;
    uint warp_offset;
    uint n_warps;
    uint stride;
    uint nx;
    uint ny;
    uint i_lo;
    uint i_hi;
    uint j_lo;
    uint j_hi;
    uint seed_offset;    // offset into global seeds / seed_scores arrays
    uint depth_offset;   // offset into global depth array
    float near_z;
    float far_z;
    uint _pad0;
    uint _pad1;
};

struct StereoSweepJob {
    uint target_idx;
    ushort si;
    ushort sj;
};

struct StereoCellPlane {
    float z;
    float slope_x;
    float slope_y;
    uint valid;
};

struct StereoPatch {
    uchar data[25];
    short2 center_rg;
    bool has_rgb;
    float sum;
    float inv;
    float sigma;
    float gxx;
    float gxy;
    float gyy;
};

inline bool st_read_patch(
    device const uchar* gray_pool,
    device const uchar* inside_pool,
    device const char2* chroma_pool,
    constant StereoImageDesc& im,
    uint idx,
    thread StereoPatch& out
) {
    if (inside_pool[im.inside_offset + idx] == 0u) return false;
    uint w = im.width;
    uint a = 0u;
    uint b = 0u;
    uint j = im.gray_offset + idx - uint(ST_R) * (w + 1u);
    for (int r = 0; r < ST_SIDE; ++r) {
        for (int c = 0; c < ST_SIDE; ++c) {
            uchar v = gray_pool[j + uint(c)];
            out.data[r * ST_SIDE + c] = v;
            uint vu = uint(v);
            a += vu;
            b += vu * vu;
        }
        j += w;
    }
    float var = float(b) * float(ST_N) - float(a * a);
    if (var < float(ST_N * ST_N) * ST_SIGMA * ST_SIGMA) return false;

    uchar lo = 255u;
    uchar hi = 0u;
    for (int dy = 0; dy < 3; ++dy) {
        for (int dx = 0; dx < 3; ++dx) {
            uchar v = out.data[(dy + 1) * ST_SIDE + (dx + 1)];
            hi = max(hi, v);
            lo = min(lo, v);
        }
    }
    if (int(hi) - int(lo) < 4 || out.data[12] >= 253u) return false;

    int xx = 0, xy = 0, yy = 0;
    for (int y = 1; y < ST_SIDE - 1; ++y) {
        for (int x = 1; x < ST_SIDE - 1; ++x) {
            int k = y * ST_SIDE + x;
            int dx = int(out.data[k + 1]) - int(out.data[k - 1]);
            int dy = int(out.data[k + ST_SIDE]) - int(out.data[k - ST_SIDE]);
            xx += dx * dx;
            yy += dy * dy;
            xy += dx * dy;
        }
    }
    if (xx + yy < 36) return false;

    if (im.chroma_offset != 0xFFFFFFFFu) {
        char2 ch = chroma_pool[im.chroma_offset + idx];
        out.center_rg = short2(short(ch.x), short(ch.y));
        out.has_rgb = true;
    } else {
        out.center_rg = short2(0, 0);
        out.has_rgb = false;
    }
    float std_n = sqrt(var);
    out.sum = float(a);
    out.inv = 1.0f / std_n;
    out.sigma = std_n / float(ST_N);
    out.gxx = float(xx);
    out.gxy = float(xy);
    out.gyy = float(yy);
    return true;
}

inline float st_score(thread const StereoPatch& p, uint a, uint b, uint c) {
    float var = float(b) * float(ST_N) - float(a * a);
    if (var < float(ST_N * ST_N) * ST_SIGMA * ST_SIGMA * 0.55f) return -1.0f;
    return (float(c) * float(ST_N) - float(a) * p.sum) * p.inv / sqrt(var);
}

inline bool st_chroma_ok(
    thread const StereoPatch& p,
    device const char2* chroma_pool,
    constant StereoImageDesc& im,
    uint idx,
    int max_half_diff
) {
    if (!p.has_rgb || im.chroma_offset == 0xFFFFFFFFu) return true;
    char2 c = chroma_pool[im.chroma_offset + idx];
    int d0 = abs(int(c.x) - int(p.center_rg.x));
    int d1 = abs(int(c.y) - int(p.center_rg.y));
    return max(d0, d1) <= max_half_diff;
}

inline float st_nearest(
    thread const StereoPatch& p,
    device const uchar* gray_pool,
    device const char2* chroma_pool,
    constant StereoImageDesc& im,
    uint idx
) {
    if (!st_chroma_ok(p, chroma_pool, im, idx, 13)) return -1.0f;
    uint w = im.width;
    uint j = im.gray_offset + idx - uint(ST_R) * (w + 1u);
    uint a = 0u, b = 0u, c = 0u;
    for (int r = 0; r < ST_SIDE; ++r) {
        int ro = r * ST_SIDE;
        for (int k = 0; k < ST_SIDE; ++k) {
            uint v = uint(gray_pool[j + uint(k)]);
            a += v;
            b += v * v;
            c += v * uint(p.data[ro + k]);
        }
        j += w;
    }
    return st_score(p, a, b, c);
}

inline bool st_detail(thread const StereoPatch& p, thread const uchar* sample, float sample_sigma) {
    const int LEN = 9;
    int a = 0, b = 0, aa = 0, bb = 0, ab = 0;
    for (int y = 1; y < ST_SIDE - 1; ++y) {
        for (int x = 1; x < ST_SIDE - 1; ++x) {
            int i = y * ST_SIDE + x;
            int r = 4 * int(p.data[i]) - int(p.data[i - 1]) - int(p.data[i + 1]) -
                    int(p.data[i - ST_SIDE]) - int(p.data[i + ST_SIDE]);
            int v = 4 * int(sample[i]) - int(sample[i - 1]) - int(sample[i + 1]) -
                    int(sample[i - ST_SIDE]) - int(sample[i + ST_SIDE]);
            a += r;
            b += v;
            aa += r * r;
            bb += v * v;
            ab += r * v;
        }
    }
    float faa = float(LEN * aa - a * a);
    float fbb = float(LEN * bb - b * b);
    float fab = float(LEN * ab - a * b);
    float t1 = 9.0f * max(0.20f * p.sigma, 2.0f);
    float t2 = 9.0f * max(0.16f * sample_sigma, 1.8f);
    return faa > t1 * t1 && fbb > t2 * t2 && fab > 0.14f * sqrt(faa * fbb);
}

inline float st_subpixel(
    thread const StereoPatch& p,
    device const uchar* gray_pool,
    device const uchar* inside_pool,
    device const char2* chroma_pool,
    constant StereoImageDesc& im,
    float2 uv_in,
    bool do_check
) {
    float2 uv = uv_in - float2(0.5f, 0.5f);
    if (!(uv.x >= 0.0f && uv.y >= 0.0f && uv.x < float(im.width - 1u) && uv.y < float(im.height - 1u))) {
        return -1.0f;
    }
    uint x = uint(uv.x);
    uint y = uint(uv.y);
    uint w = im.width;
    uint idx = y * w + x;
    uint io = im.inside_offset + idx;
    if ((inside_pool[io] & inside_pool[io + 1u] & inside_pool[io + w] & inside_pool[io + w + 1u]) == 0u) {
        return -1.0f;
    }
    if (do_check && !st_chroma_ok(p, chroma_pool, im, idx, 14)) {
        return -1.0f;
    }
    uint fu = uint(round((uv.x - float(x)) * 64.0f));
    uint fv = uint(round((uv.y - float(y)) * 64.0f));
    uint u0 = 64u - fu;
    uint v0 = 64u - fv;
    uint j = im.gray_offset + idx - uint(ST_R) * (w + 1u);
    uint a = 0u, b = 0u, c = 0u;
    uchar sample[25];
    for (int r = 0; r < ST_SIDE; ++r) {
        int ro = r * ST_SIDE;
        for (int k = 0; k < ST_SIDE; ++k) {
            uint p0 = j + uint(k);
            uint top = u0 * uint(gray_pool[p0]) + fu * uint(gray_pool[p0 + 1u]);
            uint bot = u0 * uint(gray_pool[p0 + w]) + fu * uint(gray_pool[p0 + w + 1u]);
            uint val = (v0 * top + fv * bot + 2048u) >> 12u;
            if (do_check) sample[ro + k] = uchar(val);
            a += val;
            b += val * val;
            c += val * uint(p.data[ro + k]);
        }
        j += w;
    }
    float sc = st_score(p, a, b, c);
    if (do_check && sc > 0.60f) {
        float q = sqrt(float(b) * float(ST_N) - float(a * a));
        float gain = q * p.inv;
        float offset = (float(a) - gain * p.sum) / float(ST_N);
        float sigma = q / float(ST_N);
        float err = 0.0f;
        for (int dy = 0; dy < 3; ++dy) {
            for (int dx = 0; dx < 3; ++dx) {
                int k = (dy + 1) * ST_SIDE + (dx + 1);
                float diff = float(sample[k]) - (gain * float(p.data[k]) + offset);
                if (dx == 1 && dy == 1 && fabs(diff) > 4.5f + 0.9f * sigma) {
                    return -1.0f;
                }
                err += diff * diff;
            }
        }
        if (err > 9.0f * (18.0f + 0.25f * sigma * sigma) || !st_detail(p, sample, sigma)) {
            return -1.0f;
        }
    }
    return sc;
}

inline bool st_observable_along(thread const StereoPatch& p, float2 edir) {
    float len2 = dot(edir, edir);
    if (len2 < 1e-6f) return false;
    float inv_l = rsqrt(len2);
    float ex = edir.x * inv_l;
    float ey = edir.y * inv_l;
    float dir_energy = p.gxx * ex * ex + 2.0f * p.gxy * ex * ey + p.gyy * ey * ey;
    float trace = p.gxx + p.gyy;
    return dir_energy > 28.0f && dir_energy > 0.08f * trace;
}

inline bool st_pixel_idx(
    device const uchar* inside_pool,
    constant StereoImageDesc& im,
    float2 q,
    thread uint& out_idx
) {
    if (!(q.x >= 0.0f && q.y >= 0.0f && q.x < float(im.width) && q.y < float(im.height))) {
        return false;
    }
    uint idx = uint(q.y) * im.width + uint(q.x);
    if (inside_pool[im.inside_offset + idx] == 0u) return false;
    out_idx = idx;
    return true;
}

inline bool st_is_periodic_along(
    thread const StereoPatch& p,
    device const uchar* gray_pool,
    device const uchar* inside_pool,
    device const char2* chroma_pool,
    constant StereoImageDesc& im,
    float px,
    float py,
    float2 edir
) {
    float len = length(edir);
    if (len < 1e-4f) return false;
    float2 step = edir / len;
    for (int lag = 4; lag <= 10; ++lag) {
        float2 d = step * float(lag);
        for (int s = 0; s < 2; ++s) {
            float sgn = (s == 0) ? -1.0f : 1.0f;
            uint j;
            if (st_pixel_idx(inside_pool, im, float2(px + d.x * sgn, py + d.y * sgn), j)) {
                if (st_nearest(p, gray_pool, chroma_pool, im, j) >= 0.78f) {
                    return true;
                }
            }
        }
    }
    return false;
}

inline float3 st_mul_h(constant StereoWarpDesc& w, float3 p) {
    return float3(dot(w.h0.xyz, p), dot(w.h1.xyz, p), dot(w.h2.xyz, p));
}

inline float st_eval_sub(
    thread const StereoPatch& patch,
    thread const float3* rays,
    thread const uint* act_k,
    uint act_len,
    uint warp_offset,
    constant StereoWarpDesc* warps,
    constant StereoImageDesc* images,
    device const uchar* gray_pool,
    device const uchar* inside_pool,
    device const char2* chroma_pool,
    float inv_z
) {
    if (inv_z <= 1e-6f) return -1.0f;
    float z = 1.0f / inv_z;
    float s1 = -1.0f, s2 = -1.0f, s3 = -1.0f;
    uint cnt = 0u;
    for (uint ai = 0u; ai < act_len; ++ai) {
        uint k = act_k[ai];
        constant StereoWarpDesc& wd = warps[warp_offset + k];
        float3 q = rays[k] * z + wd.t_vec.xyz;
        if (q.z <= 1e-5f) continue;
        float s = st_subpixel(patch, gray_pool, inside_pool, chroma_pool, images[wd.img_idx], q.xy / q.z, false);
        if (s > 0.35f) {
            cnt += 1u;
            if (s > s1) { s3 = s2; s2 = s1; s1 = s; }
            else if (s > s2) { s3 = s2; s2 = s; }
            else if (s > s3) { s3 = s; }
        }
    }
    if (cnt < 2u) return -1.0f;
    if (cnt >= 3u && s3 > 0.50f) return 0.40f * s1 + 0.35f * s2 + 0.25f * s3;
    return 0.52f * s1 + 0.48f * s2;
}

// ============================================================================
// Kernel 3: Batched Stage A multi-view inverse-depth plane sweep across targets
// ============================================================================
kernel void stereo_sweep_seeds(
    device const StereoSweepJob* jobs       [[buffer(0)]],
    constant StereoTargetDesc* targets      [[buffer(1)]],
    constant StereoWarpDesc* warps          [[buffer(2)]],
    constant StereoImageDesc* images        [[buffer(3)]],
    device const uchar* gray_pool           [[buffer(4)]],
    device const uchar* inside_pool         [[buffer(5)]],
    device const char2* chroma_pool         [[buffer(6)]],
    device float* out_seeds                 [[buffer(7)]],
    device float* out_scores                [[buffer(8)]],
    constant uint& n_jobs                   [[buffer(9)]],
    uint gid                                [[thread_position_in_grid]]
) {
    if (gid >= n_jobs) return;
    StereoSweepJob job = jobs[gid];
    constant StereoTargetDesc& tgt = targets[job.target_idx];
    constant StereoImageDesc& ref_im = images[tgt.ref_img_idx];

    uint si = uint(job.si);
    uint sj = uint(job.sj);
    uint x = min(si * tgt.stride, ref_im.width - 1u);
    uint y = min(sj * tgt.stride, ref_im.height - 1u);
    uint seed_idx = tgt.seed_offset + sj * tgt.nx + si;

    StereoPatch patch;
    if (!st_read_patch(gray_pool, inside_pool, chroma_pool, ref_im, y * ref_im.width + x, patch)) {
        return;
    }

    float3 p = float3(float(x) + 0.5f, float(y) + 0.5f, 1.0f);
    uint k_max = min(tgt.n_warps, 6u);
    float3 rays[6];
    bool active[6];
    uint n_active = 0u;
    float max_span = 0.0f;
    bool checked_periodic = false;

    for (uint k = 0u; k < k_max; ++k) {
        active[k] = false;
        constant StereoWarpDesc& wd = warps[tgt.warp_offset + k];
        float3 ray = st_mul_h(wd, p);
        rays[k] = ray;
        float3 t = wd.t_vec.xyz;
        float3 a = ray * tgt.near_z + t;
        float3 b = ray * tgt.far_z + t;
        if (a.z <= 1e-4f || b.z <= 1e-4f) continue;
        float2 span = b.xy / b.z - a.xy / a.z;
        float len = length(span);
        if (len >= 4.5f && len < 260.0f && st_observable_along(patch, span)) {
            if (!checked_periodic) {
                checked_periodic = true;
                if (st_is_periodic_along(patch, gray_pool, inside_pool, chroma_pool, ref_im, p.x, p.y, span)) {
                    return;
                }
            }
            active[k] = true;
            n_active += 1u;
            max_span = max(max_span, len);
        }
    }
    if (n_active < 2u) return;

    int steps = clamp(int(ceil(max_span * 1.15f)), 16, ST_SWEEP_STEPS);
    float inv_near = 1.0f / tgt.near_z;
    float inv_far = 1.0f / tgt.far_z;
    float inv_step = (inv_far - inv_near) / float(steps - 1);

    uint act_k[6];
    float3 q0[6];
    float3 dq[6];
    uint act_len = 0u;
    for (uint k = 0u; k < k_max; ++k) {
        if (active[k]) {
            constant StereoWarpDesc& wd = warps[tgt.warp_offset + k];
            act_k[act_len] = k;
            q0[act_len] = rays[k] + wd.t_vec.xyz * inv_near;
            dq[act_len] = wd.t_vec.xyz * inv_step;
            act_len += 1u;
        }
    }

    // Maintain only the top 6 distinct depth-step scores (48 B instead of 224 B agg_scores[56]):
    // since at most 5 indices satisfy |di - best_i| < 3, the true runner-up outside [best_i-2..best_i+2]
    // is mathematically guaranteed to appear inside the top 6!
    float top_s[6] = {-1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f};
    int top_i[6] = {-1, -1, -1, -1, -1, -1};

    for (int di = 0; di < steps; ++di) {
        float s1 = -1.0f, s2 = -1.0f, s3 = -1.0f;
        uint cnt = 0u;
        float inv_z = inv_near + inv_step * float(di);
        float z_min = 1e-5f * inv_z;
        for (uint ai = 0u; ai < act_len; ++ai) {
            float3 q = q0[ai] + dq[ai] * float(di);
            if (q.z <= z_min) continue;
            float inv_qz = 1.0f / q.z;
            constant StereoWarpDesc& wd = warps[tgt.warp_offset + act_k[ai]];
            constant StereoImageDesc& sim = images[wd.img_idx];
            uint j;
            if (!st_pixel_idx(inside_pool, sim, float2(q.x * inv_qz, q.y * inv_qz), j)) continue;
            float s = st_nearest(patch, gray_pool, chroma_pool, sim, j);
            if (s > 0.30f) {
                cnt += 1u;
                if (s > s1) { s3 = s2; s2 = s1; s1 = s; }
                else if (s > s2) { s3 = s2; s2 = s; }
                else if (s > s3) { s3 = s; }
            }
        }
        if (cnt >= 2u && s2 >= 0.45f) {
            float agg = (cnt >= 3u && s3 >= 0.48f)
                ? (0.40f * s1 + 0.35f * s2 + 0.25f * s3)
                : (0.52f * s1 + 0.48f * s2);
            if (agg > top_s[5]) {
                int pos = 5;
                while (pos > 0 && agg > top_s[pos - 1]) {
                    top_s[pos] = top_s[pos - 1];
                    top_i[pos] = top_i[pos - 1];
                    pos -= 1;
                }
                top_s[pos] = agg;
                top_i[pos] = di;
            }
        }
    }

    int best_i = top_i[0];
    float best_s = top_s[0];
    if (best_i <= 0 || best_i + 1 >= steps || best_s < 0.58f) return;

    float other = -1.0f;
    int other_i = -1;
    for (int k = 1; k < 6; ++k) {
        if (top_i[k] >= 0 && abs(top_i[k] - best_i) >= 3) {
            other = top_s[k];
            other_i = top_i[k];
            break;
        }
    }
    if (best_s - other < 0.038f) return;

    if (other_i >= 0) {
        float inv_o = inv_near + inv_step * float(other_i);
        other = max(other, st_eval_sub(patch, rays, act_k, act_len, tgt.warp_offset, warps, images, gray_pool, inside_pool, chroma_pool, inv_o - 0.5f * inv_step));
        other = max(other, st_eval_sub(patch, rays, act_k, act_len, tgt.warp_offset, warps, images, gray_pool, inside_pool, chroma_pool, inv_o));
        other = max(other, st_eval_sub(patch, rays, act_k, act_len, tgt.warp_offset, warps, images, gray_pool, inside_pool, chroma_pool, inv_o + 0.5f * inv_step));
    }

    float inv_center = inv_near + inv_step * float(best_i);
    float sc0 = st_eval_sub(patch, rays, act_k, act_len, tgt.warp_offset, warps, images, gray_pool, inside_pool, chroma_pool, inv_center - inv_step);
    float sc1 = st_eval_sub(patch, rays, act_k, act_len, tgt.warp_offset, warps, images, gray_pool, inside_pool, chroma_pool, inv_center);
    float sc2 = st_eval_sub(patch, rays, act_k, act_len, tgt.warp_offset, warps, images, gray_pool, inside_pool, chroma_pool, inv_center + inv_step);
    float denom = 2.0f * (sc0 + sc2 - 2.0f * sc1);
    float delta = (denom < -0.004f && sc0 > 0.0f && sc2 > 0.0f)
        ? clamp((sc0 - sc2) / denom, -0.65f, 0.65f)
        : 0.0f;
    float z_ref = 1.0f / (inv_center + delta * inv_step);
    if (!(z_ref >= tgt.near_z && z_ref <= tgt.far_z)) return;

    // Strict verified multi-view check (CHECK = true, all k_max sources)
    float vb1 = -1.0f, vb2 = -1.0f, vb3 = -1.0f;
    uint good = 0u;
    for (uint k = 0u; k < k_max; ++k) {
        constant StereoWarpDesc& wd = warps[tgt.warp_offset + k];
        float3 q = rays[k] * z_ref + wd.t_vec.xyz;
        if (q.z <= 1e-5f) continue;
        float s = st_subpixel(patch, gray_pool, inside_pool, chroma_pool, images[wd.img_idx], q.xy / q.z, true);
        if (s >= 0.66f) {
            good += 1u;
            if (s > vb1) { vb3 = vb2; vb2 = vb1; vb1 = s; }
            else if (s > vb2) { vb3 = vb2; vb2 = s; }
            else if (s > vb3) { vb3 = s; }
        }
    }
    if (good < 2u) return;
    float agg_ver = (good >= 3u) ? ((vb1 + vb2 + vb3) / 3.0f) : (0.5f * (vb1 + vb2));
    if (agg_ver < 0.72f || (agg_ver - other) < 0.045f) return;

    out_seeds[seed_idx] = z_ref;
    out_scores[seed_idx] = agg_ver;
}

// ============================================================================
// Kernel 4: Batched Stage C full-resolution slanted-plane verification
// One thread per pixel inside each valid stride x stride seed cell.
// ============================================================================
struct StereoExpandJob {
    uint target_idx;
    ushort x;
    ushort y;
    float obs_z;
};

kernel void stereo_expand_dense(
    device const StereoExpandJob* jobs      [[buffer(0)]],
    constant StereoTargetDesc* targets      [[buffer(1)]],
    constant StereoWarpDesc* warps          [[buffer(2)]],
    constant StereoImageDesc* images        [[buffer(3)]],
    device const uchar* gray_pool           [[buffer(4)]],
    device const uchar* inside_pool         [[buffer(5)]],
    device const char2* chroma_pool         [[buffer(6)]],
    device float* out_depth                 [[buffer(7)]],
    constant uint& n_jobs                   [[buffer(8)]],
    uint gid                                [[thread_position_in_grid]]
) {
    if (gid >= n_jobs) return;
    StereoExpandJob job = jobs[gid];
    constant StereoTargetDesc& tgt = targets[job.target_idx];
    constant StereoImageDesc& ref_im = images[tgt.ref_img_idx];

    uint q_idx = uint(job.y) * ref_im.width + uint(job.x);
    StereoPatch patch;
    if (!st_read_patch(gray_pool, inside_pool, chroma_pool, ref_im, q_idx, patch)) {
        return;
    }

    float3 p = float3(float(job.x) + 0.5f, float(job.y) + 0.5f, 1.0f);
    uint k_max = min(tgt.n_warps, 6u);
    uint passed = 0u;
    float sum_s = 0.0f;

    for (uint k = 0u; k < k_max; ++k) {
        constant StereoWarpDesc& wd = warps[tgt.warp_offset + k];
        float3 ray = st_mul_h(wd, p);
        float3 q = ray * job.obs_z + wd.t_vec.xyz;
        if (q.z <= 1e-5f) continue;
        float s = st_subpixel(patch, gray_pool, inside_pool, chroma_pool, images[wd.img_idx], q.xy / q.z, true);
        if (s >= 0.65f) {
            passed += 1u;
            sum_s += s;
            if (passed >= 2u && sum_s >= 1.40f) {
                out_depth[tgt.depth_offset + q_idx] = job.obs_z;
                return;
            }
        }
    }
}
