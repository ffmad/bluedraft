#ifndef BD_METAL_RUNTIME_H
#define BD_METAL_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float p0[4];
    float p1[4];
    float p2[4];
    uint32_t width;
    uint32_t height;
    uint32_t sdf_offset;
    uint32_t unexp_offset;
    uint32_t depth_offset;
    uint32_t border_mask;
    float inv_f_px;
    float weight;
    float thin_ref_px;
    float inv_r2;
    uint32_t has_depth;
    uint32_t _pad0;
} BdFieldViewParam;

typedef struct {
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t n_views;
    uint32_t n_bricks;
    uint32_t mode;
    uint32_t has_unexp;
    uint32_t use_depth;
    float voxel_size;
    float trunc;
    float origin_x;
    float origin_y;
    float origin_z;
    uint32_t max_solid_pts;
    uint32_t _pad0;
    uint32_t _pad1;
} BdFieldVolumeParam;

typedef struct {
    uint16_t x0;
    uint16_t y0;
    uint16_t z0;
    uint16_t _pad;
} BdBrickCoord;

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t gray_offset;
    uint32_t inside_offset;
    uint32_t chroma_offset;
    uint32_t _pad0;
} BdStereoImageDesc;

typedef struct {
    float h0[4];
    float h1[4];
    float h2[4];
    float t_vec[4];
    uint32_t img_idx;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
} BdStereoWarpDesc;

typedef struct {
    uint32_t ref_img_idx;
    uint32_t warp_offset;
    uint32_t n_warps;
    uint32_t stride;
    uint32_t nx;
    uint32_t ny;
    uint32_t i_lo;
    uint32_t i_hi;
    uint32_t j_lo;
    uint32_t j_hi;
    uint32_t seed_offset;
    uint32_t depth_offset;
    float near_z;
    float far_z;
    uint32_t _pad0;
    uint32_t _pad1;
} BdStereoTargetDesc;

typedef struct {
    uint32_t target_idx;
    uint16_t si;
    uint16_t sj;
} BdStereoSweepJob;

typedef struct {
    uint32_t target_idx;
    uint16_t x;
    uint16_t y;
    float obs_z;
} BdStereoExpandJob;

/// Initialize the shared Metal device, command queue, and precompiled kernel library once.
/// Returns 1 if ready, 0 if Metal is unavailable or initialization failed.
int bd_metal_init(const uint8_t* metallib_bytes, size_t metallib_len);

typedef struct BdMetalFieldSession BdMetalFieldSession;
typedef struct BdMetalStereoSession BdMetalStereoSession;

BdMetalFieldSession* bd_metal_field_create(
    const BdFieldViewParam* views,
    uint32_t n_views,
    const BdBrickCoord* bricks,
    uint32_t n_bricks,
    const float* sdf_buf,
    size_t sdf_len,
    const float* depth_buf,
    const float* depth_min_buf,
    const float* depth_jump_buf,
    size_t depth_len
);

void bd_metal_field_destroy(BdMetalFieldSession* session);

/// Run Stage 1 early-exit visual hull on GPU; writes up to `max_solid_pts` `[f32; 3]` points
/// into `out_solid_pts` and sets `*out_count` to the total number of solid voxels found.
/// Returns 0 on success, non-zero on failure.
int bd_metal_field_stage1(
    BdMetalFieldSession* session,
    const BdFieldVolumeParam* vol,
    float* out_solid_pts,
    uint32_t max_solid_pts,
    uint32_t* out_count
);

/// Run Stage 2 full fused multi-view SDF on GPU into `in_out_values` (pre-filled with `-4*voxel_size`).
/// `unexp_buf` may be NULL (`unexp_len == 0`) when no unexplained foreground exists.
/// Returns 0 on success, non-zero on failure.
int bd_metal_field_stage2(
    BdMetalFieldSession* session,
    const BdFieldVolumeParam* vol,
    const BdFieldViewParam* updated_views,
    uint32_t n_views,
    const float* unexp_buf,
    size_t unexp_len,
    float* in_out_values,
    size_t values_len
);

BdMetalStereoSession* bd_metal_stereo_create(
    const BdStereoTargetDesc* targets,
    uint32_t n_targets,
    const BdStereoWarpDesc* warps,
    uint32_t n_warps,
    const BdStereoImageDesc* images,
    uint32_t n_images,
    const uint8_t* gray_pool,
    size_t gray_len,
    const uint8_t* inside_pool,
    size_t inside_len,
    const int8_t* chroma_pool,
    size_t chroma_len_pairs
);

void bd_metal_stereo_destroy(BdMetalStereoSession* session);

/// Run batched Stage A inverse-depth plane sweep across all targets.
/// `out_seeds` and `out_scores` must be pre-zeroed of length `total_seeds`.
/// Returns 0 on success, non-zero on failure.
int bd_metal_stereo_sweep(
    BdMetalStereoSession* session,
    const BdStereoSweepJob* jobs,
    uint32_t n_jobs,
    float* out_seeds,
    float* out_scores,
    size_t total_seeds
);

/// Run batched Stage C dense slanted-plane verification across all targets.
/// `out_depth` must be pre-zeroed of length `total_depth`.
/// Returns 0 on success, non-zero on failure.
int bd_metal_stereo_expand(
    BdMetalStereoSession* session,
    const BdStereoExpandJob* jobs,
    uint32_t n_jobs,
    float* out_depth,
    size_t total_depth
);

#ifdef __cplusplus
}
#endif

#endif // BD_METAL_RUNTIME_H
