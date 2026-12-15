#import "metal_runtime.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#import <stdlib.h>
#import <string.h>

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLComputePipelineState> pso_field_stage1;
    id<MTLComputePipelineState> pso_field_fill;
    id<MTLComputePipelineState> pso_field_stage2;
    id<MTLComputePipelineState> pso_stereo_sweep;
    id<MTLComputePipelineState> pso_stereo_expand;
    id<MTLBuffer> dummy_buf;
    int ready;
} BdMetalCtx;

static BdMetalCtx g_ctx = {0};

static id<MTLBuffer> make_shared_buf(const void* data, size_t bytes) {
    if (!g_ctx.device) return nil;
    if (bytes == 0 || data == NULL) {
        return g_ctx.dummy_buf;
    }
    return [g_ctx.device newBufferWithBytes:data
                                     length:bytes
                                    options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> make_empty_shared_buf(size_t bytes) {
    if (!g_ctx.device) return nil;
    size_t alloc_len = (bytes == 0) ? 16 : bytes;
    return [g_ctx.device newBufferWithLength:alloc_len
                                     options:MTLResourceStorageModeShared];
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) return nil;
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (err || !pso) return nil;
    return pso;
}

int bd_metal_init(const uint8_t* metallib_bytes, size_t metallib_len) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        @autoreleasepool {
            if (!metallib_bytes || metallib_len == 0) {
                g_ctx.ready = 0;
                return;
            }
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (!dev) {
                g_ctx.ready = 0;
                return;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (!q) {
                g_ctx.ready = 0;
                return;
            }
            dispatch_data_t ddata = dispatch_data_create(
                metallib_bytes,
                metallib_len,
                DISPATCH_TARGET_QUEUE_DEFAULT,
                DISPATCH_DATA_DESTRUCTOR_DEFAULT
            );
            NSError* err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithData:ddata error:&err];
            if (err || !lib) {
                g_ctx.ready = 0;
                return;
            }
            id<MTLComputePipelineState> p1 = make_pso(dev, lib, @"field_stage1_solid");
            id<MTLComputePipelineState> pf = make_pso(dev, lib, @"field_fill_values");
            id<MTLComputePipelineState> p2 = make_pso(dev, lib, @"field_stage2_fuse");
            id<MTLComputePipelineState> p3 = make_pso(dev, lib, @"stereo_sweep_seeds");
            id<MTLComputePipelineState> p4 = make_pso(dev, lib, @"stereo_expand_dense");
            id<MTLBuffer> dummy = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
            if (!p1 || !pf || !p2 || !p3 || !p4 || !dummy) {
                g_ctx.ready = 0;
                return;
            }
            memset([dummy contents], 0, 64);
            g_ctx.device = dev;
            g_ctx.queue = q;
            g_ctx.library = lib;
            g_ctx.pso_field_stage1 = p1;
            g_ctx.pso_field_fill = pf;
            g_ctx.pso_field_stage2 = p2;
            g_ctx.pso_stereo_sweep = p3;
            g_ctx.pso_stereo_expand = p4;
            g_ctx.dummy_buf = dummy;
            g_ctx.ready = 1;
        }
    });
    return g_ctx.ready;
}

// ============================================================================
// Field Session
// ============================================================================

struct BdMetalFieldSession {
    id<MTLBuffer> views_buf;
    id<MTLBuffer> bricks_buf;
    id<MTLBuffer> sdf_buf;
    id<MTLBuffer> depth_buf;
    id<MTLBuffer> depth_min_buf;
    id<MTLBuffer> depth_jump_buf;
    uint32_t n_bricks;
};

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
) {
    if (!g_ctx.ready || n_views == 0 || n_bricks == 0) return NULL;
    @autoreleasepool {
        BdMetalFieldSession* s = (BdMetalFieldSession*)calloc(1, sizeof(BdMetalFieldSession));
        if (!s) return NULL;
        s->n_bricks = n_bricks;
        s->views_buf = make_shared_buf(views, (size_t)n_views * sizeof(BdFieldViewParam));
        s->bricks_buf = make_shared_buf(bricks, (size_t)n_bricks * sizeof(BdBrickCoord));
        s->sdf_buf = make_shared_buf(sdf_buf, sdf_len * sizeof(float));
        if (depth_len > 0 && depth_buf && depth_min_buf && depth_jump_buf) {
            s->depth_buf = make_shared_buf(depth_buf, depth_len * sizeof(float));
            s->depth_min_buf = make_shared_buf(depth_min_buf, depth_len * sizeof(float));
            s->depth_jump_buf = make_shared_buf(depth_jump_buf, depth_len * sizeof(float));
        } else {
            s->depth_buf = g_ctx.dummy_buf;
            s->depth_min_buf = g_ctx.dummy_buf;
            s->depth_jump_buf = g_ctx.dummy_buf;
        }
        if (!s->views_buf || !s->bricks_buf || !s->sdf_buf ||
            !s->depth_buf || !s->depth_min_buf || !s->depth_jump_buf) {
            bd_metal_field_destroy(s);
            return NULL;
        }
        return s;
    }
}

void bd_metal_field_destroy(BdMetalFieldSession* s) {
    if (!s) return;
    @autoreleasepool {
        s->views_buf = nil;
        s->bricks_buf = nil;
        s->sdf_buf = nil;
        s->depth_buf = nil;
        s->depth_min_buf = nil;
        s->depth_jump_buf = nil;
        free(s);
    }
}

int bd_metal_field_stage1(
    BdMetalFieldSession* s,
    const BdFieldVolumeParam* vol,
    float* out_solid_pts,
    uint32_t max_solid_pts,
    uint32_t* out_count
) {
    if (!g_ctx.ready || !s || !vol || !out_solid_pts || !out_count) return -1;
    @autoreleasepool {
        size_t pts_bytes = (size_t)max_solid_pts * 3 * sizeof(float);
        id<MTLBuffer> pts_buf = make_empty_shared_buf(pts_bytes);
        id<MTLBuffer> cnt_buf = make_empty_shared_buf(sizeof(uint32_t));
        if (!pts_buf || !cnt_buf) return -2;
        *(uint32_t*)[cnt_buf contents] = 0u;

        id<MTLCommandBuffer> cmd = [g_ctx.queue commandBuffer];
        if (!cmd) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -4;

        [enc setComputePipelineState:g_ctx.pso_field_stage1];
        [enc setBytes:vol length:sizeof(BdFieldVolumeParam) atIndex:0];
        [enc setBuffer:s->views_buf offset:0 atIndex:1];
        [enc setBuffer:s->bricks_buf offset:0 atIndex:2];
        [enc setBuffer:s->sdf_buf offset:0 atIndex:3];
        [enc setBuffer:pts_buf offset:0 atIndex:4];
        [enc setBuffer:cnt_buf offset:0 atIndex:5];

        MTLSize tg_count = MTLSizeMake(s->n_bricks, 1, 1);
        MTLSize tg_size = MTLSizeMake(64, 1, 1);
        [enc dispatchThreadgroups:tg_count threadsPerThreadgroup:tg_size];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) return -5;

        uint32_t count = *(const uint32_t*)[cnt_buf contents];
        *out_count = count;
        uint32_t to_copy = (count < max_solid_pts) ? count : max_solid_pts;
        if (to_copy > 0) {
            memcpy(out_solid_pts, [pts_buf contents], (size_t)to_copy * 3 * sizeof(float));
        }
        return 0;
    }
}

int bd_metal_field_stage2(
    BdMetalFieldSession* s,
    const BdFieldVolumeParam* vol,
    const BdFieldViewParam* updated_views,
    uint32_t n_views,
    const float* unexp_buf,
    size_t unexp_len,
    float* in_out_values,
    size_t values_len
) {
    if (!g_ctx.ready || !s || !vol || !in_out_values || values_len == 0) return -1;
    @autoreleasepool {
        if (updated_views && n_views > 0) {
            size_t vbytes = (size_t)n_views * sizeof(BdFieldViewParam);
            if ([s->views_buf length] >= vbytes) {
                memcpy([s->views_buf contents], updated_views, vbytes);
            } else {
                s->views_buf = make_shared_buf(updated_views, vbytes);
                if (!s->views_buf) return -2;
            }
        }
        id<MTLBuffer> u_buf = (unexp_buf && unexp_len > 0)
            ? make_shared_buf(unexp_buf, unexp_len * sizeof(float))
            : g_ctx.dummy_buf;
        id<MTLBuffer> val_buf = make_empty_shared_buf(values_len * sizeof(float));
        if (!u_buf || !val_buf) return -2;

        id<MTLCommandBuffer> cmd = [g_ctx.queue commandBuffer];
        if (!cmd) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -4;

        // Fill background value directly on GPU in the same encoder (avoids 8MB CPU upload).
        float fill_val = -4.0f * vol->voxel_size;
        uint32_t n_vals = (uint32_t)values_len;
        [enc setComputePipelineState:g_ctx.pso_field_fill];
        [enc setBuffer:val_buf offset:0 atIndex:0];
        [enc setBytes:&fill_val length:sizeof(float) atIndex:1];
        [enc setBytes:&n_vals length:sizeof(uint32_t) atIndex:2];
        NSUInteger fill_tg = 256;
        NSUInteger fill_groups = ((NSUInteger)n_vals + fill_tg - 1) / fill_tg;
        [enc dispatchThreadgroups:MTLSizeMake(fill_groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(fill_tg, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:g_ctx.pso_field_stage2];
        [enc setBytes:vol length:sizeof(BdFieldVolumeParam) atIndex:0];
        [enc setBuffer:s->views_buf offset:0 atIndex:1];
        [enc setBuffer:s->bricks_buf offset:0 atIndex:2];
        [enc setBuffer:s->sdf_buf offset:0 atIndex:3];
        [enc setBuffer:u_buf offset:0 atIndex:4];
        [enc setBuffer:s->depth_buf offset:0 atIndex:5];
        [enc setBuffer:s->depth_min_buf offset:0 atIndex:6];
        [enc setBuffer:s->depth_jump_buf offset:0 atIndex:7];
        [enc setBuffer:val_buf offset:0 atIndex:8];

        MTLSize tg_count = MTLSizeMake(s->n_bricks, 1, 1);
        MTLSize tg_size = MTLSizeMake(64, 1, 1);
        [enc dispatchThreadgroups:tg_count threadsPerThreadgroup:tg_size];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) return -5;

        memcpy(in_out_values, [val_buf contents], values_len * sizeof(float));
        return 0;
    }
}

// ============================================================================
// Stereo Session
// ============================================================================

struct BdMetalStereoSession {
    id<MTLBuffer> targets_buf;
    id<MTLBuffer> warps_buf;
    id<MTLBuffer> images_buf;
    id<MTLBuffer> gray_buf;
    id<MTLBuffer> inside_buf;
    id<MTLBuffer> chroma_buf;
};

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
) {
    if (!g_ctx.ready || n_targets == 0 || n_warps == 0 || n_images == 0) return NULL;
    @autoreleasepool {
        BdMetalStereoSession* s = (BdMetalStereoSession*)calloc(1, sizeof(BdMetalStereoSession));
        if (!s) return NULL;
        s->targets_buf = make_shared_buf(targets, (size_t)n_targets * sizeof(BdStereoTargetDesc));
        s->warps_buf = make_shared_buf(warps, (size_t)n_warps * sizeof(BdStereoWarpDesc));
        s->images_buf = make_shared_buf(images, (size_t)n_images * sizeof(BdStereoImageDesc));
        s->gray_buf = make_shared_buf(gray_pool, gray_len);
        s->inside_buf = make_shared_buf(inside_pool, inside_len);
        s->chroma_buf = (chroma_pool && chroma_len_pairs > 0)
            ? make_shared_buf(chroma_pool, chroma_len_pairs * 2)
            : g_ctx.dummy_buf;
        if (!s->targets_buf || !s->warps_buf || !s->images_buf ||
            !s->gray_buf || !s->inside_buf || !s->chroma_buf) {
            bd_metal_stereo_destroy(s);
            return NULL;
        }
        return s;
    }
}

void bd_metal_stereo_destroy(BdMetalStereoSession* s) {
    if (!s) return;
    @autoreleasepool {
        s->targets_buf = nil;
        s->warps_buf = nil;
        s->images_buf = nil;
        s->gray_buf = nil;
        s->inside_buf = nil;
        s->chroma_buf = nil;
        free(s);
    }
}

int bd_metal_stereo_sweep(
    BdMetalStereoSession* s,
    const BdStereoSweepJob* jobs,
    uint32_t n_jobs,
    float* out_seeds,
    float* out_scores,
    size_t total_seeds
) {
    if (!g_ctx.ready || !s || !jobs || !out_seeds || !out_scores || total_seeds == 0) return -1;
    if (n_jobs == 0) return 0;
    @autoreleasepool {
        id<MTLBuffer> jobs_buf = make_shared_buf(jobs, (size_t)n_jobs * sizeof(BdStereoSweepJob));
        id<MTLBuffer> seeds_buf = make_empty_shared_buf(total_seeds * sizeof(float));
        id<MTLBuffer> scores_buf = make_empty_shared_buf(total_seeds * sizeof(float));
        if (!jobs_buf || !seeds_buf || !scores_buf) return -2;
        memset([seeds_buf contents], 0, total_seeds * sizeof(float));
        memset([scores_buf contents], 0, total_seeds * sizeof(float));

        id<MTLCommandBuffer> cmd = [g_ctx.queue commandBuffer];
        if (!cmd) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -4;

        [enc setComputePipelineState:g_ctx.pso_stereo_sweep];
        [enc setBuffer:jobs_buf offset:0 atIndex:0];
        [enc setBuffer:s->targets_buf offset:0 atIndex:1];
        [enc setBuffer:s->warps_buf offset:0 atIndex:2];
        [enc setBuffer:s->images_buf offset:0 atIndex:3];
        [enc setBuffer:s->gray_buf offset:0 atIndex:4];
        [enc setBuffer:s->inside_buf offset:0 atIndex:5];
        [enc setBuffer:s->chroma_buf offset:0 atIndex:6];
        [enc setBuffer:seeds_buf offset:0 atIndex:7];
        [enc setBuffer:scores_buf offset:0 atIndex:8];
        [enc setBytes:&n_jobs length:sizeof(uint32_t) atIndex:9];

        NSUInteger tg_w = g_ctx.pso_stereo_sweep.maxTotalThreadsPerThreadgroup;
        if (tg_w > 128) tg_w = 128;
        if (tg_w < 32) tg_w = 32;
        NSUInteger n_groups = ((NSUInteger)n_jobs + tg_w - 1) / tg_w;
        [enc dispatchThreadgroups:MTLSizeMake(n_groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_w, 1, 1)];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) return -5;

        memcpy(out_seeds, [seeds_buf contents], total_seeds * sizeof(float));
        memcpy(out_scores, [scores_buf contents], total_seeds * sizeof(float));
        return 0;
    }
}

int bd_metal_stereo_expand(
    BdMetalStereoSession* s,
    const BdStereoExpandJob* jobs,
    uint32_t n_jobs,
    float* out_depth,
    size_t total_depth
) {
    if (!g_ctx.ready || !s || !jobs || !out_depth || total_depth == 0) return -1;
    if (n_jobs == 0) return 0;
    @autoreleasepool {
        id<MTLBuffer> jobs_buf = make_shared_buf(jobs, (size_t)n_jobs * sizeof(BdStereoExpandJob));
        id<MTLBuffer> depth_buf = make_empty_shared_buf(total_depth * sizeof(float));
        if (!jobs_buf || !depth_buf) return -2;
        memset([depth_buf contents], 0, total_depth * sizeof(float));

        id<MTLCommandBuffer> cmd = [g_ctx.queue commandBuffer];
        if (!cmd) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -4;

        [enc setComputePipelineState:g_ctx.pso_stereo_expand];
        [enc setBuffer:jobs_buf offset:0 atIndex:0];
        [enc setBuffer:s->targets_buf offset:0 atIndex:1];
        [enc setBuffer:s->warps_buf offset:0 atIndex:2];
        [enc setBuffer:s->images_buf offset:0 atIndex:3];
        [enc setBuffer:s->gray_buf offset:0 atIndex:4];
        [enc setBuffer:s->inside_buf offset:0 atIndex:5];
        [enc setBuffer:s->chroma_buf offset:0 atIndex:6];
        [enc setBuffer:depth_buf offset:0 atIndex:7];
        [enc setBytes:&n_jobs length:sizeof(uint32_t) atIndex:8];

        NSUInteger tg_w = g_ctx.pso_stereo_expand.maxTotalThreadsPerThreadgroup;
        if (tg_w > 128) tg_w = 128;
        if (tg_w < 32) tg_w = 32;
        NSUInteger n_groups = ((NSUInteger)n_jobs + tg_w - 1) / tg_w;
        [enc dispatchThreadgroups:MTLSizeMake(n_groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_w, 1, 1)];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) return -5;

        memcpy(out_depth, [depth_buf contents], total_depth * sizeof(float));
        return 0;
    }
}
