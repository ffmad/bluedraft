#import "macos_decode.h"

#import <AVFoundation/AVFoundation.h>
#import <Accelerate/Accelerate.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <VideoToolbox/VideoToolbox.h>

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

static void set_err(char *buf, size_t cap, const char *msg) {
    if (!buf || cap == 0) return;
    snprintf(buf, cap, "%s", msg ? msg : "unknown error");
}

/* Matches ffmpeg: scale=max_dim:max_dim:force_original_aspect_ratio=decrease */
static void compute_scaled_dims(
    uint32_t src_w, uint32_t src_h, uint32_t max_dim,
    uint32_t *out_w, uint32_t *out_h
) {
    if (src_w >= src_h) {
        *out_w = max_dim;
        uint32_t h = (uint32_t)llround((double)src_h * (double)max_dim / (double)src_w);
        if (h < 2) h = 2;
        *out_h = h;
    } else {
        *out_h = max_dim;
        uint32_t w = (uint32_t)llround((double)src_w * (double)max_dim / (double)src_h);
        if (w < 2) w = 2;
        *out_w = w;
    }
}

/* Parse pure 90-degree clockwise rotations from AVAssetTrack.preferredTransform.
 * Returns 1 on supported pure rotation, 0 for mirrored/arbitrary transforms (fallback to ffmpeg).
 */
static int parse_rotation_cw(CGAffineTransform t, int *cw_steps_out) {
    double a = t.a, b = t.b, c = t.c, d = t.d;
    double det = a * d - b * c;
    if (fabs(det - 1.0) > 0.05) return 0;
    if (fabs(a - 1.0) < 0.05 && fabs(b) < 0.05 && fabs(c) < 0.05 && fabs(d - 1.0) < 0.05) {
        *cw_steps_out = 0;
        return 1;
    }
    if (fabs(a) < 0.05 && fabs(b - 1.0) < 0.05 && fabs(c + 1.0) < 0.05 && fabs(d) < 0.05) {
        *cw_steps_out = 1; /* 90 deg CW (ffprobe rotation=-90) */
        return 1;
    }
    if (fabs(a + 1.0) < 0.05 && fabs(b) < 0.05 && fabs(c) < 0.05 && fabs(d + 1.0) < 0.05) {
        *cw_steps_out = 2; /* 180 deg */
        return 1;
    }
    if (fabs(a) < 0.05 && fabs(b + 1.0) < 0.05 && fabs(c - 1.0) < 0.05 && fabs(d) < 0.05) {
        *cw_steps_out = 3; /* 270 deg CW / 90 deg CCW (ffprobe rotation=+90) */
        return 1;
    }
    return 0;
}

/* Exact integer k*k box downscale (matches ffmpeg `flags=area` on exact integer factors
 * like 1920x1440 -> 480x360 [4x] and 3840x2160 -> 480x270 [8x]). */
static void box_downscale_planar8(
    const uint8_t *src, size_t src_rb,
    uint8_t *dst, uint32_t dst_w, uint32_t dst_h, uint32_t factor
) {
    uint32_t area = factor * factor;
    uint32_t half = area / 2;
    if (factor == 4) {
        for (uint32_t y = 0; y < dst_h; ++y) {
            const uint8_t *r0 = src + (size_t)(y * 4 + 0) * src_rb;
            const uint8_t *r1 = r0 + src_rb;
            const uint8_t *r2 = r1 + src_rb;
            const uint8_t *r3 = r2 + src_rb;
            uint8_t *out = dst + (size_t)y * dst_w;
            uint32_t x = 0;
#if defined(__aarch64__)
            for (; x + 4 <= dst_w; x += 4) {
                uint32_t sx = x * 4;
                uint16x8_t a0 = vpaddlq_u8(vld1q_u8(r0 + sx));
                uint16x8_t a1 = vpaddlq_u8(vld1q_u8(r1 + sx));
                uint16x8_t a2 = vpaddlq_u8(vld1q_u8(r2 + sx));
                uint16x8_t a3 = vpaddlq_u8(vld1q_u8(r3 + sx));
                uint16x8_t s = vaddq_u16(vaddq_u16(a0, a1), vaddq_u16(a2, a3));
                uint32x4_t q = vpaddlq_u16(s);
                uint16x4_t avg = vqmovn_u32(vrshrq_n_u32(q, 4));
                out[x + 0] = (uint8_t)vget_lane_u16(avg, 0);
                out[x + 1] = (uint8_t)vget_lane_u16(avg, 1);
                out[x + 2] = (uint8_t)vget_lane_u16(avg, 2);
                out[x + 3] = (uint8_t)vget_lane_u16(avg, 3);
            }
#endif
            for (; x < dst_w; ++x) {
                uint32_t sx = x * 4;
                uint32_t sum =
                    (uint32_t)r0[sx] + r0[sx + 1] + r0[sx + 2] + r0[sx + 3] +
                    (uint32_t)r1[sx] + r1[sx + 1] + r1[sx + 2] + r1[sx + 3] +
                    (uint32_t)r2[sx] + r2[sx + 1] + r2[sx + 2] + r2[sx + 3] +
                    (uint32_t)r3[sx] + r3[sx + 1] + r3[sx + 2] + r3[sx + 3];
                out[x] = (uint8_t)((sum + 8u) >> 4);
            }
        }
        return;
    }
    for (uint32_t y = 0; y < dst_h; ++y) {
        uint8_t *out = dst + (size_t)y * dst_w;
        for (uint32_t x = 0; x < dst_w; ++x) {
            uint32_t sum = 0;
            uint32_t sx = x * factor;
            for (uint32_t dy = 0; dy < factor; ++dy) {
                const uint8_t *row = src + (size_t)(y * factor + dy) * src_rb + sx;
                for (uint32_t dx = 0; dx < factor; ++dx) sum += row[dx];
            }
            out[x] = (uint8_t)((sum + half) / area);
        }
    }
}

static void box_downscale_cbcr8(
    const uint8_t *src, size_t src_rb,
    uint8_t *dst, uint32_t dst_w, uint32_t dst_h, uint32_t factor
) {
    uint32_t area = factor * factor;
    uint32_t half = area / 2;
    for (uint32_t y = 0; y < dst_h; ++y) {
        uint8_t *out = dst + (size_t)y * dst_w * 2;
        for (uint32_t x = 0; x < dst_w; ++x) {
            uint32_t sum_u = 0, sum_v = 0;
            uint32_t sx = x * factor * 2;
            for (uint32_t dy = 0; dy < factor; ++dy) {
                const uint8_t *row = src + (size_t)(y * factor + dy) * src_rb + sx;
                for (uint32_t dx = 0; dx < factor; ++dx) {
                    sum_u += row[dx * 2 + 0];
                    sum_v += row[dx * 2 + 1];
                }
            }
            out[x * 2 + 0] = (uint8_t)((sum_u + half) / area);
            out[x * 2 + 1] = (uint8_t)((sum_v + half) / area);
        }
    }
}

/* Fused NEON ARGB8888 (A,R,G,B) -> packed RGB24 + Rec.709 gray + Laplacian sharpness.
 * Bit-identical to Rust `decode::rgb_to_gray_and_sharpness`:
 *   gray[i] = ((54 * r + 183 * g + 19 * b) >> 8) as u8
 */
static double argb_to_rgb_gray_sharpness(
    const uint8_t *argb, uint8_t *rgb, uint8_t *gray, uint32_t w, uint32_t h
) {
    size_t n = (size_t)w * h;
    size_t i = 0;
#if defined(__aarch64__)
    const uint8x8_t w_r = vdup_n_u8(54);
    const uint8x8_t w_g = vdup_n_u8(183);
    const uint8x8_t w_b = vdup_n_u8(19);
    for (; i + 8 <= n; i += 8) {
        uint8x8x4_t px = vld4_u8(argb + i * 4);
        uint8x8x3_t out_rgb;
        out_rgb.val[0] = px.val[1];
        out_rgb.val[1] = px.val[2];
        out_rgb.val[2] = px.val[3];
        vst3_u8(rgb + i * 3, out_rgb);
        uint16x8_t acc = vmull_u8(px.val[1], w_r);
        acc = vmlal_u8(acc, px.val[2], w_g);
        acc = vmlal_u8(acc, px.val[3], w_b);
        vst1_u8(gray + i, vshrn_n_u16(acc, 8));
    }
#endif
    for (; i < n; ++i) {
        uint32_t r = argb[i * 4 + 1];
        uint32_t g = argb[i * 4 + 2];
        uint32_t b = argb[i * 4 + 3];
        rgb[i * 3 + 0] = (uint8_t)r;
        rgb[i * 3 + 1] = (uint8_t)g;
        rgb[i * 3 + 2] = (uint8_t)b;
        gray[i] = (uint8_t)((54u * r + 183u * g + 19u * b) >> 8);
    }

    double lap_sum = 0.0;
    size_t lap_cnt = 0;
    if (w >= 4 && h >= 4) {
        for (uint32_t y = 1; y + 1 < h; y += 2) {
            const uint8_t *row = gray + (size_t)y * w;
            const uint8_t *up = row - w;
            const uint8_t *dn = row + w;
            for (uint32_t x = 1; x + 1 < w; x += 2) {
                int lap = -4 * (int)row[x]
                    + (int)row[x - 1]
                    + (int)row[x + 1]
                    + (int)up[x]
                    + (int)dn[x];
                lap_sum += (double)(lap * lap);
                lap_cnt += 1;
            }
        }
    }
    return lap_cnt > 0 ? sqrt(lap_sum / (double)lap_cnt) : 0.0;
}

typedef struct {
    CMSampleBufferRef sb;
    double pts;
    double dur;
    int is_nonref;
    int decode_idx;
    /* Output slot range in presentation order [slot_first, slot_first + slot_count) */
    uint32_t slot_first;
    uint32_t slot_count;
} PktInfo;

static int cmp_pkt_pts(const void *a, const void *b) {
    const PktInfo *pa = *(const PktInfo *const *)a;
    const PktInfo *pb = *(const PktInfo *const *)b;
    if (pa->pts < pb->pts) return -1;
    if (pa->pts > pb->pts) return 1;
    return pa->decode_idx - pb->decode_idx;
}

/* Per-slot ready output frame (ordered delivery buffer) */
typedef struct {
    uint8_t *rgb;
    uint8_t *gray;
    double sharpness;
    int ready; /* 0 = pending, 1 = ready, -1 = failed */
} ReadyFrame;

/* Work queue item: raw Media Engine CVPixelBuffer waiting for vImage conversion */
typedef struct {
    CVPixelBufferRef pb;
    uint32_t slot_first;
    uint32_t slot_count;
} ConvJob;

#define QUEUE_CAP 32

typedef struct {
    /* Shared immutable config */
    uint32_t enc_w;
    uint32_t enc_h;
    uint32_t out_w;
    uint32_t out_h;
    int cw_steps;
    vImage_YpCbCrToARGB yuv_conv;
    double step_ms;
    size_t total_slots;

    /* Conversion job queue (VT callback -> worker threads) */
    pthread_mutex_t q_mu;
    pthread_cond_t q_not_empty;
    pthread_cond_t q_not_full;
    ConvJob queue[QUEUE_CAP];
    size_t q_head;
    size_t q_tail;
    size_t q_count;
    int q_closed;

    /* Ordered output slot table (worker threads -> consumer thread) */
    pthread_mutex_t out_mu;
    pthread_cond_t out_cv;
    ReadyFrame *slots;
    int workers_done;
    int abort_flag;
    int had_error;
} Pipeline;

typedef struct {
    Pipeline *pipe;
} WorkerArg;

static void *conv_worker(void *arg) {
    Pipeline *p = ((WorkerArg *)arg)->pipe;
    uint32_t uv_w = (p->enc_w + 1) / 2;
    uint32_t uv_h = (p->enc_h + 1) / 2;
    uint8_t *y_small = (uint8_t *)malloc((size_t)p->enc_w * p->enc_h);
    uint8_t *uv_small = (uint8_t *)malloc((size_t)uv_w * uv_h * 2);
    uint8_t *argb_enc = (uint8_t *)malloc((size_t)p->enc_w * p->enc_h * 4);
    uint8_t *argb_rot = (uint8_t *)malloc((size_t)p->out_w * p->out_h * 4);
    void *temp_y = NULL;
    size_t temp_y_sz = 0;
    void *temp_uv = NULL;
    size_t temp_uv_sz = 0;

    if (!y_small || !uv_small || !argb_enc || !argb_rot) {
        pthread_mutex_lock(&p->out_mu);
        p->had_error = 1;
        pthread_cond_broadcast(&p->out_cv);
        pthread_mutex_unlock(&p->out_mu);
        free(y_small); free(uv_small); free(argb_enc); free(argb_rot);
        return NULL;
    }

    size_t rgb_bytes = (size_t)p->out_w * p->out_h * 3;
    size_t gray_bytes = (size_t)p->out_w * p->out_h;

    for (;;) {
        ConvJob job;
        pthread_mutex_lock(&p->q_mu);
        while (p->q_count == 0 && !p->q_closed && !p->abort_flag) {
            pthread_cond_wait(&p->q_not_empty, &p->q_mu);
        }
        if (p->abort_flag || (p->q_count == 0 && p->q_closed)) {
            pthread_mutex_unlock(&p->q_mu);
            break;
        }
        job = p->queue[p->q_head];
        p->q_head = (p->q_head + 1) % QUEUE_CAP;
        p->q_count -= 1;
        pthread_cond_signal(&p->q_not_full);
        pthread_mutex_unlock(&p->q_mu);

        uint8_t *rgb_buf = (uint8_t *)malloc(rgb_bytes);
        uint8_t *gray_buf = (uint8_t *)malloc(gray_bytes);
        double sharp = 0.0;
        int ok = (rgb_buf != NULL && gray_buf != NULL);

        if (ok && CVPixelBufferLockBaseAddress(job.pb, kCVPixelBufferLock_ReadOnly) == kCVReturnSuccess) {
            vImage_Buffer y_src = {
                CVPixelBufferGetBaseAddressOfPlane(job.pb, 0),
                CVPixelBufferGetHeightOfPlane(job.pb, 0),
                CVPixelBufferGetWidthOfPlane(job.pb, 0),
                CVPixelBufferGetBytesPerRowOfPlane(job.pb, 0)
            };
            vImage_Buffer uv_src = {
                CVPixelBufferGetBaseAddressOfPlane(job.pb, 1),
                CVPixelBufferGetHeightOfPlane(job.pb, 1),
                CVPixelBufferGetWidthOfPlane(job.pb, 1),
                CVPixelBufferGetBytesPerRowOfPlane(job.pb, 1)
            };
            vImage_Buffer y_dst = { y_small, p->enc_h, p->enc_w, p->enc_w };
            vImage_Buffer uv_dst = { uv_small, uv_h, uv_w, (size_t)uv_w * 2 };

            vImage_Buffer *y_use = &y_src;
            vImage_Buffer *uv_use = &uv_src;

            if (y_src.width != p->enc_w || y_src.height != p->enc_h) {
                if (y_src.width % p->enc_w == 0 && y_src.height % p->enc_h == 0 &&
                    (y_src.width / p->enc_w) == (y_src.height / p->enc_h) &&
                    uv_src.width == uv_w * (y_src.width / p->enc_w) &&
                    uv_src.height == uv_h * (y_src.height / p->enc_h)) {
                    uint32_t factor = (uint32_t)(y_src.width / p->enc_w);
                    box_downscale_planar8(
                        (const uint8_t *)y_src.data, y_src.rowBytes,
                        y_small, p->enc_w, p->enc_h, factor
                    );
                    box_downscale_cbcr8(
                        (const uint8_t *)uv_src.data, uv_src.rowBytes,
                        uv_small, uv_w, uv_h, factor
                    );
                    y_use = &y_dst;
                    uv_use = &uv_dst;
                } else {
                    vImage_Flags sflags = kvImageNoFlags;
                    ssize_t need_y = vImageScale_Planar8(&y_src, &y_dst, NULL, sflags | kvImageGetTempBufferSize);
                    if (need_y > 0 && (size_t)need_y > temp_y_sz) {
                        free(temp_y);
                        temp_y = malloc((size_t)need_y);
                        temp_y_sz = temp_y ? (size_t)need_y : 0;
                    }
                    ssize_t need_uv = vImageScale_CbCr8(&uv_src, &uv_dst, NULL, kvImageGetTempBufferSize);
                    if (need_uv > 0 && (size_t)need_uv > temp_uv_sz) {
                        free(temp_uv);
                        temp_uv = malloc((size_t)need_uv);
                        temp_uv_sz = temp_uv ? (size_t)need_uv : 0;
                    }
                    if (vImageScale_Planar8(&y_src, &y_dst, temp_y, sflags) != kvImageNoError ||
                        vImageScale_CbCr8(&uv_src, &uv_dst, temp_uv, kvImageNoFlags) != kvImageNoError) {
                        ok = 0;
                    } else {
                        y_use = &y_dst;
                        uv_use = &uv_dst;
                    }
                }
            }

            if (ok) {
                uint8_t *argb_target = (p->cw_steps == 0) ? argb_rot : argb_enc;
                vImage_Buffer argb_buf = { argb_target, p->enc_h, p->enc_w, (size_t)p->enc_w * 4 };
                if (vImageConvert_420Yp8_CbCr8ToARGB8888(
                        y_use, uv_use, &argb_buf, &p->yuv_conv, NULL, 255, kvImageNoFlags) != kvImageNoError) {
                    ok = 0;
                }
            }
            CVPixelBufferUnlockBaseAddress(job.pb, kCVPixelBufferLock_ReadOnly);

            if (ok && p->cw_steps != 0) {
                vImage_Buffer src_rot = { argb_enc, p->enc_h, p->enc_w, (size_t)p->enc_w * 4 };
                vImage_Buffer dst_rot = { argb_rot, p->out_h, p->out_w, (size_t)p->out_w * 4 };
                uint8_t rot_const = (p->cw_steps == 1) ? kRotate90DegreesClockwise
                                  : (p->cw_steps == 2) ? kRotate180DegreesClockwise
                                                       : kRotate90DegreesCounterClockwise;
                Pixel_8888 bg = { 255, 0, 0, 0 };
                if (vImageRotate90_ARGB8888(&src_rot, &dst_rot, rot_const, bg, kvImageNoFlags) != kvImageNoError) {
                    ok = 0;
                }
            }

            if (ok) {
                sharp = argb_to_rgb_gray_sharpness(argb_rot, rgb_buf, gray_buf, p->out_w, p->out_h);
            }
        } else {
            ok = 0;
        }
        CVPixelBufferRelease(job.pb);

        pthread_mutex_lock(&p->out_mu);
        if (!ok) {
            free(rgb_buf);
            free(gray_buf);
            p->had_error = 1;
            for (uint32_t k = 0; k < job.slot_count; ++k) {
                p->slots[job.slot_first + k].ready = -1;
            }
        } else {
            for (uint32_t k = 0; k < job.slot_count; ++k) {
                uint32_t idx = job.slot_first + k;
                if (k == 0) {
                    p->slots[idx].rgb = rgb_buf;
                    p->slots[idx].gray = gray_buf;
                } else {
                    /* Rare duplication when sample_fps > source_fps */
                    p->slots[idx].rgb = (uint8_t *)malloc(rgb_bytes);
                    p->slots[idx].gray = (uint8_t *)malloc(gray_bytes);
                    if (p->slots[idx].rgb && p->slots[idx].gray) {
                        memcpy(p->slots[idx].rgb, rgb_buf, rgb_bytes);
                        memcpy(p->slots[idx].gray, gray_buf, gray_bytes);
                    } else {
                        free(p->slots[idx].rgb);
                        free(p->slots[idx].gray);
                        p->slots[idx].rgb = NULL;
                        p->slots[idx].gray = NULL;
                        p->had_error = 1;
                        p->slots[idx].ready = -1;
                        continue;
                    }
                }
                p->slots[idx].sharpness = sharp;
                p->slots[idx].ready = 1;
            }
        }
        pthread_cond_broadcast(&p->out_cv);
        pthread_mutex_unlock(&p->out_mu);
    }

    free(y_small);
    free(uv_small);
    free(argb_enc);
    free(argb_rot);
    free(temp_y);
    free(temp_uv);
    return NULL;
}

/* VideoToolbox output callback: O(1), retains pixel buffer and enqueues without blocking Media Engine */
static void vt_output_cb(
    void *refCon, void *frameRefCon, OSStatus status,
    VTDecodeInfoFlags flags, CVImageBufferRef ib, CMTime pts, CMTime dur
) {
    (void)flags; (void)pts; (void)dur;
    Pipeline *p = (Pipeline *)refCon;
    PktInfo *pkt = (PktInfo *)frameRefCon;
    if (!pkt || pkt->slot_count == 0) return;

    if (status != noErr || !ib) {
        pthread_mutex_lock(&p->out_mu);
        p->had_error = 1;
        for (uint32_t k = 0; k < pkt->slot_count; ++k) {
            p->slots[pkt->slot_first + k].ready = -1;
        }
        pthread_cond_broadcast(&p->out_cv);
        pthread_mutex_unlock(&p->out_mu);
        return;
    }

    CVPixelBufferRetain(ib);
    pthread_mutex_lock(&p->q_mu);
    while (p->q_count == QUEUE_CAP && !p->abort_flag) {
        pthread_cond_wait(&p->q_not_full, &p->q_mu);
    }
    if (p->abort_flag) {
        pthread_mutex_unlock(&p->q_mu);
        CVPixelBufferRelease(ib);
        return;
    }
    p->queue[p->q_tail] = (ConvJob){ ib, pkt->slot_first, pkt->slot_count };
    p->q_tail = (p->q_tail + 1) % QUEUE_CAP;
    p->q_count += 1;
    pthread_cond_signal(&p->q_not_empty);
    pthread_mutex_unlock(&p->q_mu);
}

typedef struct {
    CMFormatDescriptionRef fd;
    int full_range;
    Pipeline *pipe;
    VTDecompressionSessionRef sess;
    OSStatus status;
} VtCreateArg;

static void *vt_create_thread(void *arg) {
    VtCreateArg *a = (VtCreateArg *)arg;
    @autoreleasepool {
        OSType pf = a->full_range
            ? kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
            : kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
        NSDictionary *decSpec = @{
            (id)kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder: @YES,
        };
        NSDictionary *dstAttrs = @{
            (id)kCVPixelBufferPixelFormatTypeKey: @(pf),
        };
        VTDecompressionOutputCallbackRecord cbr = { vt_output_cb, a->pipe };
        a->status = VTDecompressionSessionCreate(
            kCFAllocatorDefault, a->fd,
            (__bridge CFDictionaryRef)decSpec,
            (__bridge CFDictionaryRef)dstAttrs,
            &cbr, &a->sess
        );
    }
    return NULL;
}

typedef struct {
    VTDecompressionSessionRef sess;
    PktInfo *pkts;
    size_t last_needed;
    Pipeline *pipe;
    int feed_error;
} FeederArg;

static void *feeder_thread(void *arg) {
    FeederArg *f = (FeederArg *)arg;
    Pipeline *p = f->pipe;
    for (size_t i = 0; i <= f->last_needed; ++i) {
        pthread_mutex_lock(&p->q_mu);
        int aborted = p->abort_flag;
        pthread_mutex_unlock(&p->q_mu);
        if (aborted) break;

        PktInfo *pkt = &f->pkts[i];
        if (pkt->slot_count == 0 && pkt->is_nonref) {
            continue;
        }
        VTDecodeFrameFlags flags =
            kVTDecodeFrame_EnableAsynchronousDecompression |
            kVTDecodeFrame_EnableTemporalProcessing;
        if (pkt->slot_count == 0) {
            flags |= kVTDecodeFrame_DoNotOutputFrame;
        }
        VTDecodeInfoFlags outFlags = 0;
        OSStatus st = VTDecompressionSessionDecodeFrame(
            f->sess, pkt->sb, flags, (void *)pkt, &outFlags
        );
        if (st != noErr) {
            f->feed_error = 1;
            pthread_mutex_lock(&p->out_mu);
            p->had_error = 1;
            pthread_cond_broadcast(&p->out_cv);
            pthread_mutex_unlock(&p->out_mu);
            break;
        }
    }
    VTDecompressionSessionWaitForAsynchronousFrames(f->sess);
    pthread_mutex_lock(&p->q_mu);
    p->q_closed = 1;
    pthread_cond_broadcast(&p->q_not_empty);
    pthread_mutex_unlock(&p->q_mu);
    return NULL;
}

int bd_macos_decode_video(
    const char *path,
    double sample_fps,
    uint32_t max_dim,
    size_t max_frames,
    uint32_t max_workers,
    BdMacFrameCallback cb,
    void *ctx,
    char *err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!path || !cb || !(sample_fps > 0.1 && sample_fps <= 30.0) || max_dim < 16 || max_frames < 2) {
            set_err(err_buf, err_cap, "invalid arguments");
            return BD_MAC_ERROR;
        }

        NSString *nsPath = [NSString stringWithUTF8String:path];
        NSURL *url = [NSURL fileURLWithPath:nsPath];
        AVURLAsset *asset = [AVURLAsset URLAssetWithURL:url options:@{
            AVURLAssetPreferPreciseDurationAndTimingKey: @NO
        }];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        NSArray<AVAssetTrack *> *tracks = [asset tracksWithMediaType:AVMediaTypeVideo];
#pragma clang diagnostic pop
        if (tracks.count == 0) {
            set_err(err_buf, err_cap, "no video track");
            return BD_MAC_UNSUPPORTED;
        }
        AVAssetTrack *track = tracks[0];

        int cw_steps = 0;
        if (!parse_rotation_cw(track.preferredTransform, &cw_steps)) {
            set_err(err_buf, err_cap, "unsupported preferredTransform matrix");
            return BD_MAC_UNSUPPORTED;
        }
        NSArray *fdescs = track.formatDescriptions;
        if (fdescs.count != 1) {
            set_err(err_buf, err_cap, "unsupported multi-format video track");
            return BD_MAC_UNSUPPORTED;
        }
        CMFormatDescriptionRef fd = (__bridge CMFormatDescriptionRef)fdescs[0];

        CGSize nat = track.naturalSize;
        if (nat.width < 16.0 || nat.height < 16.0) {
            set_err(err_buf, err_cap, "invalid naturalSize");
            return BD_MAC_UNSUPPORTED;
        }
        uint32_t raw_w = (uint32_t)llround(nat.width);
        uint32_t raw_h = (uint32_t)llround(nat.height);
        uint32_t disp_w = (cw_steps % 2 == 1) ? raw_h : raw_w;
        uint32_t disp_h = (cw_steps % 2 == 1) ? raw_w : raw_h;

        uint32_t out_w = 0, out_h = 0;
        compute_scaled_dims(disp_w, disp_h, max_dim, &out_w, &out_h);
        uint32_t enc_w = (cw_steps % 2 == 1) ? out_h : out_w;
        uint32_t enc_h = (cw_steps % 2 == 1) ? out_w : out_h;

        int full_range = 0;
        /* Match ffmpeg swscale default: unspecified YCbCr matrix defaults to BT.601 */
        int bt601 = 1;
        CFBooleanRef fr = (CFBooleanRef)CMFormatDescriptionGetExtension(
            fd, kCMFormatDescriptionExtension_FullRangeVideo
        );
        if (fr && CFGetTypeID(fr) == CFBooleanGetTypeID() && CFBooleanGetValue(fr)) {
            full_range = 1;
        }
        CFStringRef mx = (CFStringRef)CMFormatDescriptionGetExtension(
            fd, kCMFormatDescriptionExtension_YCbCrMatrix
        );
        if (mx && CFGetTypeID(mx) == CFStringGetTypeID()) {
            if (CFStringCompare(mx, kCMFormatDescriptionYCbCrMatrix_ITU_R_709_2, 0) == kCFCompareEqualTo) {
                bt601 = 0;
            }
        }

        NSError *error = nil;
        AVAssetReader *reader = [[AVAssetReader alloc] initWithAsset:asset error:&error];
        if (!reader || error) {
            set_err(err_buf, err_cap, error ? error.localizedDescription.UTF8String : "AVAssetReader init failed");
            return BD_MAC_UNSUPPORTED;
        }
        AVAssetReaderTrackOutput *output =
            [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:track outputSettings:nil];
        output.alwaysCopiesSampleData = NO;
        if (![reader canAddOutput:output]) {
            set_err(err_buf, err_cap, "AVAssetReader cannot add track output");
            return BD_MAC_UNSUPPORTED;
        }
        [reader addOutput:output];
        if (![reader startReading]) {
            set_err(err_buf, err_cap, reader.error ? reader.error.localizedDescription.UTF8String : "startReading failed");
            return BD_MAC_UNSUPPORTED;
        }

        Pipeline pipe;
        memset(&pipe, 0, sizeof(pipe));
        pipe.enc_w = enc_w;
        pipe.enc_h = enc_h;
        pipe.out_w = out_w;
        pipe.out_h = out_h;
        pipe.cw_steps = cw_steps;
        pipe.step_ms = 1000.0 / sample_fps;

        vImage_YpCbCrPixelRange range = full_range
            ? (vImage_YpCbCrPixelRange){ 0, 128, 255, 255, 255, 0, 255, 0 }
            : (vImage_YpCbCrPixelRange){ 16, 128, 235, 240, 255, 0, 255, 0 };
        const vImage_YpCbCrToARGBMatrix *mat = bt601
            ? kvImage_YpCbCrToARGBMatrix_ITU_R_601_4
            : kvImage_YpCbCrToARGBMatrix_ITU_R_709_2;
        if (vImageConvert_YpCbCrToARGB_GenerateConversion(
                mat, &range, &pipe.yuv_conv,
                kvImage420Yp8_CbCr8, kvImageARGB8888, kvImageNoFlags) != kvImageNoError) {
            [reader cancelReading];
            set_err(err_buf, err_cap, "vImage YUV conversion table failed");
            return BD_MAC_UNSUPPORTED;
        }

        /* Overlap VTDecompressionSessionCreate (~45ms HW init) with reading compressed packets (~15ms)! */
        VtCreateArg vt_arg = { fd, full_range, &pipe, NULL, -1 };
        pthread_t vt_tid;
        int vt_started = (pthread_create(&vt_tid, NULL, vt_create_thread, &vt_arg) == 0);
        if (!vt_started) {
            vt_create_thread(&vt_arg);
        }

        /* Demux all compressed video packets (skips empty edit/sync sample buffers without data!) */
        size_t pkt_cap = 512, pkt_n = 0;
        PktInfo *pkts = (PktInfo *)calloc(pkt_cap, sizeof(PktInfo));
        if (!pkts) {
            if (vt_started) pthread_join(vt_tid, NULL);
            if (vt_arg.sess) { VTDecompressionSessionInvalidate(vt_arg.sess); CFRelease(vt_arg.sess); }
            [reader cancelReading];
            set_err(err_buf, err_cap, "out of memory");
            return BD_MAC_ERROR;
        }
        while (1) {
            CMSampleBufferRef sb = [output copyNextSampleBuffer];
            if (!sb) break;
            CMTime pts_cm = CMSampleBufferGetPresentationTimeStamp(sb);
            if (!CMTIME_IS_VALID(pts_cm) ||
                CMSampleBufferGetNumSamples(sb) == 0 ||
                CMSampleBufferGetDataBuffer(sb) == NULL) {
                CFRelease(sb);
                continue;
            }
            if (pkt_n == pkt_cap) {
                pkt_cap *= 2;
                PktInfo *np = (PktInfo *)realloc(pkts, pkt_cap * sizeof(PktInfo));
                if (!np) {
                    CFRelease(sb);
                    break;
                }
                pkts = np;
            }
            int nonref = 0;
            CFArrayRef atts = CMSampleBufferGetSampleAttachmentsArray(sb, false);
            if (atts && CFArrayGetCount(atts) > 0) {
                CFDictionaryRef d = (CFDictionaryRef)CFArrayGetValueAtIndex(atts, 0);
                CFBooleanRef dep = (CFBooleanRef)CFDictionaryGetValue(d, kCMSampleAttachmentKey_IsDependedOnByOthers);
                if (dep == kCFBooleanFalse) nonref = 1;
            }
            pkts[pkt_n].sb = sb;
            pkts[pkt_n].pts = CMTimeGetSeconds(pts_cm);
            CMTime dur_cm = CMSampleBufferGetDuration(sb);
            double dur_s = (CMTIME_IS_VALID(dur_cm) && !CMTIME_IS_INDEFINITE(dur_cm))
                ? CMTimeGetSeconds(dur_cm)
                : 0.0;
            pkts[pkt_n].dur = (dur_s > 0.0 && dur_s < 1.0) ? dur_s : 0.0;
            pkts[pkt_n].is_nonref = nonref;
            pkts[pkt_n].decode_idx = (int)pkt_n;
            pkts[pkt_n].slot_first = 0;
            pkts[pkt_n].slot_count = 0;
            pkt_n += 1;
        }
        if (reader.status == AVAssetReaderStatusReading) [reader cancelReading];

        if (vt_started) pthread_join(vt_tid, NULL);

        if (vt_arg.status != noErr || !vt_arg.sess || pkt_n < 2) {
            if (vt_arg.sess) { VTDecompressionSessionInvalidate(vt_arg.sess); CFRelease(vt_arg.sess); }
            for (size_t i = 0; i < pkt_n; ++i) CFRelease(pkts[i].sb);
            free(pkts);
            set_err(err_buf, err_cap, "VideoToolbox decoder unavailable for codec");
            return BD_MAC_UNSUPPORTED;
        }

        /* Exact ffmpeg `setpts=PTS-STARTPTS,fps=sample_fps:start_time=0:round=near` selection:
         * Each input packet maps to rounded slot `floor((pts - t0) * sample_fps + 0.5)`.
         * For each output slot `s` in `0 .. min(last_slot, max_frames)`, emit the LAST
         * input frame whose rounded slot <= s (matching libavfilter/vf_fps.c).
         */
        PktInfo **by_pts = (PktInfo **)malloc(pkt_n * sizeof(PktInfo *));
        for (size_t i = 0; i < pkt_n; ++i) by_pts[i] = &pkts[i];
        qsort(by_pts, pkt_n, sizeof(PktInfo *), cmp_pkt_pts);

        double t0 = by_pts[0]->pts;
        double eof_rel = (by_pts[pkt_n - 1]->pts - t0) + by_pts[pkt_n - 1]->dur;
        size_t total_slots = (size_t)llround(floor(eof_rel * sample_fps + 0.5));
        if (total_slots > max_frames) total_slots = max_frames;

        size_t cur = 0;
        for (size_t s = 0; s < total_slots; ++s) {
            while (cur + 1 < pkt_n) {
                double rel = by_pts[cur + 1]->pts - t0;
                int64_t rslot = (int64_t)floor(rel * sample_fps + 0.5);
                if (rslot <= (int64_t)s) {
                    cur += 1;
                } else {
                    break;
                }
            }
            if (by_pts[cur]->slot_count == 0) {
                by_pts[cur]->slot_first = (uint32_t)s;
            }
            by_pts[cur]->slot_count += 1;
        }
        free(by_pts);

        if (total_slots < 2) {
            VTDecompressionSessionInvalidate(vt_arg.sess);
            CFRelease(vt_arg.sess);
            for (size_t i = 0; i < pkt_n; ++i) CFRelease(pkts[i].sb);
            free(pkts);
            set_err(err_buf, err_cap, "video must yield at least 2 decoded frames");
            return BD_MAC_UNSUPPORTED;
        }

        size_t last_needed = 0;
        for (size_t i = 0; i < pkt_n; ++i) {
            if (pkts[i].slot_count > 0) last_needed = i;
        }

        pipe.total_slots = total_slots;
        pipe.slots = (ReadyFrame *)calloc(total_slots, sizeof(ReadyFrame));
        pthread_mutex_init(&pipe.q_mu, NULL);
        pthread_cond_init(&pipe.q_not_empty, NULL);
        pthread_cond_init(&pipe.q_not_full, NULL);
        pthread_mutex_init(&pipe.out_mu, NULL);
        pthread_cond_init(&pipe.out_cv, NULL);

        /* Spawn vImage conversion workers (defaults to 3 workers — plenty to saturate 0.3ms/frame) */
        uint32_t n_workers = max_workers;
        if (n_workers == 0) {
            long cpus = sysconf(_SC_NPROCESSORS_ONLN);
            n_workers = (cpus >= 6) ? 3 : (cpus >= 3 ? 2 : 1);
        }
        if (n_workers > 4) n_workers = 4;
        if (n_workers < 1) n_workers = 1;

        pthread_t w_tids[4];
        WorkerArg w_arg = { &pipe };
        uint32_t w_started = 0;
        for (uint32_t i = 0; i < n_workers; ++i) {
            if (pthread_create(&w_tids[w_started], NULL, conv_worker, &w_arg) == 0) {
                w_started += 1;
            }
        }

        /* Spawn Media Engine feeder thread so consumer streams frames live as they decode! */
        FeederArg f_arg = { vt_arg.sess, pkts, last_needed, &pipe, 0 };
        pthread_t feed_tid;
        int feed_started = (pthread_create(&feed_tid, NULL, feeder_thread, &f_arg) == 0);
        if (!feed_started) {
            feeder_thread(&f_arg);
        }

        /* Stream finished frames to callback in strict presentation order 0..total_slots */
        int ret = BD_MAC_OK;
        for (size_t idx = 0; idx < total_slots; ++idx) {
            ReadyFrame rf;
            pthread_mutex_lock(&pipe.out_mu);
            while (pipe.slots[idx].ready == 0 && !pipe.had_error) {
                pthread_cond_wait(&pipe.out_cv, &pipe.out_mu);
            }
            rf = pipe.slots[idx];
            pipe.slots[idx].rgb = NULL;
            pipe.slots[idx].gray = NULL;
            int err_now = pipe.had_error;
            pthread_mutex_unlock(&pipe.out_mu);

            if (rf.ready != 1 || err_now) {
                free(rf.rgb);
                free(rf.gray);
                set_err(err_buf, err_cap, "Media Engine frame decode failed");
                ret = BD_MAC_ERROR;
                break;
            }

            BdMacFrame fr;
            fr.index = (uint32_t)idx;
            fr.time_ms = (uint64_t)llround((double)idx * pipe.step_ms);
            fr.width = out_w;
            fr.height = out_h;
            fr.rgb = rf.rgb;
            fr.gray = rf.gray;
            fr.sharpness = rf.sharpness;
            int cbr = cb(&fr, ctx);
            free(rf.rgb);
            free(rf.gray);
            if (cbr != 0) {
                ret = BD_MAC_ABORTED;
                break;
            }
        }

        /* Clean shutdown on normal completion or early abort */
        if (ret != BD_MAC_OK) {
            pthread_mutex_lock(&pipe.q_mu);
            pipe.abort_flag = 1;
            pthread_cond_broadcast(&pipe.q_not_empty);
            pthread_cond_broadcast(&pipe.q_not_full);
            pthread_mutex_unlock(&pipe.q_mu);
        }
        if (feed_started) pthread_join(feed_tid, NULL);
        for (uint32_t i = 0; i < w_started; ++i) pthread_join(w_tids[i], NULL);

        /* Drain any unconsumed buffers */
        while (pipe.q_count > 0) {
            CVPixelBufferRelease(pipe.queue[pipe.q_head].pb);
            pipe.q_head = (pipe.q_head + 1) % QUEUE_CAP;
            pipe.q_count -= 1;
        }
        for (size_t i = 0; i < total_slots; ++i) {
            free(pipe.slots[i].rgb);
            free(pipe.slots[i].gray);
        }
        free(pipe.slots);
        pthread_mutex_destroy(&pipe.q_mu);
        pthread_cond_destroy(&pipe.q_not_empty);
        pthread_cond_destroy(&pipe.q_not_full);
        pthread_mutex_destroy(&pipe.out_mu);
        pthread_cond_destroy(&pipe.out_cv);

        VTDecompressionSessionInvalidate(vt_arg.sess);
        CFRelease(vt_arg.sess);
        for (size_t i = 0; i < pkt_n; ++i) CFRelease(pkts[i].sb);
        free(pkts);
        return ret;
    }
}
