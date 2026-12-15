#ifndef BLUEDRAFT_MACOS_DECODE_H
#define BLUEDRAFT_MACOS_DECODE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t index;
    uint64_t time_ms;
    uint32_t width;
    uint32_t height;
    /* Owned buffers allocated by the decoder; valid only for the duration of the callback,
     * unless the callback copies them (or takes ownership when documented). */
    const uint8_t *rgb;   /* width * height * 3, packed RGB24 */
    const uint8_t *gray;  /* width * height, Rec.709 luma */
    double sharpness;
} BdMacFrame;

/* Callback returns 0 to continue, non-zero to abort early. */
typedef int (*BdMacFrameCallback)(const BdMacFrame *frame, void *ctx);

enum {
    BD_MAC_OK = 0,
    BD_MAC_UNSUPPORTED = 1, /* Safe to fall back to ffmpeg (0 frames emitted) */
    BD_MAC_ERROR = -1,
    BD_MAC_ABORTED = -2,
};

/*
 * Decode local video via Apple Media Engine (AVAssetReader compressed demux +
 * async VTDecompressionSession hardware decode + Accelerate vImage + NEON).
 *
 * Streams upright RGB24 + Rec.709 gray frames in strict presentation order at
 * uniform `sample_fps` (matching ffmpeg `setpts=PTS-STARTPTS,fps=...:start_time=0:round=near`).
 *
 * `max_workers`: 0 = auto (clamped 1..4 for vImage conversion workers).
 */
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
);

#ifdef __cplusplus
}
#endif

#endif
