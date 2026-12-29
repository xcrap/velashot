// The only transfers of packages/gpuframe: the curve and the finished bytes.
#import "mac.h"

const float *velashot_frame_curve(size_t *bytes, bool *undithered);

vx_count vx_ext_hostFrameCurve(uint64_t slot) {
    @autoreleasepool {
        size_t bytes;
        bool plain;
        const float *table = velashot_frame_curve(&bytes, &plain);
        uint8_t *to = mac_frame_buffer(slot, bytes, false);
        if (!to) return (vx_count){0, vx_error("no buffer for the movie curve").error};
        memcpy(to, table, bytes);
        return (vx_count){plain, mac_ok().error};
    }
}

vx_result vx_ext_hostFrameBytes(uint64_t slot, uint8_t *out, uint64_t len) {
    @autoreleasepool {
        const uint8_t *from = mac_frame_buffer(slot, len, true);
        if (!from) return vx_error("cannot read the movie frame from the GPU");
        memcpy(out, from, len);
        return mac_ok();
    }
}
