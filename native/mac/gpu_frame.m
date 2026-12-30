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

// Deflate independent row bands concurrently. Every band except the
// last ends in a byte-aligned SYNC_FLUSH block. A single zlib stream
// with one Adler checksum is valid even for very small PNG readers.
@import zlib;

static void put32be(uint8_t *p, uint32_t v) {
    v = CFSwapInt32HostToBig(v);
    memcpy(p, &v, 4);
}

static uint8_t *close_chunk(uint8_t *p, uint32_t n) {
    put32be(p, n);
    put32be(p + 8 + n, (uint32_t)crc32(0, p + 4, n + 4));
    return p + 12 + n;
}

typedef struct {
    uint8_t *bytes;
    size_t size, length;
    uLong adler;
} PngBand;

static vx_buffer encode_png(const uint8_t *rows, size_t stride, size_t w, size_t h, size_t jobs) {
    const size_t count = MAX(1ull, MIN(MIN(jobs, 12ull), (stride * h) / (256u << 10)));
    PngBand bands[12] = {0};
    PngBand *parts = bands;
    dispatch_apply(count, DISPATCH_APPLY_AUTO, ^(size_t i) {
        const size_t begin = h * i / count, end = h * (i + 1) / count;
        const uint8_t *from = rows + begin * stride;
        PngBand *b = parts + i;
        b->length = (end - begin) * stride;
        z_stream z = {0};
        if (deflateInit2(&z, Z_BEST_SPEED, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY) != Z_OK) return;
        z.avail_out = (uInt)deflateBound(&z, b->length) + 32;
        z.next_out = b->bytes = malloc(z.avail_out);
        if (z.next_out) {
            z.next_in = (Bytef *)from;
            z.avail_in = (uInt)b->length;
            const bool last = i + 1 == count;
            int rc = deflate(&z, last ? Z_FINISH : Z_SYNC_FLUSH);
            if (rc == (last ? Z_STREAM_END : Z_OK) && !z.avail_in && z.avail_out) {
                b->size = z.total_out;
                b->adler = adler32(1, from, (uInt)b->length);
            }
        }
        deflateEnd(&z);
    });
    bool valid = true;
    size_t idat = 6;
    for (size_t i = 0; i < count; ++i) {
        if (!parts[i].size) valid = false;
        idat += parts[i].size;
    }
    const size_t size = 8 + 25 + 13 + 12 + idat + 12;
    uint8_t *file = valid ? malloc(size) : NULL;
    if (file) {
        memcpy(file, "\x89PNG\r\n\x1a\n", 8);
        uint8_t *p = file + 8;
        memcpy(p + 4, "IHDR", 4);
        put32be(p + 8, (uint32_t)w);
        put32be(p + 12, (uint32_t)h);
        memcpy(p + 16, "\10\2\0\0\0", 5);
        p = close_chunk(p, 13);
        memcpy(p + 4, "sRGB\0", 5);
        p = close_chunk(p, 1);
        memcpy(p + 4, "IDAT\x78\x01", 6);
        uint8_t *to = p + 10;
        uLong checksum = 1;
        for (size_t i = 0; i < count; ++i) {
            memcpy(to, parts[i].bytes, parts[i].size);
            to += parts[i].size;
            checksum = adler32_combine(checksum, parts[i].adler, parts[i].length);
        }
        put32be(to, (uint32_t)checksum);
        p = close_chunk(p, (uint32_t)idat);
        memcpy(p + 4, "IEND", 4);
        close_chunk(p, 0);
    }
    for (size_t i = 0; i < count; ++i) free(parts[i].bytes);
    return (vx_buffer){file ? file : calloc(1, 1), file ? size : 0};
}

static const uint8_t *png_rows(uint64_t slot, uint64_t w, uint64_t h) {
    if (!w || !h || w > 16384 || h > 16384) return NULL;
    return mac_frame_buffer(slot, (w * 3 + 1) * h, true);
}

vx_buffer vx_ext_hostFramePng(uint64_t slot, uint64_t w, uint64_t h, uint64_t jobs) {
    const uint8_t *rows = png_rows(slot, w, h);
    return rows ? encode_png(rows, w * 3 + 1, w, h, jobs) : (vx_buffer){calloc(1, 1), 0};
}

// One producer per film process. Own just one pending copy so the next
// exposure can reuse the Metal slot immediately. Only the producer writes
// files, in request order, after the group has finished.
static dispatch_group_t pending;
static vx_buffer packet;

uint64_t vx_ext_hostPngQueue(uint64_t slot, uint64_t w, uint64_t h, uint64_t jobs) {
    if (pending) return 0;
    const uint8_t *rows = png_rows(slot, w, h);
    if (!rows) return 0;
    const size_t stride = w * 3 + 1;
    // A very large still is cheaper to finish inline than to duplicate.
    if (stride * h > (32u << 20)) return 0;
    uint8_t *copy = malloc(stride * h);
    if (!copy) return 0;
    memcpy(copy, rows, stride * h);
    pending = dispatch_group_create();
    dispatch_group_async(pending, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        packet = encode_png(copy, stride, w, h, jobs);
        free(copy);
    });
    return 1;
}

vx_buffer vx_ext_hostPngDrain(void) {
    if (!pending) return (vx_buffer){calloc(1, 1), 0};
    dispatch_group_wait(pending, DISPATCH_TIME_FOREVER);
    pending = nil;
    vx_buffer file = packet;
    packet = (vx_buffer){0};
    return file;
}
