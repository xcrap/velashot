// Movies as input: pictures at exact film times, in linear light, and their
// sound. Adapted from bloodshot src/mac/video_reader_mac.m and
// video_reader_index_mac.m. AVSampleCursor indexes the timing once without
// reading the bitstream, VideoToolbox takes samples in decode order, and only
// the presentation index decides which picture a time shows.
//
// Upstream lets VideoToolbox make BGRA with eight bits. Here the decoder keeps
// its own pixels, and `convert` applies the matrix, range, transfer and
// primaries of the file.
#import "mac.h"
@import AVFoundation;
@import AudioToolbox;
@import CoreMedia;
@import CoreVideo;
@import VideoToolbox;
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <unistd.h>

// WINDOW is the reorder depth of H.264 and HEVC plus the read-ahead.
enum { HANDLES = 32, BATCH = 4, WINDOW = 16 + BATCH, BACK = 32, STORE = 64, INFO = 20 };
enum { SAMPLES = 1 << 24, NONE = UINT32_MAX };
// Bit 2 of an orientation mirrors x after the clockwise quarter turns below it.
enum { MIRROR = 4, UNTURNED = 8 };
static const size_t BACK_BYTES = 256u << 20;

typedef struct {
    int64_t pts;       // track ticks, before the edit of the movie
    uint64_t start;    // nanoseconds from the first visible picture, rounded down
    uint32_t decode;   // number of the sample in the bitstream
    uint32_t sync;     // sample where decoding for this picture has to start
} Shown;

typedef struct {
    uint32_t index;
    CVPixelBufferRef pixels;
} Kept;

@interface VelashotVideo : NSObject {
@public
    AVSampleBufferGenerator *generator;
    AVSampleBufferRequest *request;
    VTDecompressionSessionRef decoder;
    CVPixelBufferPoolRef png_pool;
    OSType png_format;
    bool png;
    CMVideoFormatDescriptionRef format;
    Shown *pictures;
    uint32_t *shown;   // sample number to picture, or NONE for a trimmed one
    uint32_t samples, count, width, height, orientation;
    uint32_t position, runStart, next, last, back, forward;
    Kept kept[STORE];
    atomic_int trouble;
    pid_t owner;
    bool gbr, alpha, premultiplied, failed;
    int primaries;     // H.273 number from the file, 2 when it has none
    uint64_t info[INFO];
    NSString *sourcePath;
}
@end
@implementation VelashotVideo
- (void)dealloc {
    if (decoder) {
        VTDecompressionSessionInvalidate(decoder);
        CFRelease(decoder);
    }
    for (int i = 0; i < STORE; i++) CVPixelBufferRelease(kept[i].pixels);
    if (format) CFRelease(format);
    if (png_pool) CVPixelBufferPoolRelease(png_pool);
    free(pictures);
    free(shown);
}
@end

static VelashotVideo *videos[HANDLES];
static uint64_t generations[HANDLES];
static uint64_t touched;

// What this process has used, so that a fork of it must not: 1 for the movie
// reader and 2 for the sound reader.
uint64_t vx_ext_hostVideoUsed(void) { return touched; }

static bool no(NSString **why, NSString *text) {
    *why = text;
    return false;
}

static bool no_status(NSString **why, const char *what, OSStatus status) {
    *why = [NSString stringWithFormat:@"%s (VideoToolbox status %d)", what, (int)status];
    return false;
}

#include "video_png.h"

// ---- Bitstream of lossless RGB, from video_reader_index_mac.m ----

typedef struct {
    const uint8_t *data;
    size_t size, pos;
    uint8_t byte, left, zeros;
    bool over;
} Bits;

static uint32_t bit(Bits *b) {
    if (!b->left) {
        // 00 00 03 hides a start code. The 03 is not data.
        if (b->zeros >= 2 && b->pos + 1 < b->size && b->data[b->pos] == 3 && b->data[b->pos + 1] <= 3) {
            b->pos++;
            b->zeros = 0;
        }
        if (b->pos >= b->size) {
            b->over = true;
            return 0;
        }
        b->byte = b->data[b->pos++];
        b->zeros = b->byte ? 0 : (uint8_t)MIN(b->zeros + 1, 2);
        b->left = 8;
    }
    return (b->byte >> --b->left) & 1u;
}

static uint32_t bits(Bits *b, int n) {
    uint32_t v = 0;
    while (n--) v = v << 1 | bit(b);
    return v;
}

static uint32_t golomb(Bits *b) {
    int zeros = 0;
    while (!b->over && !bit(b))
        if (++zeros >= 31) b->over = true;
    return b->over ? 0 : (1u << zeros) - 1 + bits(b, zeros);
}

static int32_t signed_golomb(Bits *b) {
    uint32_t code = golomb(b);
    return code & 1 ? (int32_t)((code + 1) >> 1) : -(int32_t)(code >> 1);
}

// Matrix and range of an H.264 sequence with 8-bit 4:4:4 in one plane each, -1
// for what it leaves out. ITU-T H.264 7.3.2.1.1 and E.1.1.
static bool sequence_444(const uint8_t *nal, size_t size, int *matrix, int *full) {
    if (size < 4) return false;
    Bits b = {.data = nal + 1, .size = size - 1};
    uint32_t profile = bits(&b, 8);
    bits(&b, 16);
    golomb(&b);
    static const uint8_t chroma[] = {100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135};
    if (!memchr(chroma, (int)profile, sizeof chroma)) return false;
    if (golomb(&b) != 3 || bit(&b) || golomb(&b) || golomb(&b)) return false;
    bit(&b);
    if (bit(&b))
        for (int i = 0; i < 12; i++) {
            if (!bit(&b)) continue;
            for (int32_t j = 0, before = 8, after = 8; j < (i < 6 ? 16 : 64); j++) {
                if (after) after = (before + signed_golomb(&b) + 256) & 255;
                if (after) before = after;
            }
        }
    golomb(&b);
    uint32_t order = golomb(&b);
    if (order == 0) golomb(&b);
    else if (order == 1) {
        bit(&b);
        signed_golomb(&b);
        signed_golomb(&b);
        uint32_t cycle = golomb(&b);
        if (cycle > 255) return false;
        while (cycle--) signed_golomb(&b);
    } else if (order > 2) return false;
    golomb(&b);
    bit(&b);
    golomb(&b);
    golomb(&b);
    if (!bit(&b)) bit(&b);
    bit(&b);
    if (bit(&b)) for (int i = 0; i < 4; i++) golomb(&b);
    *matrix = *full = -1;
    if (bit(&b)) {
        if (bit(&b) && bits(&b, 8) == 255) bits(&b, 32);
        if (bit(&b)) bit(&b);
        if (bit(&b)) {
            bits(&b, 3);
            *full = (int)bit(&b);
            if (bit(&b)) {
                bits(&b, 16);
                *matrix = (int)bits(&b, 8);
            }
        }
    }
    return !b.over;
}

// Core Media has no name for the identity matrix of libx264rgb, and
// VideoToolbox would guess another one. Then the planes are G, B and R.
static bool holds_gbr(CMVideoFormatDescriptionRef format) {
    if (CMFormatDescriptionGetMediaSubType(format) != kCMVideoCodecType_H264) return false;
    if (CMFormatDescriptionGetExtension(format, kCMFormatDescriptionExtension_YCbCrMatrix)) return false;
    CFPropertyListRef range = CMFormatDescriptionGetExtension(format, kCMFormatDescriptionExtension_FullRangeVideo);
    const bool full = range && CFEqual(range, kCFBooleanTrue);
    size_t count = 0;
    bool found = false;
    for (size_t i = 0; i == 0 || i < count; i++) {
        const uint8_t *nal = NULL;
        size_t size = 0;
        if (CMVideoFormatDescriptionGetH264ParameterSetAtIndex(format, i, &nal, &size, &count, NULL)) return false;
        if (!nal || !size || (nal[0] & 31) != 7) continue;
        int matrix, wide;
        if (!sequence_444(nal, size, &matrix, &wide) || matrix != 0 || !(wide < 0 ? full : wide)) return false;
        found = true;
    }
    return found;
}

// ---- Index ----

static uint32_t orientation_of(CGAffineTransform t) {
    static const int8_t turns[4][4] = {{1, 0, 0, 1}, {0, 1, -1, 0}, {-1, 0, 0, -1}, {0, -1, 1, 0}};
    for (uint32_t i = 0; i < UNTURNED; i++) {
        const int8_t *m = turns[i & 3];
        const int x = i & MIRROR ? -1 : 1;
        if (fabs(t.a - x * m[0]) < 1e-6 && fabs(t.b - m[1]) < 1e-6 && fabs(t.c - x * m[2]) < 1e-6 && fabs(t.d - m[3]) < 1e-6) return i;
    }
    return UNTURNED;
}

static int by_time(const void *a, const void *b) {
    const Shown *x = a, *y = b;
    return (x->pts > y->pts) - (x->pts < y->pts);
}

static uint64_t gcd(uint64_t a, uint64_t b) {
    while (b) {
        uint64_t r = a % b;
        a = b;
        b = r;
    }
    return a;
}

// Count in ticks of the track until the last step. Two rounded nanosecond times
// must not be subtracted, and nominalFrameRate is only a float.
static bool make_index(VelashotVideo *v, AVAssetTrack *track, AVSampleCursor *first, uint64_t bytes, uint64_t *info, NSString **why) {
    CMTimeRange range = kCMTimeRangeInvalid;
    CMTime placed = kCMTimeZero, edit = kCMTimeInvalid;
    for (AVAssetTrackSegment *s in track.segments) {
        if (s.isEmpty) continue;
        if (CMTIMERANGE_IS_VALID(range) || CMTimeCompare(s.timeMapping.source.duration, s.timeMapping.target.duration)) return no(why, @"a movie with several edits or a changed speed is not supported");
        range = s.timeMapping.source;
        placed = s.timeMapping.target.start;
        edit = s.timeMapping.target.duration;
    }
    const CMTime end = CMTimeRangeGetEnd(range), length = CMTimeConvertScale(range.duration, NSEC_PER_SEC, kCMTimeRoundingMethod_RoundTowardZero);
    if (!CMTIME_IS_NUMERIC(range.start) || !CMTIME_IS_NUMERIC(end) || !CMTIME_IS_NUMERIC(length) || length.value <= 0) return no(why, @"the movie has no valid length");
    AVSampleCursor *cursor = [first copy];
    const int64_t steps = [cursor stepInDecodeOrderByCount:SAMPLES];
    if (steps < 0 || steps >= SAMPLES || (uint64_t)steps >= bytes || [cursor stepInDecodeOrderByCount:-steps] != -steps) return no(why, @"the table of pictures is damaged or too long");
    v->samples = (uint32_t)steps + 1;
    v->pictures = calloc(v->samples, sizeof *v->pictures);
    v->shown = malloc(v->samples * sizeof *v->shown);
    if (!v->pictures || !v->shown) return no(why, @"no memory for the index of the movie");
    Shown *p = v->pictures;
    const int32_t scale = first.presentationTimeStamp.timescale;
    const CMTime sample = first.currentSampleDuration;
    bool uniform = CMTIME_IS_NUMERIC(sample) && sample.value > 0;

    for (uint32_t i = 0; i < v->samples; i++) {
        if (i && [cursor stepInDecodeOrderByCount:1] != 1) return no(why, @"the table of pictures is incomplete");
        const AVSampleCursorStorageRange at = cursor.currentSampleStorageRange;
        if (at.offset < 0 || at.length <= 0 || (uint64_t)at.offset + (uint64_t)at.length > bytes) return no(why, @"the movie is damaged or cut short");
        const CMTime pts = cursor.presentationTimeStamp;
        if (uniform) {
            const CMTime duration = cursor.currentSampleDuration;
            uniform = CMTIME_IS_NUMERIC(duration) && CMTimeCompare(duration, sample) == 0;
        }
        if (!CMTIME_IS_NUMERIC(pts) || pts.timescale != scale || scale <= 0) return no(why, @"a picture has no valid time");
        p[i] = (Shown){.pts = pts.value, .decode = i, .sync = (v->png || cursor.currentSampleSyncInfo.sampleIsFullSync) ? i : NONE};
        v->shown[i] = NONE;
    }
    // A picture that shows before a sync sample but comes after it in the file
    // needs the sync sample before that, so find them in the order of display.
    uint32_t sync = p[0].sync;
    qsort(p, v->samples, sizeof *p, by_time);
    CMTime origin = kCMTimeInvalid;
    for (uint32_t i = 0; i < v->samples; i++) {
        Shown one = p[i];
        if (one.sync != NONE) sync = one.decode;
        const CMTime pts = CMTimeMake(one.pts, scale);
        // Time zero is the first picture that the edit shows.
        if (CMTimeCompare(pts, range.start) < 0) continue;
        if (CMTimeCompare(pts, end) >= 0) break;
        if (sync > one.decode) return no(why, @"a picture has no sync sample before it");
        one.sync = sync;
        if (!v->count) origin = pts;
        const CMTime t = CMTimeConvertScale(CMTimeSubtract(pts, origin), NSEC_PER_SEC, kCMTimeRoundingMethod_RoundTowardNegativeInfinity);
        if (!CMTIME_IS_NUMERIC(t) || (v->count && t.value <= (int64_t)p[v->count - 1].start)) return no(why, @"two pictures have the same time");
        one.start = (uint64_t)t.value;
        v->shown[one.decode] = v->count;
        p[v->count++] = one;
    }
    if (!v->count) return no(why, @"the movie shows no picture");
    // An even rate is exact even when a coarse movie clock rounded the end. A
    // changing one is the number of pictures over the length.
    bool varies = false;
    for (uint32_t i = 2; i < v->count && !varies; i++) varies = p[i].pts - p[i - 1].pts != p[1].pts - p[0].pts;
    uint64_t num = (uint64_t)v->count * (uint64_t)range.duration.timescale, den = (uint64_t)range.duration.value;
    info[4] = (uint64_t)length.value;
    if (!varies && v->count > 1) {
        num = (uint64_t)scale;
        den = (uint64_t)(p[1].pts - p[0].pts);
        // For a full CFR edit the movie header can be a tick coarser
        // than the samples (e.g. 1202 ms for 72 frames at 60000/1001).
        // Correct sub-tick rounding only when the edit clock can resolve
        // at least half a frame. Keep true cuts and stretched holds.
        if (uniform && v->count == v->samples && CMTimeCompare(origin, range.start) == 0 &&
            den <= INT64_MAX / v->count && CMTimeCompare(sample, CMTimeMake(den, scale)) == 0 &&
            CMTIME_IS_NUMERIC(edit) && edit.timescale > 0) {
            const int64_t span = (int64_t)(den * v->count);
            const __int128 diff = (__int128)edit.value * scale - (__int128)span * edit.timescale;
            if (diff > -scale && diff < scale && (__int128)den * edit.timescale >= 2LL * scale) {
                CMTime exact = CMTimeConvertScale(CMTimeMake(span, scale), NSEC_PER_SEC, kCMTimeRoundingMethod_RoundTowardZero);
                if (CMTIME_IS_NUMERIC(exact) && exact.value > 0) info[4] = (uint64_t)exact.value;
            }
        }
    }
    const uint64_t shared = gcd(num, den);
    info[2] = num / shared;
    info[3] = den / shared;
    info[5] = v->count;
    info[8] = varies;
    const CMTime begins = CMTimeConvertScale(CMTimeAdd(placed, CMTimeSubtract(origin, range.start)), NSEC_PER_SEC, kCMTimeRoundingMethod_RoundTowardNegativeInfinity);
    info[18] = CMTIME_IS_NUMERIC(begins) && begins.value > 0 ? (uint64_t)begins.value : 0;
    return true;
}

// ---- Decoder ----

// Whether `convert` can read the pixels of a decoder as they are.
static bool readable(OSType type) {
    switch (type) {
        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange: case kCVPixelFormatType_420YpCbCr8BiPlanarFullRange:
        case kCVPixelFormatType_422YpCbCr8BiPlanarVideoRange: case kCVPixelFormatType_422YpCbCr8BiPlanarFullRange:
        case kCVPixelFormatType_444YpCbCr8BiPlanarVideoRange: case kCVPixelFormatType_444YpCbCr8BiPlanarFullRange:
        case kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange: case kCVPixelFormatType_420YpCbCr10BiPlanarFullRange:
        case kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange: case kCVPixelFormatType_422YpCbCr10BiPlanarFullRange:
        case kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange: case kCVPixelFormatType_444YpCbCr10BiPlanarFullRange:
        case kCVPixelFormatType_422YpCbCr16: case kCVPixelFormatType_4444AYpCbCr16: return true;
        default: return false;
    }
}

// Pictures arrive in any order and on other threads. Each has a slot of its own
// until the batch is done. A picture that only others refer to has none.
static void arrived(void *context, void *slot, OSStatus status, VTDecodeInfoFlags flags, CVImageBufferRef pixels, CMTime pts, CMTime duration) {
    (void)pts;
    (void)duration;
    VelashotVideo *v = (__bridge VelashotVideo *)context;
    Kept *to = slot;
    // After a jump into HEVC the decoder drops pictures of the group before.
    if (!to && (flags & kVTDecodeInfo_SkippedLeadingFrameDropped) && status == kVTVideoDecoderReferenceMissingErr) return;
    if (status || (to && (!pixels || (flags & kVTDecodeInfo_FrameDropped)))) atomic_store(&v->trouble, status ? status : kVTVideoDecoderBadDataErr);
    else if (to) to->pixels = CVPixelBufferRetain(pixels);
}

static bool open_decoder(VelashotVideo *v, OSType type, NSString **why) {
    if (v->decoder) {
        VTDecompressionSessionInvalidate(v->decoder);
        CFRelease(v->decoder);
        v->decoder = NULL;
    }
    NSMutableDictionary *shape = [@{(id)kCVPixelBufferIOSurfacePropertiesKey: @{}} mutableCopy];
    if (type) shape[(id)kCVPixelBufferPixelFormatTypeKey] = @(type);
    VTDecompressionOutputCallbackRecord to = {arrived, (__bridge void *)v};
    OSStatus status = VTDecompressionSessionCreate(NULL, v->format, NULL, (__bridge CFDictionaryRef)shape, &to, &v->decoder);
    if (status) return no_status(why, "no decoder for this movie", status);
    v->runStart = v->next = 0;
    v->last = NONE;
    return true;
}

// Send one sample. The cursor moves by one between neighbors.
static bool submit(VelashotVideo *v, uint32_t decode, Kept *slot, NSString **why) {
    AVSampleCursor *cursor = v->request.startCursor;
    const int64_t step = (int64_t)decode - v->position;
    if (step && [cursor stepInDecodeOrderByCount:step] != step) return no(why, @"the movie ended early");
    v->position = decode;
    VTDecodeFrameFlags flags = kVTDecodeFrame_EnableAsynchronousDecompression;
    if (!slot) {
        // Nothing refers to a droppable picture, so skip it on the way.
        if (cursor.currentSampleSyncInfo.sampleIsDroppable) return true;
        flags |= kVTDecodeFrame_DoNotOutputFrame;
    }
    NSError *error = nil;
    CMSampleBufferRef sample = [v->generator createSampleBufferForRequest:v->request error:&error];
    if (!sample || !CMSampleBufferDataIsReady(sample) || CMSampleBufferGetNumSamples(sample) != 1) {
        if (sample) CFRelease(sample);
        return no(why, [NSString stringWithFormat:@"a sample could not be read: %@", mac_reason(error)]);
    }
    if (v->png) {
        if (slot) slot->pixels = png_decode(v, sample);
        CFRelease(sample);
        return !slot || slot->pixels || no(why, @(png_problem ?: "invalid PNG sample"));
    }
    OSStatus status = VTDecompressionSessionDecodeFrame(v->decoder, sample, flags, slot, NULL);
    CFRelease(sample);
    return !status || no_status(why, "a sample was refused", status);
}

static Kept *find(VelashotVideo *v, uint32_t index) {
    for (int i = 0; i < STORE; i++) if (v->kept[i].pixels && v->kept[i].index == index) return &v->kept[i];
    return NULL;
}

// The picture `index` in display order. Pictures ahead that decoding already
// gave stay for the next calls. Going backwards decodes a group of pictures
// again, so then as many as fit into 256 MB stay behind the current one too.
static CVPixelBufferRef picture(VelashotVideo *v, uint32_t index, NSString **why) {
    const Shown one = v->pictures[index];
    const bool following = v->last != NONE && index == v->last + 1;
    if (v->last != NONE && index < v->last) v->forward = 0;
    else if (index != v->last && v->back && ++v->forward >= 6) v->back = 0;
    if (v->last != NONE && index < v->last && !v->back) {
        Kept *seen = find(v, v->last);
        size_t each = seen ? CVPixelBufferGetDataSize(seen->pixels) : 0;
        v->back = each ? (uint32_t)MIN(MAX(BACK_BYTES / each, 2), (size_t)BACK) : 2;
    }
    v->last = index;
    Kept *hit = find(v, index);
    if (hit) return hit->pixels;
    uint32_t low = index;
    while (low && index - low < v->back && v->pictures[low - 1].sync == one.sync) low--;
    for (int i = 0; i < STORE; i++) {
        Kept *k = &v->kept[i];
        if (!k->pixels || (k->index + v->back >= index && k->index < index + WINDOW)) continue;
        CVPixelBufferRelease(k->pixels);
        *k = (Kept){0};
    }
    const bool restart = v->next > one.decode || v->next < one.sync || v->runStart > one.sync;
    if (restart) v->runStart = v->next = one.sync;
    uint32_t limit = one.decode + 1;
    if (following && !restart) limit = MIN(v->samples, MAX(limit, v->next + BATCH));
    bool sent = true;
    @try {
        for (int spare = 0; sent && v->next < limit; v->next++) {
            const uint32_t i = v->shown[v->next];
            Kept *slot = NULL;
            if (i != NONE && i >= low && !find(v, i)) {
                while (spare < STORE && v->kept[spare].pixels) spare++;
                if (spare == STORE || i >= index + 2 * WINDOW) {
                    sent = no(why, @"the movie reorders its pictures too far");
                    break;
                }
                slot = &v->kept[spare++];
                slot->index = i;
            }
            sent = submit(v, v->next, slot, why);
            if (!sent) break;
        }
    } @finally {
        OSStatus status = v->decoder ? VTDecompressionSessionWaitForAsynchronousFrames(v->decoder) : 0;
        if (status) atomic_store(&v->trouble, status);
    }
    if (!sent) return NULL;
    const OSStatus status = atomic_load(&v->trouble);
    if (status) {
        no_status(why, "a picture could not be decoded", status);
        return NULL;
    }
    hit = find(v, index);
    if (!hit) *why = @"the decoder did not give the picture";
    return hit ? hit->pixels : NULL;
}

static bool open_video(VelashotVideo *v, const char *path, uint64_t *info, NSString **why) {
    NSURL *url = [NSURL fileURLWithPath:@(path)].URLByResolvingSymlinksInPath;
    NSError *error = nil;
    NSDictionary *file = [NSFileManager.defaultManager attributesOfItemAtPath:url.path error:&error];
    if (!file) return no(why, mac_reason(error));
    if (![file.fileType isEqual:NSFileTypeRegular] || !file.fileSize) return no(why, @"the file is empty or not a file");
    v->sourcePath = url.path;
    VTRegisterSupplementalVideoDecoderIfAvailable(kCMVideoCodecType_VP9);
    AVURLAsset *asset = [AVURLAsset URLAssetWithURL:url options:@{
        AVURLAssetPreferPreciseDurationAndTimingKey: @YES,
        AVURLAssetReferenceRestrictionsKey: @(AVAssetReferenceRestrictionForbidAll),
    }];
    dispatch_semaphore_t loaded = dispatch_semaphore_create(0);
    __block AVAssetTrack *track;
    __block NSError *trouble;
    [asset loadTracksWithMediaType:AVMediaTypeVideo completionHandler:^(NSArray<AVAssetTrack *> *tracks, NSError *e) {
        track = tracks.firstObject;
        trouble = e;
        dispatch_semaphore_signal(loaded);
    }];
    if (dispatch_semaphore_wait(loaded, dispatch_time(DISPATCH_TIME_NOW, 10 * (int64_t)NSEC_PER_SEC))) return no(why, @"the movie did not open in 10 seconds");
    if (!track) return no(why, trouble ? mac_reason(trouble) : @"the file has no video");
    if (!track.canProvideSampleCursors || track.formatDescriptions.count != 1) return no(why, @"macOS cannot decode this kind of video");
    AVSampleCursor *first = [track makeSampleCursorAtFirstSampleInDecodeOrder];
    if (!first) return no(why, @"the video has no pictures");
    v->format = (CMVideoFormatDescriptionRef)CFRetain((__bridge CFTypeRef)track.formatDescriptions.firstObject);
    // AVFoundation indexes PNG-in-MOV but VideoToolbox has no PNG decoder.
    v->png = CMFormatDescriptionGetMediaSubType(v->format) == 'png ';
    if (!v->png && !track.isDecodable) return no(why, @"macOS cannot decode this kind of video");
    const CMVideoDimensions size = CMVideoFormatDescriptionGetDimensions(v->format);
    if (size.width <= 0 || size.height <= 0 || size.width > 16384 || size.height > 16384) return no(why, @"a movie has 1 to 16384 pixels on each side");
    v->width = (uint32_t)size.width;
    v->height = (uint32_t)size.height;
    if (!make_index(v, track, first, file.fileSize, info, why)) return false;
    v->generator = [[AVSampleBufferGenerator alloc] initWithAsset:asset timebase:NULL];
    v->request = [[AVSampleBufferRequest alloc] initWithStartCursor:first];
    v->gbr = holds_gbr(v->format);
    v->orientation = orientation_of(track.preferredTransform);
    v->alpha = [track hasMediaCharacteristic:AVMediaCharacteristicContainsAlphaChannel];
    CFPropertyListRef mode = CMFormatDescriptionGetExtension(v->format, kCMFormatDescriptionExtension_AlphaChannelMode);
    v->premultiplied = !mode || CFEqual(mode, kCMFormatDescriptionAlphaChannelMode_PremultipliedAlpha);
    CFStringRef named = CMFormatDescriptionGetExtension(v->format, kCMFormatDescriptionExtension_ColorPrimaries);
    v->primaries = named ? CVColorPrimariesGetIntegerCodePointForString(named) : 2;
    // Take the decoder's own pixels when `convert` reads them, then the nearest
    // ones without packing, then 16 bits for each part.
    if (v->png) {
        v->premultiplied = false;
        v->last = NONE;
    } else if (!open_decoder(v, v->gbr ? kCVPixelFormatType_444YpCbCr8BiPlanarFullRange : 0, why)) return false;
    CVPixelBufferRef sample = picture(v, 0, why);
    if (!sample) return false;
    OSType type = CVPixelBufferGetPixelFormatType(sample), nearest = kCVPixelFormatType_4444AYpCbCr16;
    if (!v->png && !readable(type)) {
        if (type == 'p420' || type == 'P420') nearest = kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange;
        if (type == 'pf20') nearest = kCVPixelFormatType_420YpCbCr10BiPlanarFullRange;
        if (type == 'p422') nearest = kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange;
        for (int turn = 0; turn < 2; turn++) {
            for (int i = 0; i < STORE; i++) {
                CVPixelBufferRelease(v->kept[i].pixels);
                v->kept[i] = (Kept){0};
            }
            atomic_store(&v->trouble, 0);
            if (!open_decoder(v, nearest, why)) return false;
            sample = picture(v, 0, why);
            if (sample) break;
            nearest = kCVPixelFormatType_4444AYpCbCr16;
        }
        if (!sample) return false;
        type = CVPixelBufferGetPixelFormatType(sample);
        if (!readable(type)) return no(why, @"the decoder gives pixels in an unknown layout");
    }
    NSDictionary *tags = CFBridgingRelease(CVBufferCopyAttachments(sample, kCVAttachmentMode_ShouldPropagate));
    CFStringRef curve = (__bridge CFStringRef)tags[(id)kCVImageBufferTransferFunctionKey], matrix = (__bridge CFStringRef)tags[(id)kCVImageBufferYCbCrMatrixKey];
    CFPropertyListRef range = CMFormatDescriptionGetExtension(v->format, kCMFormatDescriptionExtension_FullRangeVideo);
    const bool turned = v->orientation != UNTURNED && (v->orientation & 1);
    info[0] = v->width;
    info[1] = v->height;
    info[6] = v->alpha;
    info[7] = CMFormatDescriptionGetMediaSubType(v->format);
    info[9] = v->orientation == UNTURNED ? 0 : turned ? v->height : v->width;
    info[10] = v->orientation == UNTURNED ? 0 : turned ? v->width : v->height;
    info[11] = v->orientation;
    info[12] = (uint64_t)v->primaries;
    info[13] = curve ? (uint64_t)CVTransferFunctionGetIntegerCodePointForString(curve) : 2;
    info[14] = v->gbr || v->png ? 0 : matrix ? (uint64_t)CVYCbCrMatrixGetIntegerCodePointForString(matrix) : 2;
    info[15] = v->gbr || v->png || (range && CFEqual(range, kCFBooleanTrue));
    info[16] = v->alpha && v->premultiplied;
    info[17] = type;
    return true;
}

// ---- Color ----

enum { CURVE = 4096 };

// Light of a code from 0 to 1. The numbers are those of ITU-T H.273.
static double light_of(double x, int transfer) {
    switch (transfer) {
        case 4: return pow(x, 2.2);
        case 5: return pow(x, 2.8);
        case 8: return x;
        case 16: {
            // PQ counts candelas. Diffuse white is 203 of them, as in BT.2408.
            const double p = pow(x, 32 / 2523.0);
            return pow(MAX(p - 3424 / 4096.0, 0) / (2413 / 128.0 - 2392 / 128.0 * p), 16384 / 2610.0) * 10000 / 203;
        }
        case 18: {
            // HLG light of the scene. `convert` adds the curve of the display.
            const double a = 0.17883277, b = 1 - 4 * a, c = 0.5 - a * log(4 * a);
            return x <= 0.5 ? x * x / 3 : (exp((x - c) / a) + b) / 12;
        }
        // Display conversion includes legacy 8-bit movies carrying sRGB
        // codes under the Rec. 709 tag. Scene conversion honors the tag.
        default: return x <= 0.04045 ? x / 12.92 : pow((x + 0.055) / 1.055, 2.4);
    }
}

typedef struct { double x[3][3]; } Mat;

static Mat inverse(Mat m) {
    Mat r;
    double det = 0;
    for (int i = 0; i < 3; i++) det += m.x[0][i] * (m.x[1][(i + 1) % 3] * m.x[2][(i + 2) % 3] - m.x[1][(i + 2) % 3] * m.x[2][(i + 1) % 3]);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            r.x[j][i] = (m.x[(i + 1) % 3][(j + 1) % 3] * m.x[(i + 2) % 3][(j + 2) % 3] - m.x[(i + 1) % 3][(j + 2) % 3] * m.x[(i + 2) % 3][(j + 1) % 3]) / det;
    return r;
}

static Mat times(Mat a, Mat b) {
    Mat r = {0};
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++) r.x[i][j] += a.x[i][k] * b.x[k][j];
    return r;
}

// Linear RGB of three primaries and a white point to XYZ.
static Mat to_xyz(const double c[8]) {
    Mat m;
    for (int i = 0; i < 3; i++) {
        m.x[0][i] = c[i * 2] / c[i * 2 + 1];
        m.x[1][i] = 1;
        m.x[2][i] = (1 - c[i * 2] - c[i * 2 + 1]) / c[i * 2 + 1];
    }
    const Mat inv = inverse(m);
    const double white[3] = {c[6] / c[7], 1, (1 - c[6] - c[7]) / c[7]};
    for (int i = 0; i < 3; i++) {
        const double k = inv.x[i][0] * white[0] + inv.x[i][1] * white[1] + inv.x[i][2] * white[2];
        for (int j = 0; j < 3; j++) m.x[j][i] *= k;
    }
    return m;
}

// Linear RGB of a file to Rec. 709, with a Bradford shift when the whites
// differ. False when nothing has to change.
static bool to_709(int primaries, Mat *out) {
    static const double d65[2] = {0.3127, 0.329}, rec709[8] = {0.64, 0.33, 0.3, 0.6, 0.15, 0.06, 0.3127, 0.329};
    double c[8] = {0};
    switch (primaries) {
        case 4: memcpy(c, (double[]){0.67, 0.33, 0.21, 0.71, 0.14, 0.08, 0.31, 0.316}, sizeof c); break;
        case 5: memcpy(c, (double[]){0.64, 0.33, 0.29, 0.6, 0.15, 0.06, 0.3127, 0.329}, sizeof c); break;
        case 6: case 7: memcpy(c, (double[]){0.63, 0.34, 0.31, 0.595, 0.155, 0.07, 0.3127, 0.329}, sizeof c); break;
        case 9: memcpy(c, (double[]){0.708, 0.292, 0.17, 0.797, 0.131, 0.046, 0.3127, 0.329}, sizeof c); break;
        case 11: memcpy(c, (double[]){0.68, 0.32, 0.265, 0.69, 0.15, 0.06, 0.314, 0.351}, sizeof c); break;
        case 12: memcpy(c, (double[]){0.68, 0.32, 0.265, 0.69, 0.15, 0.06, 0.3127, 0.329}, sizeof c); break;
        default: return false;
    }
    Mat in = to_xyz(c);
    if (c[6] != d65[0] || c[7] != d65[1]) {
        const Mat cone = {{{0.8951, 0.2664, -0.1614}, {-0.7502, 1.7135, 0.0367}, {0.0389, -0.0685, 1.0296}}};
        const double from[3] = {c[6] / c[7], 1, (1 - c[6] - c[7]) / c[7]}, to[3] = {d65[0] / d65[1], 1, (1 - d65[0] - d65[1]) / d65[1]};
        Mat scale = {0};
        for (int i = 0; i < 3; i++) {
            double a = 0, b = 0;
            for (int j = 0; j < 3; j++) a += cone.x[i][j] * from[j], b += cone.x[i][j] * to[j];
            scale.x[i][i] = b / a;
        }
        in = times(times(inverse(cone), times(scale, cone)), in);
    }
    *out = times(inverse(to_xyz(rec709)), in);
    return true;
}

// Where a sample of color sits between those of brightness, in halves of a
// pixel: 0 on the first of a pair, 1 between both.
static void chroma_place(CVPixelBufferRef from, bool *acrossMid, bool *downMid) {
    CFStringRef s = CVBufferCopyAttachment(from, kCVImageBufferChromaLocationTopFieldKey, NULL);
    const bool is_center = s && CFEqual(s, kCVImageBufferChromaLocation_Center), top = s && (CFEqual(s, kCVImageBufferChromaLocation_TopLeft) || CFEqual(s, kCVImageBufferChromaLocation_Top));
    const bool above = s && CFEqual(s, kCVImageBufferChromaLocation_Top);
    *acrossMid = is_center || above;
    *downMid = !top;
    if (s) CFRelease(s);
}

typedef struct {
    const uint8_t *base[2];
    size_t stride[2];
    size_t w, h;
    int across, down;    // pixels for each sample of color
    int bytes;           // of a number in the biplanar layouts
    float yOff, yMul, cOff, cMul;
    OSType type;
    bool mono_alpha;
} Planes;

static bool open_planes(CVPixelBufferRef p, Planes *s) {
    *s = (Planes){.w = CVPixelBufferGetWidth(p), .h = CVPixelBufferGetHeight(p), .across = 1, .down = 1, .bytes = 1, .type = CVPixelBufferGetPixelFormatType(p)};
    if (CVPixelBufferIsPlanar(p)) {
        for (size_t i = 0; i < 2; i++) {
            s->base[i] = CVPixelBufferGetBaseAddressOfPlane(p, i);
            s->stride[i] = CVPixelBufferGetBytesPerRowOfPlane(p, i);
        }
        const size_t cw = CVPixelBufferGetWidthOfPlane(p, 1), ch = CVPixelBufferGetHeightOfPlane(p, 1);
        s->across = cw < s->w ? 2 : 1;
        s->down = ch < s->h ? 2 : 1;
        bool full = false, ten = false;
        switch (s->type) {
            case kCVPixelFormatType_420YpCbCr8BiPlanarFullRange: case kCVPixelFormatType_422YpCbCr8BiPlanarFullRange: case kCVPixelFormatType_444YpCbCr8BiPlanarFullRange: full = true; break;
            case kCVPixelFormatType_420YpCbCr10BiPlanarFullRange: case kCVPixelFormatType_422YpCbCr10BiPlanarFullRange: case kCVPixelFormatType_444YpCbCr10BiPlanarFullRange: full = ten = true; break;
            case kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange: case kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange: case kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange: ten = true; break;
            default: break;
        }
        s->bytes = ten ? 2 : 1;
        // Ten bits sit at the top of 16.
        const float one = ten ? 256 : 1, top = ten ? 1023 * 64 : 255;
        s->yOff = full ? 0 : 16 * one;
        s->yMul = 1 / (full ? top : 219 * one);
        s->cOff = 128 * one;
        s->cMul = 1 / (full ? top : 224 * one);
        return s->base[0] && s->base[1];
    }
    s->base[0] = CVPixelBufferGetBaseAddress(p);
    s->stride[0] = CVPixelBufferGetBytesPerRow(p);
    if (s->type == kCVPixelFormatType_422YpCbCr16) s->across = 2;
    s->yOff = 16 * 256;
    s->yMul = 1 / (219 * 256.0f);
    s->cOff = 128 * 256;
    s->cMul = 1 / (224 * 256.0f);
    return s->base[0];
}

// One row of brightness, and of color at its own size.
static void read_luma(const Planes *s, size_t y, float *luma, float *alpha) {
    const uint8_t *row = s->base[0] + y * s->stride[0];
    const uint16_t *wide = (const uint16_t *)row;
    if (s->type == kCVPixelFormatType_4444AYpCbCr16) {
        for (size_t x = 0; x < s->w; x++) {
            luma[x] = (wide[x * 4 + 1] - s->yOff) * s->yMul;
            alpha[x] = wide[x * 4] * (1 / 65535.0f);
        }
        return;
    }
    if (s->type == kCVPixelFormatType_422YpCbCr16) for (size_t x = 0; x < s->w; x++) luma[x] = (wide[x * 2 + 1] - s->yOff) * s->yMul;
    else if (s->bytes == 2) for (size_t x = 0; x < s->w; x++) luma[x] = (wide[x] - s->yOff) * s->yMul;
    else for (size_t x = 0; x < s->w; x++) luma[x] = (row[x] - s->yOff) * s->yMul;
}

static void read_chroma(const Planes *s, size_t y, float *cb, float *cr) {
    const size_t n = (s->w + (size_t)s->across - 1) / (size_t)s->across;
    if (s->base[1]) {
        const uint8_t *row = s->base[1] + y * s->stride[1];
        const uint16_t *wide = (const uint16_t *)row;
        for (size_t x = 0; x < n; x++) {
            cb[x] = ((s->bytes == 2 ? wide[x * 2] : row[x * 2]) - s->cOff) * s->cMul;
            cr[x] = ((s->bytes == 2 ? wide[x * 2 + 1] : row[x * 2 + 1]) - s->cOff) * s->cMul;
        }
        return;
    }
    const uint16_t *wide = (const uint16_t *)(s->base[0] + y * s->stride[0]);
    const bool packed = s->type == kCVPixelFormatType_4444AYpCbCr16;
    for (size_t x = 0; x < n; x++) {
        cb[x] = (wide[x * 4 + (packed ? 2 : 0)] - s->cOff) * s->cMul;
        cr[x] = (wide[x * 4 + (packed ? 3 : 2)] - s->cOff) * s->cMul;
    }
}

// Read color between the samples around pixel `x` of a row or column.
static inline void between(size_t x, bool mid, size_t n, size_t *a, size_t *b, float *u) {
    const float at = mid ? (float)x * 0.5f - 0.25f : (float)x * 0.5f;
    const float low = floorf(at);
    *u = at - low;
    *a = low < 0 ? 0 : MIN((size_t)low, n - 1);
    *b = MIN((size_t)(low + 1), n - 1);
}

typedef struct { float curve[CURVE + 2]; int transfer; bool made; } Curve;

static inline float bend(const float *curve, float x) {
    if (!(x > 0)) return curve[0];
    if (x >= 1) return curve[CURVE];
    const float at = x * CURVE;
    const int i = (int)at;
    return curve[i] + (curve[i + 1] - curve[i]) * (at - (float)i);
}

// The light of a scene for a Rec. 709 signal, as in linear_camera.metal.inc of
// bloodshot: below black and above white it goes on.
static inline float scene_of(float v, int transfer) {
    const float x = fabsf(v);
    if (transfer == 13) return copysignf(x <= 0.04045f ? x / 12.92f : powf((x + 0.055f) / 1.055f, 2.4f), v);
    return copysignf(x < 0.081242858f ? x / 4.5f : powf((x + 0.099296827f) / 1.099296827f, 1 / 0.45f), v);
}

// Turn a decoded picture into the pixels a film takes: a canvas or a plate of
// ARCHITECTURE.md with the size of the turned picture, or with `bytes` the
// numbers of the file as BGRA with eight bits, without turning. `scene` gives the
// light of the scene instead of that of a display, for opaque Rec. 709 with ten bits.
static bool convert(VelashotVideo *v, CVPixelBufferRef from, uint64_t *canvas, uint8_t *bytes, uint32_t turn, bool scene, NSString **why) {
    static Curve cached;
    NSDictionary *tags = CFBridgingRelease(CVBufferCopyAttachments(from, kCVAttachmentMode_ShouldPropagate));
    NSString *curve = tags[(id)kCVImageBufferTransferFunctionKey], *named = tags[(id)kCVImageBufferYCbCrMatrixKey], *mode = tags[(id)kCVImageBufferAlphaChannelModeKey];
    const int transfer = curve ? CVTransferFunctionGetIntegerCodePointForString((__bridge CFStringRef)curve) : 1;
    const int matrix = named ? CVYCbCrMatrixGetIntegerCodePointForString((__bridge CFStringRef)named) : 1;
    const bool premultiplied = mode ? [mode isEqual:(id)kCVImageBufferAlphaChannelMode_PremultipliedAlpha] : v->premultiplied;
    float kr = 0.2126f, kb = 0.0722f;
    if (matrix == 4) kr = 0.3f, kb = 0.11f;
    if (matrix == 5 || matrix == 6) kr = 0.299f, kb = 0.114f;
    if (matrix == 7) kr = 0.212f, kb = 0.087f;
    if (matrix == 9 || matrix == 10) kr = 0.2627f, kb = 0.0593f;
    const float kg = 1 - kr - kb;
    if (scene && (!curve || !named || (transfer != 1 && transfer != 13) || matrix != 1 || v->primaries != 1 || v->alpha || v->gbr)) return no(why, @"the light of the scene needs an opaque picture with Rec. 709 tags");
    if (!cached.made || cached.transfer != transfer) {
        for (int i = 0; i <= CURVE; i++) cached.curve[i] = (float)light_of((double)i / CURVE, transfer);
        cached.curve[CURVE + 1] = cached.curve[CURVE];
        cached.transfer = transfer;
        cached.made = true;
    }
    Mat gamut;
    const bool wide = !bytes && to_709(v->primaries, &gamut);
    float g[3][3];
    if (wide) for (int i = 0; i < 9; i++) g[i / 3][i % 3] = (float)gamut.x[i / 3][i % 3];
    if (CVPixelBufferLockBaseAddress(from, kCVPixelBufferLock_ReadOnly)) return no(why, @"the decoded picture cannot be read");
    Planes s;
    const bool open = open_planes(from, &s), good = open && s.w == v->width && s.h == v->height && !(scene && (s.bytes != 2 || !s.base[1]));
    const size_t w = v->width, h = v->height, cw = (w + (size_t)s.across - 1) / (size_t)s.across, ch = (h + (size_t)s.down - 1) / (size_t)s.down;
    float *room = good ? malloc((w * 8 + cw * 6) * sizeof(float)) : NULL;
    if (room) {
        float *luma = room, *alpha = room + w, *rgb = room + w * 2, *blue = room + w * 5, *redd = room + w * 6;
        float *rows[2][2] = {{room + w * 8, room + w * 8 + cw}, {room + w * 8 + cw * 2, room + w * 8 + cw * 3}}, *mb = room + w * 8 + cw * 4, *mr = room + w * 8 + cw * 5;
        size_t held[2] = {SIZE_MAX, SIZE_MAX};
        bool acrossMid, downMid;
        chroma_place(from, &acrossMid, &downMid);
        const bool turned = turn & 1;
        const size_t ow = turned ? h : w, channels = canvas && canvas[4] == 4 ? 4 : 3;
        if (canvas) canvas[8] = 0;   // Wakes it, see mac_wake_mut.
        for (size_t x = 0; x < w; x++) alpha[x] = 1;
        for (size_t y = 0; y < h; y++) {
            if (v->png) {
                const uint8_t *row = s.base[0] + y * s.stride[0];
                if (s.type == kCVPixelFormatType_64RGBALE) {
                    const uint16_t *p = (const uint16_t *)row;
                    for (size_t x = 0; x < w; ++x, p += 4) {
                        for (int k = 0; k < 3; ++k) rgb[3*x+k] = p[k] / 65535.0f;
                        alpha[x] = p[3] / 65535.0f;
                    }
                } else {
                    for (size_t x = 0; x < w; ++x, row += 4) {
                        for (int k = 0; k < 3; ++k) rgb[3*x+k] = row[2-k] / 255.0f;
                        alpha[x] = row[3] / 255.0f;
                    }
                }
            } else {
                read_luma(&s, y, luma, alpha);
                size_t a = y, b = y;
                float u = 0;
                if (s.down == 2) between(y, downMid, ch, &a, &b, &u);
                // Neighboring rows share their color, so keep two of them.
                for (int k = 0; k < 2; k++) {
                    const size_t want = k ? b : a;
                    if (held[want & 1] == want) continue;
                    read_chroma(&s, want, rows[want & 1][0], rows[want & 1][1]);
                    held[want & 1] = want;
                }
                const float *b0 = rows[a & 1][0], *r0 = rows[a & 1][1], *b1 = rows[b & 1][0], *r1 = rows[b & 1][1];
                for (size_t x = 0; x < cw; x++) {
                    mb[x] = b0[x] + (b1[x] - b0[x]) * u;
                    mr[x] = r0[x] + (r1[x] - r0[x]) * u;
                }
                if (s.across == 2) {
                    for (size_t x = 0; x < w; x++) {
                        size_t p, q;
                        float t;
                        between(x, acrossMid, cw, &p, &q, &t);
                        blue[x] = mb[p] + (mb[q] - mb[p]) * t;
                        redd[x] = mr[p] + (mr[q] - mr[p]) * t;
                    }
                } else {
                    memcpy(blue, mb, w * sizeof(float));
                    memcpy(redd, mr, w * sizeof(float));
                }
                for (size_t x = 0; x < w; x++) {
                    float *to = rgb + x * 3;
                    if (v->gbr) {
                        // Brightness is green, and the other two carry an offset.
                        to[0] = redd[x] + 128 / 255.0f;
                        to[1] = luma[x];
                        to[2] = blue[x] + 128 / 255.0f;
                    } else {
                        to[0] = luma[x] + 2 * (1 - kr) * redd[x];
                        to[2] = luma[x] + 2 * (1 - kb) * blue[x];
                        to[1] = (luma[x] - kr * to[0] - kb * to[2]) / kg;
                    }
                }
            }
            if (bytes) {
                uint8_t *to = bytes + y * w * 4;
                for (size_t x = 0; x < w; x++, to += 4) {
                    for (int k = 0; k < 3; k++) to[2 - k] = (uint8_t)(fminf(fmaxf(rgb[x * 3 + k], 0), 1) * 255 + 0.5f);
                    to[3] = (uint8_t)(alpha[x] * 255 + 0.5f);
                }
                continue;
            }
            for (size_t x = 0; x < w; x++) {
                float c[3];
                const float cover = v->alpha ? alpha[x] : 1;
                const float undo = premultiplied && cover > 0 && cover < 1 ? 1 / cover : 1;
                for (int k = 0; k < 3; k++) c[k] = scene ? scene_of(rgb[x * 3 + k], transfer) : bend(cached.curve, rgb[x * 3 + k] * undo);
                if (transfer == 18) {
                    // The curve of a display with 1000 candelas, over white.
                    const float seen = 0.2627f * c[0] + 0.678f * c[1] + 0.0593f * c[2];
                    const float k = seen > 0 ? powf(seen, 0.2f) * (1000 / 203.0f) : 0;
                    for (int i = 0; i < 3; i++) c[i] *= k;
                }
                if (wide) {
                    const float i[3] = {c[0], c[1], c[2]};
                    for (int k = 0; k < 3; k++) c[k] = fmaxf(g[k][0] * i[0] + g[k][1] * i[1] + g[k][2] * i[2], 0);
                }
                size_t ox = x, oy = y;
                switch (turn & 3) {
                    case 1: ox = h - 1 - y; oy = x; break;
                    case 2: ox = w - 1 - x; oy = h - 1 - y; break;
                    case 3: ox = y; oy = w - 1 - x; break;
                }
                if (turn & MIRROR) ox = ow - 1 - ox;
                uint64_t *to = canvas + 8 + (oy * ow + ox) * channels;
                for (int k = 0; k < 3; k++) to[k] = mac_bits(c[k] * cover);
                if (channels == 4) to[3] = mac_bits(cover);
            }
        }
    }
    free(room);
    CVPixelBufferUnlockBaseAddress(from, kCVPixelBufferLock_ReadOnly);
    return room || no(why, scene && open ? @"the light of the scene needs ten bits" : @"the decoded picture has an unknown layout");
}

// ---- Calls from Vela ----

static VelashotVideo *video(uint64_t handle, NSString **why) {
    const uint64_t i = (handle & 255) - 1;
    VelashotVideo *v = i < HANDLES && generations[i] == handle >> 8 ? videos[i] : nil;
    if (!v) *why = @"the movie is closed";
    else if (v->owner != getpid()) {
        // Apple's frameworks do not survive a fork.
        *why = @"the movie was opened before this process was forked";
        return nil;
    } else if (v->failed) {
        *why = @"the movie failed before";
        return nil;
    }
    return v;
}

// Open a movie and fill INFO words: 0 width, 1 height, 2 and 3 pictures per
// second as a fraction, 4 length in nanoseconds, 5 pictures, 6 alpha, 7 codec, 8
// changing rate, 9 and 10 size after turning or zeros, 11 orientation, 12
// primaries, 13 transfer, 14 matrix, 15 full range, 16 premultiplied, 17 layout,
// 18 when the first picture shows, in nanoseconds of the movie, where hostSoundOpen starts
// at 0. Everything else counts from that picture.
vx_count vx_ext_hostVideoOpen(const char *path, uint64_t *info, uint64_t n) {
    @autoreleasepool {
        touched |= 1;
        NSString *why = @"the info buffer is too short";
        VelashotVideo *v = [VelashotVideo new];
        v->owner = getpid();
        int slot = 0;
        while (slot < HANDLES && videos[slot]) slot++;
        bool ok = n >= INFO;
        if (ok && slot == HANDLES) ok = no(&why, @"too many movies are open");
        @try {
            ok = ok && open_video(v, path, v->info, &why);
        } @catch (NSException *e) { ok = no(&why, e.reason ?: e.name); }
        if (!ok) return (vx_count){0, vx_error(why.UTF8String).error};
        memcpy(info, v->info, sizeof v->info);
        videos[slot] = v;
        generations[slot]++;
        return (vx_count){generations[slot] << 8 | (uint64_t)(slot + 1), vx_ok("", 0).error};
    }
}

// The same words again, for a painter that keeps only the handle.
uint64_t vx_ext_hostVideoInfo(uint64_t handle, uint64_t *info, uint64_t n) {
    @autoreleasepool {
        NSString *why = nil;
        VelashotVideo *v = video(handle, &why);
        if (v && n >= INFO) memcpy(info, v->info, sizeof v->info);
        return v && n >= INFO;
    }
}

void vx_ext_hostVideoClose(uint64_t handle) {
    @autoreleasepool {
        NSString *why = nil;
        VelashotVideo *v = video(handle, &why);
        if (v || [why hasPrefix:@"the movie failed"]) videos[(handle & 255) - 1] = nil;
    }
}

static uint32_t index_at(const VelashotVideo *v, uint64_t ns) {
    uint32_t low = 0, high = v->count;
    while (high - low > 1) {
        const uint32_t mid = low + (high - low) / 2;
        if (v->pictures[mid].start <= ns) low = mid;
        else high = mid;
    }
    return low;
}

// The number of the picture at a time, from 1, or 0 for a closed movie. This
// decodes nothing.
uint64_t vx_ext_hostVideoIndex(uint64_t handle, uint64_t ns) {
    @autoreleasepool {
        NSString *why = nil;
        VelashotVideo *v = video(handle, &why);
        return v ? index_at(v, ns) + 1ull : 0;
    }
}

// Hash only when a resume stamp is requested. Replacing a file with one of
// the same size and timestamp must not allow frames from the old movie.
extern uint64_t vx_ext_hostHashFile(const char *, uint64_t *, uint64_t);
uint64_t vx_ext_hostVideoStamp(void) {
    uint64_t h = 0;
    for (int i = 0; i < HANDLES; i++) if (videos[i]) {
        uint64_t digest[4];
        if (!vx_ext_hostHashFile(videos[i]->sourcePath.fileSystemRepresentation, digest, 4))
            return arc4random_uniform(UINT32_MAX) ^ ((uint64_t)arc4random() << 32);
        h = (h ^ (uint64_t)i) * 0x100000001b3ull;
        for (int j = 0; j < 4; j++) h = (h ^ digest[j]) * 0x100000001b3ull;
    }
    return h;
}

// The start of every picture in nanoseconds.
uint64_t vx_ext_hostVideoStarts(uint64_t handle, uint64_t *starts, uint64_t n) {
    @autoreleasepool {
        NSString *why = nil;
        VelashotVideo *v = video(handle, &why);
        if (!v || n < v->count) return 0;
        for (uint32_t i = 0; i < v->count; i++) starts[i] = v->pictures[i].start;
        return v->count;
    }
}

static vx_count read_picture(uint64_t handle, uint64_t ns, uint64_t *canvas, uint8_t *bytes, uint64_t n, uint64_t turned, bool scene) {
    @autoreleasepool {
        NSString *why = nil;
        VelashotVideo *v = video(handle, &why);
        uint32_t index = 0;
        bool ok = v != nil;
        if (ok) {
            const uint32_t turn = turned ? v->orientation : 0;
            const uint64_t w = turn & 1 ? v->height : v->width, h = turn & 1 ? v->width : v->height, size = w * h;
            if (turn == UNTURNED) ok = no(&why, @"the track is scaled or sheared, not turned by quarters");
            else if (bytes ? n < size * 4 : n < 8 || canvas[0] != w || canvas[1] != h || n < 8 + size * (canvas[4] == 4 ? 4 : 3)) ok = no(&why, @"the buffer does not fit the picture");
            @try {
                index = index_at(v, ns);
                CVPixelBufferRef from = ok ? picture(v, index, &why) : NULL;
                if (ok && !from) {
                    v->failed = true;
                    ok = false;
                }
                ok = ok && convert(v, from, canvas, bytes, turn, scene, &why);
            } @catch (NSException *e) {
                v->failed = true;
                ok = no(&why, e.reason ?: e.name);
            }
        }
        if (!ok) return (vx_count){0, vx_error(why.UTF8String).error};
        return (vx_count){index, vx_ok("", 0).error};
    }
}

// Fill a canvas, or a plate with alpha, with the picture at a time. Gives its
// number from 0.
vx_count vx_ext_hostVideoRead(uint64_t handle, uint64_t ns, uint64_t turned, uint64_t *canvas, uint64_t n) {
    return read_picture(handle, ns, canvas, NULL, n, turned, false);
}

// The same with the light of the scene, without a limit on either side.
vx_count vx_ext_hostVideoScene(uint64_t handle, uint64_t ns, uint64_t turned, uint64_t *canvas, uint64_t n) {
    return read_picture(handle, ns, canvas, NULL, n, turned, true);
}

// The numbers of the file in eight bits: blue, green, red, alpha.
vx_count vx_ext_hostVideoBytes(uint64_t handle, uint64_t ns, uint8_t *out, uint64_t n) {
    return read_picture(handle, ns, NULL, out, n, 0, false);
}

// ---- Sound ----

static NSMutableData *heard;
static uint64_t heardRate;

// The packets of a track as they are in the file.
typedef struct {
    NSMutableData *bytes, *list;
    uint32_t next, channels;
} Packets;

static OSStatus hand_over(AudioConverterRef converter, UInt32 *count, AudioBufferList *out, AudioStreamPacketDescription **told, void *from) {
    (void)converter;
    static AudioStreamPacketDescription one;
    Packets *p = from;
    const bool more = p->next < p->list.length / sizeof one;
    if (more) one = ((const AudioStreamPacketDescription *)p->list.bytes)[p->next++];
    out->mBuffers[0] = (AudioBuffer){p->channels, more ? one.mDataByteSize : 0, more ? (char *)p->bytes.mutableBytes + one.mStartOffset : NULL};
    if (more) one.mStartOffset = 0;
    if (told) *told = &one;
    *count = more;
    return noErr;
}

static Packets packets_of(AVAsset *asset, AVAssetTrack *track) {
    Packets p = {[NSMutableData data], [NSMutableData data], 0, 0};
    AVAssetReader *reader = [AVAssetReader assetReaderWithAsset:asset error:nil];
    AVAssetReaderTrackOutput *output = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:track outputSettings:nil];
    output.alwaysCopiesSampleData = NO;
    if (!reader || ![reader canAddOutput:output]) return p;
    [reader addOutput:output];
    if (![reader startReading]) return p;
    for (CMSampleBufferRef part; (part = [output copyNextSampleBuffer]); CFRelease(part)) {
        CMBlockBufferRef block = CMSampleBufferGetDataBuffer(part);
        const size_t size = block ? CMBlockBufferGetDataLength(block) : 0, was = p.bytes.length;
        if (!size) continue;
        p.bytes.length += size;
        CMBlockBufferCopyDataBytes(block, 0, size, (char *)p.bytes.mutableBytes + was);
        const AudioStreamPacketDescription *told = NULL;
        size_t room = 0;
        const CMItemCount count = CMSampleBufferGetNumSamples(part);
        if (CMSampleBufferGetAudioStreamPacketDescriptionsPtr(part, &told, &room) || room < (size_t)count * sizeof *told) told = NULL;
        SInt64 at = 0;
        for (CMItemCount i = 0; i < count; i++) {
            AudioStreamPacketDescription one = told ? told[i] : (AudioStreamPacketDescription){at, 0, (UInt32)CMSampleBufferGetSampleSize(part, i)};
            if (count == 1 && !one.mDataByteSize) one = (AudioStreamPacketDescription){0, 0, (UInt32)size};
            at += one.mDataByteSize;
            if (one.mStartOffset < 0 || (uint64_t)one.mStartOffset + one.mDataByteSize > size) return p;
            one.mStartOffset += (SInt64)was;
            [p.list appendBytes:&one length:sizeof one];
        }
    }
    return p;
}

// The samples of both decoders, their frames, and how far they may differ.
typedef struct {
    float *a;
    const float *b;
    int64_t count, have;
    float by;
} Match;

static bool close_by(const Match *m, int64_t i, int64_t at) {
    return i < m->count && at >= 0 && at < m->have && fabsf(m->a[i * 2] - m->b[at * 2]) < m->by && fabsf(m->a[i * 2 + 1] - m->b[at * 2 + 1]) < m->by;
}

static int64_t alike(const Match *m, int64_t first, int64_t n, int64_t from) {
    int64_t good = 0;
    for (int64_t i = first; i < first + n; i++) good += close_by(m, i, i + from);
    return good;
}

// The frame of the second decoder where 512 frames from `i` on are, nearest to a guess.
static int64_t search(const Match *m, int64_t i, int64_t guess) {
    const int64_t most = llabs(guess) + m->have;
    for (int64_t d = 0; d <= most; d++)
        for (int side = 0; side < 2; side++) {
            const int64_t at = side ? guess - d : guess + d;
            int k = 0;
            while (k < 512 && close_by(m, i + k, at + k)) k++;
            if (k == 512) return at;
        }
    return -1;
}

static void replace(Match *m, int64_t first, int64_t n, int64_t from) {
    for (int64_t i = first; i < first + n; i++)
        if (close_by(m, i, i + from))
            for (int k = 0; k < 2; k++) m->a[i * 2 + k] = m->b[(i + from) * 2 + k];
}

// AVAssetReader decodes AAC a little differently from run to run, and now and then it leaves
// out the last frames. AudioConverter always does the same. So take the samples of this
// second decoder where they are the same but for that: up to about 1e-6 for plain AAC and
// 5e-5 for HE-AAC. With more than two channels the reader's mix is 0.0008 dB louder. The
// reader still says when each sample sounds. `parts` has the first frame and the length of
// every piece in `all`, and what `all` has after the last one is missing.
static void steady(NSMutableData *all, NSData *parts, AVAsset *asset, AVAssetTrack *track, CMAudioFormatDescriptionRef form, const AudioStreamBasicDescription *own) {
    Packets p = packets_of(asset, track);
    p.channels = own->mChannelsPerFrame;
    const AudioStreamBasicDescription want = {own->mSampleRate, kAudioFormatLinearPCM, kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked, 8, 1, 8, 2, 32, 0};
    AudioConverterRef converter;
    if (AudioConverterNew(own, &want, &converter)) return;
    size_t size = 0;
    const void *cookie = CMAudioFormatDescriptionGetMagicCookie(form, &size);
    if (size) AudioConverterSetProperty(converter, kAudioConverterDecompressionMagicCookie, (UInt32)size, cookie);
    const AudioChannelLayout *seats = CMAudioFormatDescriptionGetChannelLayout(form, &size), pair = {.mChannelLayoutTag = kAudioChannelLayoutTag_Stereo};
    if (own->mChannelsPerFrame > 2 && seats) {
        AudioConverterSetProperty(converter, kAudioConverterInputChannelLayout, (UInt32)size, seats);
        AudioConverterSetProperty(converter, kAudioConverterOutputChannelLayout, sizeof pair, &pair);
    }
    const UInt32 raw = kConverterPrimeMethod_None;
    AudioConverterSetProperty(converter, kAudioConverterPrimeMethod, sizeof raw, &raw);
    NSMutableData *mine = [NSMutableData data];
    // The last bit of a sample depends on where in memory it goes, so that is a whole page.
    enum { PIECE = 4096 };
    float *some;
    if (posix_memalign((void **)&some, 16384, PIECE * 8)) abort();
    for (;;) {
        AudioBufferList list = {1, {{2, PIECE * 8, some}}};
        UInt32 n = PIECE;
        const OSStatus state = AudioConverterFillComplexBuffer(converter, hand_over, &p, &n, &list, NULL);
        [mine appendBytes:some length:n * 8];
        if (state || !n) break;
    }
    free(some);
    AudioConverterDispose(converter);
    const bool plain = own->mFormatID == kAudioFormatMPEG4AAC && own->mChannelsPerFrame <= 2;
    Match m = {all.mutableBytes, mine.bytes, (int64_t)(all.length / 8), (int64_t)(mine.length / 8), plain ? 2e-6f : 2e-4f};
    const int64_t *piece = parts.bytes, count = (int64_t)(parts.length / 16);
    // Frame 0 of the file is frame `from` of the second decoder. A file with cuts has
    // another number for every part.
    int64_t from = 1024, waiting = 0;
    bool known = false;
    for (int64_t k = 0, searches = 0; k < count; k++) {
        const int64_t first = piece[k * 2], n = piece[k * 2 + 1];
        if (!known || alike(&m, first, n, from) * 2 < n) {
            int64_t loud = first, found = -1;
            while (loud < first + n && loud < m.count && fabsf(m.a[loud * 2]) < m.by * 100) loud++;
            if (loud + 512 <= first + n && searches < 16) {
                searches++;
                found = search(&m, loud, loud + from);
            }
            if (found >= 0) {
                from = found - loud;
                known = true;
            }
        }
        // Quiet pieces wait for the first one with a sound.
        for (; known && waiting <= k; waiting++) replace(&m, piece[waiting * 2], piece[waiting * 2 + 1], from);
    }
    for (int64_t i = count ? piece[count * 2 - 2] + piece[count * 2 - 1] : m.count; known && i < m.count && i + from < m.have; i++)
        memcpy(m.a + i * 2, m.b + (i + from) * 2, 8);
}

// Decode the first sound track of a movie or sound file to stereo at its own
// rate. `info` gets the frames and the rate, or zeros without a sound track.
// hostSoundTake then gives the samples. Time zero is that of the file.
vx_result vx_ext_hostSoundOpen(const char *path, uint64_t *info, uint64_t n) {
    @autoreleasepool {
        touched |= 2;
        heard = nil;
        if (n < 2) return mac_fail(@"the info buffer is too short");
        AVURLAsset *asset = [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:@(path)] options:@{AVURLAssetPreferPreciseDurationAndTimingKey: @YES, AVURLAssetReferenceRestrictionsKey: @(AVAssetReferenceRestrictionForbidAll)}];
        dispatch_semaphore_t loaded = dispatch_semaphore_create(0);
        __block AVAssetTrack *track;
        __block NSError *trouble;
        [asset loadTracksWithMediaType:AVMediaTypeAudio completionHandler:^(NSArray<AVAssetTrack *> *tracks, NSError *e) {
            track = tracks.firstObject;
            trouble = e;
            dispatch_semaphore_signal(loaded);
        }];
        if (dispatch_semaphore_wait(loaded, dispatch_time(DISPATCH_TIME_NOW, 10 * (int64_t)NSEC_PER_SEC))) return mac_fail(@"the file did not open in 10 seconds");
        info[0] = info[1] = 0;
        if (!track) return trouble ? mac_fail(@"%@", mac_reason(trouble)) : mac_ok();
        CMAudioFormatDescriptionRef form = (__bridge CMAudioFormatDescriptionRef)track.formatDescriptions.firstObject;
        // HE-AAC calls itself plain AAC at half the rate for old players.
        const AudioFormatListItem *best = form ? CMAudioFormatDescriptionGetRichestDecodableFormat(form) : NULL;
        const AudioStreamBasicDescription *own = best ? &best->mASBD : form ? CMAudioFormatDescriptionGetStreamBasicDescription(form) : NULL;
        const double rate = own ? own->mSampleRate : 0;
        if (!(rate >= 8000 && rate <= 192000)) return mac_fail(@"the sound needs 8000 to 192000 samples a second");
        NSError *error = nil;
        AVAssetReader *reader = [AVAssetReader assetReaderWithAsset:asset error:&error];
        if (!reader) return mac_fail(@"%@", mac_reason(error));
        AVAssetReaderTrackOutput *output = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:track outputSettings:@{
            AVFormatIDKey: @(kAudioFormatLinearPCM), AVSampleRateKey: @(rate), AVNumberOfChannelsKey: @2, AVLinearPCMBitDepthKey: @32,
            AVLinearPCMIsFloatKey: @YES, AVLinearPCMIsBigEndianKey: @NO, AVLinearPCMIsNonInterleaved: @NO,
        }];
        output.alwaysCopiesSampleData = NO;
        if (![reader canAddOutput:output]) return mac_fail(@"macOS cannot decode this sound");
        [reader addOutput:output];
        if (![reader startReading]) return mac_fail(@"%@", mac_reason(reader.error));
        NSMutableData *all = [NSMutableData data], *parts = [NSMutableData data];
        for (CMSampleBufferRef part; (part = [output copyNextSampleBuffer]); CFRelease(part)) {
            CMBlockBufferRef block = CMSampleBufferGetDataBuffer(part);
            const size_t size = block ? CMBlockBufferGetDataLength(block) & ~(size_t)7 : 0;
            const CMTime at = CMSampleBufferGetOutputPresentationTimeStamp(part);
            if (!size || !CMTIME_IS_NUMERIC(at)) continue;
            const int64_t first = llround(CMTimeGetSeconds(at) * rate);
            const int64_t cut = first < 0 ? -first : 0;
            if ((uint64_t)cut * 8 >= size) continue;
            const uint64_t start = (uint64_t)(first + cut) * 8, bytes = size - (uint64_t)cut * 8;
            if (start + bytes > 8ull << 30) {
                CFRelease(part);
                return mac_fail(@"the sound is too long");
            }
            if (all.length < start + bytes) all.length = start + bytes;
            if (CMBlockBufferCopyDataBytes(block, (size_t)cut * 8, bytes, (char *)all.mutableBytes + start)) {
                CFRelease(part);
                return mac_fail(@"the sound cannot be read");
            }
            const int64_t piece[2] = {(int64_t)(start / 8), (int64_t)(bytes / 8)};
            [parts appendBytes:piece length:sizeof piece];
        }
        if (reader.status != AVAssetReaderStatusCompleted) return mac_fail(@"the sound is damaged: %@", mac_reason(reader.error));
        // The reader sometimes stops a packet too early or too late.
        const double whole = CMTimeGetSeconds(CMTimeRangeGetEnd(track.timeRange)) * rate, had = (double)(all.length / 8);
        if (fabs(whole - had) <= 4096 && had > 0) all.length = (NSUInteger)llround(whole) * 8;
        const uint32_t codec = own->mFormatID;
        if (all.length && (codec == kAudioFormatMPEG4AAC || codec == kAudioFormatMPEG4AAC_HE || codec == kAudioFormatMPEG4AAC_HE_V2 || codec == kAudioFormatMPEG4AAC_LD || codec == kAudioFormatMPEG4AAC_ELD))
            steady(all, parts, asset, track, form, own);
        heard = all;
        heardRate = (uint64_t)llround(rate);
        info[0] = all.length / 8;
        info[1] = heardRate;
        return mac_ok();
    }
}

// Fill a Track of the size from hostSoundOpen, and forget it.
void vx_ext_hostSoundTake(uint64_t *track, uint64_t n) {
    @autoreleasepool {
        const uint64_t frames = heard.length / 8;
        if (n < 8 + frames * 2) return;
        track[0] = frames;
        track[1] = heardRate;
        const float *from = heard.bytes;
        for (uint64_t i = 0; i < frames * 2; i++) track[8 + i] = mac_bits(from[i]);
        heard = nil;
    }
}
