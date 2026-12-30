// Movie files through AVFoundation: H.264, HEVC Main10 and ProRes, with sound.
// Adapted from bloodshot src/mac/avwriter_mac.m, avwriter_audio_mac.m and
// avwriter_capture_mac.m, and pieces from avwriter_piece_mac.m. The caller writes
// to a temporary path and renames it.
#import "mac.h"
@import AVFoundation;
@import UniformTypeIdentifiers;
@import CoreMedia;
@import CoreVideo;
@import VideoToolbox;
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>

// Matches encode.Codec in packages/encode.
enum { H264, HEVC, PRORES422, PRORES4444, CODECS };
enum { SLOTS = 8, AUDIO_CHUNK = 4096, MOST_TICKS = 10000000 };
static const double PATIENCE = 60;

// A piece: a short run of frames as fragmented MP4, which a web page appends to
// a movie that is playing. The writer hands over the header and one segment.
@interface VelashotPiece : NSObject <AVAssetWriterDelegate> {
@public
    NSString *path;
    int file, trouble;
}
@end

@implementation VelashotPiece
- (void)dealloc {
    if (file >= 0) close(file);
}

- (void)assetWriter:(AVAssetWriter *)writer didOutputSegmentData:(NSData *)data segmentType:(AVAssetSegmentType)type {
    @synchronized (self) {
        if (trouble) return;
        // Never through a link and never over a file that is there.
        if (file < 0) file = open(path.fileSystemRepresentation, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
        if (file < 0) { trouble = errno; return; }
        for (NSUInteger at = 0; at < data.length && !trouble;) {
            ssize_t n = write(file, (const uint8_t *)data.bytes + at, data.length - at);
            if (n > 0) at += (NSUInteger)n;
            else if (n == 0 || errno != EINTR) trouble = n ? errno : EIO;
        }
    }
}

- (NSString *)finish {
    @synchronized (self) {
        if (file < 0 && !trouble) return @"the piece is empty";
        if (file >= 0 && close(file) && !trouble) trouble = errno;
        file = -1;
        return trouble ? [NSString stringWithFormat:@"cannot write the piece: %s", strerror(trouble)] : nil;
    }
}
@end

@interface VelashotMovie : NSObject {
@public
    AVAssetWriter *writer;
    AVAssetWriterInput *video, *audio;
    VelashotPiece *piece;
    CVPixelBufferPoolRef pool;
    CMAudioFormatDescriptionRef sound;
    NSData *samples;
    uint64_t width, height, frames;
    int64_t played, total;
    int32_t num, den, rate;   // num / den pictures and `rate` samples a second
    int codec;
    bool srgbTransfer;
    bool soundDone;
}
@end

@implementation VelashotMovie
- (void)dealloc {
    if (pool) CVPixelBufferPoolRelease(pool);
    if (sound) CFRelease(sound);
}
@end

static VelashotMovie *movies[SLOTS];

static OSType pixel_format(int codec) {
    if (codec == H264) return kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
    if (codec == HEVC) return kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange;
    return kCVPixelFormatType_4444AYpCbCr16;
}

// CRF 0 to 51 on VideoToolbox's scale from 1 down to 0, 0.86 at 17.
static double quality(uint64_t crf) {
    double x = MIN(crf, 51ull);
    return x <= 17 ? 1 - x / 17 * 0.14 : 0.86 - (x - 17) / 34 * 0.71;
}

static vx_count refuse(NSString *why) { return (vx_count){0, vx_error(why.UTF8String).error}; }

static NSString *writer_reason(AVAssetWriter *w) {
    return w.error ? mac_reason(w.error) : @"the encoder gave no reason";
}

// Append sound up to `until`, as far as the writer takes it.
static bool pump(VelashotMovie *m, int64_t until, NSString **why) {
    while (m->audio && !m->soundDone && m->played < MIN(until, m->total) && m->audio.readyForMoreMediaData) {
        int64_t n = MIN(MIN(until, m->total) - m->played, (int64_t)AUDIO_CHUNK);
        CMBlockBufferRef block = NULL;
        CMSampleBufferRef sample = NULL;
        size_t bytes = (size_t)n * 8;
        OSStatus status = CMBlockBufferCreateWithMemoryBlock(NULL, NULL, bytes, NULL, NULL, 0, bytes, kCMBlockBufferAssureMemoryNowFlag, &block);
        if (!status) status = CMBlockBufferReplaceDataBytes((const char *)m->samples.bytes + m->played * 8, block, 0, bytes);
        if (!status) status = CMAudioSampleBufferCreateReadyWithPacketDescriptions(NULL, block, m->sound, n, CMTimeMake(m->played, m->rate), NULL, &sample);
        bool ok = !status && [m->audio appendSampleBuffer:sample];
        if (sample) CFRelease(sample);
        if (block) CFRelease(block);
        if (!ok) {
            *why = status ? [NSString stringWithFormat:@"a sound buffer failed with status %d", (int)status] : writer_reason(m->writer);
            return false;
        }
        m->played += n;
    }
    // An input that is out of data but still open would hold the picture back.
    if (m->audio && !m->soundDone && m->played >= m->total) {
        [m->audio markAsFinished];
        m->soundDone = true;
    }
    return true;
}

// Wait until an input takes data. The writer interleaves, so it may hold the
// picture back until it has more sound.
static bool ready(VelashotMovie *m, AVAssetWriterInput *input, NSString **why) {
    NSDate *limit = [NSDate dateWithTimeIntervalSinceNow:PATIENCE];
    while (!input.readyForMoreMediaData) {
        if (m->writer.status != AVAssetWriterStatusWriting) {
            *why = writer_reason(m->writer);
            return false;
        }
        if (limit.timeIntervalSinceNow < 0) {
            *why = @"the encoder stopped taking frames";
            return false;
        }
        if (input == m->video && !pump(m, m->total, why)) return false;
        if (!input.readyForMoreMediaData) usleep(500);
    }
    return true;
}

// `track` is a Track of doubles, empty for a silent movie. Zero kilobits per
// second keep the quality mode. Picture k starts at k * den / num seconds. `how` has bit 0 for a draft, bit 1 for a piece, bit 2 for Rec. 709 input.
vx_count vx_ext_hostMovieOpenRated(const char *path, uint64_t width, uint64_t height, uint64_t num, uint64_t den, uint64_t codec,
                              uint64_t crf, uint64_t kbps, uint64_t keyframes, uint64_t how,
                              const uint64_t *track, uint64_t trackLen) {
    @autoreleasepool {
        if (codec >= CODECS) return refuse(@"unknown codec");
        if (width < 16 || height < 16 || width > 16384 || height > 16384 || !den || num < den || num > MOST_TICKS || num / den + (num % den != 0) > 1000) return refuse(@"a movie needs 16 to 16384 pixels a side and 1 to 1000 frames per second");
        bool intra = codec == PRORES422 || codec == PRORES4444;
        if (!intra && ((width | height) & 1)) return refuse(@"4:2:0 video needs an even width and height");
        bool draft = how & 1, piece = how & 2;
        if (piece && (intra || trackLen)) return refuse(@"a piece is silent H.264 or HEVC");
        int slot = 0;
        while (slot < SLOTS && movies[slot]) slot++;
        if (slot == SLOTS) return refuse(@"too many movies are open");
        VelashotMovie *m = [VelashotMovie new];
        m->width = width;
        m->height = height;
        m->num = (int32_t)num;
        m->den = (int32_t)den;
        m->codec = (int)codec;
        // Deep frames use the sRGB curve. Keep 8-bit H.264 compatible with
        // existing rolls. Apply matching metadata to pieces and pixel buffers.
        NSString *transfer = AVVideoTransferFunction_ITU_R_709_2;
        if (@available(macOS 15.0, *)) {
            if (codec != H264 && !(how & 4)) {
                transfer = AVVideoTransferFunction_IEC_sRGB;
                m->srgbTransfer = true;
            }
        }

        NSError *error = nil;
        NSURL *url = [NSURL fileURLWithPath:@(path)];
        [NSFileManager.defaultManager removeItemAtURL:url error:nil];
        if (piece) {
            m->piece = [VelashotPiece new];
            m->piece->path = @(path);
            m->piece->file = -1;
            m->writer = [[AVAssetWriter alloc] initWithContentType:[UTType typeWithIdentifier:AVFileTypeMPEG4]];
            m->writer.outputFileTypeProfile = AVFileTypeProfileMPEG4AppleHLS;
            // Longer than any piece, so everything after the header is one segment.
            m->writer.preferredOutputSegmentInterval = CMTimeMake(3600, 1);
            m->writer.initialSegmentStartTime = kCMTimeZero;
            m->writer.delegate = m->piece;
        } else {
            m->writer = [AVAssetWriter assetWriterWithURL:url fileType:intra ? AVFileTypeQuickTimeMovie : AVFileTypeMPEG4 error:&error];
        }
        if (!m->writer) return refuse([NSString stringWithFormat:@"cannot open the movie: %@", mac_reason(error)]);
        m->writer.shouldOptimizeForNetworkUse = !intra && !piece;

        NSMutableDictionary *settings = [@{
            AVVideoCodecKey: @[AVVideoCodecTypeH264, AVVideoCodecTypeHEVC, AVVideoCodecTypeAppleProRes422, AVVideoCodecTypeAppleProRes4444][codec],
            AVVideoWidthKey: @(width),
            AVVideoHeightKey: @(height),
            AVVideoColorPropertiesKey: @{
                AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
                AVVideoTransferFunctionKey: transfer,
                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2,
            },
        } mutableCopy];
        if (!intra) {
            NSMutableDictionary *tuning = [@{
                AVVideoExpectedSourceFrameRateKey: den == 1 ? @(num) : @((double)num / (double)den),
                AVVideoMaxKeyFrameIntervalKey: @(keyframes ? keyframes : (num * 2 + den) / (den * 2)),
                AVVideoAllowFrameReorderingKey: piece ? @NO : @YES,
                AVVideoProfileLevelKey: codec == HEVC ? (__bridge NSString *)kVTProfileLevel_HEVC_Main10_AutoLevel : AVVideoProfileLevelH264HighAutoLevel,
            } mutableCopy];
            if (kbps) tuning[AVVideoAverageBitRateKey] = @(kbps * 1000);
            else tuning[AVVideoQualityKey] = @(quality(crf));
            if (draft) tuning[(__bridge NSString *)kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality] = @YES;
            settings[AVVideoCompressionPropertiesKey] = tuning;
        }
        @try {
            m->video = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:settings];
            m->video.expectsMediaDataInRealTime = NO;
            // The default clock of 600 ticks a second rounds 48, 144 and 240 fps, and 24000/1001.
            if (den != 1 || 600 % num) {
                const CMTimeScale ticks = (CMTimeScale)(num > 1000 ? num : 600 * num);
                m->writer.movieTimeScale = ticks;
                m->video.mediaTimeScale = ticks;
            }
            if (![m->writer canAddInput:m->video]) return refuse(@"the encoder refused the picture settings");
            [m->writer addInput:m->video];
            if (trackLen > 8 && track[0]) {
                uint64_t count = track[0];
                if (track[1] < 8000 || track[1] > 192000 || trackLen < 8 + count * 2) return refuse(@"the sound track is malformed");
                m->rate = (int32_t)track[1];
                m->total = (int64_t)count;
                NSMutableData *floats = [NSMutableData dataWithLength:(NSUInteger)m->total * 8];
                float *to = floats.mutableBytes;
                for (int64_t i = 0; i < m->total * 2; i++) to[i] = mac_float(track[8 + i]);
                m->samples = floats;
                AudioStreamBasicDescription form = {
                    .mSampleRate = m->rate, .mFormatID = kAudioFormatLinearPCM,
                    .mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked,
                    .mBytesPerPacket = 8, .mFramesPerPacket = 1, .mBytesPerFrame = 8, .mChannelsPerFrame = 2, .mBitsPerChannel = 32,
                };
                if (CMAudioFormatDescriptionCreate(NULL, &form, 0, NULL, 0, NULL, NULL, &m->sound)) return refuse(@"no sound format");
                // ProRes is for editing, so its sound stays uncompressed.
                NSDictionary *kind = intra ? @{
                    AVFormatIDKey: @(kAudioFormatLinearPCM), AVSampleRateKey: @(m->rate), AVNumberOfChannelsKey: @2,
                    AVLinearPCMBitDepthKey: @24, AVLinearPCMIsFloatKey: @NO, AVLinearPCMIsBigEndianKey: @NO, AVLinearPCMIsNonInterleaved: @NO,
                } : @{
                    AVFormatIDKey: @(kAudioFormatMPEG4AAC), AVSampleRateKey: @(m->rate), AVNumberOfChannelsKey: @2, AVEncoderBitRateKey: @256000,
                };
                m->audio = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeAudio outputSettings:kind];
                m->audio.expectsMediaDataInRealTime = NO;
                if (![m->writer canAddInput:m->audio]) return refuse(@"the encoder refused the sound settings");
                [m->writer addInput:m->audio];
            }
        } @catch (NSException *e) {
            return refuse([NSString stringWithFormat:@"the encoder refused the settings: %@", e.reason]);
        }
        NSDictionary *shape = @{
            (__bridge NSString *)kCVPixelBufferPixelFormatTypeKey: @(pixel_format(m->codec)),
            (__bridge NSString *)kCVPixelBufferWidthKey: @(width),
            (__bridge NSString *)kCVPixelBufferHeightKey: @(height),
            (__bridge NSString *)kCVPixelBufferIOSurfacePropertiesKey: @{},
        };
        if (CVPixelBufferPoolCreate(NULL, NULL, (__bridge CFDictionaryRef)shape, &m->pool)) return refuse(@"no memory for the pictures");
        if (![m->writer startWriting]) return refuse([NSString stringWithFormat:@"the movie did not start: %@", writer_reason(m->writer)]);
        [m->writer startSessionAtSourceTime:kCMTimeZero];
        movies[slot] = m;
        return (vx_count){(uint64_t)slot + 1, vx_ok("", 0).error};
    }
}

// The same with a whole number of frames per second.
vx_count vx_ext_hostMovieOpen(const char *path, uint64_t width, uint64_t height, uint64_t fps, uint64_t codec,
                              uint64_t crf, uint64_t kbps, uint64_t keyframes, uint64_t how,
                              const uint64_t *track, uint64_t trackLen) {
    return vx_ext_hostMovieOpenRated(path, width, height, fps, 1, codec, crf, kbps, keyframes, how, track, trackLen);
}

static VelashotMovie *movie(uint64_t handle) { return handle && handle <= SLOTS ? movies[handle - 1] : nil; }

// Keep small transfers on the caller. For large planes, each band can copy
// in one operation unless Core Video added padding between rows.
static void copy_plane(uint8_t *base, size_t stride, const uint8_t *from, size_t row, size_t height) {
    size_t bands = row * height < (4u << 20) ? 1 : (height + 63) / 64;
    void (^copy)(size_t) = ^(size_t band) {
        size_t first = band * height / bands, end = (band + 1) * height / bands;
        if (stride == row) {
            memcpy(base + first * row, from + first * row, (end - first) * row);
        } else {
            for (size_t y = first; y < end; y++) memcpy(base + y * stride, from + y * row, row);
        }
    };
    if (bands == 1) copy(0);
    else dispatch_apply(bands, DISPATCH_APPLY_AUTO, copy);
}

static bool copy_planes(CVPixelBufferRef to, const uint8_t *from, uint64_t size) {
    size_t planes = CVPixelBufferIsPlanar(to) ? CVPixelBufferGetPlaneCount(to) : 1, h = CVPixelBufferGetHeight(to), used = 0;
    if (!h || !planes || planes > 2 || CVPixelBufferLockBaseAddress(to, 0)) return false;
    // The rows of `from` have no padding: every plane of a layout has the same width in bytes.
    size_t rows = planes == 2 ? h + h / 2 : h, row = size / rows;
    for (size_t p = 0; p < planes; p++) {
        uint8_t *base = CVPixelBufferIsPlanar(to) ? CVPixelBufferGetBaseAddressOfPlane(to, p) : CVPixelBufferGetBaseAddress(to);
        size_t stride = CVPixelBufferIsPlanar(to) ? CVPixelBufferGetBytesPerRowOfPlane(to, p) : CVPixelBufferGetBytesPerRow(to);
        if (!base || stride < row) break;
        size_t height = p ? h / 2 : h;
        copy_plane(base, stride, from + used, row, height);
        used += row * height;
    }
    CVPixelBufferUnlockBaseAddress(to, 0);
    return used == size;
}

extern uint64_t vx_ext_hostFrameSize(uint64_t width, uint64_t height, uint64_t layout);

// Append the next frame, in the layout that encode.layout names for the codec.
vx_result vx_ext_hostMovieFrame(uint64_t handle, const uint8_t *data, uint64_t size) {
    @autoreleasepool {
        VelashotMovie *m = movie(handle);
        if (!m) return mac_fail(@"the movie is not open");
        uint64_t layout = m->codec == H264 ? 1 : m->codec == HEVC ? 2 : 3;
        if (size != vx_ext_hostFrameSize(m->width, m->height, layout)) return mac_fail(@"the frame has the wrong size");
        NSString *why = nil;
        // Keep half a second of sound ahead of the picture.
        if (!pump(m, (int64_t)((m->frames + 1) * (uint64_t)m->den * (uint64_t)m->rate / (uint64_t)m->num) + m->rate / 2, &why)) return mac_fail(@"%@", why);
        if (!ready(m, m->video, &why)) return mac_fail(@"%@", why);
        CVPixelBufferRef picture = NULL;
        CMVideoFormatDescriptionRef form = NULL;
        CMSampleBufferRef sample = NULL;
        OSStatus status = CVPixelBufferPoolCreatePixelBuffer(NULL, m->pool, &picture);
        bool ok = !status && copy_planes(picture, data, size);
        if (ok) {
            CVBufferSetAttachment(picture, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate);
            CVBufferSetAttachment(picture, kCVImageBufferTransferFunctionKey, m->srgbTransfer ? kCVImageBufferTransferFunction_sRGB : kCVImageBufferTransferFunction_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate);
            CVBufferSetAttachment(picture, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate);
            if (m->codec == H264 || m->codec == HEVC) CVBufferSetAttachment(picture, kCVImageBufferChromaLocationTopFieldKey, kCVImageBufferChromaLocation_Left, kCVAttachmentMode_ShouldPropagate);
            else CVBufferSetAttachment(picture, kCVImageBufferAlphaChannelModeKey, kCVImageBufferAlphaChannelMode_StraightAlpha, kCVAttachmentMode_ShouldPropagate);
            const CMSampleTimingInfo when = {CMTimeMake(m->den, m->num), CMTimeMake((int64_t)m->frames * m->den, m->num), kCMTimeInvalid};
            ok = !CMVideoFormatDescriptionCreateForImageBuffer(NULL, picture, &form)
                && !CMSampleBufferCreateReadyWithImageBuffer(NULL, picture, form, &when, &sample)
                && [m->video appendSampleBuffer:sample];
        }
        if (sample) CFRelease(sample);
        if (form) CFRelease(form);
        if (picture) CVPixelBufferRelease(picture);
        if (!ok) return mac_fail(@"frame %llu was not encoded: %@", m->frames, writer_reason(m->writer));
        m->frames++;
        return mac_ok();
    }
}

// Finish the file. The sound ends with the picture.
vx_result vx_ext_hostMovieClose(uint64_t handle) {
    @autoreleasepool {
        VelashotMovie *m = movie(handle);
        if (!m) return mac_fail(@"the movie is not open");
        movies[handle - 1] = nil;
        NSString *why = nil;
        CMTime end = CMTimeMake((int64_t)m->frames * m->den, m->num);
        bool ok = m->frames > 0;
        if (!ok) why = @"the movie has no frames";
        if (ok && m->audio) {
            m->total = MIN(m->total, (int64_t)((m->frames * (uint64_t)m->den * (uint64_t)m->rate + (uint64_t)m->num / 2) / (uint64_t)m->num));
        }
        [m->video markAsFinished];
        while (ok && m->audio && !m->soundDone && m->played < m->total) ok = ready(m, m->audio, &why) && pump(m, m->total, &why);
        if (m->audio && !m->soundDone) [m->audio markAsFinished];
        if (ok) {
            [m->writer endSessionAtSourceTime:end];
            dispatch_semaphore_t done = dispatch_semaphore_create(0);
            [m->writer finishWritingWithCompletionHandler:^{ dispatch_semaphore_signal(done); }];
            if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(PATIENCE * NSEC_PER_SEC)))) {
                ok = false;
                why = @"the encoder did not finish";
            } else if (m->writer.status != AVAssetWriterStatusCompleted) {
                ok = false;
                why = writer_reason(m->writer);
            } else if (m->piece) {
                why = [m->piece finish];
                ok = !why;
            }
        }
        if (ok) return mac_ok();
        [m->writer cancelWriting];
        return mac_fail(@"%@", why);
    }
}

// Drop the movie and its file.
void vx_ext_hostMovieAbort(uint64_t handle) {
    @autoreleasepool {
        VelashotMovie *m = movie(handle);
        if (!m) return;
        movies[handle - 1] = nil;
        [m->writer cancelWriting];
    }
}
