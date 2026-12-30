// Still pictures through ImageIO: PNG, JPEG, HEIC and WebP bytes to a Texture
// of ARCHITECTURE.md. The limits, the checks for damaged files and the rules
// for profiles and orientation follow bloodshot src/mac/image_mac.m. Upstream
// decodes to eight bits. This keeps the depth of the file, and the color under
// transparent pixels.
#import "mac.h"
@import Accelerate;
@import AppKit;
@import CoreGraphics;
@import ImageIO;
#include <math.h>
#include <stdlib.h>

enum { FILE_BYTES = 128 << 20, PIXELS = 64 << 20, SIDE = 16384 };
// Matches picture.Use in packages/picture.
enum { PHOTO, COLOR, DATA };

// Whether this process has used Apple's picture frameworks. A fork of it must
// not use them again.
static bool used;
uint64_t vx_ext_hostPictureUsed(void) { return used; }

// PNG allows eXIf after the pixels, where ImageIO does not look. Move it.
static NSData *metadata_first(NSData *data) {
    const uint8_t *bytes = data.bytes;
    if (data.length < 8 || memcmp(bytes, "\x89PNG\r\n\x1a\n", 8)) return data;
    size_t first = 0;
    for (size_t at = 8; at + 12 <= data.length;) {
        uint32_t length;
        memcpy(&length, bytes + at, 4);
        const size_t next = at + 12 + CFSwapInt32BigToHost(length);
        if (next > data.length) return data;
        if (!first && !memcmp(bytes + at + 4, "IDAT", 4)) first = at;
        if (first && !memcmp(bytes + at + 4, "eXIf", 4)) {
            NSMutableData *ordered = [NSMutableData dataWithCapacity:data.length];
            [ordered appendBytes:bytes length:first];
            [ordered appendBytes:bytes + at length:next - at];
            [ordered appendBytes:bytes + first length:at - first];
            [ordered appendBytes:bytes + next length:data.length - next];
            return ordered;
        }
        at = next;
    }
    return data;
}

typedef struct {
    CGImageSourceRef source;
    size_t index, width, height;
    uint32_t orientation;
    bool plain;   // The file says nothing about its color, which means sRGB.
} Still;

// Open a file and check it. On success the caller releases the source.
static bool open_still(const uint8_t *bytes, uint64_t len, uint64_t use, Still *s, NSString **why) {
    *s = (Still){0};
    used = true;
    if (!len || len > FILE_BYTES) {
        *why = @"a picture file has 1 byte to 128 MB";
        return false;
    }
    NSData *data = metadata_first([NSData dataWithBytes:bytes length:len]);
    s->source = CGImageSourceCreateWithData((__bridge CFDataRef)data, NULL);
    NSString *type = s->source ? (__bridge NSString *)CGImageSourceGetType(s->source) : nil;
    const bool png = [type isEqual:@"public.png"], jpeg = [type isEqual:@"public.jpeg"];
    if (!png && !jpeg && ![@[@"public.heic", @"public.heif", @"org.webmproject.webp"] containsObject:type ?: @""]) {
        *why = type ? [NSString stringWithFormat:@"expected a PNG, JPEG, HEIC or WebP picture, got %@", type] : @"expected a PNG, JPEG, HEIC or WebP picture";
        return false;
    }
    // ImageIO makes up the missing part of a file that was cut short.
    if (CGImageSourceGetStatus(s->source) != kCGImageStatusComplete ||
        (png && (len < 12 || memcmp(bytes + len - 12, "\0\0\0\0IEND\xae\x42\x60\x82", 12))) ||
        (jpeg && memcmp(bytes + len - 2, "\xff\xd9", 2))) {
        *why = @"the picture is damaged or cut short";
        return false;
    }
    s->index = CGImageSourceGetPrimaryImageIndex(s->source);
    NSDictionary *props = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(s->source, s->index, NULL));
    NSDictionary *own = props[(NSString *)kCGImagePropertyPNGDictionary];
    if (((png || jpeg) && CGImageSourceGetCount(s->source) != 1) || own[(NSString *)kCGImagePropertyAPNGDelayTime]) {
        *why = @"expected one still picture, not an animation";
        return false;
    }
    s->width = [props[(NSString *)kCGImagePropertyPixelWidth] unsignedLongValue];
    s->height = [props[(NSString *)kCGImagePropertyPixelHeight] unsignedLongValue];
    if (!s->width || !s->height || s->width > SIDE || s->height > SIDE || s->width * s->height > PIXELS) {
        *why = @"a picture has 1 to 16384 pixels on each side and at most 67108864 in all";
        return false;
    }
    // A texture of a model keeps the grid of the file, as glTF asks.
    s->orientation = use == PHOTO ? [props[(NSString *)kCGImagePropertyOrientation] unsignedIntValue] : 1;
    if (s->orientation < 1 || s->orientation > 8) s->orientation = 1;
    s->plain = (png || jpeg) && !props[(NSString *)kCGImagePropertyProfileName] && !own[(NSString *)kCGImagePropertyPNGGamma];
    return true;
}

static CGImageRef decode_still(const Still *s, NSData *__strong *pixels, NSString **why) {
    NSDictionary *options = @{(NSString *)kCGImageSourceShouldCacheImmediately: @YES, (NSString *)kCGImageSourceShouldAllowFloat: @NO};
    CGImageRef image = CGImageSourceCreateImageAtIndex(s->source, s->index, (__bridge CFDictionaryRef)options);
    // Damaged pixels can still give an image, but one without data.
    *pixels = image ? CFBridgingRelease(CGDataProviderCopyData(CGImageGetDataProvider(image))) : nil;
    if (image && (*pixels).length && CGImageGetWidth(image) == s->width && CGImageGetHeight(image) == s->height &&
        CGImageSourceGetStatusAtIndex(s->source, s->index) == kCGImageStatusComplete) return image;
    CGImageRelease(image);
    *why = @"the pixels of the picture are damaged";
    return NULL;
}

static CGColorSpaceRef base_space(CGImageRef image) {
    CGColorSpaceRef space = CGImageGetColorSpace(image);
    return space && CGColorSpaceGetModel(space) == kCGColorSpaceModelIndexed ? CGColorSpaceGetBaseColorSpace(space) : space;
}

static bool has_alpha(CGImageRef image) {
    const CGImageAlphaInfo a = CGImageGetAlphaInfo(image);
    return a != kCGImageAlphaNone && a != kCGImageAlphaNoneSkipFirst && a != kCGImageAlphaNoneSkipLast;
}

// Fill `info` with width, height, channels and bits per channel of a picture as
// `use` reads it.
vx_result vx_ext_hostPictureProbe(const uint8_t *data, uint64_t len, uint64_t use, uint64_t *info, uint64_t n) {
    @autoreleasepool {
        NSString *why = nil;
        Still s;
        CGImageRef image = NULL;
        if (n >= 4 && open_still(data, len, use, &s, &why)) image = CGImageSourceCreateImageAtIndex(s.source, s.index, NULL);
        if (image) {
            const bool turned = s.orientation >= 5;
            info[0] = turned ? s.height : s.width;
            info[1] = turned ? s.width : s.height;
            const bool gray = use == DATA && CGColorSpaceGetModel(base_space(image)) == kCGColorSpaceModelMonochrome;
            info[2] = (gray ? 1 : 3) + has_alpha(image);
            info[3] = CGImageGetBitsPerComponent(image);
        } else if (!why) why = @"the pixels of the picture are damaged";
        CGImageRelease(image);
        if (s.source) CFRelease(s.source);
        return why ? mac_fail(@"%@", why) : mac_ok();
    }
}

// Read unassociated bytes straight into the texture. A lookup returns precisely
// the same double as round(component * 255) / 255, without a float image.
// A gray file fills each color channel, and a missing alpha is always opaque.
static bool copy_bytes(CGImageRef image, NSData *pixels, size_t w, size_t h, size_t channels, uint64_t *texture) {
    CGColorSpaceModel model = CGColorSpaceGetModel(CGImageGetColorSpace(image));
    const bool gray = model == kCGColorSpaceModelMonochrome;
    if ((!gray && model != kCGColorSpaceModelRGB) || CGImageGetBitsPerComponent(image) != 8 || CGImageGetDecode(image)) return false;
    CGImageAlphaInfo a = CGImageGetAlphaInfo(image);
    if (a != kCGImageAlphaNone && a != kCGImageAlphaNoneSkipLast && a != kCGImageAlphaLast) return false;
    CGBitmapInfo order = CGImageGetBitmapInfo(image) & kCGBitmapByteOrderMask;
    if (order != kCGBitmapByteOrderDefault && order != kCGBitmapByteOrder32Big) return false;
    size_t stride = CGImageGetBytesPerRow(image), step = (gray ? 1 : 3) + (a != kCGImageAlphaNone);
    if (CGImageGetBitsPerPixel(image) != step * 8 || stride < w * step || stride > pixels.length / h) return false;

    static uint64_t values[256];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        for (size_t i = 0; i < 256; i++) values[i] = mac_bits((double)i / 255);
    });
    const bool alpha = a == kCGImageAlphaLast;
    const size_t bands = w * h < 65536 ? 1 : (h + 31) / 32;
    void (^copy)(size_t) = ^(size_t band) {
        const uint8_t *base = pixels.bytes;
        size_t end = (band + 1) * h / bands;
        for (size_t y = band * h / bands; y < end; y++) {
            const uint8_t *p = base + y * stride;
            uint64_t *out = texture + y * w * channels;
            if (channels == step && a != kCGImageAlphaNoneSkipLast) {
                for (size_t i = 0; i < w * channels; i++) out[i] = values[p[i]];
                continue;
            }
            for (size_t x = 0; x < w; x++, p += step, out += channels) {
                out[0] = values[p[0]];
                if (channels >= 3) {
                    out[1] = gray ? out[0] : values[p[1]];
                    out[2] = gray ? out[0] : values[p[2]];
                }
                if (channels == 2 || channels == 4) out[channels - 1] = alpha ? values[p[step - 1]] : values[255];
            }
        }
    };
    if (bands == 1) copy(0);
    else dispatch_apply(bands, DISPATCH_APPLY_AUTO, copy);
    return true;
}

// Fill a texture whose header has the size and the number of channels: 1 gray
// or red, 2 with alpha, 3 rgb, 4 with alpha.
vx_result vx_ext_hostPictureDecode(const uint8_t *data, uint64_t len, uint64_t use, uint64_t *texture, uint64_t n) {
    @autoreleasepool {
        NSString *why = nil;
        Still s;
        CGImageRef image = NULL;
        vImage_Buffer raw = {0};
        CGColorSpaceRef srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        NSData *pixels = nil;
        if (open_still(data, len, use, &s, &why)) image = decode_still(&s, &pixels, &why);
        if (image) {
            const bool turned = s.orientation >= 5;
            const size_t w = turned ? s.height : s.width, h = turned ? s.width : s.height;
            const uint64_t channels = n >= 8 ? texture[2] : 0;
            if (n < 8 || texture[0] != w || texture[1] != h || channels < 1 || channels > 4 || n < 8 + w * h * channels) why = @"the texture does not fit the picture";
            CGColorSpaceRef space = base_space(image);
            const CGColorSpaceModel model = space ? CGColorSpaceGetModel(space) : kCGColorSpaceModelUnknown;
            const bool gray = model == kCGColorSpaceModelMonochrome;
            // Numbers stay as they are, unless a photo has a color space of its own.
            CFStringRef name = space ? CGColorSpaceGetName(space) : NULL;
            const bool keep = use != PHOTO || s.plain || (name && CFEqual(name, kCGColorSpaceSRGB));
            if (!why && keep && !gray && model != kCGColorSpaceModelRGB) why = @"the picture is neither gray nor RGB";
            const bool copied = !why && keep && s.orientation == 1 && copy_bytes(image, pixels, w, h, channels, texture + 8);
            pixels = nil; // Release the provider copy before allocating a vImage buffer.
            const bool single = keep && gray;
            vImage_CGImageFormat to = {
                .bitsPerComponent = 32, .bitsPerPixel = single ? 64 : 128, .colorSpace = keep ? space : srgb,
                .bitmapInfo = (CGBitmapInfo)kCGImageAlphaLast | kCGBitmapByteOrder32Host | kCGBitmapFloatComponents,
            };
            if (!why && !copied) {
                const vImage_Error e = vImageBuffer_InitWithCGImage(&raw, &to, NULL, image, kvImageNoFlags);
                if (e != kvImageNoError) why = [NSString stringWithFormat:@"the picture could not be converted (vImage %ld)", (long)e];
            }
            if (!why && !copied) {
                const size_t bits = CGImageGetBitsPerComponent(image), rw = s.width, rh = s.height, step = single ? 2 : 4;
                // Without a conversion every number is a fraction of the file's depth.
                const double top = keep && bits <= 16 ? (double)((1u << bits) - 1) : 0;
                const bool solid = !has_alpha(image);
                for (size_t y = 0; y < h; y++)
                    for (size_t x = 0; x < w; x++) {
                        size_t sx = x, sy = y;
                        switch (s.orientation) {
                            case 2: sx = rw - 1 - x; break;
                            case 3: sx = rw - 1 - x; sy = rh - 1 - y; break;
                            case 4: sy = rh - 1 - y; break;
                            case 5: sx = y; sy = x; break;
                            case 6: sx = y; sy = rh - 1 - x; break;
                            case 7: sx = rw - 1 - y; sy = rh - 1 - x; break;
                            case 8: sx = rw - 1 - y; sy = x; break;
                        }
                        const float *from = (const float *)((const char *)raw.data + sy * raw.rowBytes) + sx * step;
                        double v[4];
                        for (int k = 0; k < 3; k++) v[k] = from[single ? 0 : k];
                        v[3] = solid ? 1 : from[step - 1];
                        for (int k = 0; k < 4; k++) {
                            v[k] = v[k] >= 0 ? fmin(v[k], 1) : 0;
                            if (top) v[k] = round(v[k] * top) / top;
                        }
                        uint64_t *out = texture + 8 + (y * w + x) * channels;
                        out[0] = mac_bits(v[0]);
                        if (channels == 2) out[1] = mac_bits(v[3]);
                        if (channels >= 3) out[1] = mac_bits(v[1]), out[2] = mac_bits(v[2]);
                        if (channels == 4) out[3] = mac_bits(v[3]);
                    }
            }
            if (!why) texture[3] = use != DATA;
        }
        free(raw.data);
        CGImageRelease(image);
        CGColorSpaceRelease(srgb);
        if (s.source) CFRelease(s.source);
        return why ? mac_fail(@"%@", why) : mac_ok();
    }
}

// An SF Symbol as AppKit draws it: a template, so only its cover counts.
static NSImage *symbol(const char *name, uint64_t points, uint64_t weight, uint64_t scale, size_t *w, size_t *h, NSString **why) {
    used = true;
    const NSFontWeight weights[] = {
        NSFontWeightUltraLight, NSFontWeightThin, NSFontWeightLight, NSFontWeightRegular, NSFontWeightMedium,
        NSFontWeightSemibold, NSFontWeightBold, NSFontWeightHeavy, NSFontWeightBlack,
    };
    const double pt = mac_double(points), k = mac_double(scale);
    if (!(pt >= 4 && pt <= 512) || !(k >= 1 && k <= 8) || weight > 8) {
        *why = @"a symbol has 4 to 512 points and 1 to 8 pixels per point";
        return nil;
    }
    NSImage *base = [NSImage imageWithSystemSymbolName:@(name) accessibilityDescription:nil];
    NSImage *image = [base imageWithSymbolConfiguration:[NSImageSymbolConfiguration configurationWithPointSize:pt weight:weights[weight] scale:NSImageSymbolScaleMedium]];
    *w = (size_t)ceil(image.size.width * k);
    *h = (size_t)ceil(image.size.height * k);
    if (!image || !*w || !*h || *w > 8192 || *h > 8192) {
        *why = [NSString stringWithFormat:@"this macOS has no symbol named %s", name];
        return nil;
    }
    return image;
}

vx_result vx_ext_hostSymbolSize(const char *name, uint64_t points, uint64_t weight, uint64_t scale, uint64_t *size, uint64_t n) {
    @autoreleasepool {
        NSString *why = nil;
        size_t w, h;
        if (n < 2 || !symbol(name, points, weight, scale, &w, &h, &why)) return mac_fail(@"%@", why);
        size[0] = w;
        size[1] = h;
        return mac_ok();
    }
}

// Write the cover of a symbol, from 0 to 1, into the last channel of a texture.
vx_result vx_ext_hostSymbol(const char *name, uint64_t points, uint64_t weight, uint64_t scale, uint64_t *texture, uint64_t n) {
    @autoreleasepool {
        NSString *why = nil;
        size_t w, h;
        NSImage *image = symbol(name, points, weight, scale, &w, &h, &why);
        if (!image) return mac_fail(@"%@", why);
        const uint64_t channels = n >= 8 ? texture[2] : 0;
        if (n < 8 || texture[0] != w || texture[1] != h || !channels || channels > 4 || n < 8 + w * h * channels) return mac_fail(@"the texture does not fit the symbol");
        // AppKit draws nothing into a bitmap that has only alpha.
        NSMutableData *cover = [NSMutableData dataWithLength:w * h * 4];
        CGColorSpaceRef srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGContextRef c = CGBitmapContextCreate(cover.mutableBytes, w, h, 8, w * 4, srgb, kCGBitmapByteOrder32Big | (CGBitmapInfo)kCGImageAlphaPremultipliedLast);
        CGColorSpaceRelease(srgb);
        if (!c) return mac_fail(@"no memory for the symbol");
        [NSGraphicsContext saveGraphicsState];
        NSGraphicsContext.currentContext = [NSGraphicsContext graphicsContextWithCGContext:c flipped:NO];
        CGContextScaleCTM(c, mac_double(scale), mac_double(scale));
        [image drawInRect:NSMakeRect(0, 0, image.size.width, image.size.height) fromRect:NSZeroRect operation:NSCompositingOperationSourceOver fraction:1];
        [NSGraphicsContext restoreGraphicsState];
        CGContextRelease(c);
        const uint8_t *from = cover.bytes;
        for (size_t i = 0; i < w * h; i++) texture[8 + i * channels + channels - 1] = mac_bits(from[i * 4 + 3] / 255.0);
        return mac_ok();
    }
}

// ---- JPEG and the Rec. 709 profile, from src/mac/project_os_mac.m ----

static vx_buffer given(CFDataRef data) {
    size_t n = data ? (size_t)CFDataGetLength(data) : 0;
    uint8_t *out = n ? malloc(n) : NULL;
    if (out) memcpy(out, CFDataGetBytePtr(data), n);
    if (data) CFRelease(data);
    return (vx_buffer){out, out ? n : 0};
}

// Packed BGRA bytes, rows from the top, as an opaque sRGB JPEG. Empty when it
// did not work.
vx_buffer vx_ext_hostPictureJpeg(const uint8_t *bgra, uint64_t size, uint64_t width, uint64_t height, uint64_t quality) {
    used = true;
    double q = mac_double(quality);
    if (!width || !height || width > 16384 || height > 16384 || size != width * height * 4 || !(q >= 0 && q <= 1)) return (vx_buffer){0};
    @autoreleasepool {
        CGColorSpaceRef srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGDataProviderRef bytes = CGDataProviderCreateWithData(NULL, bgra, size, NULL);
        CGImageRef image = CGImageCreate(width, height, 8, 32, width * 4, srgb, kCGBitmapByteOrder32Little | (CGBitmapInfo)kCGImageAlphaNoneSkipFirst, bytes, NULL, false, kCGRenderingIntentDefault);
        CFMutableDataRef file = CFDataCreateMutable(NULL, 0);
        CGImageDestinationRef to = CGImageDestinationCreateWithData(file, CFSTR("public.jpeg"), 1, NULL);
        bool ok = image && to;
        if (ok) {
            CGImageDestinationAddImage(to, image, (__bridge CFDictionaryRef)@{(__bridge NSString *)kCGImageDestinationLossyCompressionQuality: @(q)});
            ok = CGImageDestinationFinalize(to);
        }
        if (to) CFRelease(to);
        if (image) CGImageRelease(image);
        CGDataProviderRelease(bytes);
        CGColorSpaceRelease(srgb);
        if (!ok) { CFRelease(file); file = NULL; }
        return given(file);
    }
}

// The ICC profile of Rec. 709, for files that name their colors.
vx_buffer vx_ext_hostProfile709(void) {
    CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceITUR_709);
    CFDataRef data = space ? CGColorSpaceCopyICCData(space) : NULL;
    if (space) CGColorSpaceRelease(space);
    return given(data);
}


// Lossless 8-bit RGB output for rendered still sequences.
vx_buffer vx_ext_hostPicturePng(const uint8_t *rgb, uint64_t size, uint64_t width, uint64_t height) {
    used = true;
    if (!width || !height || width > 16384 || height > 16384 || size != width * height * 3) return (vx_buffer){0};
    @autoreleasepool {
        CGColorSpaceRef srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGDataProviderRef bytes = CGDataProviderCreateWithData(NULL, rgb, size, NULL);
        CGImageRef image = CGImageCreate(width, height, 8, 24, width * 3, srgb, (CGBitmapInfo)kCGImageAlphaNone, bytes, NULL, false, kCGRenderingIntentDefault);
        CFMutableDataRef file = CFDataCreateMutable(NULL, 0);
        CGImageDestinationRef to = CGImageDestinationCreateWithData(file, CFSTR("public.png"), 1, NULL);
        bool ok = image && to;
        if (ok) {
            CGImageDestinationAddImage(to, image, NULL);
            ok = CGImageDestinationFinalize(to);
        }
        if (to) CFRelease(to);
        if (image) CGImageRelease(image);
        CGDataProviderRelease(bytes);
        CGColorSpaceRelease(srgb);
        if (!ok) { CFRelease(file); file = NULL; }
        return given(file);
    }
}
