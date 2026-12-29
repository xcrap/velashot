// The contact sheet of bloodshot src/host/viewer/preview.blood, with the sizes,
// fonts and colors of its dark theme.
#import "mac.h"
@import AppKit;

static NSColor *rgb(uint32_t v) {
    return [NSColor colorWithSRGBRed:(v >> 16 & 255) / 255.0 green:(v >> 8 & 255) / 255.0 blue:(v & 255) / 255.0 alpha:1];
}

static void put(NSString *s, NSRect r, NSFont *font, uint32_t ink, bool right) {
    NSMutableParagraphStyle *p = [NSMutableParagraphStyle new];
    p.lineBreakMode = NSLineBreakByTruncatingTail;
    p.alignment = right ? NSTextAlignmentRight : NSTextAlignmentLeft;
    [s drawWithRect:r options:NSStringDrawingUsesLineFragmentOrigin | NSStringDrawingTruncatesLastVisibleLine attributes:@{NSFontAttributeName: font, NSForegroundColorAttributeName: rgb(ink), NSParagraphStyleAttributeName: p} context:nil];
}

// Write a PNG with two pixels for each point. `shape` holds the tiles, the columns
// and the width and height of a tile in points. `tiles` has RGB bytes, two pixels
// a point, tile after tile. `words` has a line for the title, one for the facts
// beside it, and three for every tile: left, middle and right.
vx_result vx_ext_hostSheet(const char *path, const uint64_t *shape, uint64_t n, const uint8_t *tiles, uint64_t len, const char *words) {
    @autoreleasepool {
        const uint64_t count = n >= 4 ? shape[0] : 0, cols = n >= 4 ? shape[1] : 0;
        const uint64_t w = n >= 4 ? shape[2] : 0, h = n >= 4 ? shape[3] : 0;
        if (!count || !cols || !w || !h || count > 64 || cols > 64 || w > 2048 || h > 4096 || len != count * w * h * 12) return mac_fail(@"the tiles do not fit the sheet");
        NSArray<NSString *> *line = [@(words) componentsSeparatedByString:@"\n"];
        if (line.count != 2 + count * 3) return mac_fail(@"the labels do not fit the sheet");
        const CGFloat pad = 32, gap = 18, head = 56, label = 30, cell = h + label + 4;
        const uint64_t rows = (count + cols - 1) / cols;
        const NSSize size = NSMakeSize(pad * 2 + cols * w + (cols - 1) * gap, pad * 2 + head + rows * cell + (rows - 1) * gap);
        CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGContextRef c = CGBitmapContextCreate(NULL, (size_t)size.width * 2, (size_t)size.height * 2, 8, 0, space, kCGBitmapByteOrder32Little | (CGBitmapInfo)kCGImageAlphaNoneSkipFirst);
        if (!c) {
            CGColorSpaceRelease(space);
            return mac_fail(@"no memory for the sheet");
        }
        CGContextTranslateCTM(c, 0, size.height * 2);
        CGContextScaleCTM(c, 2, -2);
        [NSGraphicsContext saveGraphicsState];
        NSGraphicsContext.currentContext = [NSGraphicsContext graphicsContextWithCGContext:c flipped:YES];
        [rgb(0x080b0f) setFill];
        NSRectFill(NSMakeRect(0, 0, size.width, size.height));
        const CGFloat inner = size.width - pad * 2;
        put(line[0], NSMakeRect(pad, pad + 5, inner * 0.6, 30), [NSFont systemFontOfSize:22 weight:NSFontWeightSemibold], 0xdee2e7, false);
        put(line[1], NSMakeRect(pad + inner * 0.6, pad + 11, inner * 0.4, 18), [NSFont monospacedDigitSystemFontOfSize:13 weight:NSFontWeightRegular], 0x9a9fa6, true);
        NSFont *strong = [NSFont systemFontOfSize:11 weight:NSFontWeightSemibold], *mono = [NSFont monospacedDigitSystemFontOfSize:11 weight:NSFontWeightRegular];
        for (uint64_t i = 0; i < count; i++) {
            const CGFloat x = pad + (i % cols) * (w + gap), y = pad + head + (i / cols) * (cell + gap);
            const NSRect box = NSMakeRect(x, y, w, cell);
            NSBezierPath *round = [NSBezierPath bezierPathWithRoundedRect:box xRadius:12 yRadius:12];
            [NSGraphicsContext saveGraphicsState];
            [round addClip];
            [rgb(0x15191e) setFill];
            NSRectFill(box);
            CGDataProviderRef from = CGDataProviderCreateWithData(NULL, tiles + i * w * h * 12, w * h * 12, NULL);
            CGImageRef image = CGImageCreate(w * 2, h * 2, 8, 24, w * 6, space, (CGBitmapInfo)kCGImageAlphaNone, from, NULL, false, kCGRenderingIntentDefault);
            CGContextSaveGState(c);
            CGContextTranslateCTM(c, x, y + h);
            CGContextScaleCTM(c, 1, -1);
            CGContextSetInterpolationQuality(c, kCGInterpolationNone);
            CGContextDrawImage(c, CGRectMake(0, 0, w, h), image);
            CGContextRestoreGState(c);
            CGImageRelease(image);
            CGDataProviderRelease(from);
            [NSGraphicsContext restoreGraphicsState];
            [rgb(0x232930) setStroke];
            [[NSBezierPath bezierPathWithRoundedRect:NSInsetRect(box, 0.5, 0.5) xRadius:11.5 yRadius:11.5] stroke];
            const CGFloat base = y + h + 11;
            put(line[2 + i * 3], NSMakeRect(x + 12, base, w - 24 - 148, 18), strong, 0xdee2e7, false);
            put(line[3 + i * 3], NSMakeRect(x + w - 12 - 140, base, 84, 18), mono, 0x9a9fa6, true);
            put(line[4 + i * 3], NSMakeRect(x + w - 12 - 52, base, 52, 18), mono, 0x73787f, true);
        }
        [NSGraphicsContext restoreGraphicsState];
        CGImageRef image = CGBitmapContextCreateImage(c);
        CGContextRelease(c);
        CGColorSpaceRelease(space);
        NSBitmapImageRep *rep = [[NSBitmapImageRep alloc] initWithCGImage:image];
        CGImageRelease(image);
        NSData *png = [rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
        NSError *error = nil;
        if (![png writeToFile:@(path) options:NSDataWritingAtomic error:&error]) return mac_fail(@"%@", mac_reason(error));
        return mac_ok();
    }
}
