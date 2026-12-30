// Timeline and inspector for project preview. One persistent JSONL renderer
// owns the project and applies edits. The UI never writes over a project.
#import "mac.h"
@import AppKit;
#include <math.h>
#include <unistd.h>
#include <errno.h>
#include <fcntl.h>

static NSColor *ink(unsigned hex) {
    return [NSColor colorWithSRGBRed:(hex >> 16) / 255.0 green:((hex >> 8) & 255) / 255.0 blue:(hex & 255) / 255.0 alpha:1];
}

static void fill(NSRect rect, unsigned color) {
    [ink(color) setFill];
    NSRectFill(rect);
}

static void label(NSString *text, NSRect area, CGFloat size, unsigned color) {
    [text drawInRect:area withAttributes:@{NSFontAttributeName:[NSFont systemFontOfSize:size weight:NSFontWeightMedium],
                                          NSForegroundColorAttributeName:ink(color)}];
}

static NSString *position(NSInteger frame, double fps) {
    NSInteger nominal = MAX(1, lround(fps)), sec = frame / nominal;
    return [NSString stringWithFormat:@"%02ld:%02ld:%02ld:%02ld", sec / 3600, sec / 60 % 60, sec % 60, frame % nominal];
}

static NSImage *picture(NSDictionary *reply) {
    if (![reply[@"format"] isEqual:@"bgra"] || ![reply[@"temporary"] boolValue]) return nil;
    NSUInteger w = [reply[@"size"][0] unsignedIntegerValue], h = [reply[@"size"][1] unsignedIntegerValue];
    NSData *data = [NSData dataWithContentsOfFile:reply[@"out"]];
    if (!w || !h || data.length != w * h * 4) return nil;
    CGDataProviderRef provider = CGDataProviderCreateWithCFData((__bridge CFDataRef)data);
    CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGImageRef image = CGImageCreate(w, h, 8, 32, w * 4, space, kCGBitmapByteOrder32Little | kCGImageAlphaFirst, provider, NULL, true, kCGRenderingIntentDefault);
    NSImage *result = image ? [[NSImage alloc] initWithCGImage:image size:NSMakeSize(w, h)] : nil;
    CGImageRelease(image);
    CGColorSpaceRelease(space);
    CGDataProviderRelease(provider);
    return result;
}

@interface VSProject : NSView <NSWindowDelegate> {
@public
    NSDictionary *doc;
    NSString *file, *shot, *failure;
    NSInteger cursor, frames, selected, firstTrack, rendered;
    double fps;
    BOOL linear, gpu;
    NSTask *child;
    NSFileHandle *input, *output;
    NSTimer *timer;
    BOOL busy, playing, ended, stopped;
    CFTimeInterval start;
    NSInteger origin;
    NSMutableDictionary<NSNumber *, NSImage *> *cache;
    NSMutableArray<NSNumber *> *order;
    NSUInteger capacity;
    NSMutableArray *undo;
    NSDictionary *action;
    NSArray *tracks;
    NSImageView *image;
    NSTextField *clockLabel, *details, *status, *cacheLabel;
    NSButton *play, *back, *forward, *revert, *refresh, *save;
    NSPopUpButton *picker;
    NSMutableArray *controls;
}
- (void)prepare;
- (void)next;
- (void)change:(NSSlider *)slider;
- (void)show:(NSInteger)frame;
- (void)inspect;
@end

@implementation VSProject
- (BOOL)isFlipped { return YES; }
- (BOOL)acceptsFirstResponder { return YES; }

- (NSTextField *)text:(NSString *)value size:(CGFloat)size {
    NSTextField *v = [NSTextField labelWithString:value];
    v.font = [NSFont systemFontOfSize:size weight:NSFontWeightMedium];
    v.textColor = ink(0xDCE2E9);
    v.lineBreakMode = NSLineBreakByTruncatingTail;
    [self addSubview:v];
    return v;
}

- (NSButton *)button:(NSString *)title action:(SEL)selector {
    NSButton *v = [NSButton buttonWithTitle:title target:self action:selector];
    v.bezelStyle = NSBezelStyleRounded;
    [self addSubview:v];
    return v;
}

- (void)prepare {
    cache = [NSMutableDictionary new];
    order = [NSMutableArray new];
    undo = [NSMutableArray new];
    controls = [NSMutableArray new];
    rendered = -1;
    image = [NSImageView new];
    image.imageScaling = NSImageScaleProportionallyUpOrDown;
    [self addSubview:image];
    clockLabel = [self text:@"" size:14];
    clockLabel.font = [NSFont monospacedDigitSystemFontOfSize:14 weight:NSFontWeightMedium];
    status = [self text:@"Rendering…" size:12];
    cacheLabel = [self text:@"" size:11];
    cacheLabel.alignment = NSTextAlignmentRight;
    picker = [NSPopUpButton new];
    picker.target = self;
    picker.action = @selector(choose:);
    [self addSubview:picker];
    details = [self text:@"" size:12];
    details.textColor = ink(0xA8B4C1);
    NSMutableSet *numbers = [NSMutableSet new];
    NSInteger best = -1;
    for (NSDictionary *clip in doc[@"clips"]) {
        NSNumber *track = clip[@"track"] ?: @0;
        [numbers addObject:track];
        NSString *name = [NSString stringWithFormat:@"T%@    %@", track, clip[@"id"]];
        [picker addItemWithTitle:name];
        NSInteger at = [clip[@"at"] integerValue];
        if (at <= cursor && cursor < at + [clip[@"duration"] integerValue] && track.integerValue > best &&
            ![clip[@"video"] isEqual:@NO]) {
            best = track.integerValue;
            selected = picker.numberOfItems - 1;
        }
    }
    tracks = [[[numbers allObjects] sortedArrayUsingSelector:@selector(compare:)] reverseObjectEnumerator].allObjects;
    [picker selectItemAtIndex:selected];
    back = [self button:@"‹" action:@selector(step:)];
    forward = [self button:@"›" action:@selector(step:)];
    play = [self button:@"Play" action:@selector(toggle:)];
    play.bezelColor = ink(0x187769);
    refresh = [self button:@"Refresh" action:@selector(refresh:)];
    revert = [self button:@"Undo" action:@selector(undo:)];
    save = [self button:@"Save Copy…" action:@selector(save:)];
    play.toolTip = @"Space to play or pause";
    back.toolTip = @"Previous frame (left arrow)";
    forward.toolTip = @"Next frame (right arrow)";
    [self inspect];
    [self show:cursor];
}

- (void)resizeSubviewsWithOldSize:(NSSize)old {
    CGFloat w = self.bounds.size.width, h = self.bounds.size.height;
    CGFloat split = w - 280, bar = h - 212;
    image.frame = NSMakeRect(18, 18, split - 36, bar - 36);
    clockLabel.frame = NSMakeRect(16, bar + 16, 198, 20);
    back.frame = NSMakeRect(split / 2 - 87, bar + 10, 44, 32);
    play.frame = NSMakeRect(split / 2 - 45, bar + 10, 90, 32);
    forward.frame = NSMakeRect(split / 2 + 43, bar + 10, 44, 32);
    cacheLabel.frame = NSMakeRect(split - 244, bar + 18, 226, 18);
    picker.frame = NSMakeRect(split + 16, 38, 248, 28);
    details.frame = NSMakeRect(split + 20, 72, 246, 18);
    status.frame = NSMakeRect(split + 20, h - 90, 245, 40);
    status.maximumNumberOfLines = 2;
    status.lineBreakMode = NSLineBreakByWordWrapping;
    revert.frame = NSMakeRect(split + 12, h - 48, 65, 32);
    refresh.frame = NSMakeRect(split + 74, h - 48, 83, 32);
    save.frame = NSMakeRect(split + 154, h - 48, 115, 32);
    CGFloat dy = MIN(55, (h - 215) / MAX(1, controls.count));
    for (NSUInteger i = 0; i < controls.count; ++i) {
        NSArray *group = controls[i];
        CGFloat y = 110 + dy * i;
        [group[0] setFrame:NSMakeRect(split + 20, y, 150, 18)];
        [group[1] setFrame:NSMakeRect(split + 167, y, 92, 18)];
        [group[2] setFrame:NSMakeRect(split + 18, y + 18, 244, 22)];
    }
}

- (void)drawRect:(NSRect)dirty {
    CGFloat w = self.bounds.size.width - 280, h = self.bounds.size.height, base = h - 161;
    fill(self.bounds, 0x111418);
    fill(NSMakeRect(0, 0, w, h - 212), 0x080A0C);
    fill(NSMakeRect(w, 0, 280, h), 0x20242A);
    fill(NSMakeRect(0, base - 51, w, 51), 0x1B1F25);
    label(@"CLIP INSPECTOR", NSMakeRect(w + 20, 16, 162, 18), 11, 0xB9C1CB);
    label(linear ? @"LINEAR" : (gpu ? @"METAL" : @"CPU"), NSMakeRect(w + 211, 16, 66, 18), 11, 0x66D9C6);
    CGFloat px = (w - 71) / frames;
    NSInteger stride = MAX(1, (NSInteger)ceil(78 / px));
    for (NSInteger frame = 0; frame < frames; frame += stride) {
        CGFloat x = 56 + frame * px;
        fill(NSMakeRect(x, base + 14, 1, 8), 0x47515B);
        label([NSString stringWithFormat:@"%ld", frame], NSMakeRect(x + 4, base + 4, 70, 18), 10, 0x98A6B7);
    }
    for (NSInteger i = firstTrack; i < MIN(firstTrack + 5, (NSInteger)tracks.count); ++i) {
        CGFloat y = base + 25 + (i - firstTrack) * 26;
        NSNumber *track = tracks[i];
        label([NSString stringWithFormat:@"T%@", track], NSMakeRect(13, y + 4, 42, 18), 11, 0xBAC3D1);
        fill(NSMakeRect(56, y, w - 71, 23), 0x191D23);
        NSInteger index = -1;
        for (NSDictionary *clip in doc[@"clips"]) {
            ++index;
            if (![track isEqual:clip[@"track"] ?: @0]) continue;
            CGFloat x = 56 + px * [clip[@"at"] integerValue], len = px * [clip[@"duration"] integerValue];
            NSRect r = NSMakeRect(x, y, MAX(1, len - 2), 23);
            [ink(index == selected ? 0x276E66 : (i % 2 ? 0x354A65 : 0x423B59)) setFill];
            NSBezierPath *path = [NSBezierPath bezierPathWithRoundedRect:r xRadius:4 yRadius:4];
            [path fill];
            if (index == selected) { [ink(0x57DBBE) setStroke]; [path stroke]; }
            if (len > 22) label(clip[@"id"], NSMakeRect(x + 7, y + 4, len - 16, 16), 11, 0xF5F7FA);
        }
    }
    for (NSNumber *n in order) fill(NSMakeRect(56 + n.longValue * px, base + 21, MAX(1, px), 2), 0x49C3A6);
    CGFloat x = 56 + (cursor + 0.5) * px;
    fill(NSMakeRect(x - 1, base, 2, h - base - 4), 0xFF9964);
    fill(NSMakeRect(x - 5, base, 10, 6), 0xFF9964);
}

- (void)control:(NSString *)name key:(NSString *)key value:(id)v low:(double)lo high:(double)hi {
    BOOL animate = ![v isKindOfClass:NSNumber.class];
    BOOL whole = [@[@"rate", @"life_ms", @"kelvin"] containsObject:key];
    double n = animate ? lo : [v doubleValue];
    NSTextField *title = [self text:name size:12];
    NSTextField *value = [self text:animate ? @"Keyframed" : [NSString stringWithFormat:whole ? @"%.0f" : @"%.2f", n] size:12];
    value.alignment = NSTextAlignmentRight;
    value.textColor = ink(0x73D7C2);
    NSSlider *slider = [NSSlider sliderWithValue:n minValue:MIN(n, lo) maxValue:MAX(n, hi) target:self action:@selector(change:)];
    slider.continuous = NO;
    slider.identifier = key;
    slider.tag = controls.count;
    slider.enabled = !animate;
    slider.trackFillColor = ink(0x5DD2B7);
    [self addSubview:slider];
    [controls addObject:@[title, value, slider, @(whole), @(!animate)]];
}

- (void)inspect {
    for (NSArray *group in controls) for (int i = 0; i < 3; ++i) [group[i] removeFromSuperview];
    [controls removeAllObjects];
    NSDictionary *clip = doc[@"clips"][selected];
    id source = doc[@"media"][clip[@"src"]];
    BOOL particles = [source isKindOfClass:NSDictionary.class] && [source[@"type"] isEqual:@"particles"];
    NSInteger lane = [tracks indexOfObject:clip[@"track"] ?: @0];
    if (lane < firstTrack || lane > firstTrack + 4) firstTrack = MAX(0, lane - 2);
    details.stringValue = [NSString stringWithFormat:@"%@   ·   f%@   ·   %@ frames", clip[@"src"], clip[@"at"], clip[@"duration"]];
    if (![clip[@"video"] isEqual:@NO]) {
        NSDictionary *grade = nil;
        for (NSDictionary *fx in clip[@"effects"]) if ([fx[@"type"] isEqual:@"grade"]) { grade = fx; break; }
        [self control:@"Opacity" key:@"opacity" value:clip[@"opacity"] ?: @1 low:0 high:1];
        [self control:@"Exposure (EV)" key:@"stops" value:grade[@"stops"] ?: @0 low:-4 high:4];
        if (!linear) {
            [self control:@"Temperature (K)" key:@"kelvin" value:grade[@"kelvin"] ?: @6500 low:2500 high:10500];
            [self control:@"Saturation" key:@"saturation" value:grade[@"saturation"] ?: @1 low:0 high:2];
            [self control:@"Contrast" key:@"contrast" value:grade[@"contrast"] ?: @1 low:0 high:2];
        }
        if (particles) {
            [self control:@"Emission / s" key:@"rate" value:source[@"rate"] ?: @100 low:0 high:2000];
            [self control:@"Lifetime (ms)" key:@"life_ms" value:source[@"life_ms"] ?: @1500 low:1 high:5000];
            [self control:@"Speed (px/s)" key:@"speed" value:source[@"speed"] ?: @120 low:0 high:2000];
            [self control:@"Spread (°)" key:@"spread" value:source[@"spread"] ?: @20 low:0 high:180];
            [self control:@"Drag" key:@"drag" value:source[@"drag"] ?: @0 low:0 high:5];
            [self control:@"Size scale" key:@"size_scale" value:source[@"size_scale"] ?: @1 low:0 high:4];
        }
    }
    [self resizeSubviewsWithOldSize:NSZeroSize];
    [self setNeedsDisplay:YES];
}

- (void)pause {
    playing = NO;
    play.title = @"Play";
}

- (void)toggle:(id)sender {
    if (playing) { [self pause]; return; }
    origin = cursor;
    start = NSProcessInfo.processInfo.systemUptime;
    playing = YES;
    play.title = @"Pause";
}

- (void)step:(id)sender {
    [self pause];
    [self show:cursor + (sender == back ? -1 : 1)];
}

- (void)choose:(id)sender {
    [self pause];
    selected = picker.indexOfSelectedItem;
    [self inspect];
    [self show:[doc[@"clips"][selected][@"at"] integerValue]];
}

- (void)point:(NSEvent *)event {
    NSPoint p = [self convertPoint:event.locationInWindow fromView:nil];
    CGFloat y = p.y - self.bounds.size.height + 161, w = self.bounds.size.width - 351;
    if (y < 0 || p.x > w + 71) return;
    [self pause];
    NSInteger at = MAX(0, MIN(frames - 1, (NSInteger)floor((p.x - 56) * frames / w)));
    NSInteger lane = firstTrack + (NSInteger)((y - 25) / 26);
    if (!action && event.type == NSEventTypeLeftMouseDown && y >= 25 && lane < (NSInteger)tracks.count && lane < firstTrack + 5) {
        NSInteger i = -1;
        for (NSDictionary *clip in doc[@"clips"]) {
            ++i;
            NSInteger from = [clip[@"at"] integerValue];
            if ([tracks[lane] isEqual:clip[@"track"] ?: @0] && at >= from && at < from + [clip[@"duration"] integerValue]) {
                selected = i;
                [picker selectItemAtIndex:i];
                [self inspect];
                break;
            }
        }
    }
    [self show:at];
}

- (void)mouseDown:(NSEvent *)event { [self point:event]; }
- (void)mouseDragged:(NSEvent *)event { [self point:event]; }
- (void)scrollWheel:(NSEvent *)event {
    firstTrack = MAX(0, MIN((NSInteger)tracks.count - 5, firstTrack + (event.scrollingDeltaY > 0 ? -1 : 1)));
    [self setNeedsDisplay:YES];
}
- (void)keyDown:(NSEvent *)event {
    switch (event.keyCode) {
        case 49: [self toggle:nil]; break;
        case 123: [self step:back]; break;
        case 124: [self step:forward]; break;
        case 115: [self pause]; [self show:0]; break;
        case 119: [self pause]; [self show:frames - 1]; break;
        default: [super keyDown:event];
    }
}

// Keep interactive work ahead of prefetches. At most one frame and one
// deferred edit can be in flight, irrespective of how quickly the user scrubs.
- (void)lock:(BOOL)locked {
    for (NSArray *group in controls) [(NSSlider *)group[2] setEnabled:!locked && [group[4] boolValue]];
    revert.enabled = !locked && undo.count > 0;
    picker.enabled = save.enabled = refresh.enabled = !locked;
}

- (void)queue:(NSDictionary *)request {
    [self pause];
    action = request;
    [self lock:YES];
    [self next];
}

- (void)change:(NSSlider *)slider {
    if (action) return;
    NSDictionary *clip = doc[@"clips"][selected];
    NSMutableDictionary *next = [doc mutableCopy];
    NSString *key = slider.identifier;
    NSArray *group = controls[slider.tag];
    BOOL whole = [group[3] boolValue];
    NSNumber *number = whole ? @(lround(slider.doubleValue)) : @(round(slider.doubleValue * 100) / 100);
    [group[1] setStringValue:[NSString stringWithFormat:whole ? @"%.0f" : @"%.2f", number.doubleValue]];
    NSDictionary *op;
    if ([@[@"stops", @"kelvin", @"saturation", @"contrast", @"opacity"] containsObject:key]) {
        NSDictionary *fields = @{key:number};
        if (![key isEqual:@"opacity"]) {
            NSMutableArray *effects = [clip[@"effects"] mutableCopy] ?: [NSMutableArray new];
            NSUInteger index = 0;
            while (index < effects.count && ![effects[index][@"type"] isEqual:@"grade"]) ++index;
            if (index == effects.count) [effects addObject:@{@"type":@"grade"}];
            NSMutableDictionary *grade = [effects[index] mutableCopy];
            grade[key] = number;
            effects[index] = grade;
            fields = @{@"effects":effects};
        }
        op = @{@"op":@"set", @"id":clip[@"id"], @"fields":fields};
        NSMutableDictionary *edited = [clip mutableCopy];
        [edited addEntriesFromDictionary:fields];
        NSMutableArray *clips = [doc[@"clips"] mutableCopy];
        clips[selected] = edited;
        next[@"clips"] = clips;
    } else {
        NSMutableDictionary *media = [doc[@"media"] mutableCopy];
        NSMutableDictionary *source = [media[clip[@"src"]] mutableCopy];
        source[key] = number;
        media[clip[@"src"]] = source;
        next[@"media"] = media;
        op = @{@"op":@"generate", @"id":clip[@"src"], @"source":source};
    }
    [self queue:@{@"ops":@[op], @"doc":next}];
}

- (void)undo:(id)sender {
    if (!action && undo.count) [self queue:undo.lastObject];
}

- (void)save:(id)sender {
    if (action) return;
    [self pause];
    NSSavePanel *panel = [NSSavePanel savePanel];
    panel.nameFieldStringValue = [file.lastPathComponent.stringByDeletingPathExtension stringByAppendingString:@" copy.json"];
    panel.directoryURL = [NSURL fileURLWithPath:file.stringByDeletingLastPathComponent];
    [panel beginSheetModalForWindow:self.window completionHandler:^(NSModalResponse result) {
        if (result == NSModalResponseOK) [self queue:@{@"save":panel.URL.path}];
    }];
}

- (void)refresh:(id)sender {
    if (busy) { [self queue:@{@"refresh":@YES}]; return; }
    [self pause];
    [cache removeAllObjects];
    [order removeAllObjects];
    stopped = NO;
    rendered = -1;
    [self next];
}

- (void)show:(NSInteger)frame {
    cursor = MAX(0, MIN(frames - 1, frame));
    NSImage *hit = cache[@(cursor)];
    if (hit) { image.image = hit; rendered = cursor; }
    clockLabel.stringValue = [NSString stringWithFormat:@"%@   f%ld", position(cursor, fps), cursor];
    cacheLabel.stringValue = [NSString stringWithFormat:@"%@    %.2f fps   ·   %lu cached", hit ? @"" : @"Rendering", fps, order.count];
    [self setNeedsDisplay:YES];
}

- (void)tick:(NSTimer *)sender {
    if (playing) {
        NSInteger frame = (origin + (NSInteger)((NSProcessInfo.processInfo.systemUptime - start) * fps)) % frames;
        if (frame != cursor) [self show:frame];
    }
    [self next];
}

// Only the serial renderer queue reads and writes these pipes. No Vela
// heap pointer crosses into a block or survives the call from the CLI.
- (NSDictionary *)exchange:(NSDictionary *)request {
    NSError *error = nil;
    NSMutableData *words = [[NSJSONSerialization dataWithJSONObject:request options:0 error:&error] mutableCopy];
    if (!words) return @{@"message":error.localizedDescription};
    [words appendBytes:"\n" length:1];
    if (!child.running) return @{@"message":@"The preview renderer stopped."};
    if (![input writeData:words error:&error]) return @{@"message":error.localizedDescription};
    NSMutableData *answer = [NSMutableData new];
    while (answer.length <= (64u << 20)) {
        char bytes[65536];
        ssize_t count = read(output.fileDescriptor, bytes, sizeof bytes);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) break;
        [answer appendBytes:bytes length:count];
        if (bytes[count - 1] == '\n') break;
    }
    id reply = [NSJSONSerialization JSONObjectWithData:answer options:0 error:&error];
    if (![reply isKindOfClass:NSDictionary.class]) return @{@"message":@"The preview renderer stopped."};
    return reply;
}

- (void)stop {
    ended = YES;
    [timer invalidate];
    if (NSApp.running) {
        [NSApp stop:nil];
        [NSApp postEvent:[NSEvent otherEventWithType:NSEventTypeApplicationDefined location:NSZeroPoint modifierFlags:0
                                           timestamp:0 windowNumber:0 context:nil subtype:0 data1:0 data2:0] atStart:NO];
    }
}

- (void)finishShot {
    [self.window displayIfNeeded];
    NSBitmapImageRep *rep = [self bitmapImageRepForCachingDisplayInRect:self.bounds];
    [self cacheDisplayInRect:self.bounds toBitmapImageRep:rep];
    NSData *png = [rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
    NSError *error = nil;
    if (![png writeToFile:shot options:NSDataWritingWithoutOverwriting error:&error])
        failure = error.localizedDescription ?: @"Could not save the window";
    [self stop];
}

- (void)accept:(NSDictionary *)reply frame:(NSInteger)frame operation:(NSDictionary *)op picture:(NSImage *)result {
    if (ended) return;
    busy = NO;
    if (op) action = nil;
    if (![reply[@"ok"] boolValue] || (!result && !op[@"save"])) {
        NSString *message = reply[@"message"] ?: @"Could not read the rendered frame.";
        status.stringValue = message;
        status.toolTip = message;
        status.textColor = ink(0xFFA991);
        if (!op) stopped = YES;
        [self pause];
        if (shot.length) { failure = message; [self stop]; }
    } else if (op[@"save"]) {
        status.stringValue = [@"Saved " stringByAppendingString:[op[@"save"] lastPathComponent]];
        status.textColor = ink(0x73D7C2);
    } else {
        if (op) {
            if (op[@"ops"]) {
                if (op[@"undo"]) [undo removeLastObject];
                else if (reply[@"undo"]) {
                    [undo addObject:@{@"ops":reply[@"undo"], @"doc":doc, @"undo":@YES}];
                    if (undo.count > 128) [undo removeObjectAtIndex:0];
                }
                doc = op[@"doc"];
            }
            [cache removeAllObjects];
            [order removeAllObjects];
            stopped = NO;
        }
        NSUInteger bytes = MAX(1, (NSUInteger)result.size.width * (NSUInteger)result.size.height * 4);
        capacity = MAX(1, MIN(240, (256u << 20) / bytes));
        while (order.count >= capacity) {
            [cache removeObjectForKey:order.firstObject];
            [order removeObjectAtIndex:0];
        }
        cache[@(frame)] = result;
        [order addObject:@(frame)];
        // Retain a useful last frame while a newer seek is being rendered.
        if (playing && !cache[@(cursor)]) { image.image = result; rendered = frame; }
        if (rendered < 0 || op || frame == cursor) {
            status.stringValue = [NSString stringWithFormat:@"%@   ·   %.1f ms per frame",
                                  undo.count ? @"Edited" : @"Original", [reply[@"elapsed_ms"] doubleValue]];
            status.textColor = ink(0xA8B4C1);
            status.toolTip = nil;
        }
        [self show:cursor];
    }
    if (op) { [self inspect]; [self lock:NO]; }
    if (shot.length && !ended) [self finishShot];
    else if (action || !cache[@(cursor)]) [self next];
}

- (void)next {
    if (ended || busy || (stopped && !action)) return;
    NSInteger frame = cursor;
    NSDictionary *op = action;
    if (!op && cache[@(frame)]) {
        // Keep a short runway ahead of the playhead, bounded by memory.
        NSUInteger limit = MIN(capacity, (NSUInteger)frames);
        for (NSUInteger i = 1; i < limit; ++i) {
            NSInteger target = (cursor + i) % frames;
            if (!cache[@(target)]) { frame = target; break; }
        }
        if (frame == cursor) return;
    }
    busy = YES;
    NSDictionary *req = op[@"save"] ? op : op[@"ops"] ? @{@"at":@(frame), @"ops":op[@"ops"]} : @{@"at":@(frame)};
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        @autoreleasepool {
            NSDictionary *reply = [self exchange:req];
            NSImage *result = picture(reply);
            dispatch_async(dispatch_get_main_queue(), ^{
                [self accept:reply frame:frame operation:op picture:result];
            });
        }
    });
}

- (void)close:(id)sender { [self.window performClose:nil]; }
- (void)windowWillClose:(NSNotification *)note { [self stop]; }

- (NSString *)runWithRevision:(NSString *)revision {
    NSArray *args = NSProcessInfo.processInfo.arguments;
    NSMutableArray *forwarded = [NSMutableArray new];
    for (NSUInteger i = 1; i < args.count; ++i) {
        NSString *word = args[i];
        if ([word isEqual:@"--window"]) continue;
        if ([@[@"--at", @"--base", @"--window-shot"] containsObject:word]) { ++i; continue; }
        if ([word hasPrefix:@"--at="] || [word hasPrefix:@"--base="] || [word hasPrefix:@"--window-shot="]) continue;
        [forwarded addObject:word];
        if ([word isEqual:@"--gpu"]) gpu = YES;
        if ([word isEqual:@"--engine=linear"] || ([word isEqual:@"--engine"] && i + 1 < args.count && [args[i+1] isEqual:@"linear"])) linear = YES;
    }
    [forwarded addObjectsFromArray:@[@"--base", revision]];
    child = [NSTask new];
    child.executableURL = [NSURL fileURLWithPath:args[0]];
    child.arguments = forwarded;
    NSPipe *send = [NSPipe pipe], *receive = [NSPipe pipe];
    child.standardInput = send;
    child.standardOutput = receive;
    input = send.fileHandleForWriting;
    output = receive.fileHandleForReading;
    fcntl(input.fileDescriptor, F_SETNOSIGPIPE, 1);
    NSError *error = nil;
    if (![child launchAndReturnError:&error]) return error.localizedDescription;

    if (gpu && !mac_device(NULL)) gpu = NO;
    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:shot.length ? NSApplicationActivationPolicyAccessory : NSApplicationActivationPolicyRegular];
    NSWindow *window = [[NSWindow alloc] initWithContentRect:self.frame
        styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskResizable | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable
        backing:NSBackingStoreBuffered defer:NO];
    window.appearance = [NSAppearance appearanceNamed:NSAppearanceNameDarkAqua];
    window.title = [@"Velashot   —   " stringByAppendingString:file.lastPathComponent];
    window.releasedWhenClosed = NO;
    window.contentMinSize = NSMakeSize(945, 700);
    window.contentView = self;
    window.delegate = self;
    [self prepare];
    [self lock:NO];
    NSMenu *bar = [NSMenu new], *menu = [NSMenu new];
    [bar addItemWithTitle:@"" action:nil keyEquivalent:@""].submenu = menu;
    [menu addItemWithTitle:@"Save Copy…" action:@selector(save:) keyEquivalent:@"s"].target = self;
    [menu addItemWithTitle:@"Undo" action:@selector(undo:) keyEquivalent:@"z"].target = self;
    [menu addItemWithTitle:@"Close" action:@selector(close:) keyEquivalent:@"w"].target = self;
    [menu addItemWithTitle:@"Quit Preview" action:@selector(close:) keyEquivalent:@"q"].target = self;
    NSApp.mainMenu = bar;
    [NSApp finishLaunching];
    [window center];
    [window makeFirstResponder:self];
    if (!shot.length) {
        [window makeKeyAndOrderFront:nil];
        [NSApp activate];
        timer = [NSTimer scheduledTimerWithTimeInterval:1.0 / 60 target:self selector:@selector(tick:) userInfo:nil repeats:YES];
    }
    [self next];
    [NSApp run];
    [window orderOut:nil];
    [input closeAndReturnError:nil];
    // EOF normally lets the renderer drop its private preview directory.
    CFTimeInterval until = NSProcessInfo.processInfo.systemUptime + 2;
    while (child.running && NSProcessInfo.processInfo.systemUptime < until) [NSThread sleepForTimeInterval:0.01];
    if (child.running) [child terminate];
    [output closeAndReturnError:nil];
    return failure;
}
@end

vx_result vx_ext_hostProjectWindow(const char *json, const char *path, const char *shot,
                                    const char *revision, uint64_t first, uint64_t frames, uint64_t rate) {
    @autoreleasepool {
        NSData *data = [NSData dataWithBytes:json length:strlen(json)];
        NSDictionary *doc = [NSJSONSerialization JSONObjectWithData:data options:0 error:NULL];
        if (![doc isKindOfClass:NSDictionary.class] || ![doc[@"clips"] isKindOfClass:NSArray.class] ||
            ![doc[@"clips"] count] || first >= frames) return vx_error("expected a project with clips");
        for (id clip in doc[@"clips"]) {
            if (![clip isKindOfClass:NSDictionary.class] || ![clip[@"id"] isKindOfClass:NSString.class] ||
                ![clip[@"src"] isKindOfClass:NSString.class]) return vx_error("invalid project clip");
        }
        VSProject *view = [[VSProject alloc] initWithFrame:NSMakeRect(0, 0, 1190, 780)];
        view->doc = doc;
        view->file = @(path);
        view->shot = @(shot);
        view->cursor = first;
        view->frames = frames;
        view->fps = mac_double(rate);
        NSString *issue = [view runWithRevision:@(revision)];
        return issue ? mac_fail(@"%@", issue) : mac_ok();
    }
}
