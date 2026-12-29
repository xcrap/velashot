// The preview window behind packages/preview: one picture, a transport bar, a
// panel with the film's parameters and the inspector, marks on the picture, and
// sound. It keeps no film logic. Vela pushes a state in, and pulls events out.
// Controls and marks follow bloodshot src/host/viewer/preview.blood,
// viewer_hud.blood and viewer_annotate.blood.
#import "mac.h"
@import AppKit;
@import AVFoundation;
#include <mach/mach_time.h>

// Matches preview.Event in packages/preview.
enum { NONE, CLOSE, KEY, SCRUB, BUTTON, KNOB, POINTER, SCROLL };
// Matches preview.Button.
enum { B_PLAY, B_LOOP, B_MUTE, B_PANEL, B_DRAW, B_RESET };
enum { S_FRAME, S_TOTAL, S_FPS, S_PLAYING, S_LOOP, S_MUTED, S_FIRST, S_STOP, S_DRAW, S_PANEL, S_GENERATION, S_KNOBS, S_SOUND, S_HEAD = 16 };
enum { QUEUE = 256, BAR = 56, PANEL = 264, KNOB_H = 46, NOTE_BYTES = 240 };
static const uint64_t BUDGET = 768ull << 20;

typedef struct { uint64_t kind, a, b; double x, y; } Event;

@interface VelashotPicture : NSObject {
@public
    CGImageRef image;
    uint64_t frame, bytes;
    bool final;
}
@end
@implementation VelashotPicture
- (void)dealloc { CGImageRelease(image); }
@end

@interface VelashotView : NSView <NSWindowDelegate>
@end

static NSWindow *window;
static VelashotView *view;
static NSSize extent;
static NSMutableDictionary<NSNumber *, VelashotPicture *> *shelf;
static uint64_t generation, shelved;
static VelashotPicture *shown;
static Event queue[QUEUE];
static unsigned head, tail;
static uint64_t *state, stateLen;
static NSArray<NSString *> *words;
static uint64_t *marks, marksLen;
static int held = NONE;
static uint64_t heldKnob;
// The note being typed, or nil, and the last finished one.
static NSMutableString *draft;
static NSString *finished;

static AVAudioEngine *engine;
static AVAudioPlayerNode *player;
static AVAudioPCMBuffer *sound;
static uint64_t playFrom, playTicks;
static bool sounding;

static void post(Event e) {
    // A burst of drags needs only its last position.
    if (head != tail) {
        Event *last = &queue[(tail + QUEUE - 1) % QUEUE];
        bool drag = (e.kind == SCRUB && e.b == 1) || e.kind == KNOB;
        if (drag && last->kind == e.kind && last->b == e.b && (e.kind != KNOB || last->a == e.a)) {
            *last = e;
            return;
        }
    }
    if ((tail + 1) % QUEUE == head) return;
    queue[tail] = e;
    tail = (tail + 1) % QUEUE;
}

static uint64_t word(int i) { return state && (uint64_t)i < stateLen ? state[i] : 0; }
static NSString *line(uint64_t i) { return i < words.count ? words[i] : @""; }

// ---- Geometry ----

static NSRect barRect(void) { return NSMakeRect(0, extent.height - BAR, extent.width, BAR); }
static NSRect panelRect(void) {
    CGFloat w = word(S_PANEL) ? PANEL : 0;
    return NSMakeRect(extent.width - w, 0, w, extent.height - BAR);
}
static NSRect pictureRect(void) {
    NSRect room = NSMakeRect(0, 0, extent.width - panelRect().size.width, extent.height - BAR);
    if (!shown) return room;
    CGFloat w = CGImageGetWidth(shown->image), h = CGImageGetHeight(shown->image);
    CGFloat k = MIN(room.size.width / w, room.size.height / h);
    return NSMakeRect(room.origin.x + (room.size.width - w * k) / 2, room.origin.y + (room.size.height - h * k) / 2, w * k, h * k);
}
static NSRect trackRect(void) { return NSMakeRect(250, extent.height - BAR / 2 - 14, MAX(extent.width - 250 - 214, 1), 28); }
static NSRect buttonRect(int b) {
    CGFloat y = extent.height - BAR / 2 - 15;
    if (b == B_PLAY) return NSMakeRect(14, y, 36, 30);
    if (b == B_RESET) return NSMakeRect(extent.width - 74, 12, 60, 22);
    const int place[] = {0, 0, 1, 3, 2};
    return NSMakeRect(extent.width - 198 + place[b] * 46, y, 42, 30);
}
static NSRect knobRect(uint64_t i) {
    NSRect p = panelRect();
    return NSMakeRect(p.origin.x + 16, 44 + (CGFloat)i * KNOB_H, p.size.width - 32, KNOB_H - 8);
}
static double knobWord(uint64_t i, int k) { return mac_double(word(S_HEAD + (int)i * 3 + k)); }

// ---- Drawing ----

static NSColor *gray(CGFloat white, CGFloat alpha) { return [NSColor colorWithSRGBRed:white green:white blue:white * 1.03 alpha:alpha]; }
static NSColor *red(void) { return [NSColor colorWithSRGBRed:0.863 green:0.149 blue:0.149 alpha:1]; }
static NSColor *coral(void) { return [NSColor colorWithSRGBRed:1 green:0.478 blue:0.271 alpha:0.95]; }

static void write_text(NSString *s, NSRect r, CGFloat size, NSColor *ink, NSTextAlignment align, bool strong) {
    NSMutableParagraphStyle *p = [NSMutableParagraphStyle new];
    p.alignment = align;
    p.lineBreakMode = NSLineBreakByTruncatingTail;
    NSFont *font = [NSFont monospacedDigitSystemFontOfSize:size weight:strong ? NSFontWeightSemibold : NSFontWeightRegular];
    NSDictionary *look = @{NSFontAttributeName: font, NSForegroundColorAttributeName: ink, NSParagraphStyleAttributeName: p};
    CGFloat h = ceil([s sizeWithAttributes:look].height);
    [s drawInRect:NSMakeRect(r.origin.x, r.origin.y + (r.size.height - h) / 2, r.size.width, h) withAttributes:look];
}

static void fill_round(NSRect r, CGFloat radius, NSColor *c) {
    [c setFill];
    [[NSBezierPath bezierPathWithRoundedRect:r xRadius:radius yRadius:radius] fill];
}

static void draw_button(int b, NSString *name, bool on) {
    NSRect r = buttonRect(b);
    fill_round(r, 7, on ? gray(1, 0.18) : gray(1, 0.06));
    write_text(name, r, 11, on ? gray(0.97, 1) : gray(0.64, 1), NSTextAlignmentCenter, on);
}

static void draw_play(void) {
    NSRect r = buttonRect(B_PLAY);
    fill_round(r, 7, gray(1, 0.1));
    CGFloat x = NSMidX(r), y = NSMidY(r);
    [gray(0.97, 1) setFill];
    if (word(S_PLAYING)) {
        NSRectFill(NSMakeRect(x - 5, y - 6, 3.5, 12));
        NSRectFill(NSMakeRect(x + 1.5, y - 6, 3.5, 12));
        return;
    }
    NSBezierPath *p = [NSBezierPath bezierPath];
    [p moveToPoint:NSMakePoint(x - 4, y - 6.5)];
    [p lineToPoint:NSMakePoint(x + 7, y)];
    [p lineToPoint:NSMakePoint(x - 4, y + 6.5)];
    [p closePath];
    [p fill];
}

static CGFloat along(NSRect track, uint64_t frame) {
    uint64_t last = MAX(word(S_TOTAL), 2ull) - 1;
    return track.origin.x + track.size.width * (CGFloat)MIN(frame, last) / (CGFloat)last;
}

static void draw_bar(void) {
    [[NSColor colorWithSRGBRed:0.071 green:0.078 blue:0.098 alpha:1] setFill];
    NSRectFill(barRect());
    draw_play();
    uint64_t frame = word(S_FRAME), fps = MAX(word(S_FPS), 1ull), ms = (frame * 1000 + fps / 2) / fps;
    NSString *time = [NSString stringWithFormat:@"%02llu:%02llu.%03llu", ms / 60000, ms / 1000 % 60, ms % 1000];
    write_text(time, NSMakeRect(62, extent.height - BAR, 92, BAR), 14, gray(0.97, 1), NSTextAlignmentLeft, true);
    NSString *count = [NSString stringWithFormat:@"f%llu / %llu", frame, word(S_TOTAL)];
    write_text(count, NSMakeRect(150, extent.height - BAR, 92, BAR), 11, gray(0.62, 1), NSTextAlignmentLeft, false);

    NSRect t = trackRect();
    CGFloat mid = NSMidY(t);
    fill_round(NSMakeRect(t.origin.x, mid - 2, t.size.width, 4), 2, gray(1, 0.13));
    // The part that --from and --to select, and the frames that are ready.
    CGFloat a = along(t, word(S_FIRST)), b = along(t, MAX(word(S_STOP), 1ull) - 1);
    fill_round(NSMakeRect(a, mid - 2, MAX(b - a, 1), 4), 2, gray(1, 0.13));
    CGFloat each = t.size.width / (CGFloat)MAX(word(S_TOTAL), 1ull);
    [gray(1, 0.42) setFill];
    for (NSNumber *n in shelf) NSRectFillUsingOperation(NSMakeRect(along(t, n.unsignedLongLongValue) - each / 2, mid - 2, MAX(each, 1), 4), NSCompositingOperationSourceOver);
    CGFloat x = along(t, frame);
    fill_round(NSMakeRect(x - 1.5, mid - 11, 3, 22), 1.5, red());

    draw_button(B_LOOP, @"Loop", word(S_LOOP));
    draw_button(B_MUTE, @"Sound", word(S_SOUND) && !word(S_MUTED));
    draw_button(B_DRAW, @"Draw", word(S_DRAW));
    draw_button(B_PANEL, @"Info", word(S_PANEL));
}

static void draw_panel(void) {
    if (!word(S_PANEL)) return;
    NSRect p = panelRect();
    [[NSColor colorWithSRGBRed:0.094 green:0.102 blue:0.125 alpha:1] setFill];
    NSRectFill(p);
    uint64_t knobs = word(S_KNOBS);
    CGFloat x = p.origin.x + 16, w = p.size.width - 32;
    write_text(knobs ? @"Parameters" : @"Inspector", NSMakeRect(x, 12, w, 22), 12, gray(0.97, 1), NSTextAlignmentLeft, true);
    if (knobs) {
        NSRect r = buttonRect(B_RESET);
        fill_round(r, 6, gray(1, 0.08));
        write_text(@"Reset", r, 11, gray(0.75, 1), NSTextAlignmentCenter, false);
    }
    [NSGraphicsContext saveGraphicsState];
    NSRectClip(p);
    for (uint64_t i = 0; i < knobs; i++) {
        NSRect r = knobRect(i);
        double v = knobWord(i, 0), low = knobWord(i, 1), high = knobWord(i, 2);
        write_text(line(2 + i), NSMakeRect(r.origin.x, r.origin.y, r.size.width - 70, 18), 11.5, gray(0.85, 1), NSTextAlignmentLeft, false);
        write_text([NSString stringWithFormat:@"%.5g", v], NSMakeRect(NSMaxX(r) - 70, r.origin.y, 70, 18), 11.5, gray(0.97, 1), NSTextAlignmentRight, true);
        double u = high > low ? (v - low) / (high - low) : 0;
        CGFloat y = r.origin.y + 26;
        fill_round(NSMakeRect(r.origin.x, y - 2, r.size.width, 4), 2, gray(1, 0.13));
        fill_round(NSMakeRect(r.origin.x, y - 2, r.size.width * u, 4), 2, red());
        fill_round(NSMakeRect(r.origin.x + r.size.width * u - 5, y - 5, 10, 10), 5, gray(0.97, 1));
    }
    CGFloat y = 44 + (CGFloat)knobs * KNOB_H + (knobs ? 14 : 0);
    if (knobs && words.count > 2 + knobs) {
        write_text(@"Inspector", NSMakeRect(x, y, w, 22), 12, gray(0.97, 1), NSTextAlignmentLeft, true);
        y += 28;
    }
    for (uint64_t i = 2 + knobs; i < words.count; i++, y += 18) {
        // A tab splits a name from its value.
        NSArray<NSString *> *two = [words[i] componentsSeparatedByString:@"\t"];
        write_text(two[0], NSMakeRect(x, y, w, 17), 11, gray(0.62, 1), NSTextAlignmentLeft, false);
        if (two.count > 1) write_text(two[1], NSMakeRect(x + 74, y, w - 74, 17), 11, gray(0.93, 1), NSTextAlignmentRight, false);
    }
    [NSGraphicsContext restoreGraphicsState];
}

static double mark(uint64_t i) { return i < marksLen ? mac_double(marks[i]) : 0; }

// `marks` holds a selection (1, u, v), then pins (count, u, v each), then
// strokes (count, then points and u, v each), all as doubles.
static void draw_marks(NSRect r) {
    uint64_t at = 3;
    NSBezierPath *p = [NSBezierPath bezierPath];
    if (mark(0)) {
        CGFloat x = r.origin.x + mark(1) * r.size.width, y = r.origin.y + mark(2) * r.size.height;
        [p appendBezierPathWithOvalInRect:NSMakeRect(x - 7, y - 7, 14, 14)];
        const int way[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
        for (int k = 0; k < 4; k++) {
            [p moveToPoint:NSMakePoint(x + way[k][0] * 4, y + way[k][1] * 4)];
            [p lineToPoint:NSMakePoint(x + way[k][0] * 12, y + way[k][1] * 12)];
        }
        p.lineWidth = 1.6;
        [[NSColor colorWithSRGBRed:0.353 green:0.784 blue:0.98 alpha:0.95] setStroke];
        [p stroke];
    }
    uint64_t pins = (uint64_t)mark(at), first = at + 1;
    at = first + pins * 2;
    for (uint64_t strokes = (uint64_t)mark(at++); strokes > 0 && at < marksLen; strokes--) {
        uint64_t n = (uint64_t)mark(at++);
        NSBezierPath *s = [NSBezierPath bezierPath];
        s.lineWidth = 3.2;
        s.lineCapStyle = NSLineCapStyleRound;
        s.lineJoinStyle = NSLineJoinStyleRound;
        for (uint64_t i = 0; i < n; i++, at += 2) {
            NSPoint to = NSMakePoint(r.origin.x + mark(at) * r.size.width, r.origin.y + mark(at + 1) * r.size.height);
            if (i) [s lineToPoint:to];
            else [s moveToPoint:to];
        }
        [coral() setStroke];
        if (n > 1) [s stroke];
    }
    for (uint64_t i = 0; i < pins; i++) {
        CGFloat x = r.origin.x + mark(first + i * 2) * r.size.width, y = r.origin.y + mark(first + 1 + i * 2) * r.size.height;
        NSRect dot = NSMakeRect(x - 10, y - 10, 20, 20);
        fill_round(dot, 10, coral());
        write_text([NSString stringWithFormat:@"%llu", i + 1], dot, 10, gray(1, 1), NSTextAlignmentCenter, true);
    }
}

static void draw_pill(NSString *s, NSPoint at, NSColor *ink) {
    if (!s.length) return;
    NSDictionary *look = @{NSFontAttributeName: [NSFont monospacedDigitSystemFontOfSize:11 weight:NSFontWeightRegular]};
    NSRect r = NSMakeRect(at.x, at.y, MIN([s sizeWithAttributes:look].width + 26, extent.width - 24), 26);
    fill_round(r, 13, [NSColor colorWithSRGBRed:0.071 green:0.078 blue:0.098 alpha:0.88]);
    write_text(s, NSInsetRect(r, 12, 0), 11, ink, NSTextAlignmentLeft, false);
}

static void draw_picture(NSRect r) {
    if (!shown) return;
    CGContextRef c = NSGraphicsContext.currentContext.CGContext;
    CGContextSaveGState(c);
    CGContextSetInterpolationQuality(c, kCGInterpolationHigh);
    // The view counts rows downwards and a CGImage draws upwards.
    CGContextTranslateCTM(c, r.origin.x, NSMaxY(r));
    CGContextScaleCTM(c, 1, -1);
    CGContextDrawImage(c, CGRectMake(0, 0, r.size.width, r.size.height), shown->image);
    CGContextRestoreGState(c);
}

static void draw_all(void) {
    [[NSColor colorWithSRGBRed:0.035 green:0.039 blue:0.051 alpha:1] setFill];
    NSRectFill(NSMakeRect(0, 0, extent.width, extent.height));
    NSRect r = pictureRect();
    draw_picture(r);
    if (!shown) write_text(@"Rendering", r, 13, gray(0.5, 1), NSTextAlignmentCenter, false);
    else draw_marks(r);
    draw_pill(line(1), NSMakePoint(12, 12), word(S_DRAW) ? coral() : gray(0.93, 1));
    if (draft) draw_pill([NSString stringWithFormat:@"Note: %@_  (Return saves, Esc cancels)", draft], NSMakePoint(12, 44), gray(0.97, 1));
    draw_panel();
    draw_bar();
}

// A press (0), drag (1) or release (2) at a point of the content area.
static void press(NSPoint p, uint64_t phase, uint64_t mods) {
    if (phase == 0) {
        held = NONE;
        for (int b = B_PLAY; b <= B_RESET; b++) {
            if (b == B_RESET && !(word(S_PANEL) && word(S_KNOBS))) continue;
            if (NSPointInRect(p, buttonRect(b))) {
                post((Event){BUTTON, (uint64_t)b, 0, 0, 0});
                return;
            }
        }
        if (NSPointInRect(p, NSInsetRect(trackRect(), -8, 0))) held = SCRUB;
        else if (NSPointInRect(p, panelRect())) {
            for (uint64_t i = 0; i < word(S_KNOBS); i++)
                if (NSPointInRect(p, knobRect(i))) {
                    held = KNOB;
                    heldKnob = i;
                }
        } else if (shown && NSPointInRect(p, pictureRect())) held = POINTER;
    }
    if (held == SCRUB) {
        NSRect t = trackRect();
        double u = MIN(MAX((p.x - t.origin.x) / t.size.width, 0), 1);
        uint64_t last = MAX(word(S_TOTAL), 1ull) - 1;
        post((Event){SCRUB, (uint64_t)(u * (double)last + 0.5), phase, 0, 0});
    }
    if (held == KNOB) {
        NSRect r = knobRect(heldKnob);
        double u = MIN(MAX((p.x - r.origin.x) / r.size.width, 0), 1), low = knobWord(heldKnob, 1), high = knobWord(heldKnob, 2);
        post((Event){KNOB, heldKnob, 0, low + (high - low) * u, 0});
    }
    if (held == POINTER) {
        NSRect r = pictureRect();
        post((Event){POINTER, phase, mods, (p.x - r.origin.x) / r.size.width, (p.y - r.origin.y) / r.size.height});
    }
    if (phase == 2) held = NONE;
}
// One typed character. While a note is typed only Return and Escape go to Vela.
static void type(uint32_t c, uint64_t mods) {
    if (draft && c != 13 && c != 3 && c != 27) {
        if (c == 127 || c == 8) {
            if (draft.length) [draft deleteCharactersInRange:[draft rangeOfComposedCharacterSequenceAtIndex:draft.length - 1]];
        } else if (c >= 32 && (c < 0xF700 || c > 0xF8FF)) {
            uint32_t one = CFSwapInt32HostToLittle(c);
            NSString *add = [[NSString alloc] initWithBytes:&one length:4 encoding:NSUTF32LittleEndianStringEncoding];
            if (add && [draft lengthOfBytesUsingEncoding:NSUTF8StringEncoding] + [add lengthOfBytesUsingEncoding:NSUTF8StringEncoding] <= NOTE_BYTES) [draft appendString:add];
        }
        [view setNeedsDisplay:YES];
        return;
    }
    if (draft) {
        finished = [draft stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
        draft = nil;
        [view setNeedsDisplay:YES];
    }
    post((Event){KEY, c == 3 ? 13 : c, mods, 0, 0});
}

static uint64_t modifiers(NSEvent *e) {
    NSEventModifierFlags f = e.modifierFlags;
    return (f & NSEventModifierFlagCommand ? 1 : 0) | (f & NSEventModifierFlagShift ? 2 : 0) | (f & NSEventModifierFlagOption ? 4 : 0) | (f & NSEventModifierFlagControl ? 8 : 0);
}

@implementation VelashotView
- (BOOL)isFlipped { return YES; }
- (BOOL)isOpaque { return YES; }
- (BOOL)acceptsFirstResponder { return YES; }
- (BOOL)acceptsFirstMouse:(NSEvent *)e { (void)e; return YES; }
- (void)drawRect:(NSRect)dirty {
    (void)dirty;
    extent = self.bounds.size;
    draw_all();
}
- (void)press:(NSEvent *)e phase:(uint64_t)phase {
    extent = self.bounds.size;
    press([self convertPoint:e.locationInWindow fromView:nil], phase, modifiers(e));
}
- (void)mouseDown:(NSEvent *)e { [self press:e phase:0]; }
- (void)mouseDragged:(NSEvent *)e { [self press:e phase:1]; }
- (void)mouseUp:(NSEvent *)e { [self press:e phase:2]; }
- (void)scrollWheel:(NSEvent *)e { post((Event){SCROLL, 0, modifiers(e), e.scrollingDeltaX, e.scrollingDeltaY * (e.hasPreciseScrollingDeltas ? 1 : 10)}); }
- (void)keyDown:(NSEvent *)e {
    NSString *s = e.characters;
    for (NSUInteger i = 0; i < s.length; i++) {
        uint32_t c = [s characterAtIndex:i];
        // Pairs outside the basic plane arrive as two halves.
        if (c >= 0xD800 && c < 0xDC00 && i + 1 < s.length) c = 0x10000 + ((c - 0xD800) << 10) + ([s characterAtIndex:++i] - 0xDC00);
        type(c, modifiers(e));
    }
}
- (BOOL)windowShouldClose:(NSWindow *)w {
    (void)w;
    post((Event){CLOSE, 0, 0, 0, 0});
    return NO;
}
- (void)leave:(id)sender { (void)sender; post((Event){CLOSE, 0, 0, 0, 0}); }
@end

// ---- Calls from Vela ----

// Open the window with a content area of `width` by `height` points. With
// `mode` 0 nothing reaches the screen, 1 opens and activates it, and 2 opens it
// behind the front app without taking the focus.
vx_result vx_ext_hostViewOpen(const char *title, uint64_t width, uint64_t height, uint64_t mode) {
    @autoreleasepool {
        extent = NSMakeSize(width, height + BAR);
        shelf = [NSMutableDictionary new];
        if (!mode) return mac_ok();
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:mode == 1 ? NSApplicationActivationPolicyRegular : NSApplicationActivationPolicyAccessory];
        NSScreen *screen = NSScreen.mainScreen;
        if (!screen) return mac_fail(@"this session has no screen for a window");
        CGFloat k = MIN(1, MIN(screen.visibleFrame.size.width * 0.95 / extent.width, screen.visibleFrame.size.height * 0.9 / extent.height));
        NSRect frame = NSMakeRect(0, 0, floor(extent.width * k), floor(extent.height * k));
        window = [[NSWindow alloc] initWithContentRect:frame styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable backing:NSBackingStoreBuffered defer:NO];
        window.releasedWhenClosed = NO;
        window.title = @(title);
        window.appearance = [NSAppearance appearanceNamed:NSAppearanceNameDarkAqua];
        window.colorSpace = NSColorSpace.sRGBColorSpace;
        window.contentMinSize = NSMakeSize(640, 300);
        view = [[VelashotView alloc] initWithFrame:frame];
        window.contentView = view;
        window.delegate = view;
        NSMenu *bar = [NSMenu new], *own = [NSMenu new];
        NSMenuItem *item = [bar addItemWithTitle:@"" action:nil keyEquivalent:@""];
        item.submenu = own;
        NSMenuItem *quit = [own addItemWithTitle:@"Quit Preview" action:@selector(leave:) keyEquivalent:@"q"];
        quit.target = view;
        NSMenuItem *shut = [own addItemWithTitle:@"Close" action:@selector(leave:) keyEquivalent:@"w"];
        shut.target = view;
        NSApp.mainMenu = bar;
        [NSApp finishLaunching];
        [window center];
        [window makeFirstResponder:view];
        if (mode == 1) {
            [window makeKeyAndOrderFront:nil];
            [NSApp activate];
        } else [window orderBack:nil];
        return mac_ok();
    }
}

void vx_ext_hostViewClose(void) {
    @autoreleasepool {
        [player stop];
        [engine stop];
        [window orderOut:nil];
        [window close];
        window = nil;
        view = nil;
        engine = nil;
        player = nil;
    }
}

// Wait up to `ms` for an event and copy it to `out`: a, b, then x and y as
// doubles. Gives its kind, or 0.
uint64_t vx_ext_hostViewPoll(uint64_t ms, uint64_t *out, uint64_t len) {
    @autoreleasepool {
        NSDate *until = [NSDate dateWithTimeIntervalSinceNow:head == tail ? (double)ms / 1000 : 0];
        if (window) {
            for (NSEvent *e; (e = [NSApp nextEventMatchingMask:NSEventMaskAny untilDate:until inMode:NSDefaultRunLoopMode dequeue:YES]);) {
                [NSApp sendEvent:e];
                until = NSDate.distantPast;
            }
            [NSApp updateWindows];
        } else if (head == tail && ms) [NSThread sleepUntilDate:until];
        if (head == tail || len < 4) return NONE;
        Event e = queue[head];
        head = (head + 1) % QUEUE;
        out[0] = e.a;
        out[1] = e.b;
        out[2] = mac_bits(e.x);
        out[3] = mac_bits(e.y);
        return e.kind;
    }
}

// Press, drag or release at a point of the content area, for tests.
void vx_ext_hostViewTouch(uint64_t x, uint64_t y, uint64_t phase) {
    @autoreleasepool {
        press(NSMakePoint(x, y), phase, 0);
    }
}

// The same for a key, with modifiers as in the events.
void vx_ext_hostViewKey(uint64_t c, uint64_t mods) {
    @autoreleasepool {
        type((uint32_t)c, mods);
    }
}

// Start typing a note. Return or Escape ends it and arrives as a key, and
// hostViewNote then gives the text.
void vx_ext_hostViewType(const char *text) {
    @autoreleasepool {
        draft = [@(text) mutableCopy];
        [view setNeedsDisplay:YES];
    }
}

vx_buffer vx_ext_hostViewNote(void) {
    @autoreleasepool {
        NSData *all = [finished dataUsingEncoding:NSUTF8StringEncoding];
        uint8_t *copy = calloc(all.length + 1, 1);
        if (!copy) abort();
        memcpy(copy, all.bytes, all.length);
        return (vx_buffer){copy, all.length};
    }
}

static void keep(uint64_t **to, uint64_t *size, const uint64_t *from, uint64_t n) {
    uint64_t *copy = malloc(MAX(n, 1ull) * 8);
    if (!copy) abort();
    memcpy(copy, from, n * 8);
    free(*to);
    *to = copy;
    *size = n;
}

static uint64_t distance(uint64_t frame) {
    // Frames ahead of the playhead stay longer than those behind it.
    uint64_t now = word(S_FRAME);
    return frame >= now ? frame - now : (now - frame) * 4;
}

// State of the controls and the texts beside them, one per line: title, status,
// parameter names, then the inspector.
void vx_ext_hostViewState(const uint64_t *s, uint64_t n, const char *text) {
    @autoreleasepool {
        keep(&state, &stateLen, s, n);
        words = [@(text) componentsSeparatedByString:@"\n"];
        if (word(S_GENERATION) != generation) {
            generation = word(S_GENERATION);
            [shelf removeAllObjects];
            shelved = 0;
        }
        // Without this frame the nearest one just before it stands in, and
        // without that the last picture stays.
        for (uint64_t k = 0; k < 12 && k <= word(S_FRAME); k++) {
            VelashotPicture *p = shelf[@(word(S_FRAME) - k)];
            if (!p) continue;
            shown = p;
            break;
        }
        [view setNeedsDisplay:YES];
    }
}

void vx_ext_hostViewMarks(const uint64_t *m, uint64_t n) {
    keep(&marks, &marksLen, m, n);
    [view setNeedsDisplay:YES];
}

// Keep a picture from a worker: 8 words (kind, generation, frame, width, height,
// final), then BGRA bytes. Zero for a picture of an older generation.
uint64_t vx_ext_hostViewPicture(const uint8_t *data, uint64_t len) {
    @autoreleasepool {
        uint64_t h[8];
        if (len < sizeof h) return 0;
        memcpy(h, data, sizeof h);
        uint64_t size = h[3] * h[4] * 4;
        if (h[1] != generation || !h[3] || !h[4] || h[3] > 16384 || h[4] > 16384 || len != sizeof h + size) return 0;
        VelashotPicture *old = shelf[@(h[2])];
        if (old && old->final && !h[5]) return 1;
        NSData *bytes = [NSData dataWithBytes:data + sizeof h length:size];
        CGDataProviderRef from = CGDataProviderCreateWithCFData((__bridge CFDataRef)bytes);
        CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        VelashotPicture *p = [VelashotPicture new];
        p->image = CGImageCreate(h[3], h[4], 8, 32, h[3] * 4, space, kCGBitmapByteOrder32Little | (CGBitmapInfo)kCGImageAlphaNoneSkipFirst, from, NULL, true, kCGRenderingIntentDefault);
        CGColorSpaceRelease(space);
        CGDataProviderRelease(from);
        if (!p->image) return 0;
        p->frame = h[2];
        p->bytes = size;
        p->final = h[5];
        shelved += size - (old ? old->bytes : 0);
        shelf[@(h[2])] = p;
        while (shelved > BUDGET && shelf.count > 1) {
            NSNumber *worst = nil;
            for (NSNumber *n in shelf)
                if (!worst || distance(n.unsignedLongLongValue) > distance(worst.unsignedLongLongValue)) worst = n;
            shelved -= shelf[worst]->bytes;
            [shelf removeObjectForKey:worst];
        }
        if (h[2] == word(S_FRAME) || !shown) shown = p;
        [view setNeedsDisplay:YES];
        return 1;
    }
}

// 0 for a frame that is missing, 1 for a draft, 2 for a final picture.
uint64_t vx_ext_hostViewHas(uint64_t frame) {
    VelashotPicture *p = shelf[@(frame)];
    return p ? p->final ? 2 : 1 : 0;
}

// The displayed color at u, v as 0xRRGGBB.
uint64_t vx_ext_hostViewColor(uint64_t u, uint64_t v) {
    @autoreleasepool {
        if (!shown) return 0;
        size_t w = CGImageGetWidth(shown->image), h = CGImageGetHeight(shown->image);
        size_t x = MIN((size_t)(MIN(MAX(mac_double(u), 0), 1) * (double)w), w - 1), y = MIN((size_t)(MIN(MAX(mac_double(v), 0), 1) * (double)h), h - 1);
        CFDataRef all = CGDataProviderCopyData(CGImageGetDataProvider(shown->image));
        const uint8_t *p = CFDataGetBytePtr(all) + (y * w + x) * 4;
        uint64_t c = (uint64_t)p[2] << 16 | (uint64_t)p[1] << 8 | p[0];
        CFRelease(all);
        return c;
    }
}

// Write a PNG: 0 the window at two pixels per point, 1 the picture with its
// marks, 2 the picture alone.
vx_result vx_ext_hostViewSave(const char *path, uint64_t what) {
    @autoreleasepool {
        if (what && !shown) return mac_fail(@"there is no picture yet");
        NSSize size = extent;
        CGFloat scale = 2;
        if (what) {
            size = NSMakeSize(CGImageGetWidth(shown->image), CGImageGetHeight(shown->image));
            scale = 1;
        }
        CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGContextRef c = CGBitmapContextCreate(NULL, (size_t)(size.width * scale), (size_t)(size.height * scale), 8, 0, space, kCGBitmapByteOrder32Little | (CGBitmapInfo)kCGImageAlphaNoneSkipFirst);
        CGColorSpaceRelease(space);
        if (!c) return mac_fail(@"no memory for the picture");
        CGContextTranslateCTM(c, 0, size.height * scale);
        CGContextScaleCTM(c, scale, -scale);
        [NSGraphicsContext saveGraphicsState];
        NSGraphicsContext.currentContext = [NSGraphicsContext graphicsContextWithCGContext:c flipped:YES];
        if (what) {
            draw_picture(NSMakeRect(0, 0, size.width, size.height));
            if (what == 1) draw_marks(NSMakeRect(0, 0, size.width, size.height));
        } else draw_all();
        [NSGraphicsContext restoreGraphicsState];
        CGImageRef image = CGBitmapContextCreateImage(c);
        CGContextRelease(c);
        NSBitmapImageRep *rep = [[NSBitmapImageRep alloc] initWithCGImage:image];
        CGImageRelease(image);
        NSData *png = [rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
        NSError *error = nil;
        if (![png writeToFile:@(path) options:NSDataWritingAtomic error:&error]) return mac_fail(@"%@", mac_reason(error));
        return mac_ok();
    }
}

// ---- Sound ----

// Take a Track after 8 words of a worker's message. No frames mean silence.
vx_result vx_ext_hostViewSound(const uint8_t *data, uint64_t len) {
    @autoreleasepool {
        sound = nil;
        if (len < 128) return mac_ok();
        uint64_t t[8];
        memcpy(t, data + 64, sizeof t);
        if (!t[0]) return mac_ok();
        if (t[1] < 8000 || t[1] > 192000 || t[0] > UINT32_MAX || (len - 128) / 16 < t[0]) return mac_fail(@"the sound track is malformed");
        AVAudioFormat *form = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:(double)t[1] channels:2];
        AVAudioPCMBuffer *b = [[AVAudioPCMBuffer alloc] initWithPCMFormat:form frameCapacity:(AVAudioFrameCount)t[0]];
        if (!b) return mac_fail(@"no memory for the sound");
        b.frameLength = (AVAudioFrameCount)t[0];
        const uint8_t *from = data + 128;
        for (uint64_t i = 0; i < t[0] * 2; i++) {
            double x;
            memcpy(&x, from + i * 8, 8);
            b.floatChannelData[i & 1][i / 2] = (float)x;
        }
        sound = b;
        return mac_ok();
    }
}

static uint64_t nanoseconds(uint64_t ticks) {
    static mach_timebase_info_data_t base;
    if (!base.denom) mach_timebase_info(&base);
    return ticks * base.numer / base.denom;
}

// Run the clock from a time of the film, with sound when `loud` is set and
// there is any. Without a working sound device the clock runs all the same.
vx_result vx_ext_hostViewPlay(uint64_t from, uint64_t loud) {
    @autoreleasepool {
        [player stop];
        sounding = false;
        playFrom = from;
        playTicks = mach_absolute_time();
        if (!loud || !sound) return mac_ok();
        double rate = sound.format.sampleRate;
        uint64_t skip = (uint64_t)((double)from / 1e9 * rate);
        if (skip >= sound.frameLength) return mac_ok();
        NSError *error = nil;
        if (!engine) {
            engine = [AVAudioEngine new];
            player = [AVAudioPlayerNode new];
            [engine attachNode:player];
        }
        if (!engine.isRunning) {
            [engine connect:player to:engine.mainMixerNode format:sound.format];
            if (![engine startAndReturnError:&error]) return mac_fail(@"no sound: %@", mac_reason(error));
        }
        AVAudioFrameCount n = sound.frameLength - (AVAudioFrameCount)skip;
        AVAudioPCMBuffer *rest = [[AVAudioPCMBuffer alloc] initWithPCMFormat:sound.format frameCapacity:n];
        rest.frameLength = n;
        for (int c = 0; c < 2; c++) memcpy(rest.floatChannelData[c], sound.floatChannelData[c] + skip, n * sizeof(float));
        [player scheduleBuffer:rest completionHandler:nil];
        [player play];
        sounding = true;
        return mac_ok();
    }
}

void vx_ext_hostViewPause(void) {
    [player stop];
    sounding = false;
}

// The time of the film that is seen and heard now, in nanoseconds.
uint64_t vx_ext_hostViewClock(void) {
    @autoreleasepool {
        if (sounding) {
            AVAudioTime *now = player.lastRenderTime;
            AVAudioTime *mine = now.sampleTimeValid ? [player playerTimeForNodeTime:now] : nil;
            if (!mine) return playFrom;
            double t = (double)mine.sampleTime / mine.sampleRate - engine.outputNode.presentationLatency;
            return playFrom + (uint64_t)(MAX(t, 0) * 1e9);
        }
        return playFrom + nanoseconds(mach_absolute_time() - playTicks);
    }
}
