// The preview window behind packages/preview: one picture or two to compare, a
// transport bar, a panel with the film's parameters and the inspector, a library
// for the viewer, marks on the picture, and sound. It keeps no film logic. Vela
// pushes a state in, and pulls events out. Controls and marks follow bloodshot
// src/host/viewer: preview.blood, viewer_hud.blood, viewer_annotate.blood,
// viewer_app_ui.blood and src/mac/viewer_mouse_mac.m.
#import "mac.h"
@import AppKit;
@import AVFoundation;
#include <mach/mach_time.h>

// Matches preview.Event in packages/preview.
enum { NONE, CLOSE, KEY, SCRUB, BUTTON, KNOB, POINTER, SCROLL, SPLIT, ROW, SEARCH, TEXT };
// Matches preview.Button.
enum { B_PLAY, B_LOOP, B_MUTE, B_PANEL, B_DRAW, B_RESET };
enum { S_FRAME, S_TOTAL, S_FPS, S_PLAYING, S_LOOP, S_MUTED, S_FIRST, S_STOP, S_DRAW, S_PANEL, S_GENERATION, S_KNOBS, S_SOUND, S_BEATS, S_LAYOUT, S_SPLIT, S_HEAD = 16 };
// Bits of S_LAYOUT: 0 one picture, 1 split or 2 side by side, then the rest.
enum { L_PANES = 3, L_BLIND = 4, L_LIBRARY = 8, L_OTHER = 16, L_IDLE = 32 };
// Extra modifiers of the pointer, next to those of the keys.
enum { M_RIGHT = 16, M_MIDDLE = 32, M_OTHER = 64 };
enum { QUEUE = 256, BAR = 56, PANEL = 264, LIBRARY = 232, ROW_H = 40, ROWS_Y = 52, KNOB_H = 46, NOTE_BYTES = 240, ANSWER = 32 };
static const uint64_t BUDGET = 768ull << 20;

typedef struct { uint64_t kind, a, b; double x, y; } Event;

@interface VelashotPicture : NSObject {
@public
    CGImageRef image;
    uint64_t frame, bytes, generation, quality;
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
static NSMutableDictionary<NSNumber *, VelashotPicture *> *shelf, *others;
static uint64_t generation, shelved;
static VelashotPicture *shown, *beside;
// The names of both pictures, and the rows of the library: kind, title, detail.
static NSArray<NSString *> *sides, *rows;
static uint64_t chosenRow, firstRow;
static NSMutableString *query;
static bool searching;
static uint64_t buttonHeld;
static Event queue[QUEUE];
static unsigned head, tail;
static uint64_t *state, stateLen;
static NSArray<NSString *> *words;
static uint64_t *marks, marksLen;
static int held = NONE;
static uint64_t heldKnob;
static bool heldBeside;
// The note being typed, or nil, and the last finished one.
static NSMutableString *draft;
static NSString *finished;

// How the panel shows a row of the parameters. filmparams.labels writes the texts:
// a name, then fields that each start with a tab.
enum { R_HIDDEN, R_PLAIN, R_SWITCH, R_CHOICE, R_TEXT, R_PART };
enum { ROWS_TOP = 44, LINE_H = 22, SWITCH_H = 34, GROUP_GAP = 8 };
@interface VelashotRow : NSObject {
@public
    int kind;
    bool whole, tint;
    CGFloat top, height;    // Before scrolling.
    uint64_t bytes;         // Where the bytes of a text stand, in rows from this one.
    NSString *name, *caption;
    NSMutableArray<NSString *> *choices;
}
@end
@implementation VelashotRow
@end
static NSArray<VelashotRow *> *plan;
static CGFloat planEnd, panelScroll;
// The text of a parameter being typed, or nil, its row and the last finished one.
static NSMutableString *entry;
static uint64_t entryRow;
static NSString *entered;
static bool entryShort;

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
        drag = drag || e.kind == SPLIT;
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
static NSRect libraryRect(void) { return NSMakeRect(0, 0, word(S_LAYOUT) & L_LIBRARY ? LIBRARY : 0, extent.height - BAR); }
static uint64_t panes(void) { return word(S_LAYOUT) & L_OTHER ? word(S_LAYOUT) & L_PANES : 0; }
static NSRect fit(NSRect room, VelashotPicture *p) {
    if (!p) return room;
    CGFloat w = CGImageGetWidth(p->image), h = CGImageGetHeight(p->image);
    CGFloat k = MIN(room.size.width / w, room.size.height / h);
    return NSMakeRect(room.origin.x + (room.size.width - w * k) / 2, room.origin.y + (room.size.height - h * k) / 2, w * k, h * k);
}
static NSRect stageRect(void) {
    CGFloat left = libraryRect().size.width;
    return NSMakeRect(left, 0, extent.width - left - panelRect().size.width, extent.height - BAR);
}
// The film's picture, and the one it is compared with.
static NSRect pictureRect(void) {
    NSRect room = stageRect();
    if (panes() == 2) room.size.width = floor((room.size.width - 8) / 2);
    return fit(room, shown);
}
static NSRect besideRect(void) {
    NSRect room = stageRect();
    if (panes() == 2) {
        CGFloat half = floor((room.size.width - 8) / 2);
        room.origin.x += half + 8;
        room.size.width = half;
    }
    return fit(room, beside);
}
static CGFloat splitX(void) {
    NSRect r = pictureRect();
    return r.origin.x + r.size.width * MIN(MAX(mac_double(word(S_SPLIT)), 0), 1);
}
static NSRect searchRect(void) { return NSMakeRect(12, 14, LIBRARY - 24, 26); }
static uint64_t rowsVisible(void) { return (uint64_t)MAX((extent.height - BAR - ROWS_Y) / ROW_H, 1); }
static NSRect rowRect(uint64_t i) { return NSMakeRect(8, ROWS_Y + (CGFloat)(i - firstRow) * ROW_H, LIBRARY - 16, ROW_H - 2); }
static NSRect trackRect(void) { return NSMakeRect(250, extent.height - BAR / 2 - 14, MAX(extent.width - 250 - 214, 1), 28); }
static NSRect buttonRect(int b) {
    CGFloat y = extent.height - BAR / 2 - 15;
    if (b == B_PLAY) return NSMakeRect(14, y, 36, 30);
    if (b == B_RESET) return NSMakeRect(extent.width - 74, 12, 60, 22);
    const int place[] = {0, 0, 1, 3, 2};
    return NSMakeRect(extent.width - 198 + place[b] * 46, y, 42, 30);
}
static double knobWord(uint64_t i, int k) { return mac_double(word(S_HEAD + (int)i * 3 + k)); }

// Lay the rows of the panel out again after their texts changed.
static void arrange(void) {
    uint64_t n = word(S_KNOBS);
    NSMutableArray<VelashotRow *> *all = [NSMutableArray new];
    CGFloat y = ROWS_TOP;
    bool parts = false;
    for (uint64_t i = 0; i < n; i++) {
        VelashotRow *r = [VelashotRow new];
        NSArray<NSString *> *f = [line(2 + i) componentsSeparatedByString:@"\t"];
        r->name = f[0];
        r->kind = f.count == 1 && !f[0].length ? R_HIDDEN : R_PLAIN;
        for (NSUInteger k = 1; k < f.count; k++) {
            NSString *w = f[k];
            unichar c = w.length ? [w characterAtIndex:0] : 0;
            NSString *rest = w.length ? [w substringFromIndex:1] : @"";
            if (c == '#') r->whole = true;
            else if (c == '?') r->kind = R_SWITCH;
            else if (c == '%') r->tint = true;
            else if (c == '>') {
                r->kind = R_PART;
                r->caption = rest;
            } else if (c == '"') {
                r->kind = R_TEXT;
                r->bytes = (uint64_t)MAX(rest.longLongValue, 0);
            } else if (c == '=') {
                r->kind = R_CHOICE;
                if (!r->choices) r->choices = [NSMutableArray new];
                [r->choices addObject:rest];
            }
        }
        if (parts && r->kind != R_HIDDEN && !(r->kind == R_PART && !r->name.length)) {
            y += GROUP_GAP;
            parts = false;
        }
        r->top = y;
        if (r->kind == R_HIDDEN) r->height = 0;
        else if (r->kind == R_PART) {
            r->height = r->name.length ? LINE_H * 2 : LINE_H;
            parts = true;
        } else r->height = r->kind == R_SWITCH ? SWITCH_H : KNOB_H;
        y += r->height;
        [all addObject:r];
    }
    plan = all;
    planEnd = y + (parts ? GROUP_GAP : 0);
}

static VelashotRow *rowAt(uint64_t i) { return i < plan.count ? plan[i] : nil; }
// Where a row can be pressed.
static NSRect knobRect(uint64_t i) {
    NSRect p = panelRect();
    VelashotRow *r = rowAt(i);
    if (!r || r->kind == R_HIDDEN) return NSZeroRect;
    if (r->kind == R_PART) return NSMakeRect(p.origin.x + 16, r->top + r->height - LINE_H - panelScroll, p.size.width - 32, LINE_H);
    return NSMakeRect(p.origin.x + 16, r->top - panelScroll, p.size.width - 32, r->height - 8);
}
// The way of the handle of a slider.
static NSRect slideRect(uint64_t i) {
    NSRect r = knobRect(i);
    if (rowAt(i)->kind != R_PART) return r;
    return NSMakeRect(r.origin.x + 48, r.origin.y, r.size.width - 48 - 56, r.size.height);
}
static bool segmented(VelashotRow *r) { return r->kind == R_CHOICE && r->choices.count > 1 && r->choices.count <= 4; }
static NSRect choiceRect(uint64_t i, uint64_t k) {
    NSRect r = knobRect(i);
    CGFloat w = r.size.width / (CGFloat)rowAt(i)->choices.count;
    return NSMakeRect(r.origin.x + w * (CGFloat)k, r.origin.y + 18, w, 20);
}
static NSRect entryRect(uint64_t i) {
    NSRect r = knobRect(i);
    return NSMakeRect(r.origin.x, r.origin.y + 18, r.size.width, 22);
}
// The text of a row as its words hold it.
static NSString *textOf(uint64_t i) {
    VelashotRow *r = rowAt(i);
    uint64_t n = (uint64_t)MIN(MAX(knobWord(i, 0), 0), 65536);
    NSMutableData *all = [NSMutableData dataWithLength:n];
    for (uint64_t k = 0; k < n; k++) ((uint8_t *)all.mutableBytes)[k] = (uint8_t)(word(S_HEAD + (int)(i + r->bytes + k / 8) * 3) >> (k % 8 * 8));
    return [[NSString alloc] initWithData:all encoding:NSUTF8StringEncoding] ?: @"";
}
static uint64_t bytesOf(NSString *s) { return [s lengthOfBytesUsingEncoding:NSUTF8StringEncoding]; }
// How far the panel can scroll, with the lines of the inspector below the parameters.
static CGFloat panelRoom(void) {
    uint64_t knobs = word(S_KNOBS), more = 2 + knobs + word(S_BEATS);
    CGFloat end = planEnd;
    if (words.count > more) end += (knobs ? 14 + 28 : 0) + (CGFloat)(words.count - more) * 18;
    return MAX(end + 12 - (extent.height - BAR), 0);
}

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
    if (word(S_TOTAL) > 1) for (NSNumber *n in shelf) NSRectFillUsingOperation(NSMakeRect(along(t, n.unsignedLongLongValue) - each / 2, mid - 2, MAX(each, 1), 4), NSCompositingOperationSourceOver);
    // A tick for every beat, and the name of the one that plays.
    NSString *beat = nil;
    uint64_t knobs = word(S_KNOBS);
    for (uint64_t i = 0; i < word(S_BEATS); i++) {
        uint64_t at = word(S_HEAD + (int)(knobs * 3 + i));
        fill_round(NSMakeRect(along(t, at) - 0.75, mid - 7, 1.5, 14), 0.75, gray(1, 0.5));
        if (at <= frame) beat = line(2 + knobs + i);
    }
    if (beat) write_text(beat, NSMakeRect(t.origin.x, extent.height - BAR + 2, t.size.width, 14), 10, gray(0.62, 1), NSTextAlignmentLeft, false);
    CGFloat x = along(t, frame);
    fill_round(NSMakeRect(x - 1.5, mid - 11, 3, 22), 1.5, red());

    draw_button(B_LOOP, @"Loop", word(S_LOOP));
    draw_button(B_MUTE, @"Sound", word(S_SOUND) && !word(S_MUTED));
    draw_button(B_DRAW, @"Draw", word(S_DRAW));
    draw_button(B_PANEL, @"Info", word(S_PANEL));
}

static void draw_slide(NSRect r, CGFloat y, double u) {
    fill_round(NSMakeRect(r.origin.x, y - 2, r.size.width, 4), 2, gray(1, 0.13));
    fill_round(NSMakeRect(r.origin.x, y - 2, r.size.width * u, 4), 2, red());
    fill_round(NSMakeRect(r.origin.x + r.size.width * u - 5, y - 5, 10, 10), 5, gray(0.97, 1));
}

// One row of the parameters.
static void draw_row(uint64_t i) {
    VelashotRow *row = rowAt(i);
    if (row->kind == R_HIDDEN) return;
    NSRect r = knobRect(i);
    double v = knobWord(i, 0), low = knobWord(i, 1), high = knobWord(i, 2);
    double u = high > low ? (v - low) / (high - low) : 0;
    NSString *value = [NSString stringWithFormat:row->whole ? @"%.0f" : @"%.5g", v];
    if (row->kind == R_PART) {
        if (row->name.length) {
            NSRect top = NSMakeRect(r.origin.x, r.origin.y - LINE_H, r.size.width, 18);
            write_text(row->name, NSMakeRect(top.origin.x, top.origin.y, top.size.width - 90, 18), 11.5, gray(0.85, 1), NSTextAlignmentLeft, false);
            if (row->tint) {
                int c[4] = {(int)v, (int)knobWord(i + 4, 0), (int)knobWord(i + 5, 0), (int)knobWord(i + 6, 0)};
                NSString *hex = [NSString stringWithFormat:@"#%02x%02x%02x", c[0], c[1], c[2]];
                if (c[3] < 255) hex = [hex stringByAppendingFormat:@"%02x", c[3]];
                write_text(hex, NSMakeRect(NSMaxX(r) - 100, top.origin.y, 78, 18), 11.5, gray(0.97, 1), NSTextAlignmentRight, true);
                NSRect patch = NSMakeRect(NSMaxX(r) - 16, top.origin.y + 1, 16, 16);
                fill_round(patch, 4, gray(1, 0.25));
                fill_round(NSInsetRect(patch, 1, 1), 3, [NSColor colorWithSRGBRed:c[0] / 255.0 green:c[1] / 255.0 blue:c[2] / 255.0 alpha:c[3] / 255.0]);
            }
        }
        write_text(row->caption, NSMakeRect(r.origin.x, r.origin.y, 46, 18), 11, gray(0.62, 1), NSTextAlignmentLeft, false);
        write_text(value, NSMakeRect(NSMaxX(r) - 50, r.origin.y, 50, 18), 11, gray(0.93, 1), NSTextAlignmentRight, false);
        draw_slide(slideRect(i), r.origin.y + 9, u);
        return;
    }
    write_text(row->name, NSMakeRect(r.origin.x, r.origin.y, r.size.width - 70, 18), 11.5, gray(0.85, 1), NSTextAlignmentLeft, false);
    if (row->kind == R_SWITCH) {
        NSRect track = NSMakeRect(NSMaxX(r) - 32, r.origin.y, 32, 18);
        fill_round(track, 9, v > 0.5 ? red() : gray(1, 0.16));
        fill_round(NSMakeRect(v > 0.5 ? NSMaxX(track) - 16 : track.origin.x + 2, track.origin.y + 2, 14, 14), 7, gray(0.97, 1));
        return;
    }
    if (row->kind == R_TEXT) {
        NSRect f = entryRect(i);
        bool typing = entry && entryRow == i;
        fill_round(f, 5, typing && entryShort ? red() : gray(1, typing ? 0.35 : 0.12));
        fill_round(NSInsetRect(f, 1, 1), 4, [NSColor colorWithSRGBRed:0.071 green:0.078 blue:0.098 alpha:1]);
        NSString *said = typing ? [entry stringByAppendingString:@"_"] : textOf(i);
        said = [said stringByReplacingOccurrencesOfString:@"\n" withString:@"\u23ce"];
        write_text(said, NSInsetRect(f, 7, 1), 11.5, gray(0.97, 1), NSTextAlignmentLeft, false);
        if (typing) write_text([NSString stringWithFormat:@"%llu / %.0f", bytesOf(entry), high], NSMakeRect(NSMaxX(r) - 80, r.origin.y, 80, 18), 11, entryShort ? red() : gray(0.62, 1), NSTextAlignmentRight, false);
        return;
    }
    if (row->kind == R_CHOICE) {
        uint64_t now = (uint64_t)MAX(v, 0);
        if (segmented(row)) {
            for (uint64_t k = 0; k < row->choices.count; k++) {
                NSRect c = choiceRect(i, k);
                fill_round(NSInsetRect(c, 1, 0), 5, k == now ? gray(1, 0.24) : gray(1, 0.07));
                write_text(row->choices[k], NSInsetRect(c, 4, 0), 11, k == now ? gray(0.97, 1) : gray(0.64, 1), NSTextAlignmentCenter, k == now);
            }
            return;
        }
        value = now < row->choices.count ? row->choices[now] : @"";
        write_text(value, NSMakeRect(NSMaxX(r) - 110, r.origin.y, 110, 18), 11.5, gray(0.97, 1), NSTextAlignmentRight, true);
    } else write_text(value, NSMakeRect(NSMaxX(r) - 70, r.origin.y, 70, 18), 11.5, gray(0.97, 1), NSTextAlignmentRight, true);
    draw_slide(r, r.origin.y + 26, u);
}

static void draw_panel(void) {
    if (!word(S_PANEL)) return;
    NSRect p = panelRect();
    [[NSColor colorWithSRGBRed:0.094 green:0.102 blue:0.125 alpha:1] setFill];
    NSRectFill(p);
    uint64_t knobs = word(S_KNOBS), more = 2 + knobs + word(S_BEATS);
    CGFloat x = p.origin.x + 16, w = p.size.width - 32;
    write_text(knobs ? @"Parameters" : @"Inspector", NSMakeRect(x, 12, w, 22), 12, gray(0.97, 1), NSTextAlignmentLeft, true);
    if (knobs) {
        NSRect r = buttonRect(B_RESET);
        fill_round(r, 6, gray(1, 0.08));
        write_text(@"Reset", r, 11, gray(0.75, 1), NSTextAlignmentCenter, false);
    }
    [NSGraphicsContext saveGraphicsState];
    // The title stays while the rows scroll below it.
    NSRectClip(NSMakeRect(p.origin.x, 40, p.size.width, p.size.height - 40));
    for (uint64_t i = 0; i < plan.count; i++) draw_row(i);
    CGFloat y = planEnd - panelScroll + (knobs ? 14 : 0);
    if (knobs && words.count > more) {
        write_text(@"Inspector", NSMakeRect(x, y, w, 22), 12, gray(0.97, 1), NSTextAlignmentLeft, true);
        y += 28;
    }
    for (uint64_t i = more; i < words.count; i++, y += 18) {
        // A tab splits a name from its value.
        NSArray<NSString *> *two = [words[i] componentsSeparatedByString:@"\t"];
        write_text(two[0], NSMakeRect(x, y, w, 17), 11, gray(0.62, 1), NSTextAlignmentLeft, false);
        if (two.count > 1) write_text(two[1], NSMakeRect(x + 74, y, w - 74, 17), 11, gray(0.93, 1), NSTextAlignmentRight, false);
    }
    CGFloat room = panelRoom(), tall = p.size.height - 44;
    if (room > 0) {
        CGFloat h = MAX(tall * tall / (tall + room), 24);
        fill_round(NSMakeRect(NSMaxX(p) - 7, 44 + (tall - h) * MIN(panelScroll / room, 1), 3, h), 1.5, gray(1, 0.18));
    }
    [NSGraphicsContext restoreGraphicsState];
}

static double mark(uint64_t i) { return i < marksLen ? mac_double(marks[i]) : 0; }

static NSColor *sky(CGFloat alpha) { return [NSColor colorWithSRGBRed:0.353 green:0.784 blue:0.98 alpha:alpha]; }

// The box around the selected part, from its eight corners (seen, u, v), and
// brackets around the area it takes.
static void draw_box(NSRect r, uint64_t at) {
    NSPoint c[8], low = {0, 0}, high = {0, 0};
    bool ok[8];
    int seen = 0;
    for (int i = 0; i < 8; i++) {
        ok[i] = mark(at + (uint64_t)i * 3) != 0;
        c[i] = NSMakePoint(r.origin.x + mark(at + (uint64_t)i * 3 + 1) * r.size.width, r.origin.y + mark(at + (uint64_t)i * 3 + 2) * r.size.height);
        if (!ok[i]) continue;
        low = seen ? NSMakePoint(MIN(low.x, c[i].x), MIN(low.y, c[i].y)) : c[i];
        high = seen ? NSMakePoint(MAX(high.x, c[i].x), MAX(high.y, c[i].y)) : c[i];
        seen++;
    }
    NSBezierPath *p = [NSBezierPath bezierPath];
    for (int i = 0; i < 8; i++)
        for (int bit = 1; bit < 8; bit *= 2)
            if (!(i & bit) && ok[i] && ok[i | bit]) {
                [p moveToPoint:c[i]];
                [p lineToPoint:c[i | bit]];
            }
    p.lineWidth = 0.6;
    [sky(0.42) setStroke];
    [p stroke];
    if (seen < 2 || high.x <= low.x + 4 || high.y <= low.y + 4) return;
    CGFloat k = MIN(12, MIN(high.x - low.x, high.y - low.y) * 0.25);
    NSBezierPath *b = [NSBezierPath bezierPath];
    for (int i = 0; i < 4; i++) {
        CGFloat x = i & 1 ? high.x : low.x, y = i & 2 ? high.y : low.y;
        [b moveToPoint:NSMakePoint(x + (i & 1 ? -k : k), y)];
        [b lineToPoint:NSMakePoint(x, y)];
        [b lineToPoint:NSMakePoint(x, y + (i & 2 ? -k : k))];
    }
    b.lineWidth = 1.2;
    [sky(0.9) setStroke];
    [b stroke];
}

// `marks` holds a selection (1, u, v), its box (0 or 8 corners), then pins
// (count, u, v each), then strokes (count, then points and u, v each), all as
// doubles.
static void draw_marks(NSRect r) {
    uint64_t at = 4 + (uint64_t)mark(3) * 3;
    NSBezierPath *p = [NSBezierPath bezierPath];
    if (mark(0) && mark(3)) draw_box(r, 4);
    if (mark(0)) {
        CGFloat x = r.origin.x + mark(1) * r.size.width, y = r.origin.y + mark(2) * r.size.height;
        [p appendBezierPathWithOvalInRect:NSMakeRect(x - 7, y - 7, 14, 14)];
        const int way[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
        for (int k = 0; k < 4; k++) {
            [p moveToPoint:NSMakePoint(x + way[k][0] * 4, y + way[k][1] * 4)];
            [p lineToPoint:NSMakePoint(x + way[k][0] * 12, y + way[k][1] * 12)];
        }
        p.lineWidth = 1.6;
        [sky(0.95) setStroke];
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

static void draw_picture(VelashotPicture *shown, NSRect r) {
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

static NSString *side(uint64_t i) {
    if (word(S_LAYOUT) & L_BLIND || i >= sides.count) return i ? @"B" : @"A";
    return sides[i];
}

// The name of a picture in its lower left corner.
static void draw_name(NSString *s, CGFloat x, CGFloat room) {
    NSDictionary *look = @{NSFontAttributeName: [NSFont monospacedDigitSystemFontOfSize:11 weight:NSFontWeightRegular]};
    CGFloat w = MIN([s sizeWithAttributes:look].width + 26, room - 24);
    if (w < 30) return;
    NSRect r = NSMakeRect(x + 12, extent.height - BAR - 38, w, 26);
    fill_round(r, 13, [NSColor colorWithSRGBRed:0.071 green:0.078 blue:0.098 alpha:0.88]);
    write_text(s, NSInsetRect(r, 12, 0), 11, gray(0.93, 1), NSTextAlignmentLeft, false);
}

static void draw_stage(void) {
    NSRect r = pictureRect(), b = besideRect();
    uint64_t both = panes();
    [NSGraphicsContext saveGraphicsState];
    NSRectClip(stageRect());
    draw_picture(shown, r);
    if (both == 1 && beside) {
        CGFloat x = splitX();
        [NSGraphicsContext saveGraphicsState];
        NSRectClip(NSMakeRect(x, r.origin.y, NSMaxX(r) - x, r.size.height));
        [[NSColor colorWithSRGBRed:0.035 green:0.039 blue:0.051 alpha:1] setFill];
        NSRectFill(r);
        draw_picture(beside, b);
        [NSGraphicsContext restoreGraphicsState];
    }
    if (both == 2) draw_picture(beside, b);
    if (!shown && word(S_LAYOUT) & L_IDLE) {}
    else if (!shown) write_text(@"Rendering", r, 13, gray(0.5, 1), NSTextAlignmentCenter, false);
    else draw_marks(r);
    if (both == 1) {
        CGFloat x = splitX();
        fill_round(NSMakeRect(x - 1, r.origin.y, 2, r.size.height), 1, gray(1, 0.9));
        fill_round(NSMakeRect(x - 7, NSMidY(r) - 16, 14, 32), 7, gray(1, 0.95));
        draw_name(side(0), r.origin.x, x - r.origin.x);
        draw_name(side(1), x, NSMaxX(r) - x);
    }
    if (both == 2) {
        draw_name(side(0), r.origin.x, r.size.width);
        draw_name(side(1), b.origin.x, b.size.width);
    }
    [NSGraphicsContext restoreGraphicsState];
}

static void draw_library(void) {
    NSRect all = libraryRect();
    if (!all.size.width) return;
    [[NSColor colorWithSRGBRed:0.094 green:0.102 blue:0.125 alpha:1] setFill];
    NSRectFill(all);
    NSRect field = searchRect();
    fill_round(field, 7, gray(1, searching ? 0.14 : 0.07));
    NSString *text = searching ? [NSString stringWithFormat:@"%@_", query] : query.length ? query : @"Search ( / )";
    write_text(text, NSInsetRect(field, 9, 0), 11.5, gray(searching || query.length ? 0.97 : 0.55, 1), NSTextAlignmentLeft, false);
    [NSGraphicsContext saveGraphicsState];
    NSRectClip(NSMakeRect(0, ROWS_Y, LIBRARY, MAX(all.size.height - ROWS_Y, 0)));
    for (uint64_t i = firstRow; i < rows.count && i <= firstRow + rowsVisible(); i++) {
        NSArray<NSString *> *part = [rows[i] componentsSeparatedByString:@"\t"];
        NSRect r = rowRect(i);
        if (part.count < 3) continue;
        if (i + 1 == chosenRow) fill_round(r, 7, gray(1, 0.13));
        bool blind = word(S_LAYOUT) & L_BLIND;
        NSString *title = blind ? [NSString stringWithFormat:@"Item %llu", i + 1] : part[1];
        write_text(title, NSMakeRect(r.origin.x + 10, r.origin.y + 3, r.size.width - 70, 17), 12, gray(0.95, 1), NSTextAlignmentLeft, i + 1 == chosenRow);
        write_text(part[0], NSMakeRect(NSMaxX(r) - 62, r.origin.y + 3, 54, 17), 10, gray(0.55, 1), NSTextAlignmentRight, false);
        if (!blind) write_text(part[2], NSMakeRect(r.origin.x + 10, r.origin.y + 19, r.size.width - 20, 15), 10.5, gray(0.6, 1), NSTextAlignmentLeft, false);
    }
    [NSGraphicsContext restoreGraphicsState];
}

static void draw_all(void) {
    [[NSColor colorWithSRGBRed:0.035 green:0.039 blue:0.051 alpha:1] setFill];
    NSRectFill(NSMakeRect(0, 0, extent.width, extent.height));
    draw_stage();
    CGFloat left = libraryRect().size.width + 12;
    draw_pill(line(1), NSMakePoint(left, 12), word(S_DRAW) ? coral() : gray(0.93, 1));
    if (draft) draw_pill([NSString stringWithFormat:@"Note: %@_  (Return saves, Esc cancels)", draft], NSMakePoint(left, 44), gray(0.97, 1));
    draw_library();
    draw_panel();
    draw_bar();
}

// End the text being typed and send it. One that is too short stays, or is dropped with
// `leave`.
static void enter(bool leave) {
    if (!entry) return;
    entryShort = (double)bytesOf(entry) < knobWord(entryRow, 1);
    if (!entryShort && ![entry isEqualToString:textOf(entryRow)]) {
        entered = [entry copy];
        post((Event){TEXT, entryRow, rowAt(entryRow)->bytes, 0, 0});
    }
    if (!entryShort || leave) entry = nil;
    [view setNeedsDisplay:YES];
}

// A press (0), drag (1) or release (2) at a point of the content area.
static void press(NSPoint p, uint64_t phase, uint64_t mods) {
    if (phase == 0) {
        held = NONE;
        if (!(entry && NSPointInRect(p, panelRect()) && NSPointInRect(p, entryRect(entryRow)))) enter(true);
        bool found = NSPointInRect(p, libraryRect()) && NSPointInRect(p, searchRect());
        if (searching != found) {
            searching = found;
            [view setNeedsDisplay:YES];
        }
        for (int b = B_PLAY; b <= B_RESET; b++) {
            if (b == B_RESET && !(word(S_PANEL) && word(S_KNOBS))) continue;
            if (NSPointInRect(p, buttonRect(b))) {
                post((Event){BUTTON, (uint64_t)b, 0, 0, 0});
                return;
            }
        }
        if (NSPointInRect(p, NSInsetRect(trackRect(), -8, 0))) held = SCRUB;
        else if (NSPointInRect(p, libraryRect())) {
            for (uint64_t i = firstRow; i < rows.count && i <= firstRow + rowsVisible(); i++)
                if (NSPointInRect(p, rowRect(i))) post((Event){ROW, i, 0, 0, 0});
        } else if (NSPointInRect(p, panelRect())) {
            for (uint64_t i = 0; i < plan.count && p.y >= 40; i++) {
                VelashotRow *r = rowAt(i);
                if (r->kind == R_HIDDEN || !NSPointInRect(p, knobRect(i))) continue;
                if (r->kind == R_SWITCH) post((Event){KNOB, i, 0, knobWord(i, 0) > 0.5 ? 0 : 1, 0});
                else if (r->kind == R_TEXT) {
                    if (entry) break;
                    entry = [textOf(i) mutableCopy];
                    entryRow = i;
                    entryShort = false;
                    [view setNeedsDisplay:YES];
                } else if (segmented(r)) {
                    for (uint64_t k = 0; k < r->choices.count; k++) if (NSPointInRect(p, choiceRect(i, k))) post((Event){KNOB, i, 0, (double)k, 0});
                } else {
                    held = KNOB;
                    heldKnob = i;
                }
                break;
            }
        } else if (panes() == 1 && NSPointInRect(p, pictureRect()) && fabs(p.x - splitX()) <= 16) held = SPLIT;
        else if (shown && (NSPointInRect(p, pictureRect()) || (panes() == 2 && NSPointInRect(p, besideRect())))) held = POINTER;
        heldBeside = held == POINTER && !NSPointInRect(p, pictureRect());
    }
    if (held == SCRUB) {
        NSRect t = trackRect();
        double u = MIN(MAX((p.x - t.origin.x) / t.size.width, 0), 1);
        uint64_t last = MAX(word(S_TOTAL), 1ull) - 1;
        post((Event){SCRUB, (uint64_t)(u * (double)last + 0.5), phase, 0, 0});
    }
    if (held == KNOB) {
        NSRect r = slideRect(heldKnob);
        double u = MIN(MAX((p.x - r.origin.x) / r.size.width, 0), 1), low = knobWord(heldKnob, 1), high = knobWord(heldKnob, 2);
        double v = low + (high - low) * u;
        if (rowAt(heldKnob)->whole || rowAt(heldKnob)->kind == R_CHOICE) v = MIN(MAX(floor(v + 0.5), low), high);
        post((Event){KNOB, heldKnob, 0, v, 0});
    }
    if (held == SPLIT) {
        NSRect r = pictureRect();
        post((Event){SPLIT, 0, 0, MIN(MAX((p.x - r.origin.x) / r.size.width, 0), 1), 0});
    }
    if (held == POINTER) {
        NSRect r = heldBeside ? besideRect() : pictureRect();
        if (heldBeside) mods |= M_OTHER;
        post((Event){POINTER, phase, mods, (p.x - r.origin.x) / r.size.width, (p.y - r.origin.y) / r.size.height});
    }
    if (phase == 2) held = NONE;
}
// One typed character. While a note is typed only Return and Escape go to Vela.
static bool edit(NSMutableString *line, uint32_t c, uint64_t most) {
    if (c == 127 || c == 8) {
        if (!line.length) return false;
        [line deleteCharactersInRange:[line rangeOfComposedCharacterSequenceAtIndex:line.length - 1]];
        return true;
    }
    if (c < 32 || (c >= 0xF700 && c <= 0xF8FF)) return false;
    uint32_t one = CFSwapInt32HostToLittle(c);
    NSString *add = [[NSString alloc] initWithBytes:&one length:4 encoding:NSUTF32LittleEndianStringEncoding];
    if (!add || [line lengthOfBytesUsingEncoding:NSUTF8StringEncoding] + [add lengthOfBytesUsingEncoding:NSUTF8StringEncoding] > most) return false;
    [line appendString:add];
    return true;
}

static void type(uint32_t c, uint64_t mods) {
    if (entry && !(mods & 1)) {
        // Return and Tab end the text, Option-Return is a new line, and Escape drops it.
        uint64_t most = (uint64_t)MAX(knobWord(entryRow, 2), 0);
        if (c == 27) entry = nil;
        else if ((c == 13 || c == 3) && mods & 4) {
            if (bytesOf(entry) < most) [entry appendString:@"\n"];
        } else if (c == 13 || c == 3 || c == 9) enter(false);
        else {
            edit(entry, c, most);
            entryShort = false;
        }
        [view setNeedsDisplay:YES];
        return;
    }
    if (searching && !(mods & 1)) {
        // Return keeps the search and opens its first row, and Escape drops it.
        if (c == 27) [query setString:@""];
        if (c == 27 || c == 13 || c == 3) searching = false;
        if (c == 13 || c == 3) post((Event){ROW, 0, 0, 0, 0});
        else if (c == 27 || edit(query, c, NOTE_BYTES)) post((Event){SEARCH, 0, 0, 0, 0});
        [view setNeedsDisplay:YES];
        return;
    }
    if (draft && c != 13 && c != 3 && c != 27) {
        edit(draft, c, NOTE_BYTES);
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

// Scroll the panel when the pointer is above it and something is out of sight.
static bool wheel(NSPoint p, CGFloat dy) {
    if (!NSPointInRect(p, panelRect())) return false;
    panelScroll = MIN(MAX(panelScroll - dy, 0), panelRoom());
    [view setNeedsDisplay:YES];
    return true;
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
    press([self convertPoint:e.locationInWindow fromView:nil], phase, modifiers(e) | buttonHeld);
}
- (void)mouseDown:(NSEvent *)e { [self press:e phase:0]; }
- (void)mouseDragged:(NSEvent *)e { [self press:e phase:1]; }
- (void)mouseUp:(NSEvent *)e { [self press:e phase:2]; }
// One button at a time keeps the pointer until it is released.
- (void)other:(NSEvent *)e button:(uint64_t)button phase:(uint64_t)phase {
    if (phase == 0 ? held != NONE : buttonHeld != button) return;
    buttonHeld = button;
    [self press:e phase:phase];
    if (phase == 2) buttonHeld = 0;
}
- (void)rightMouseDown:(NSEvent *)e { [self other:e button:M_RIGHT phase:0]; }
- (void)rightMouseDragged:(NSEvent *)e { [self other:e button:M_RIGHT phase:1]; }
- (void)rightMouseUp:(NSEvent *)e { [self other:e button:M_RIGHT phase:2]; }
- (void)otherMouseDown:(NSEvent *)e { [self other:e button:M_MIDDLE phase:0]; }
- (void)otherMouseDragged:(NSEvent *)e { [self other:e button:M_MIDDLE phase:1]; }
- (void)otherMouseUp:(NSEvent *)e { [self other:e button:M_MIDDLE phase:2]; }
- (void)scrollWheel:(NSEvent *)e {
    extent = self.bounds.size;
    if (wheel([self convertPoint:e.locationInWindow fromView:nil], e.scrollingDeltaY * (e.hasPreciseScrollingDeltas ? 1 : 10))) return;
    if (NSPointInRect([self convertPoint:e.locationInWindow fromView:nil], libraryRect())) {
        static double left;
        left -= e.scrollingDeltaY * (e.hasPreciseScrollingDeltas ? 1 : 10);
        uint64_t last = rows.count > rowsVisible() ? rows.count - rowsVisible() : 0;
        while (left >= ROW_H && firstRow < last) { firstRow++; left -= ROW_H; }
        while (left <= -ROW_H && firstRow > 0) { firstRow--; left += ROW_H; }
        left = MIN(MAX(left, -ROW_H), ROW_H);
        [self setNeedsDisplay:YES];
        return;
    }
    post((Event){SCROLL, 0, modifiers(e), e.scrollingDeltaX, e.scrollingDeltaY * (e.hasPreciseScrollingDeltas ? 1 : 10)});
}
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
        others = [NSMutableDictionary new];
        query = [NSMutableString new];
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

// The same with modifiers and another button.
void vx_ext_hostViewTouchWith(uint64_t x, uint64_t y, uint64_t phase, uint64_t mods) {
    @autoreleasepool {
        press(NSMakePoint(x, y), phase, mods);
    }
}

// Turn the wheel at a point: `down` points toward the end, or `up` points back.
void vx_ext_hostViewWheel(uint64_t x, uint64_t y, uint64_t down, uint64_t up) {
    @autoreleasepool {
        wheel(NSMakePoint(x, y), (CGFloat)up - (CGFloat)down);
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

// The last text that was typed for a parameter.
vx_buffer vx_ext_hostViewEntered(void) {
    @autoreleasepool {
        NSData *all = [entered dataUsingEncoding:NSUTF8StringEncoding];
        uint8_t *copy = calloc(all.length + 1, 1);
        if (!copy) abort();
        memcpy(copy, all.bytes, all.length);
        return (vx_buffer){copy, all.length};
    }
}

// What stands in the search field of the library.
vx_buffer vx_ext_hostViewQuery(void) {
    @autoreleasepool {
        NSData *all = [query dataUsingEncoding:NSUTF8StringEncoding];
        uint8_t *copy = calloc(all.length + 1, 1);
        if (!copy) abort();
        memcpy(copy, all.bytes, all.length);
        return (vx_buffer){copy, all.length};
    }
}

void vx_ext_hostViewSearch(void) {
    searching = true;
    [view setNeedsDisplay:YES];
}

// The names of the picture and of the one beside it, one per line.
void vx_ext_hostViewSides(const char *names) {
    @autoreleasepool {
        sides = [@(names) componentsSeparatedByString:@"\n"];
        [view setNeedsDisplay:YES];
    }
}

// Rows of the library as kind, title and detail with tabs between them, one per
// line, and the number of the open one plus one.
void vx_ext_hostViewRows(const char *all, uint64_t open) {
    @autoreleasepool {
        NSString *s = @(all);
        rows = s.length ? [s componentsSeparatedByString:@"\n"] : @[];
        chosenRow = open;
        if (open && open - 1 < firstRow) firstRow = open - 1;
        if (open > firstRow + rowsVisible()) firstRow = open - rowsVisible();
        if (firstRow >= rows.count) firstRow = 0;
        [view setNeedsDisplay:YES];
    }
}

// Forget every picture and mark before another film or file takes the window.
void vx_ext_hostViewClear(const char *title) {
    @autoreleasepool {
        [player stop];
        sounding = false;
        sound = nil;
        [shelf removeAllObjects];
        [others removeAllObjects];
        shelved = 0;
        shown = beside = nil;
        marksLen = 0;
        draft = nil;
        entry = nil;
        panelScroll = 0;
        head = tail;
        window.title = @(title);
        [view setNeedsDisplay:YES];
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
        arrange();
        panelScroll = MIN(panelScroll, panelRoom());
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
        // A still stands at frame 0 for the whole film.
        for (uint64_t k = 0; k < 12 && k <= word(S_FRAME); k++) {
            VelashotPicture *p = others[@(word(S_FRAME) - k)];
            if (!p) continue;
            beside = p;
            break;
        }
        [view setNeedsDisplay:YES];
    }
}

void vx_ext_hostViewMarks(const uint64_t *m, uint64_t n) {
    keep(&marks, &marksLen, m, n);
    [view setNeedsDisplay:YES];
}

static VelashotPicture *unpack(const uint8_t *data, const uint64_t *h, uint64_t size) {
    NSData *bytes = [NSData dataWithBytes:data + ANSWER * 8 length:size];
    CGDataProviderRef from = CGDataProviderCreateWithCFData((__bridge CFDataRef)bytes);
    CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    VelashotPicture *p = [VelashotPicture new];
    p->image = CGImageCreate(h[3], h[4], 8, 32, h[3] * 4, space, kCGBitmapByteOrder32Little | (CGBitmapInfo)kCGImageAlphaNoneSkipFirst, from, NULL, true, kCGRenderingIntentDefault);
    CGColorSpaceRelease(space);
    CGDataProviderRelease(from);
    p->generation = h[1];
    p->frame = h[2];
    p->bytes = size;
    p->quality = h[5];
    return p->image ? p : nil;
}

static void evict(NSMutableDictionary<NSNumber *, VelashotPicture *> *from) {
    while (shelved > BUDGET && from.count > 1) {
        NSNumber *worst = nil;
        for (NSNumber *n in from)
            if (!worst || distance(n.unsignedLongLongValue) > distance(worst.unsignedLongLongValue)) worst = n;
        shelved -= from[worst]->bytes;
        [from removeObjectForKey:worst];
    }
}

// Keep a picture from a worker: ANSWER words (kind, generation, frame, width,
// height, quality), then BGRA bytes. A picture of an older generation gives 0, or
// 2 when it is shown for the time being because nothing newer is there, as in a
// long drag.
uint64_t vx_ext_hostViewPicture(const uint8_t *data, uint64_t len) {
    @autoreleasepool {
        uint64_t h[8];
        if (len < ANSWER * 8) return 0;
        memcpy(h, data, sizeof h);
        uint64_t size = h[3] * h[4] * 4;
        if (!h[3] || !h[4] || h[3] > 16384 || h[4] > 16384 || len != ANSWER * 8 + size) return 0;
        if (h[1] != generation) {
            if (h[2] != word(S_FRAME) || shelf[@(h[2])] || (shown && shown->frame == h[2] && shown->generation >= h[1])) return 0;
            VelashotPicture *p = unpack(data, h, size);
            if (p) shown = p;
            [view setNeedsDisplay:YES];
            return p ? 2 : 0;
        }
        VelashotPicture *old = shelf[@(h[2])];
        if (old && old->quality > h[5]) return 1;
        VelashotPicture *p = unpack(data, h, size);
        if (!p) return 0;
        shelved += size - (old ? old->bytes : 0);
        shelf[@(h[2])] = p;
        evict(shelf);
        if (h[2] == word(S_FRAME) || !shown) shown = p;
        [view setNeedsDisplay:YES];
        return 1;
    }
}

// The same for the picture beside it.
void vx_ext_hostViewOther(const uint8_t *data, uint64_t len) {
    @autoreleasepool {
        uint64_t h[8];
        if (len < ANSWER * 8) return;
        memcpy(h, data, sizeof h);
        uint64_t size = h[3] * h[4] * 4;
        if (!h[3] || !h[4] || h[3] > 16384 || h[4] > 16384 || len != ANSWER * 8 + size || others[@(h[2])]) return;
        VelashotPicture *p = unpack(data, h, size);
        if (!p) return;
        shelved += size;
        others[@(h[2])] = p;
        evict(others);
        if (h[2] == word(S_FRAME) || !beside) beside = p;
        [view setNeedsDisplay:YES];
    }
}

// The quality of a frame, from 1 for a draft to 9 for the final picture, or 0.
uint64_t vx_ext_hostViewHas(uint64_t frame) {
    VelashotPicture *p = shelf[@(frame)];
    return p ? p->quality : 0;
}

uint64_t vx_ext_hostViewHasOther(uint64_t frame) { return others[@(frame)] != nil; }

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
            draw_picture(shown, NSMakeRect(0, 0, size.width, size.height));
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

// Take a Track after the ANSWER words of a worker's message. No frames mean silence.
vx_result vx_ext_hostViewSound(const uint8_t *data, uint64_t len) {
    @autoreleasepool {
        sound = nil;
        const uint64_t before = ANSWER * 8 + 64;
        if (len < before) return mac_ok();
        uint64_t t[8];
        memcpy(t, data + ANSWER * 8, sizeof t);
        if (!t[0]) return mac_ok();
        if (t[1] < 8000 || t[1] > 192000 || t[0] > UINT32_MAX || (len - before) / 16 < t[0]) return mac_fail(@"the sound track is malformed");
        AVAudioFormat *form = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:(double)t[1] channels:2];
        AVAudioPCMBuffer *b = [[AVAudioPCMBuffer alloc] initWithPCMFormat:form frameCapacity:(AVAudioFrameCount)t[0]];
        if (!b) return mac_fail(@"no memory for the sound");
        b.frameLength = (AVAudioFrameCount)t[0];
        const uint8_t *from = data + before;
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
