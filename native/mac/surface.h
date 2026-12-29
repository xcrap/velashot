// Which words of a World material the GPU tracer may ignore. The full record is
// in packages/material/material.vel. The first 12 words are drawn. A word that
// switches a feature on must keep its neutral value, and a word that only tunes
// a feature which is off may hold anything. Every word that is in neither list
// must be zero, so a word added later stops the GPU instead of being lost.
#ifndef VELASHOT_SURFACE_H
#define VELASHOT_SURFACE_H
#include <stdint.h>

// `neutral` is the only accepted value, as raw bits. `when` names a drawn word
// that has to be nonzero for this one to matter, or 0.
struct SurfaceRule {
    uint16_t first, count, when;
    uint64_t neutral;
    const char *name;
};

#define ONE 0x3FF0000000000000ull

static const struct SurfaceRule surface_rules[] = {
    {12, 1, 0, 0, "anisotropy"},
    {13, 1, 0, 0, "diffuse roughness"},
    {14, 1, 0, 0, "fuzz"},
    {15, 1, 0, 0, "diffuse transmission"},
    {16, 1, 0, ONE, "a specular weight"},
    {17, 3, 0, ONE, "a specular tint"},
    {20, 3, 6, ONE, "a coat color"},
    {28, 1, 0, 0, "a thin film"},
    {31, 1, 0, 0, "highlight antialiasing"},
    {32, 4, 0, 0, "subsurface light"},
    {38, 1, 0, 0, "a transparent solid"},
    {43, 6, 0, 0, "a medium"},
    {50, 1, 0, 0, "a thin pane"},
    {51, 1, 0, 0, "solid priorities"},
    {52, 1, 0, 0, "transparent shadows"},
    {53, 1, 0, 1, "a surface hidden from the camera"},
    {54, 1, 0, 0, "a holdout"},
    {55, 1, 0, 0, "shadow groups"},
    {56, 1, 0, 0, "reflection sets"},
    {57, 1, 0, 0, "matte groups"},
    {58, 1, 0, 0, "light groups"},
    {60, 1, 0, 0, "a grain"},
    {62, 1, 0, 0, "wear"},
    {63, 1, 0, 0, "weathering"},
    {64, 1, 0, 0, "wetness"},
    {68, 1, 0, 0, "print"},
    {69, 1, 0, 0, "fire"},
    {70, 2, 0, 0, "hair"},
    {81, 1, 0, 0, "triplanar maps"},
    {88, 12, 0, 0, "a map"},
    {100, 23, 0, 0, "a mask"},
    {123, 1, 0, 0, "woven cloth"},
    {129, 2, 0, 0, "woven cloth"},
    {132, 2, 0, 0, "woven cloth"},
    {135, 1, 0, 0, "woven cloth"},
    {139, 1, 0, 0, "crevice dirt"},
    {144, 3, 0, 0, "mottling"},
    {148, 1, 0, 0, "dust on top"},
    {154, 1, 0, 0, "grime"},
    {160, 1, 0, 0, "rain streaks"},
    {162, 1, 0, 0, "a volume"},
};

// First word and count of the tuning words.
static const uint16_t surface_tuning[][2] = {
    {23, 1}, {24, 4}, {29, 2}, {36, 2}, {39, 4}, {49, 1}, {59, 1}, {61, 1}, {65, 3}, {72, 8}, {80, 1}, {82, 6},
    {124, 5}, {131, 1}, {134, 1}, {136, 3}, {140, 4}, {147, 1}, {149, 5}, {155, 5}, {161, 1}, {163, 25},
};
#endif
