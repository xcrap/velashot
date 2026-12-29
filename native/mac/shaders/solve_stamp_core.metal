// Stamps, lens cards, clouds and waves. For packages/gpustamp.

// ---- For packages/stamp and its relatives ----

// Interleaved gradient noise of whole numbers, which decides where a print has a dot. A
// float would lose the digits that matter, so this counts in parts of 2^64.
static uint stamp_dot(uint x, uint y, ulong times) {
    ulong a = 1237971324963329280ul * x + 107676412169853712ul * y;
    return uint((a >> 32) * times >> 26);
}

static float stamp_ign(float x, float y) {
    // Whole parts exactly, and what is left as a float.
    float i = floor(x), j = floor(y), rest = fract(0.06711056f * (x - i) + 0.00583715f * (y - j));
    ulong a = 1237971324963329280ul * uint(i) + 107676412169853712ul * uint(j) + (ulong(rest * 0x1p24f) << 40);
    return float(uint((a >> 32) * 3555623499ul >> 26)) * 0x1p-32f;
}

static float stampcloud_jitter(uint x, uint y) { return float(stamp_dot(x, y, 3555561832ul)) * 0x1p-32f; }

// @translated
