// The three sweeps of sand.step use the same grid. Each column has a private
// scratch pad for its eight neighbors and the slopes of the eight triangles.
// sand.send and sand.ring see the pad at a fixed offset above any grid word.
constant uint slope_pad = 0x80000000u;

struct SlopeWord {
    device uint *s;
    thread uint *pad;
    uint i;
    operator uint() const { return i < slope_pad ? s[i] : pad[i - slope_pad]; }
    void operator=(uint v) {
        if (i < slope_pad) s[i] = v;
        else pad[i - slope_pad] = v;
    }
    void operator=(SlopeWord w) { *this = uint(w); }
};

struct SlopeColumn {
    device uint *s;
    thread uint *pad;
    SlopeWord operator[](uint i) const { return SlopeWord{s, pad, i}; }
};

// @translated

// @kernel send: s=buffer loss=buffer dt=real
static void slope_send(device uint *s, device uint *loss, float dt, uint index_) {
    uint nx = s[sand_NX], pad[sand_PAD];
    sand_send(SlopeColumn{s, pad}, sand_Pass{1.f / real_of(s[sand_CELL]), dt, slope_pad}, index_ % nx, index_ / nx);
    uint out = sand_HEAD + sand_SENT * s[sand_COLUMNS] + index_ * sand_SENDS;
    loss[index_] = word_of(real_of(loss[index_]) + real_of(s[out + 10]));
}

// Report a bad result before writing the first column back to the CPU.
// @kernel check: s=buffer loss=buffer
static void slope_check(device uint *s, device uint *loss, uint index_) {
    uint n = s[sand_COLUMNS], i = sand_HEAD + index_;
    float rest = real_of(s[i + sand_REST * n]), roll = real_of(s[i + sand_ROLL * n]);
    if (rest < 0.f || roll < 0.f || !fluid_finite(rest + roll) || !fluid_finite(real_of(s[i + sand_HEIGHT * n])))
        loss[index_] = word_of(NAN);
}
