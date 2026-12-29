// What the light of fire and smoke needs beside the loops of the packages.
// solve.py puts it in front of the translated kernels.

// The moment of pyroflame.instant. packages/gpuflare writes it behind the streams in the
// head of a fire, because the GPU cannot stop a film with a message, and because the tick
// of an age has to be found in doubles.
constant uint moment_at = 500;

struct pyroflame_Instant {
    uint before;
    uint now;
    float time;
    float blend;
    uint step;
};

static pyroflame_Instant pyroflame_instant(const device uint *f, float age) {
    pyroflame_Instant m;
    m.before = f[moment_at];
    m.now = f[moment_at + 1];
    m.time = real_of(f[moment_at + 2]);
    m.blend = real_of(f[moment_at + 3]);
    m.step = f[moment_at + 4];
    return m;
}

// @translated
