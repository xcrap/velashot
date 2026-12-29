# The film look: grain, bloom, halation, print and lenses. For packages/gpulook.
"""Loops of packages that solve.py turns into kernels of solve_look.metal. `Loop` comes from there."""

# A function of a package that does row y of a picture becomes a kernel for all rows. It
# finds its words itself, so the first word of a row, which `layer` wants, has no use.
ROW = 'y none'


# The kernel does nothing unless `test` holds. The CPU asks before it calls the function.
def only(test):
    return [('uint at_ = index_;', f'if (!({test})) return;\n    uint at_ = index_;')]


LOOPS = {
    # grade
    'appleSource': Loop('grade.appleDarkBy', 0, temps='source'),
    'appleLight': Loop('grade.appleLight', 0, layer='j none'),
    'apple': Loop('grade.appleRow', 0, layer=ROW),
    'cinemaLight': Loop('grade.cinemaLight', 0, layer='j none'),
    'cinema': Loop('grade.cinemaRow', 0, layer=ROW),
    'scatter': Loop('grade.scatter', 1, temps='tail'),
    # gradebloom: the pyramid, the two Gaussians, and laying their light over the picture
    'extract': Loop('gradebloom.extractRow', 0, layer=ROW),
    'reduce': Loop('gradebloom.reduce', 0, 2, own='sum=4'),
    'expand': Loop('gradebloom.expand', 0, 2, own='sum=4 wing=1', change=[
        ('    uint line[(w + 2u * gradebloom_PAD) * 3u] = {};\n', ''),
        ('    if (share > 0.0f) {\n        gradebloom_wings(p, from, w, h, y, dw, stretch, line, wing);\n    }\n', ''),
        ('real_of(wing[i * 4u + n])', 'look_wing(p, from, w, h, y, dw, stretch, i)[n]')]),
    'glow': Loop('gradebloom.glowBy', 0, temps='light out'),
    'quarter': Loop('gradebloom.quarterRow', 0, layer=ROW),
    'haloCore': Loop('gradebloom.gaussians', 0, temps='light out'),
    'haloOwn': Loop('gradebloom.gaussians', 2, temps='light tail'),
    'haloTail': Loop('gradebloom.gaussians', 3, temps='out tail'),
    'haloSum': Loop('gradebloom.gaussians', 4, temps='out tail'),
    'bent': Loop('gradebloom.bentRow', 0, layer=ROW),
    # gradefilm
    'clean': Loop('gradefilm.clean', 0),
    'units': Loop('gradefilm.units', 0),
    'veilRest': Loop('gradefilm.scatterOf', 1, temps='flare'),
    'lens': Loop('gradefilm.bentRow', 0, layer=ROW),
    'disperse': Loop('gradefilm.disperseRow', 0, layer=ROW),
    'ambient': Loop('gradefilm.ambientRow', 1, layer=ROW),
    'falloff': Loop('gradefilm.falloffRow', 0, layer=ROW),
    'sensor': Loop('gradefilm.sensorRow', 0, layer=ROW),
    'over': Loop('gradefilm.overRow', 0, layer=ROW),
    # gradeaperture
    'spikes': Loop('gradeaperture.spikesRow', 0, layer=ROW),
    'glint': Loop('gradeaperture.glintRow', 0, layer=ROW, change=only('real_of(s[gradeaperture_POINT]) >= 0.0001f')),
    'wash': Loop('gradeaperture.washRow', 0, layer=ROW, change=only('real_of(s[gradeaperture_FLUX]) > 0.f')),
    # gradeprint
    'prism': Loop('gradeprint.prismRow', 0, layer=ROW),
    'stain': Loop('gradeprint.exposeBy', 0, temps='stain'),
}
