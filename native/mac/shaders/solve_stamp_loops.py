"""Loops of packages that solve.py turns into kernels of solve_stamp.metal. `Loop` comes from there."""

LOOPS = {
    # stampcloud: a bank and the look at it.
    'cloudShape': Loop('stampcloud.shapeSlice', 0, 2, layer='z to'),
    'cloudMist': Loop('stampcloud.occupy', 0),
    'cloudHalve': Loop('stampcloud.halve', 0, 3),
    'cloudPeaks': Loop('stampcloud.summit', 0, 3),
    'cloudLight': Loop('stampcloud.shineSlice', 0, 2, layer='z to'),
    'clouds': Loop('stampcloud.viewRow', 0, layer='y to'),
    # stampgfx
    'orb': Loop('stampgfx.orbRow', 0, layer='y to'),
    'comet': Loop('stampgfx.cometRow', 0, layer='y to'),
    'shock': Loop('stampgfx.shockRow', 0, layer='y to'),
    'flare': Loop('stampgfx.flareRow', 0, layer='y to'),
}
