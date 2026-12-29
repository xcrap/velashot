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
    'shock': Loop('stampgfx.shockRow', 0, layer='y to', change=[
        ('(num_atan2(py, px) * 0.159154943f + 0.5f) * 192.0f',
         'stamp_lane(px, py, x, y, given)'),
    ]),
    'flare': Loop('stampgfx.flareRow', 0, layer='y to'),
    # stamp.noise computes four corners locally. No cache between threads.
    'bar': Loop('stamp.barRow', layer='y to', own='m=1'),
    'drop': Loop('stamp.dropRow', layer='y to', own='m=1'),
    'card': Loop('stamp.cardRow', layer='y to', own='m=1'),
    'beam': Loop('stamp.beamRow', layer='y to'),
    'hatch': Loop('stamp.hatchRow', layer='y to'),
    'codecFix': Loop('stampglitch.codecFix'),
    'codecCells': Loop('stampglitch.codecCells'),
    'video': Loop('stampglitch.videoRow', layer='y to'),
    'rain': Loop('stampstorm.rainRow', layer='y to'),
    'lightning': Loop('stampstorm.boltRow', layer='y to'),
    'water': Loop('stampink.waterRow', layer='y to'),
    'trail': Loop('stampink.trailRow', layer='y to'),
    'window': Loop('stampink.windowRow', layer='y to'),
    'bend': Loop('stampwave.bendRow', layer='y to'),
    'frosted': Loop('stampwave.frostedRow', layer='y to'),
}
