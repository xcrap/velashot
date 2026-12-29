"""Loops of packages that solve.py turns into kernels of solve_paint.metal. `Loop` comes from there."""

LOOPS = {
    # The GPU writes the pixel itself. Remove the CPU's call to queue ink,
    # leaving sent false so the same blend runs on each thread.
    'stageBox': Loop('stagepaint.boxRow', layer='y none', drop='sent'),
    'stageShadow': Loop('stagepaint.shadowRow', layer='y none'),
    'stageGradient': Loop('stagepaint.gradientRow', layer='y none'),
    'stageGlow': Loop('stagepaint.glowRow', layer='y none'),
    'stagePour': Loop('stagepaint.pourRow', layer='j none'),
    'stageOver': Loop('stagepaint.overRow', layer='j none'),
}
