"""Loops of packages that solve.py turns into kernels of solve_paint.metal. `Loop` comes from there."""

LOOPS = {
    'stageGradient': Loop('stagepaint.gradientRow', layer='y none'),
    'stageGlow': Loop('stagepaint.glowRow', layer='y none'),
    'stagePour': Loop('stagepaint.pourRow', layer='j none'),
    'stageOver': Loop('stagepaint.overRow', layer='j none'),
}
