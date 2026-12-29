# The film look: grain, bloom, halation, print and lenses. For packages/gpulook.
"""Loops of packages that solve.py turns into kernels of solve_look.metal. `Loop` comes from there."""

# A function of a package that does row y of a picture becomes a kernel for all rows. It
# finds its words itself, so the first word of a row, which `layer` wants, has no use.
ROW = 'y none'

LOOPS = {
    # grade
    'appleSource': Loop('grade.appleDarkBy', 0, temps='source'),
    'appleLight': Loop('grade.appleLight', 0, layer='j none'),
    'apple': Loop('grade.appleRow', 0, layer=ROW),
    'cinemaLight': Loop('grade.cinemaLight', 0, layer='j none'),
    'cinema': Loop('grade.cinemaRow', 0, layer=ROW),
    'scatter': Loop('grade.scatter', 1, temps='tail'),
}
