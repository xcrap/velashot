"""One thread for each column of packages/sand. The CPU visits only the moving spans."""
LOOPS = {
    'receive': Loop('sand.sweep', 4, 2, whole='nz nx'),
    'gather': Loop('sand.sweep', 6, 2, whole='nz nx'),
}
