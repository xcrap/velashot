"""Loops of the packages that become kernels of gpueffect. `Loop` comes from solve.py."""
# One thread for each pixel of a plate: `per` pixels a row of `size` words, from `base` on.
row = 'y_ from'
LOOPS = {
    'invert': Loop('effect.invertRow', layer=row),
    'chroma': Loop('effect.chromaRow', layer=row),
    'luma': Loop('effect.lumaRow', layer=row),
    'select': Loop('effect.selectRow', layer=row),
}
