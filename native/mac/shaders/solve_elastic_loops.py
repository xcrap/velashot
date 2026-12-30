"""One independent strand, cell or node per thread. Carry only the live state back to the CPU."""

LOOPS = {
    'density': Loop('hairvolume.smooth', 0),
    'gatherHair': Loop('hairvolume.gather', 0),
    'strands': Loop('hair.simulate', 0),
    'hexApply': Loop('solidpcg.apply', 0),
    'hexGather': Loop('solidpcg.gather', 0, reduce={'dot': 'sum'}),
    'hexPrecondition': Loop('solidpcg.precondition', 0, reduce={'dot': 'sum'}),
    'predict': Loop('solid.predict', 0),
    'forces': Loop('solid.evaluate', 0),
    'correct': Loop('solid.correct', 0),
    'velocities': Loop('solid.update', 0),
    'pack': Loop('elastic.pack', 0),
}
