"""Loops that solve.py extracts from packages/mpm for the three stages of each substep."""

LOOPS = {
    # The first half of `scatter`. mpm_send keeps what a particle brings to its nodes.
    'settle': Loop('mpm.scatter', 0, 1, 'send list cells', own='s=57', stop='bx', change=[
        ('float z = (real_of(w[p + 2u]) - oz) * inverse;', '''float z = (real_of(w[p + 2u]) - oz) * inverse;
    mpm_send(w, send + SEND * index_, list, cells, index_, float3(x, y, z), float4(mass, mx, my, mz), float3(a00, a10, a20), float3(a01, a11, a21), float3(a02, a12, a22));''')], inside={
        # The seventh digit is a float's last.
        'mpmsvd.turn': [('size <= 1e-15f * sqrt(alpha * beta)', 'size <= 1e-7f * sqrt(alpha * beta)')],
        'mpmsvd.split': [('s1 > 1e-14f', 's1 > 1e-7f'), ('size <= 1e-12f', 'size <= 1e-4f')]}),
    'drive': Loop('mpm.drive', 0, 3, whole='nz ny nx', reduce={'active': 'count'}),
    'gather': Loop('mpm.gather', 0),
}
