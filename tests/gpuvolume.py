"""Verify the scene upload on mixed raw indices, double samples and partial chunks."""
from pathlib import Path
import subprocess
import sys

stage = Path(sys.argv[1]).resolve()
mac = Path(__file__).resolve().parents[1] / 'native/mac'
source = stage / 'pack.c'
source.write_text(r'''
#include "wide_upload.h"
#include <assert.h>
#include <stdlib.h>

int main(void) {
    size_t n = 2 * WIDE_CHUNK + 7;
    uint64_t *a = calloc(n, sizeof *a);
    uint32_t *b = calloc(n, sizeof *b);
    assert(a && b);
    for (size_t i = 0; i < n; ++i) {
        double x = ((int)(i % 1025) - 512) / 193.0;
        memcpy(a+i, &x, sizeof x);
        if (i % 5 == 0) a[i] = (uint32_t)(0xfffffff0u + i);
    }
    const double edges[] = {-0., 0., 1e-300, -1e-300, 1.2e-38, -1.2e-38,
                            3.4e38, -3.4e38, 1e300, -1e300, INFINITY, -INFINITY, NAN};
    memcpy(a + WIDE_CHUNK - 3, edges, sizeof edges);
    wide_copy(b, a, n);
    for (size_t i = 0; i < n; ++i) assert(b[i] == narrow(a[i]));
    uint64_t before = wide_digest(a, n);
    assert(before == wide_digest(a, n));
    for (size_t i = 0; i < n; i += WIDE_CHUNK) {
        a[i] ^= 1;
        assert(before != wide_digest(a, n));
        a[i] ^= 1;
    }
    a[n-1] ^= 1;
    assert(before != wide_digest(a, n));
    free(a);
    free(b);
}
''')
subprocess.run(['clang', '-O2', '-fblocks', '-I', str(mac), str(source), '-o', 'pack'], check=True, cwd=stage)
subprocess.run(['./pack'], check=True, cwd=stage)
