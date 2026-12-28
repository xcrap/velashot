# Vela gaps found while writing bsdf, trace and grade

Vela 0.7.0-dev on Apple Silicon, 28 December 2026. Every program below was run and the output is copied from that run. Times are user CPU seconds, three runs each, on a machine that was busy with other builds. C comparisons use `clang -O2`.

**No miscompile found.** 120 BSDF evaluations, both grades on a 43 x 26 plate and the 98,304 entries of the sample table agree with independent Python versions. The traced picture is bit-identical for 1, 3, 8, 21 and 30 jobs.

## Costly

### Calls that take or return doubles are never inlined

Needed: small helpers for the shading math, such as `disk`, `fresnel`, `num.max` and `vec.dot`.

```vela
struct Pair { a: f64, b: f64 }

fn spot(a: f64, b: f64) -> Pair {
    return Pair(a * b, a + b)
}

fn called(n: u64) -> f64 {
    sum = 0.0
    for i in 0..n {
        p = spot(0.25, sum * 0.5)
        sum = p.b - p.a * 0.125
    }
    return sum
}

fn main() {
    print(called(100000000))
}
```

This takes 1.36 s. With the two expressions written in the loop it takes 0.70 s and prints the same number. In the assembly the arguments and both results travel through integer registers:

```text
    fmov x23, d0
    mov x0, x22
    mov x1, x23
    bl _spot
    mov x24, x0
    mov x25, x1
    mov x16, x24
    fmov d16, x16
```

Workaround: the hottest expressions in `bsdf.setup`, `bsdf.eval` and `trace.path` are written out by hand, which makes them longer than they should be. The small helpers that remain still show up in a profile of a Celadon frame: `num.max`, `bsdf.sat`, `num.min`, `vec.dot` and `num.mix` together take 9% of the samples. geometry.md measures the same gap in the ray walk.

### No threads and no shared memory

Needed: render rows on several cores into one picture.

```vela
fn work(mut out: u64[], from: u64) {
    out[from] = 1
}

fn main() {
    out = array(8)
    spawn work(mut out, 0)
    print(out[0])
}
```

```text
thread.vel:7:11 [syntax_error] Expected a newline or '}' after the statement, found 'work'
      spawn work(mut out, 0)
            ^
```

Workaround: `trace.spread` forks through the native `host` package. Each child writes its rows to a file in `/tmp`, and the parent reads and deletes them. Every denoiser pass does this again, because children cannot see each other's results. The worker split, the file names and the byte conversion are 55 lines that a parallel loop over rows would replace.

### A record holds eight scalars at most, and no records

Needed: a surface with its frame, colors and lobe weights, and the state of a path.

```vela
struct Surface { nx: f64, ny: f64, nz: f64, r: f64, g: f64, b: f64, metal: f64, rough: f64, ior: f64 }
```

```text
nine.vel:1:8 [field_limit] a struct must have between one and eight fields
```

```vela
struct V3 { x: f64, y: f64, z: f64 }
struct Ray { from: V3, along: V3 }
```

```text
nest.vel:2:14 [field_type] use a Blob, string, number or bool for a field
```

Workaround: a `u64[]` with numbered slots. `bsdf` keeps 48 words for a surface, `trace` keeps 16 for a sample and 18 for a pixel. The meaning of `s[33]` lives in a comment, every access needs `fromBits` or `floatBits`, and a wrong index is a wrong picture instead of a compile error. This made the shading code the hardest part to read.

## Minor

### No constants and no tables of numbers

```vela
fireflyLimit = 18.0

fn main() {
    print(fireflyLimit)
}
```

```text
const.vel:1:1 [syntax_error] Expected fn or struct, found 'fireflyLimit'
```

An array literal holds bytes only:

```vela
fn main() {
    columns = [0x1A2B3C4D5E6F, 7]
    print(columns[0])
}
```

```text
table.vel:2:16 [invalid_constant] byte exceeds 255
```

Strings have no numeric escapes either, so they cannot carry raw bytes:

```vela
fn main() {
    s = "\x03"
    print(s[0])
}
```

```text
escape.vel:2:10 [invalid_escape] Unknown string escape
```

Workaround: functions without parameters for constants. The 88 generator words of the sample net are one long hexadecimal string that `trace.hex` decodes on every render.

### No bit reversal

Needed: the Sobol digits of every random number are reversed after scrambling.

Reversing 32 bits with five shift-and-mask steps, 200 million times, takes 0.37 s. C with `__builtin_bitreverse32`, which is one `rbit` instruction, takes 0.07 s. `trace.reverse` is 2% of a Celadon frame.

Workaround: the shift-and-mask version.

### No bulk copy between words and bytes

Needed: write a `u64[]` to a file and read it back.

```vela
for i in 0..n {
    w = words[i]
    for k in 0..8 { data[i * 8 + k] = (w >> (k * 8)) & 255 }
}
```

Ten passes over 4 million words take 0.13 s. `memcpy` in C takes 0.01 s or less. `scan.little64` reads eight bytes at once, but nothing writes them.

Workaround: the loop above. The cost is small next to tracing.

### A buffer name cannot be bound twice, even on one branch

```vela
m = finish(0)
if m[1] == 0 { m = finish(1) }
```

```text
rebind.vel:9:20 [buffer_rebind] use a fresh name for a new buffer
      if m[1] == 0 { m = finish(1) }
                     ^
```

Workaround: choose an index or a parameter first, then make a single call.

### An owned result cannot be passed straight to a call

`pack` returns a `u8[]` and `total` takes one:

```vela
print(total(pack(3)))
```

```text
argument.vel:12:17 [buffer_argument] expected a named u8[] argument
```

Workaround: a local name for each step, such as `data = pack(part)` before `host.write(name, data)`.

### Division by zero stops the program for doubles

```vela
fn main() {
    d = array(1)
    slope = 1.0 / fromBits(d[0])
    print(slope)
}
```

```text
runtime error: division by zero
exit 70
```

Path tracers commonly let an infinite or undefined value through and drop the sample at the end. Here one grazing ray would end the whole render, without saying where.

Workaround: every divisor in `bsdf` and `trace` is bounded or tested first.

### No conversion from text to a number

```vela
fn main() {
    print(parse(arg(1)))
}
```

```text
parse.vel:2:11 [unknown_function] undefined function 'parse'
```

The README lists no other name for it. Workaround: a loop over digits in each test scene that takes arguments.
