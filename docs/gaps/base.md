# Vela gaps found while writing clock, color, canvas and png

Vela 0.7.0-dev on Apple Silicon, 28 December 2026. Every program below was run and the output is copied from that run. Timings are user CPU time on a machine that was busy with other builds.

**No miscompile found.** PNG output decodes to the input for every test image and stream. The sRGB table matches the direct formula at 100 values on each side of all 255 byte changes.

## Costly

### Built-in names are reserved inside packages

The contract asks for `canvas.clear`.

```vela
fn clear(mut c: u64[]) {
    c[0] = 0
}
```

```text
clear.vel:1:4 [reserved] 'clear' is a built-in function
```

The call would be `canvas.clear`, so nothing is ambiguous. `sort` fails the same way. **Workaround:** the function is `canvas.erase`, which breaks the agreed name for callers.

### Runtime errors do not say where they happened

```vela
fn read(a: u64[], i: u64) -> u64 {
    return a[i]
}

fn main() {
    a = array(4)
    print(read(a, 4))
}
```

```text
runtime error: array index out of bounds
```

There is no file, line, index or length. The same is true of `runtime error: byte exceeds 255`. **Workaround:** small functions and tests that name each case.

### No constants or static tables

```vela
const limit = 5
```

```text
const.vel:1:1 [syntax_error] Expected fn or struct, found 'const'
```

An array literal holds bytes only, so `[300, 5]` gives `[invalid_constant] byte exceeds 255`. **Workaround:** functions stand in for constants, and each call rebuilds its tables. `canvas.toRgb8` spends about 70 µs on its table, even for one pixel. `png.encode` rebuilds the CRC and DEFLATE symbol tables for each image.

### A record cannot hold a buffer

```vela
struct Writer {
    out: u8[]
    at: u64
}
```

```text
field.vel:2:5 [field_type] use a Blob, string, number or bool for a field
```

A compressor is mostly buffers that travel together. **Workaround:** pass each one. `png.block` takes 11 parameters, and the bit writer returns a new `Bits` record from every call while its buffer travels separately.

## Minor

### No break or continue, and the diagnostic does not say so

```vela
fn main() {
    for i in 0..9 {
        if i == 3 { break }
    }
}
```

```text
break.vel:3:21 [unused] expected an assignment or function call
```

`continue` gives the same message. **Workaround:** `while` with an extra condition. `png.search` sets its remaining tries to zero, and `clock.solve` sets its step count to the limit.

### Functions with f64 parameters are not inlined

```vela
fn mix(a: f64, b: f64, u: f64) -> f64 {
    return a + (b - a) * u
}

fn called(mut a: u64[], b: u64[]) {
    for i in 0..a.len { a[i] = floatBits(mix(fromBits(a[i]), fromBits(b[i]), 0.5)) }
}
```

`vela asm` shows `bl _mix` inside the loop. The same function on `u64` is inlined. Over 205 million elements the call takes 0.20 s and the expression written in place takes 0.14 s. **Workaround:** write the arithmetic in place in per-pixel loops such as `canvas.accumulate`.

### Simple array loops are not vectorized

```vela
fn add(mut a: u64[], b: u64[], w: f64) {
    if a.len != b.len { return }
    for i in 0..a.len { a[i] = floatBits(fromBits(a[i]) + fromBits(b[i]) * w) }
}
```

The loop handles one double at a time and checks both bounds each time. 100 passes over a 1080p canvas take 0.27 s, against 0.11 s for the same C loop at `-O3`. Setting every word to zero takes 0.20 s, against 0.03 s for `memset`. The built-in `clear` rejects arrays with `[type_mismatch] clear expects a vector`. **Workaround:** none needed at 2–3 ms per frame.

### An owned result cannot be passed straight to a call

```vela
fn main() {
    print(size(make()))
}
```

With `make() -> u8[]` and `size(a: u8[])`:

```text
nested.vel:11:16 [buffer_argument] expected a named u8[] argument
```

**Workaround:** bind the result to a local first.

### No view of part of a buffer, and a buffer cannot shrink

`sum(a[2..4])` gives `[syntax_error] Expected ']', found '..'`. **Workaround:** pass start and stop offsets. `png.encode` allocates for the worst case, then copies the finished file into a buffer of the exact size.

### Missing bit and byte operations

`trailingZeros(8)`, `leadingZeros(8)` and `scan.putLittle64(mut a, 0, 77)` all give `[unknown_function]`. `scan.little64` reads eight bytes at once, but nothing writes them. **Workaround:** `popcount((x & (0 - x)) - 1)` counts trailing zeros. `popcount` works but the README does not list it. The bit writer stores one byte at a time.

### A package cannot be checked on its own, and packages cannot be symlinked

With `packages/user/user.vel` importing `packages/leafy/leafy.vel`:

```text
$ vela check packages/user/user.vel
packages/user/user.vel:1:8 [missing_module] cannot load 'leafy.vel': No such file or directory (os error 2)
```

Imports resolve beside the entry file only. A `packages` symlink beside the entry gives `[module_path] 'leafy' must resolve to a sibling .vel file or a local package entry`. **Workaround:** copy the packages beside each test, as `./velashot test` does.

### No private functions

`priv fn hidden()` gives `[syntax_error] Expected fn or struct, found 'priv'`. Every helper is callable from outside, such as `png.adler` or `clock.solve`. **Workaround:** comments and the table in ARCHITECTURE.md.

### Small syntax gaps

- `n += 2` gives `[syntax_error] Expected an expression, found '='`.
- `b = if a > 2 { 1 } else { 0 }` gives `[syntax_error] Expected a name, found 'if'`.
- `f().r` gives `[syntax_error] Expected ')', found '.'`. Bind the record first.
- A function whose last statement is `fail("bad")` gives `[missing_return]`, so it needs a return that never runs.
