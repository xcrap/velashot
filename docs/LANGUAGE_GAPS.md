# What Vela was missing for this port

Ranked by how much each gap cost while porting part of Bloodshot. Checked with Vela 0.7.0-dev on 28 December 2026, using the working tree at `~/www/vela`. Every diagnostic is copied from a run. More programs and workarounds are in [gaps/](gaps/).

Constants, enums and `match` (item 5) and crash locations (item 8) are being built in other Vela sessions. The Vela session reproduced the diagnostics it tried from items 1, 2, 3, 5, 6, 7 and 10. It did not check the timings in item 9 or the worker limits in item 4.

No gap stopped the port. Items 3 and 4 would have, without a [C adapter](../native/host.c) of about 100 lines.

## Costly

### 1. Records cannot hold records, buffers or callbacks, or more than eight fields

```vela
struct Ray { origin: V }                 // [field_type] use a Blob, string, number or bool for a field
struct Mesh { points: u64[] }            // [field_type] the same
struct Film { draw: fn(u64) -> u64 }     // [syntax_error] Expected a name, found 'fn'
// nine f64 fields                          [field_limit] a struct must have between one and eight fields
```

Meshes, cameras, materials and the scene are flat `u64[]` arenas with offsets kept in a document. `film.run` takes ten positional arguments and `png.block` takes eleven. The compiler cannot catch a wrong offset.

### 2. No float arrays

```vela
a = array(2)
a[0] = 1.5                               // [type_mismatch] expected u64, found f64
path = [0.5, 1.25]                       // [type_mismatch] expected u64, found f64
fn first(x: f64[]) -> f64                // [syntax_error] Expected ')', found '['
```

Every pixel, vertex and audio sample passes through `floatBits` and `fromBits`. There is no `f32` either, so canvases and tracks take twice the memory and `f32` rounding is done by hand.

### 3. No binary files and no way to start a program

```vela
writeBytes("out.bin", b)                 // [unknown_function]
readFile("b.bin")?                       // at run time: expected NUL-free UTF-8 text
```

PNG, WAV, fonts and running `ffmpeg` all go through C.

### 4. Workers cannot share memory

A `net.spawn` handler receives only a socket, and a job is limited to 65,536 bytes of text each way. The renderer calls `fork` from C so that children inherit the scene, then passes rows back through temporary files, once for the picture and again for every denoiser pass. A parallel loop over a borrowed buffer would replace all of it.

### 5. No constants, number tables, enums or match

```vela
const PORT = 36.0                        // [syntax_error] Expected fn or struct, found 'const'
enum Ease { In }                         // [syntax_error] Expected fn or struct, found 'enum'
[9600, 11200]                            // [invalid_constant] byte exceeds 255
```

Functions stand in for constants, and tables are rebuilt on every call.

### 6. A function cannot change a record

```vela
fn step(mut f: Filter, x: f64) -> f64    // [parameter] use mut only for collections, and pass scalars by value
```

Audio filter state is written out by hand in each loop. A slip between channels still compiles.

### 7. Buffers are hard to pass around

```vela
fn build() -> vector                     // [buffer_escape] a dictionary or vector cannot escape its function
total(a[2..4])                           // [syntax_error] Expected ']', found '..'
for pass in 0..2 { t = limit(t) }        // [buffer_rebind] use a fresh name for a new buffer
size(make())                             // [buffer_argument] expected a named u8[] argument
fn[pixels](i) { ... }                    // [capture_type] capture text, numbers or booleans only
```

### 8. Runtime errors have no location

`read(a, 4)` on a four-word array prints `runtime error: array index out of bounds`, with no file, line, index or length.

### 9. Numeric code needs hand tuning

| Loop | Vela | Reference |
| --- | --- | --- |
| Ray through the scene tree, using `num.min` and `num.max` | 300 ns primary, 566 ns bounce | 149 and 308 ns in Vela with the comparisons written in place |
| True-peak filter, 240 s of stereo | 0.44 s | clang 0.14 s scalar, 0.09 s at `-O2` |
| Scale a 1080p canvas, 400 times | 0.82 s | clang 0.42 s at `-O2` |
| Add two 1080p canvases, 100 times | 0.27 s | clang 0.11 s at `-O3` |

Four causes were seen in the generated assembly or by changing one thing at a time. All timings come from a busy machine.

- **Small `f64` functions are never inlined.** The same function on `u64` is. Each call also moves every live double out of the floating-point registers. A loop of 100 million calls that return a two-field record takes 1.36 s, and 0.70 s with the expressions written in place.
- **Registers go to whichever value is defined first.** Loop-wide values take them and the innermost loop spills to the stack. Removing three such integers took a primary ray from 275 to 182 ns.
- **No minimum, maximum or select for `f64`.** An `if` on doubles is a branch that random rays mispredict. Choosing through a `u64` helper took a bounce ray from 402 to 308 ns.
- **Loops over doubles are not vectorized.**

The ray walk ended up as one 200-line function that cannot use the vector package.

### 10. No break or continue

```vela
if i == 3 { break }                      // [unused] expected an assignment or function call
```

`continue` gives the same message, which does not say that the statement does not exist. Four of the five agents on this port ran into it.

### 11. No small word storage on the stack, and no state between calls

`array(64)` calls `calloc` every time, and `bytes(64)` holds only bytes. An array for each ray made primary rays 178 ns instead of 143. There are no globals, so `font.write` decodes the same glyphs again for each of eight shutter samples.

## Minor

- **Packages.** Built-in names such as `clear` and `sort` are reserved inside packages: `[reserved] 'clear' is a built-in function`. Imports resolve only beside the entry file, so tests cannot live in `tests/` and a package cannot be checked alone. A symbolic link to a package is refused with a message that does not mention links. There are no private functions.
- **Results.** `f().ok` is a syntax error. There is no built-in conversion from text to a number. An imported module whose `main` uses `?` is rejected with `[propagation]`. `fail` cannot be observed by a test in the same process.
- **Syntax.** There is no `+=`, no `if` expression, no default or named arguments, no multiple results and no `%` for `f64`. `for c in arg(1)` needs a name first. Number parameters cannot be reassigned.
- **Dictionaries.** Values are always `u64`, so text values need a second list.
- **Division.** Dividing an `f64` by zero stops the program. This is documented, but the usual ray and box test relies on infinity.
- **Bytes.** Nothing copies words to bytes in bulk, and strings have no numeric escapes such as `\x03`.
- **Arguments.** An empty argument and a missing one both read as `""`.
- **Bits.** Bit reversal, `trailingZeros`, `leadingZeros`, a little-endian store, and big-endian or signed narrow loads are missing. Reversing 32 bits by shifts 200 million times takes 0.37 s, against 0.07 s for the one instruction in C. `popcount` and `print` of an `f64` work but are undocumented. `text(2.9)` prints `2.8999999999999999`.

## What worked well

- No miscompile was found. The Copper Relay soundtrack matches a C transliteration of upstream in every one of 240,000 samples.
- The type and buffer diagnostics quoted above were specific enough to fix each problem on the first try.
- A build takes well under a second, which made small experiments cheap.
