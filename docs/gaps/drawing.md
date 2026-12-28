# Vela gaps found while writing draw and font

Vela 0.7.0-dev on Apple Silicon, 28 December 2026. Every program below was run and the output is copied from that run. Timings are user CPU time on a machine that was busy with other builds.

**No miscompile found.** Line widths agree with Core Text to within 1e-7 of the point size for the system face, and glyph pixels agree with Core Text's outlines to 0.006 of full coverage. Most of that is the sampling error of the reference.

## Costly

### No `break` or `continue`

Parsing a font is mostly searching tables. The first version of `font` used `break` in four places.

```vela
fn main() {
    for i in 0..10 {
        if i == 3 { break }
    }
}
```

```text
g01.vel:3:21 [unused] expected an assignment or function call
```

`continue` gives the same text. The message reads as if `break` were a variable, so it does not say that the statement is missing from the language. **Workaround:** move the search into its own function and `return`, or carry a flag, or set the loop bound (`low = high` ends the binary search in `kerning`).

### Runtime errors have no location

```vela
fn third(d: u8[], at: u64) -> u64 {
    return d[at]
}

fn main() {
    d = heap(4)
    n = 2
    print(third(d, n * 3))
}
```

```text
runtime error: byte index out of bounds
```

A wrong offset in a 7.8 MB font ends with this line and nothing else. A function name, or the index and length, would be enough. **Workaround:** print the offsets by hand and bisect.

### A record cannot hold a buffer, or more than eight fields

An opened font is naturally one value: the bytes, the table offsets and the design position.

```vela
struct Font {
    data: u8[]
    size: u64
}
```

```text
g03.vel:2:5 [field_type] use a Blob, string, number or bool for a field
```

A record with nine numbers is refused as well.

```text
g04.vel:1:8 [field_limit] a struct must have between one and eight fields
```

**Workaround:** `font.Face` holds exactly eight offsets, and the bytes, the face and the design position travel as three separate arguments through every function. `spread` takes nine arguments and `load` seven. Offsets that did not fit are looked up again in the table directory for each glyph. The chosen weight had no place in the value that `font.system` returns, so it is stored as eight extra bytes after the font.

### Nothing can be kept between calls

There are no globals and the caller holds only the font's bytes, so `font.write` decodes the same glyphs again for every shutter sample. "Send" and "Receive" at 18 points take about 0.2 ms per line, or 3 ms for the eight samples of a frame. **Workaround:** none needed at this size. A film with paragraphs of text would need a cache that the caller owns and passes in as `mut`.

## Minor

### No `f64[]`

```vela
fn sum(a: f64[]) -> f64 {
    return a[0]
}
```

```text
g06.vel:1:14 [syntax_error] Expected ')', found '['
```

**Workaround:** `floatBits` and `fromBits` around every element. They cost nothing at run time. They do hide the formulas, and the type checker cannot tell an index from a coordinate in the same `u64[]`.

### A vector cannot be returned or chosen

```vela
fn build() -> vector {
    v = vector()
    push(mut v, 1)
    return move v
}
```

```text
g05.vel:1:4 [buffer_escape] a dictionary or vector cannot escape its function
```

Nor can a local name stand for one of two vectors.

```vela
    list = common
    if own.len > 0 { list = own }
```

```text
g25.vel:11:12 [buffer_copy] buffers cannot be copied, pass a loan or move an owner
```

**Workaround:** `pairTables` copies its vector into an array to return it, and `vary` repeats a block of six lines for the shared and the private point list.

### No conversion for signed fields inside a buffer

TrueType is big-endian and mostly signed 16-bit. The library has `scan.little64` and nothing for big-endian or narrow integers.

```vela
fn main() {
    a = heap(2)
    a[0] = 0xFF
    a[1] = 0x38
    n = i64(a[0] << 8 | a[1])
    print(n)
    print(i64(a[0] << 56 | a[1] << 48) >> 48)
}
```

```text
65336
-200
```

**Workaround:** `b16`, `b32`, `s8`, `s16` and `s32` in `font.vel`. Each byte has its own bounds check.

### No conditional expression, compound assignment or multiple results

```vela
    b = if a > 2 { 1 } else { 0 }
```

```text
g11.vel:3:9 [syntax_error] Expected a name, found 'if'
```

```vela
    c[0] += 1
```

```text
g23.vel:4:11 [syntax_error] Expected an expression, found '='
```

```vela
fn pair() -> (u64, u64) {
```

```text
g16.vel:1:14 [syntax_error] Expected a name, found '('
```

**Workaround:** assign a default and overwrite it, spell the target twice, and pack two numbers in one word (`decode` returns the code point and its length that way).

### No slices

```vela
    print(first(d[4..8]))
```

```text
g15.vel:7:20 [syntax_error] Expected ']', found '..'
```

**Workaround:** every reader takes the whole font and an absolute offset. That suits a font, whose tables refer to each other by offset.

### No named arguments

`draw.panel` takes six numbers of the same type in a row.

```vela
    print(shape(1.0, 2.0, h: 3.0, w: 4.0))
```

```text
g27.vel:6:28 [syntax_error] Expected ')', found ':'
```

Upstream passes a `PanelSpec` with field names and defaults, so a swapped width and height is visible there. **Workaround:** none.

### A symbolic link to a package is refused with a misleading message

With `packages` linked to a directory that holds `thing/thing.vel`:

```text
a.vel:1:8 [module_path] 'thing' must resolve to a sibling .vel file or a local package entry
```

The same directory copied into place works. Refusing links may be deliberate, but the message does not mention them. **Workaround:** copy the packages for every scratch build.

### Loops over doubles use one lane

```vela
fn flat(mut c: u64[], keep: f64, add: f64) {
    for i in 0..c.len {
        c[i] = floatBits(fromBits(c[i]) * keep + add)
    }
}
```

Scaling a 1080p canvas 400 times takes 0.82 s in Vela and 0.42 s in C with `clang -O2`, which uses both SIMD lanes. The three-channel loop in `draw.span`, written out per channel, takes 0.57 s against 0.43 s. The compiler already hoists the bounds checks out of both loops.
