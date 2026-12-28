# Vela gaps found while porting the sound packages

These come from writing `sfx`, `loudness` and `wav` with Vela 0.7.0-dev. Each program below was run and the output copied.

**No miscompile found.** The Copper Relay raw mix, master and 16-bit samples match a C transliteration of upstream, built with clang and real `float`, in every bit (240,000 samples). A second, louder mix differs in 11 of 288,000 samples by at most 8e-26, where the two math libraries round differently.

No gap blocked the work.

## Costly

### Numeric loops run slower than clang

Needed: a true-peak meter that applies three 12-tap filters to every sample.

```vela
fn half(x: u64[], n: u64) -> f64 {
    a = fromBits(x[n + 11]) * -0.000877961502 + fromBits(x[n + 10]) * 0.006791864312
    // ten more terms
    return num.abs(a)
}
```

Observed on 240 s of stereo audio, user CPU, best of seven runs with other builds active, setup time subtracted. The C uses the same arithmetic without fused multiply-adds.

| Loop | Vela | clang -O2, scalar | clang -O2 |
| --- | --- | --- | --- |
| `loudness.truePeak` | 0.44 s | 0.14 s | 0.09 s |
| `loudness.integrated` | 0.12 s | 0.08 s | 0.08 s |

I did not separate the cost of bounds checks from the rest. Workaround: the master computes the oversampled peaks once and scales them for each limiter pass, where upstream filters again. The 2.5 s relay renders and masters in 0.03 s, so a short film does not notice.

### Records cannot be changed by a function and hold no more than eight fields

Needed: a filter that owns its memory, as in `y = step(mut filter, x)`.

```vela
struct Filter {
    b: f64
    z1: f64
    z2: f64
}
fn step(mut f: Filter, x: f64) -> f64 {
    y = f.b * x + f.z1
    f.z1 = f.z2
    return y
}
```

```text
mutrecord.vel:6:13 [parameter] use mut only for collections, and pass scalars by value
```

A ninth field gives `[field_limit] a struct must have between one and eight fields`. Workaround: filter memory lives in separate locals and each step is written out. `anticipationRiser` holds eight such numbers and repeats the filter lines four times. The eight resonators of `strike` use offsets into a `u64[]`. A copy-paste slip between channels compiles, so the test has to catch it.

### No single-precision type

Needed: upstream's `f32` samples and decibel arithmetic, to match its bits.

```vela
fn half(x: f32) -> f32 {
    return x * 0.5
}
```

```text
f32.vel:1:4 [unknown_type] unknown struct 'f32'
  fn half(x: f32) -> f32 {
     ^
```

The caret points at the function name, not the type. Workaround: `loudness.single` rounds a double to the nearest `f32` by adding and subtracting a large number. It matched Python's `struct` rounding on 20,000 values, including ties and subnormals. Tracks take twice the memory and every rounding point must be written by hand.

### No constants or tables of numbers

Needed: the resonance tables of five materials, 26 numbers each.

```vela
fn main() {
    ratios = [1.0, 2.756, 5.404]
    print(ratios.len)
}
```

```text
floatlist.vel:2:15 [type_mismatch] expected u64, found f64
```

`[9600, 11200]` gives `[invalid_constant] byte exceeds 255`, since a list literal is always bytes, and `const RATE = 48000` is a syntax error. Workaround: `material` allocates and fills an array on every strike through a ten-argument helper. The interpolation filters have their 35 coefficients typed into the expressions.

## Minor

### Arrays hold only words

`fn first(x: f64[]) -> f64` gives `[syntax_error] Expected ')', found '['`, and `x[0] = 0.5` gives `[type_mismatch] expected u64, found f64`. Every sample access needs `fromBits` or `floatBits`. Forgetting one is usually a type error, but copying the wrong word is not.

### A buffer variable cannot take a new buffer

```vela
fn limit(x: u64[]) -> u64[] {
    out = array(x.len)
    return move out
}
fn main() {
    t = array(4)
    for pass in 0..2 { t = limit(t) }
    print(t.len)
}
```

```text
moveback.vel:7:24 [buffer_rebind] use a fresh name for a new buffer
```

`a = move b` onto an existing name gives the same code. Workaround: `limit` writes into a `mut out` parameter that the caller allocates once.

### No break or continue

```vela
fn main() {
    for i in 0..10 {
        if i == 3 { break }
        print(i)
    }
}
```

```text
brk.vel:3:21 [unused] expected an assignment or function call
```

The message does not say that the statement is missing from the language. `continue` gives the same one. Workaround: the polishing loop of `loudness.master` sets its counter to the limit, and `search` returns early.

### `fail` cannot be observed

Needed: a test that `wav.encode16` rejects NaN. `fail("not finite")` prints and ends the process, and no construct recovers from it. Workaround: the test forks with `host.fork`, encodes in the child and expects a failed exit. Without the native adapter this would need a second program. The contract returns `u8[]`, and `Result<u8[]>` is rejected with `[result_type] a Result can carry text, a Blob, a number, a bool or a struct`. A `Result<Blob>` would work at the cost of a copy.

### Runtime errors carry no location

```vela
fn read(x: u64[], n: u64) -> u64 {
    return x[n + 11]
}
fn main() {
    a = array(8)
    print(read(a, 4))
}
```

```text
runtime error: array index out of bounds
```

Division by zero behaves the same way, including for `f64`, where IEEE arithmetic would give infinity. Workaround: `whoosh` returns before dividing by an empty length.

### A package cannot be checked in place

`vela check packages/sfx/sfx.vel` looks for `num.vel` beside the file and stops with `[missing_module] cannot load 'num.vel'`. A stage that links to the package folders fails too: `[module_path] 'loudness' must resolve to a sibling .vel file or a local package entry`. Workaround: check a small program at the project root, or copy the packages.

### Small things

- A field of a returned record needs a name first. `pan().l` gives `[syntax_error] Expected ')', found '.'`.
- There are no default arguments. `seed: u64 = 0` is a syntax error, so every whoosh passes a seed.
- `if` is not an expression. `tail = if k > 2 { 1.0 } else { 0.5 }` gives `[syntax_error] Expected a name, found 'if'`.
- `text(x)` and `print(x)` accept an `f64` and print 17 significant digits. The language guide mentions only `u64`, so I first printed bits.
