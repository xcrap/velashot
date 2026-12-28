# Vela gaps found while writing mesh, world and camera

Vela 0.7.0-dev on Apple Silicon, 28 December 2026. Every program below was run and the output is copied from that run. Ray timings are user CPU time for each ray, the best of seven interleaved runs of 1 million rays on a machine that was busy with other builds. The scene is Celadon's cup, foot ring and sweep, 19,108 triangles. "Bounce" means a random direction from a surface, "shadow" means `world.blocked` towards the key light.

**No miscompile found.** About 13,000 rays agree with a brute-force search that uses a different triangle formula, and every variant timed below returned the same hits and the same sum of distances.

## Costly

### Small floating-point functions are never inlined, and a call evicts every live double

```vela
fn larger(a: f64, b: f64) -> f64 {
    if a > b { return a }
    return b
}

fn called(data: u64[], scale: f64) -> f64 {
    best = 0.0
    for i in 0..data.len { best = larger(best, fromBits(data[i]) * scale) }
    return best
}
```

The loop body from `vela asm`:

```text
    ldr d16, [x19, x24, lsl #3]
    fmov d1, x21
    fmul d0, d16, d1
    fmov x25, d0
    mov x0, x22
    mov x1, x25
    bl _larger
    mov x22, x0
```

The same function with `u64` parameters is inlined as a conditional move. With `f64` it stays a call, and so do functions that return a record, such as `vec.sub`. Every value that lives across the call moves to an integer register or the stack. Over 4,096 words repeated 50,000 times this loop takes 0.27 s, against 0.14 s with the comparison written in place.

In the ray walk, replacing the inline minimum and maximum with `num.min` and `num.max` costs:

| | Primary | Bounce | Shadow |
| --- | --- | --- | --- |
| Written in place | 149 ns | 308 ns | 187 ns |
| `num.min` and `num.max` | 300 ns | 566 ns | 349 ns |

**Workaround:** `world.walk` is one 200-line function without calls, apart from a `u64` helper that is inlined. The box test appears twice, the triangle setup twice, and none of it can use `vec`.

### Registers go to whichever value is defined first

The allocator walks the values in order of definition and never takes a register back. Values that live through a loop are defined before it, so they fill the registers and the short-lived values of the innermost loop go to the stack. The first version of the walk had this in its box test:

```text
    ldr x0, [sp, #56]
    add x16, x0, x10
    str x16, [sp, #80]
    ldr x0, [sp, #80]
    cmp x0, x9
    b.hs Ltrap2
    ldr x1, [sp, #80]
    ldr x16, [x8, x1, lsl #3]
    str x16, [sp, #88]
```

Removing three loop-wide integers from a later version, with the same tree and the same tests, took a primary ray from 275 to 182 ns and a bounce from 477 to 414 ns. Those two figures come from separate runs, not interleaved ones.

**Workaround:** count live values by hand. The walk keeps a second copy of the tree in a layout that needs fewer offsets, recomputes the hit weights at the end, and packs a leaf's offset and count in one word. The result still depends on register pressure that nothing in the source shows.

### No fixed-size word storage on the stack

`array(64)` calls `calloc` and `free` even for a constant size. `bytes(n)` lives on the stack but holds bytes:

```vela
fn main() {
    stack = bytes(64)
    stack[0] = 300
    print(stack[0])
}
```

```text
words.vel:3:16 [invalid_constant] byte exceeds 255
```

Three ways to remember unvisited nodes, with everything else equal:

| | Primary | Bounce | Shadow |
| --- | --- | --- | --- |
| `array(128)` for each ray | 178 ns | 310 ns | 214 ns |
| `bytes(256)`, four bytes for each node | 151 ns | 309 ns | 180 ns |
| One bit for each level in a `u64`, plus parent links | 143 ns | 277 ns | 165 ns |

**Workaround:** the third, which limits the tree to 63 levels and stores a parent offset in each block.

### No minimum, maximum or select for doubles

```vela
fn main() {
    a = 2.0
    print(u64(max(a, 3.0)))
}
```

```text
maxf.vel:3:15 [unknown_function] undefined function 'max'
```

An `if` on doubles compiles to a branch, which random rays mispredict. A `u64` helper does become a conditional move:

```vela
fn pick(test: bool, yes: u64, no: u64) -> u64 {
    if test { return yes }
    return no
}
```

`fromBits(pick(t > near, floatBits(t), floatBits(near)))` takes a bounce from 402 to 308 ns and a primary ray from 177 to 149 ns, despite moving both values between register files. `fmin` and `fmax` would avoid that move too. **Workaround:** `pick`.

## Minor

### No `break` or `continue`

```vela
fn main() {
    for i in 0..9 {
        if i == 3 { break }
        print(i)
    }
}
```

```text
brk.vel:3:21 [unused] expected an assignment or function call
```

`continue` gives the same message, which does not say that the statement is missing from the language. **Workaround:** flags such as `settle` in the walk, and nested `if` blocks.

### A returned buffer cannot be passed straight to a function

```vela
fn make() -> u64[] {
    return array(3)
}

fn count(data: u64[]) -> u64 {
    return data.len
}

fn main() {
    print(count(make()))
}
```

```text
temp.vel:10:17 [buffer_argument] expected a named u64[] argument
```

`world.place(mut tris, mesh.panel(), ...)` fails for this reason. **Workaround:** name every mesh first.

### Division by zero stops the program for doubles

```vela
fn slope(x: f64) -> f64 {
    return 1.0 / x
}

fn main() {
    print(slope(0.0) > 1.0)
}
```

```text
runtime error: division by zero
```

This is documented. The usual box test relies on an infinite slope for a ray parallel to an axis. **Workaround:** a slope of 1e30 for components below 1e-30, and a guard before every division.

### `for` does not accept a call

```vela
fn main() {
    for c in arg(1) { print(c) }
}
```

```text
each.vel:2:14 [invalid_loop] Expected an array name or a start..end range
```

**Workaround:** assign the string first.

### A linked package directory is reported as missing

With `packages/one` as a symbolic link to a directory that holds `one.vel`:

```text
link/main.vel:1:8 [module_path] 'one' must resolve to a sibling .vel file or a local package entry
```

Refusing the link may be deliberate, but the message does not mention it. **Workaround:** copy the packages, as `./velashot test` does.
