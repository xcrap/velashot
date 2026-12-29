# What Vela lacks for this port

Checked on 29 December 2026 with Vela 0.8.0-dev (commit b79c94c). Every program below was compiled that day, and the messages are copied from the compiler. The port then had 553 packages with about 299,000 lines, and the counts come from a search through them.

**Times** are processor seconds, the best of five runs taken in turns, except in sections 3 and 4. The Mac was busy with other builds the whole time, with a load average between 36 and 61. The main loops of sections 2, 6, 7 and 9 ran again at a load of 18 to 27 and gave similar ratios. Compare times within a table, not across tables. C is `clang -O2`.

No gap stopped the port. The first five sections cost by far the most.

## Errors in the compiler

### A function of the program can replace one of the system

A function in the main file of a program is linked under its plain name. If C code in the same program calls a system function of that name, it gets the Vela function instead. There is no message. With this C function in a `--native` file, `pipe` fails, while the same program with `tube` in place of `pipe` works:

```c
uint64_t vx_ext_tryPipe(void) { int p[2]; return pipe(p) == 0; }
```

```vela
extern fn tryPipe() -> u64
fn pipe(n: u64) -> u64 { return n + 1 }
fn main() { print(text(tryPipe()) + " " + text(pipe(1))) }     // 0 2, and 1 2 with `tube`
```

In a film, a function named `pipe` stopped every worker with "cannot start a worker process". `vela asm` shows the cause: `.globl _pipe`, but `.globl _vx_user.getpid`. So Vela renames some names, and refuses others such as `malloc` and `write`, but not all of them. Of 83 names tried, these stay plain and exist in macOS:

`abs access alarm ceil chdir clock cos div dup environ err exp floor index j0 j1 jn labs link log mkdir mmap munmap nice pause pipe pow raise rand random remove rename rmdir round select setenv shutdown signal sin sleep stat sync system tan time times truncate unlink wait warn y0 y1 yn`

The prefix `vx_user.` for every function of the main file would solve it. Vela's own test scripts expect that prefix on Linux. Functions in packages are not affected: `pk.pipe` leaves the system's `pipe` alone.

### Random programs

**No crash and no wrong result found.** 20,000 randomly damaged programs all got a normal diagnostic, without a crash or a hang. 5,463 random valid programs printed exactly what Python worked out for them. They cover whole and floating-point arithmetic, loops with `break` and `continue`, buffers, small functions and records in records. They do not cover text, closures, `view`, `Result` or jobs.

### Messages that mislead

| Program | Message | What is wrong |
| --- | --- | --- |
| `r = [1.0, 2.756]` | `[type_mismatch] expected u64, found f64`, hint `Use u64(...) or f64(...) on one side` | Following the hint compiles and gives the bytes 1 and 2. The message should say that a list holds bytes |
| a program `num.vel` with `import num`, beside `packages/num` | `[import_cycle] cyclic import: num -> num` | The program hides the package. With a large package this gave six cycles, all in files without a mistake |
| `contains(m, 3)` with a `wordMap` | `[buffer_copy] buffers cannot be copied, pass a loan or move an owner` | Nothing is copied. It should name `hasKey` |
| `a == b` with two records | `[type_mismatch] expected u64, found V` | It should say that records cannot be compared |
| `for r in rows` with `vectors` | `[not_buffer] 'rows' must be a u8[]` | A loop also takes `u64[]`, `f64[]` and `vector` |
| `load()?` in the `main` of an imported file | `[propagation] use ? in main or a function returning Result` | It is in `main` |
| `void = 2`, `in = 2` | `[syntax_error] Expected a name, found 'void'` | It does not say that the word is reserved |
| `each(fn(i) { ... })` | `[syntax_error] Expected '[', found '('` | It should say to write `fn[](i)` |
| a package folder that is a symbolic link | `[module_path] 'one' must resolve to a sibling .vel file or a local package entry` | It does not say that links are refused |
| `fn clear(x: f64)` in a package | first `[borrow_mode] add mut before 'x' for clear` at each call, then `[reserved] 'clear' is a built-in function` | The cause comes last |

`vela explain` gives `the inliner does not take a helper that uses f64 or a conversion` when an `f64` helper stays a call. The compiler does inline others, so the real reason is a record, or a call inside the helper.

One trap compiles without any message. A list with computed values is a list of bytes, and it stops only when a value is large:

```vela
head = [0, 0, size]     // at run time: byte exceeds 255 at listwords.vel:4:19 (value 1920)
```

## Solved since the first list

The numbers are those of the first list, because some port documents still use them.

| First list | Today |
| --- | --- |
| 1 Records in records | One level works, for numbers, bools and enums within eight words. The rest is in section 1 |
| 2 No float arrays | `floats(n)` and `f64[]` |
| 3 No binary files | `readBlob` and `writeBlob`. Starting a program still needs C |
| 4 Workers share no memory | Open, section 3 |
| 5 Constants, enums, `match` | Solved. Tables of numbers are open, section 7 |
| 6 A function cannot change a record | Open, section 1 |
| 7 Passing buffers around | `view` lends a part of a `u8[]`. The rest is open, sections 1 and 5 |
| 8 Runtime errors without a location | Solved: `array index out of bounds at where.vel:2:14 (index 4, length 4)` |
| 9 Numeric code needs tuning by hand | Small `f64` functions with plain numbers are inlined. The rest is open, sections 2 and 6 |
| 10 `break` and `continue` | Solved |
| 11 Small word storage on the stack | Open, section 9 |

Also solved: messages for `+=`, `if` as a value, `f32` and `f().x` now say what to write, `vela fix` makes many of the edits, a buffer can be zeroed or scaled with `for mut x in a`, and C inputs may use `vx_ok` in programs without results.

## Still missing, by cost

### 1. Records cannot hold buffers, and functions cannot take part of a buffer

```vela
struct Mesh { points: f64[], count: u64 }   // [field_type] use a Blob, string, number, bool or enum for a field
struct Frame { x: V, y: V, z: V }           // [field_limit] a struct and its nested fields must fit in eight words
fn step(mut f: Filter, x: f64) -> f64       // [parameter] use mut only for collections, and pass scalars by value
push(mut list, V(1.0, 2.0))                 // [type_mismatch] expected u64, found V
total(view(a, 4, 2))                        // a is an f64[]: [buffer_argument] expected a named f64[] argument
add(w, 0, mut w, 4)                         // [borrow_conflict] 'w' needs exclusive access for this call
```

**Workaround:** everything larger than eight numbers is a flat `u64[]` or `vector` with offsets: scenes, meshes, worlds, filters, projects. 3,023 functions in 439 packages take a buffer and an offset into it. Numbers go through `fromBits` and `floatBits` 21,003 times, because such a buffer mixes counts and doubles. 470 functions have more than eight parameters, and the longest has 26.

**Cost:** the most of all gaps. A wrong offset compiles and gives a wrong picture. The meaning of `s[33]` is only in a comment. Growing lists inside one buffer are managed by hand, about 30 for each cloth world.

**Would gain:** nearly every package, first `rigidbase`, `xpbd`, `material`, `effect`, `layer`, `meshops`, `stage`, `traceplan` and `linalg`.

**Most useful first step:** a record type over a buffer, so that `body[i].mass` reads a named field of a `u64[]` or `f64[]`. Then views of `u64[]` and `f64[]`, including two separate parts of one buffer, one of them `mut`.

### 2. Records of doubles, and functions with records or a choice, are slow

`vec` functions are called 13,974 times in 224 packages, and `num.max`, `min`, `abs`, `clamp` and `floor` 8,167 times.

```vela
fn add(a: V3, b: V3) -> V3 { return V3(a.x + b.x, a.y + b.y, a.z + b.z) }

q = vec.add(vec.mul(p, 0.5), d)
s = s * 0.5 + vec.dot(q, d)
```

`vela explain`: `[call_not_inlined] vec.add is small but stays a call`.

| Loop, 100 million passes | Functions | Written in place, plain numbers | C with functions |
| --- | --- | --- | --- |
| `vec.mul`, `vec.add`, `vec.dot` | 1.09 s | 0.20 s | 0.19 s |
| `num.max(0.0, num.min(1.0, x))` | 1.04 s | 0.18 s with `if` | 0.38 s |

**The first loop loses more in the record than in the calls.** A second measurement took them apart, at a load of 33:

| The same loop | Time |
| --- | --- |
| three functions, as above | 1.07 s |
| no functions, but `q` is still a `V3` that the next pass reads | 0.72 s |
| the same, with six register moves changed by hand in the assembly | 0.25 s |
| plain numbers instead of a record | 0.19 s |

A double that goes into or out of a record field takes a detour through an integer register: `fmov x16, d24` and then `fmov d23, x16`. The loop does that six times a pass. Changing each pair to `fmov d23, d24` gave the 0.25 s, with the same result. **This looks like the cheapest large gain in the whole list.**

| Loop, 200 million passes | Functions | Written in place |
| --- | --- | --- |
| a dot product of six numbers | 0.55 s | 0.55 s |
| a function that returns a record of two | 2.59 s | 0.74 s |
| a function that calls another small one | 1.57 s | 0.69 s |

Five causes show in the assembly:

- Doubles in record fields move through `x16`, as above.
- A function that takes or returns a record is not inlined.
- Inlining goes one level deep.
- All `f64` arguments, results and most values that live across a call go through the integer registers (`fmov x21, d0`).
- A choice between two doubles compiles to `fcmp`, `cset`, `cmp`, two `fmov`, `csel` and another `fmov`. One `fcsel` or `fminnm` would do.

A test with 52 packages has 10,245 moves between integer and floating-point registers for 5,833 additions, subtractions, multiplications and divisions, and no `fcsel` at all. Numbers such as `0.5` are also loaded again on every pass.

**Workaround:** hot loops are written out by hand in `world`, `trace`, `bsdf`, `xpbdforce`, `avbdforce`, `noise`, `layer` and `liquidpressure`. Flattening the helpers of `noise.perlin4` took it from 240 to 130 ns.

**Would gain:** the tracer, cloth, fluids, noise, effects and text drawing.

### 3. No threads and no shared memory

```vela
spawn work(mut out, 0)      // [syntax_error] Expected a newline or '}' after the statement, found 'work'
```

Jobs of `net` do not help here: a job takes at most 65,536 bytes of text and returns text or one word.

**Workaround:** `host.crew` in C forks the program, and the rows of a picture come back through shared memory. That needs care: whatever else a worker changes is lost, and Apple's readers of fonts, pictures and movies do not work after a fork.

| A pass over a Full HD picture, wall time, best of four | 1 process | 2 | 8 |
| --- | --- | --- | --- |
| almost no work | 7 ms | 24 ms | 25 ms |
| 8 steps for each number | 40 ms | 35 ms | 25 ms |
| 64 steps for each number | 435 ms | 247 ms | 75 ms |

Sharing costs about 18 ms a pass, more than a whole frame at 60 pictures a second. So passes below about 30 ms stay in one process. The renderer still uses all cores by drawing several frames at once, but a preview or a single picture with many cheap passes does not.

**Would gain:** 43 packages that share work today, such as `grade*`, `stamp*`, `trace*`, `texture` and `fluidsurface`. A parallel loop over separate rows of one buffer would be enough.

### 4. Building is slow because of the assembler

| | Lines | `vela check` | `vela asm` | `vela build` |
| --- | --- | --- | --- | --- |
| A test with 52 packages | 38,799 | 0.04 s | 0.11 s | 3.4 s |
| A test with 175 packages | 115,786 | 0.13 s | 0.33 s | 9.0 s |

Each number is one run. `clang -c` on the assembly of the first test alone takes 2.8 s, about 80% of its build. The compiler itself is very fast.

**Workaround:** `./velashot` skips builds when nothing changed. Every edit still costs the full time, and each of the port's tests is a program of its own.

**Would gain:** everyone. Writing the object file directly, or keeping an object file for each module, would make most edits take well under a second.

### 5. Buffers and vectors cannot be returned freely

```vela
fn read() -> Result<f64[]>       // [result_type] a Result can carry text, a Blob, a number, a bool, an enum or a struct
fn build() -> vector             // [buffer_escape] a dictionary or vector cannot escape its function
t = limit(t)                     // [buffer_rebind] use a fresh name for a new buffer
x = a                            // [buffer_copy] buffers cannot be copied, pass a loan or move an owner
size(make())                     // [buffer_argument] expected a named u8[] argument
total(v)                         // v is a vector: [type_mismatch] expected u64[], found vector
```

**Workaround:** the caller makes the buffer and passes it with `mut`. 1,184 functions fill a buffer and return a `Result` for the error. Decoders are called twice, once for the size. Builders copy their vector into an array at the end, 114 times in 79 packages. Some makers, such as `riverview.carve`, stop the program instead of returning an error.

**Would gain:** all readers and decoders (`png`, `exr`, `font`, `meshio`, `projectmedia*`), `projectops*`, `mesh` and `texture`.

### 6. Loops over numbers are half as fast as C

| Loop over 20,000 numbers, 20,000 times | Vela | C | C without vector instructions |
| --- | --- | --- | --- |
| `a[i] = a[i] * k` | 0.16 s | 0.07 s | 0.06 s |
| `b[i] = b[i] + a[i]` | 0.20 s | 0.12 s | 0.12 s |
| the same with offsets, `out[to + i]` | 0.27 s | | |
| the same with `u64[]` | 0.20 s | 0.11 s | 0.12 s |
| sum of an `f64[]` | 0.38 s | 0.33 s | |

Vector instructions are not the difference. C handles eight numbers in each pass and loads and stores them in pairs. `for mut x in a`, which `explain` suggests, was not faster here. `f64[]` is as fast as `u64[]` with `fromBits`.

**Workaround:** none for the loops themselves; heavy passes are shared between processes. **Would gain:** `canvas`, `layer`, `effect`, `grade*`, audio mixing and `linalg`.

### 7. No tables of numbers

```vela
const T = [0.5, 1.25]    // [constant_value] a constant takes literals, other constants and arithmetic, bitwise or comparison operators
r = [9600, 11200]        // [invalid_constant] byte exceeds 255
s = "\x03"               // [invalid_escape] Unknown string escape
```

**Workaround:** a function with a chain of `if i == 3 { return 0.4 }` (200 lines in 86 packages), a table that is filled for each call, or numbers in a long text that is parsed. A chain of eight takes 0.77 s for 100 million reads, a filled table 0.40 s.

**Would gain:** `font`, `material`, `noise`, `loudness`, `tracesmokecone`, `waveoptics`, `reveal` and `cleanupcube`.

### 8. No exact decimal text, and no numbers from text

```vela
print(text(2.9))         // 2.8999999999999999
print(f64("1.5"))        // [type_mismatch] Cannot convert string to f64
```

**Workaround:** `projectdocnum` and `decimal` print the shortest text that reads back as the same number, and read decimals exactly. Before that, several packages wrote their own reader. `scan.integer` covers whole numbers.

**Would gain:** `projectdoc*`, `meshio`, `svg`, `audiosfz` and all commands with number options.

### 9. No small word storage on the stack

`array(64)` allocates every time, even for a constant size. `bytes(64)` is on the stack, but holds bytes.

| 20 million calls | |
| --- | --- |
| `array(64)` in the function | 0.44 s |
| `bytes(64)` in the function | 0.03 s |

**Workaround:** the caller passes scratch memory, or the state is packed into bits. The ray walk of `world` keeps one bit for each level, and its trees have at most 63 levels.

### 10. No shared code for different types

```vela
fn fill<T>(mut a: T[], x: T)     // [syntax_error] Expected '(', found '<'
fill(mut b)                      // [type_mismatch] expected f64[], found u64[]
struct Film { draw: fn(u64) -> u64 }    // [syntax_error] Expected a name, found 'fn'
fn[a](i) { return a[i] }         // [capture_type] capture text, numbers, booleans or enums only
```

**Workaround:** some helpers exist twice, for `u64[]` and `f64[]`. Upstream's interfaces became enums with one callback that answers every question, as in `projectdocscene`. `film.run` takes ten arguments. Buffers for a callback go through the function that calls it.

### 11. Names are shared too widely

```vela
const side = 128
fn half(side: f64) -> f64        // [shadow] 'side' is already a constant, choose another name
fn slice(x: u64) -> u64          // [reserved] 'slice' is a built-in function
priv fn hidden() -> u64          // [syntax_error] Expected fn, struct, enum or const, found 'priv'
import num as n                  // [syntax_error] Expected a newline after the module name, found 'as'
```

A constant takes its name from every parameter and local in the file, and one file here names 188 words. `clear`, `sort`, `push`, `write`, `contains`, `vectors` and `slice` cannot be functions of a package, although they are only called as `canvas.clear`. **Workaround:** other names, chosen late.

### 12. Small things

| Missing | Message | How often |
| --- | --- | --- |
| `a += 1` | `Vela has no '+='. Write a = a + 1` | 6,038 lines |
| `if` with a value | `An if has no value in Vela. Assign or return inside each branch` | 4,364 places set a first value and then replace it |
| fields of a result: `p().x`, `r.value.x`, `t[0].len` | `Vela reads .x from a named value`, `[nested_field] assign 'r.value' to a local` | about 2,250 extra names |
| a name set in both branches | `[unknown_name] undefined name 'b'` | often |
| `max`, `min`, `abs`, `fma`, `x % 1.0` for doubles | `[unknown_function] undefined function 'max'` | 112 functions of our own |
| bit reversal, leading zeros | `[unknown_function]` | 200 million reversals take 0.37 s, in C 0.08 s |
| words to bytes in one step | none | 320 MB take 0.15 s, in C 0.01 s |
| `text(true)` | `[type_mismatch] text requires a number, found bool` | |
| `match` on numbers and text | `[syntax_error] Expected a name, found '1'` | |
| several results, default or named arguments | `[syntax_error] Expected a name, found '('` | |
| a condition that goes on in the next line | `[syntax_error] Expected '{', found '&&'` | needs parentheses |
| `push(mut rows[0], 5)` and `rows[0][1]` | `[buffer_argument] push needs a named vector` | a function with `mut v: vector` works |
| listing a `wordMap`, removing a key, texts as values | `[type_mismatch] keyAt expects a string dictionary` | second list beside it |
| `sort` for `f64[]` or with an order | `an f64[] needs its own loop` | own sorts |
| `fail`, or `while true`, as the last statement | `[missing_return] 'find' must return u64 on every path` | a `return` that never runs |
| `f32` | `Vela has no type 'f32'. Use f64` | twice the memory, rounding by hand in `loudness` |
| stopping at `x / 0.0` instead of infinity | `runtime error: division by zero` | a test before each division |
| a missing argument looks like an empty one | none | `host.args()` in C |
| catching `fail`, counting allocations | none | such tests need a fork, or are left out |

A string that grows with `s = s + part` copies itself each time: 300,000 parts of ten bytes take 8.1 s, and `joinText` 0.004 s. `vela explain` finds this and suggests the exact edit.

### 13. Calls to C

```vela
extern fn words(n: u64) -> u64[]     // [extern_type] external calls may return u64, i64, an owned string, u8[], Result, Result<u64> or nothing
extern fn mix(mut a: f64[]) -> u64   // [extern_type] use integers, strings or borrowed buffers for native calls
```

Doubles cross as bits. An Objective-C file in a link list gives `expected a C source, object, static archive or dynamic library`, so `native/build.sh` makes an archive first. Starting a program needs C as well.

## Notes from the port

[docs/gaps](gaps/) has longer notes from the first days, written for Vela 0.7. Parts of them are solved.
