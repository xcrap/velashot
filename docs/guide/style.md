# Style

[Five parts](#five-parts) · [Ten rules](#ten-rules) · [A package and its test](#a-package-and-its-test) · [Vela is not Rust or Go](#vela-is-not-rust-or-go) · [Speed](#speed) · [Before you finish](#before-you-finish)

How to write films and packages that fit in with the rest. The language is described in `../vela/docs/primer.md`, beside this folder.

## Five parts

| Part | Packages | You build it in | You use it in |
| --- | --- | --- | --- |
| Time | `clock`, `motion`, `seq` | `controls` and `setup` | `paint` |
| 2D | `canvas`, `draw`, `font`, `stage`, `kit` | `setup` for faces and pictures | `paint` |
| 3D | `mesh`, `world`, `material`, `camera`, `trace` | `setup` for shapes and lights | `paint` |
| Sound | `sfx`, `mix`, `music`, `audio` | `sound` | nowhere else |
| Movies | `edit`, `projectdoc`, `projectops` | a project file | `./velashot project` |

## Ten rules

1. **A frame depends only on its time.** `paint` must give the same picture for the same `shot.ns`, whatever was drawn before. Frames are painted in any order and by several processes.
2. **Random numbers come from a seed.** Use `num.hash2` with the number of the thing and the frame, or `random.seeded`. Never use the clock of the Mac.
3. **Work once in `setup`.** Meshes, text widths and simulations belong there. A simulation that needs the frame before runs in `setup` and stores its frames.
4. **Keep files at the edges.** Read them in `assets` or `setup`, never in `paint`.
5. **One moment, one name.** If a picture and a sound belong together, both read the same parameter or the same function.
6. **Say what a number is.** Time is in nanoseconds as `u64`, made with `clock.ms`. Places on the stage are points, lengths in 3D are meters, angles are radians unless the function says degrees. Put any other unit in the comment above.
7. **Colors are linear light.** Make them with `color.srgb(255, 151, 76)`. Add and mix them as they are.
8. **Name the places in a buffer.** Write `bars[i * BAR + HEIGHT]` and not `bars[i * 2 + 1]`. A wrong offset compiles and gives a wrong picture.
9. **Refuse bad input early.** A function that people call with their own data returns a `Result` with a message that names the field. A mistake in the program itself calls `fail`.
10. **Extend, do not change.** Films and packages depend on what a function gives today. Add a new function beside it.

And for text: short names in plain words, a comment above each function that says what it gives and in which unit, no comments that repeat the code.

## A package and its test

A package is a folder with one file. Save this as `packages/pulse/pulse.vel`:

```vela
// A row of bars that rise and fall one after the other, as a meter does.
import clock
import num

// What a row looks like. Distances are in points.
struct Row {
    count: u64
    gap: f64
    tall: f64
}

// The words of one bar in the list that `measure` fills.
const BAR = 2
const LEFT = 0
const HEIGHT = 1

// Fill `out` with the left edge and the height of every bar at `ns`.
// Bar n starts n * 60 ms after `start` and moves for 400 ms.
fn measure(row: Row, ns: u64, start: u64, mut out: vector) {
    clear(mut out)
    for i in 0..row.count {
        u = clock.ramp(ns, start + clock.ms(60 * i), clock.ms(400))
        push(mut out, floatBits(f64(i) * row.gap))
        push(mut out, floatBits(row.tall * num.sin(num.pi() * u)))
    }
}

// The height of bar `i` in a list from `measure`.
fn height(bars: vector, i: u64) -> f64 { return fromBits(bars[i * BAR + HEIGHT]) }

fn left(bars: vector, i: u64) -> f64 { return fromBits(bars[i * BAR + LEFT]) }
```

Its test is a program that calls `fail` when something is wrong. Save this as `tests/pulse.vel`:

```vela
// The bars of packages/pulse at the times where their height is known.
import clock
import pulse

fn near(name: string, got: f64, want: f64) {
    if !(got > want - 0.000001 && got < want + 0.000001) { fail(name + ": got " + text(got) + ", want " + text(want)) }
}

fn main() {
    bars = vector()
    row = pulse.Row(3, 20.0, 50.0)
    pulse.measure(row, clock.ms(200), 0, mut bars)
    near("the first bar is at its top", pulse.height(bars, 0), 50.0)
    near("the third is at 0.2 of its move", pulse.height(bars, 2), 29.389262614623657)
    near("bars stand 20 points apart", pulse.left(bars, 2), 40.0)
    pulse.measure(row, 0, clock.ms(1000), mut bars)
    near("nothing moves before the start", pulse.height(bars, 0), 0.0)
    print("pulse: ok")
}
```

```sh
./velashot test pulse
./velashot catalog --package pulse
```

- The comment on the first line describes the package, and the one above a function describes that function. `catalog` finds packages by these words.
- The caller makes the list and passes it with `mut`, because a function cannot return a `vector`.
- Test numbers that you can work out in another way, such as the height at the top. Do not copy them from the output of the code.
- A `tests/pulse.py` beside it would run after the program, with the folder of the test as its argument. Use that for files and for the text of commands.

## Vela is not Rust or Go

These cost the most time:

| Do not write | Write |
| --- | --- |
| `let x = 1`, `x += 1` | `x = 1`, `x = x + 1` |
| `x * 2` when `x` is an `f64` | `x * 2.0` |
| `3 - 5` with whole numbers, which wraps to a huge one | `i64(3) - 5` |
| `max(a, b)`, `abs(x)`, `floor(x)` | `num.max(a, b)`, `num.abs(x)`, `num.floor(x)` |
| `v = if ready { 1 } else { 2 }` | `v = 2` and then `if ready { v = 1 }` |
| `f().x`, `list[0].len` | `p = f()` and then `p.x` |
| `fn make() -> vector` | `fn make(mut out: vector)`, or copy into an `array` and `return move data` |
| a struct with a buffer in it | a flat `u64[]` with named places |
| a list of decimals in a `vector` as they are | `push(mut v, floatBits(x))` and `fromBits(v[i])` |
| `text(2.9)` for a file | `decimal` or `projectdocnum`, which print `2.9` |
| two names for one value in one file, such as a constant and a parameter called `side` | different names |

An `import` names a package and stands at the top. Import every package that you use directly. [LANGUAGE_GAPS.md](../LANGUAGE_GAPS.md) has the complete list with messages.

## Speed

- **Measure first.** `./velashot frame FILM TIME OUT.png` prints the milliseconds of a frame.
- **Do less in `paint`.** That beats every other change.
- **Write hot loops in place.** Calls to `vec` and `num.max` cost several times what the calculation costs. Everywhere else, prefer the readable form.
- **`array(n)` always allocates.** Make scratch memory once and pass it in.
- **Rows are shared between processes, not threads.** What a worker changes outside its rows is lost.

## Before you finish

```sh
./velashot check copper_relay
./velashot test pulse
./velashot verify copper_relay
```

Then look at the pictures: `strip` for movement, `frame` at full size for detail. A clean `verify` says that nothing is broken. It does not say that it looks good.
