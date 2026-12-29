# Engine

For work on Velashot itself, or when a film needs something that is not there.

## Find the owner

Velashot is a port of Bloodshot, and every package says at its top what it does and how to call it.

```sh
./velashot catalog soft shadow
./velashot catalog --package traceplan --limit 20
./velashot probe
```

| Question | Place |
| --- | --- |
| Which package is it? | `catalog`, then the comment at the top of the file |
| All functions of an area | [docs/port](../../../docs/port), one report for each area |
| What does not work yet? | [COVERAGE.md](../../../docs/COVERAGE.md) |
| What can Vela not do? | [LANGUAGE_GAPS.md](../../../docs/LANGUAGE_GAPS.md) |
| How is code written here? | [style guide](../../../docs/guide/style.md) and [PORT.md](../../../docs/PORT.md) |

## The way of a picture

1. `film.run` reads the flags and starts workers.
2. `controls`, `assets` and `setup` prepare. The result is the **rig**.
3. `paint` fills a canvas: three numbers in linear light for each pixel.
4. For 3D, `worldwide.build` makes one buffer out of the scene, `tracewide.render` traces it, and `--gpu` sends the same buffer to a Metal shader.
5. `finish` grades it, `encode` writes it.

## Trace one pixel

```sh
./velashot run celadon --pick 960,400 --at f60 --json
./velashot run celadon --pick 960,400 --at f60 --pick-dist 0.5,1,2
```

The answer names the object, its place, its material and the light from each lamp. If a pixel is wrong, find the first of the five steps in which it is wrong. A tiny scene with one object finds it faster than the whole film.

## Write Vela

- `x = x + 1`. There is no `+=`, no `;` and no array literal with decimal numbers.
- An operator at the start of a line does not continue the line before.
- Buffers are passed by name. `f(mesh.identity())` does not compile, `here = mesh.identity()` and `f(here)` do.
- A changed argument is marked in both places: `fn grow(mut v: vector)` and `grow(mut v)`.
- `host.args()` gives the arguments, `text(n)` makes text from a number.
- A result that can fail: `r = net.x()`, then `if !r.ok { fail(r.error) }`. Inside a function that returns a result, `?` passes the error on.
- `match` works on enums only.

Save this as `tests/addition.vel` to see the form of a test:

```vela
import num

fn yes(name: string, ok: bool) {
    if !ok { fail(name) }
}

fn main() {
    yes("a mix halfway", num.mix(2.0, 4.0, 0.5) == 3.0)
    print("addition: ok")
}
```

`./velashot test clock` runs one test, `./velashot test` all of them, which takes many minutes.

## Prove a change

1. A test that fails before the change and passes after it.
2. The tests of the package and of the ones that call it: `./velashot catalog NAME` shows an example with its place.
3. `./velashot pictures` draws the check pictures again and compares them.
4. For speed: the same command three times before and three times after, on a Mac that does nothing else. Say how busy it was.
5. For the tracer: the processor and `--gpu` have to agree. See [gpuwide.md](../../../docs/port/gpuwide.md) before you change a traced package.

## Where does it wait?

`--stills target/x --at f60 --json` prints the time to open, to trace and to write. `sample PROCESS` of macOS shows where a program is that does not end. A stop at the first frame is usually `setup`.
