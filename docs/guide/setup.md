# Setup

[What you need](#what-you-need) · [First run](#first-run) · [What gets built](#what-gets-built) · [Settings](#settings) · [Intel's denoiser](#intels-denoiser) · [When it fails](#when-it-fails)

Choose a [signed installation with automatic updates](install.md) or work directly in a source checkout. An installation includes the compiler and can run from any directory. The instructions below cover a checkout.

## What you need

- **A Mac with Apple Silicon.** The 2D Metal tests also run on hosted Apple Silicon Macs. Full 3D GPU validation needs a Metal device that supports ray tracing.
- **Xcode or its command line tools,** for `clang`.
- **For a checkout, Vela 0.8.0-dev** in a folder named `vela` beside this one. It builds itself the first time, and needs Rust for that. From the Velashot folder, fetch the pinned compiler and its matching submodules.

  ```sh
  sh tools/checkout-vela.sh ../vela
  ```

  The script checks an existing folder without changing its files. If you already use another Vela revision there, choose a fresh path and set `VELA` to the new executable, for example `sh tools/checkout-vela.sh ../vela-pin` followed by `export VELA="$PWD/../vela-pin/vela"`.

Some parts need more:

| Program | Needed for |
| --- | --- |
| `ffmpeg` and `ffprobe` | `project`, `review`, `sheet`, `qa --video` and other tools that read movies, and to write GIF, WebM and AV1. `track` reads movies without them |
| `python3` | the installer, automatic updates and tests |
| Node 20 or newer | Only `performance verify`. The browser assets ship with Velashot |
| Blender | live pictures from an open `.blend` file in a project |
| Godot 4 | `performance godot-check` |

Films render to H.264, HEVC and ProRes with Apple's own encoders, so they need none of these.

## First run

Work in this folder, because films look for `fonts/` there. Results go to `target/`, which git ignores.

```sh
mkdir -p target
./velashot list
./velashot verify copper_relay
./velashot render copper_relay target/copper_relay.mp4
```

`list` shows the films with a line about each. `verify` paints all 150 frames, checks them and measures the sound. It ends with status 0 and says:

```text
sound: -21.534779 LUFS, true peak -2.6 dBTP
lint: 150 frames are clean
```

`render` writes 2.5 seconds at 1920 by 1080 and 60 frames a second, which took 27 seconds on a busy M4 Pro.

## What gets built

The first command that needs a film compiles it into `.build/`. That takes a few seconds, and happens again only when a file that the film uses has changed. Tools such as `project` are built the same way, into `.build/tools/`. It is safe to remove `.build/`: the next command makes it again.

```sh
./velashot check copper_relay    # types only, in a tenth of a second
./velashot build copper_relay    # prints the path of the program
```

## Settings

Environment variables change a few things. This lists them all with their limits:

```sh
./velashot probe --section env
```

| Variable | What it does |
| --- | --- |
| `VELA` | The compiler, when it is not in `../vela/vela` |
| `VELASHOT_TEST_JOBS` | How many tests run at once, 6 without it |
| `BLOODSHOT_PARAMS` | Parameters of a film as JSON, before `--params-json` and `--set` |
| `VELASHOT_NO_GPU` | With `1`, this Mac acts like one without a GPU, so `--gpu` is refused |

The variables that Bloodshot also has keep their names.

## Tests

```sh
VELASHOT_TEST_JOBS=2 ./velashot test clock guide
```

`./velashot test` without names runs hundreds of tests and takes long.

## Intel's denoiser

3D films have a filter against noise of their own, and need nothing else. If Blender is installed, Velashot can use the one from Intel that Blender brings along:

```sh
BLOODSHOT_DENOISE=oidn ./velashot frame celadon f60 target/oidn.png --size 960x540 --spp 16 --gpu
```

It is better at glass, hair and few samples. It needs a GPU, but works without `--gpu` too. Nothing is copied or downloaded. Without a library the film stops and lists the places where it looked. `BLOODSHOT_OIDN_LIB` names another file, and [oidn.md](../port/oidn.md) has the other settings and measurements.

## When it fails

| Message | What to do |
| --- | --- |
| `no Vela compiler at ...` | Put Vela beside this folder, or set `VELA` to the program |
| `no film named 'x'` | A film is a file `x.vel` in this folder. `./velashot films` lists them |
| `another build of x does not end` | A second build waited five minutes for the first. Look for a stuck `vela` process |
| `cannot run ffprobe`, `ffprobe is not installed` or `is ffmpeg on PATH?` | Install `ffmpeg`, and check that `ffmpeg -version` works in the same terminal |
