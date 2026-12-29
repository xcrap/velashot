# Rendering

## Find out what costs time

Change one thing, and compare. Small pictures are enough:

```sh
./velashot frame celadon f60 target/a.png --size 480x270 --spp 8 --gpu
./velashot frame celadon f60 target/b.png --size 480x270 --spp 128 --gpu
./velashot measure compare target/b.png target/a.png --json
```

- **More samples** cost time in proportion, and halve the noise at four times the number.
- **A slow first frame** is usually `setup`, not the tracer. Put a long simulation on disk, see [simulation](simulation.md).
- **2D** has no samples. There, `--samples` is the number of moments in a frame. Take 8, not 64.
- `./velashot shot roll 1800 --window 300 --per-frame 0.4 --setup 5` estimates a whole film from one frame.

## Get rid of noise

In this order:

1. **Look where the noise is.** A single tiny lamp or a gap in a wall makes noise that no filter repairs. Make the lamp larger.
2. **`o[traceplan.denoise] = 3`.** This is our own filter, from 1 to 8 passes. 2 to 4 are enough.
3. **`--gpu` and more `--spp`.** 128 on the GPU are often faster than 16 on the processor.
4. **Intel's denoiser,** if Blender is installed. It is better at glass, hair and few samples:

   ```sh
   BLOODSHOT_DENOISE=oidn ./velashot frame celadon f60 target/oidn.png --size 480x270 --spp 16 --gpu
   ```

   It works with and without `--gpu`, but needs one in the Mac. [oidn.md](../../../docs/port/oidn.md) has its settings and measurements.
5. **`--temporal-merge 1` or `2`** for slow scenes on the processor that shimmer. See the [guide](../../../docs/guide/films.md#render) for when it pays.

Bright single dots are fireflies. `traceplan.firefly` limits them, at the price of a little light.

## Glass and depth

`traceplan.bounces` is 8. A glass of water needs 12, or it has black parts. `traceplan.splitGlass` follows both the reflection and the view through the first pane, which calms a window.

## Layers

Flags write what a 3D picture is made of as linear EXR files, for compositing or to find a mistake. The film needs no change:

```sh
cp skills/velashot/examples/passes.vel .
./velashot frame passes f0 target/passes.png --size 960x540 --gpu --aov-dir target/passes --aov albedo,normal,depth,id,group0,group1
./velashot measure aov-sheet target/passes 0 target/layers.png --panel-size 320
```

Without `--aov` there are seven: `albedo`, `normal`, `roughness`, `depth`, `diffuse`, `specular` and `id`. With `light.group`, as in [passes.vel](../examples/passes.vel), each lamp has a layer of its own, so that you can change the balance later without a new render. The other names are in [native.md](../../../docs/port/native.md). The picture itself stays the same.

## Noisy or slow?

Switches in front of a command change the renderer without a change to the film:

```sh
BLOODSHOT_GPU_INFO=1 BLOODSHOT_BOUNCES=4 ./velashot frame passes f0 target/fast.png --size 960x540 --gpu
```

`BLOODSHOT_GPU_INFO` prints the time of each stage. `BLOODSHOT_DENOISE=0` shows the picture as it was traced. `BLOODSHOT_ADAPTIVE_ERROR`, `BLOODSHOT_FILTER_GLOSSY` and `BLOODSHOT_LIGHT_TREE` exist too. They are for finding the cause. Put what helps into the plan of the film.

## Long renders

- `--resume` keeps the frames that are done.
- `--chunk 1/4` renders one of four parts. Parts meet every 60 frames.
- `./velashot rolls` shoots a film in pieces and joins them, see [iteration](iteration.md#a-long-film).
- `--frame-hashes` proves that two renders are equal.
- `./velashot farm` shares the frames between Macs over SSH, see the [guide](../../../docs/guide/films.md#render-on-several-macs). Nobody has tried it between two real Macs yet.

## Usual mistakes

- Final quality for a question about timing. Use `strip`, or `--preset previs`.
- A changing seed for the scene. Only the noise may change from frame to frame: `o[traceplan.seed] = 3 + shot.frame`.
- `paint` that reads files or builds meshes that never change. Move that to `setup`.

## Check

Compare one frame at full size with the same frame at four times the samples. If you see no difference at normal size, you have enough.
