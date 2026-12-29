# Intel's denoiser

`BLOODSHOT_DENOISE=oidn` filters 3D pictures with Intel's Open Image Denoise in place of our own passes. Ports `src/mac/pathtrace_oidn_mac.m` and the parts of `src/mac/pathtrace_resolve_mac.m` and the shaders that prepare its input. Our own filter stays the default, and without the setting pictures are bit-identical to before.

The library is no part of Velashot, and nothing here copies or downloads it. Blender brings one along.

| Setting | Values | Default |
| --- | --- | --- |
| `BLOODSHOT_DENOISE` | `oidn` | our own filter |
| `BLOODSHOT_DENOISE_QUALITY` | `fast`, `balanced`, `high` | `high` |
| `BLOODSHOT_DENOISE_AUX` | `clean`, `noisy`, `prefilter`, `auto` | `auto`: `prefilter` in scenes with a lit volume, otherwise `clean` |
| `BLOODSHOT_DENOISE_F32` | `1` for 32-bit numbers | 16-bit numbers |
| `BLOODSHOT_OIDN_LIB` | the library file, looked for nowhere else | the places below |
| `BLOODSHOT_GPU_INFO` | any value prints the library's place and times | off |

The library is searched for in this order: `~/.local/opt/oidn/lib`, `~/.local/opt/oidn-2.5.1/lib`, `/opt/homebrew/opt/open-image-denoise/lib`, `/Applications/Blender.app/Contents/Resources/lib`, the folders of `DYLD_LIBRARY_PATH`, `/usr/local/lib`. One without a part for Metal is passed over. If none is left, the film stops and lists the places.

The filter needs a GPU, but the paths do not: it works with and without `--gpu`.

## The gain

Relative square error against 4,096 samples with another seed, times 1,000, at 960 by 540. Lower is better. In brackets is the error that the eye sees, as a mean over the picture after gamma, of 255.

| Scene | Samples | No filter | Our filter, 5 passes | Library, `high` | Library, `fast` |
| --- | --- | --- | --- | --- | --- |
| Fur | 16 | 20.1 (9.5) | 13.3 (7.3) | 7.7 (6.2) | 9.7 (6.6) |
| Fur | 64 | 4.3 (4.6) | 5.5 (4.7) | 2.8 (3.8) | 3.5 (4.1) |
| Glass, with passes | 16 | | 1.79 (2.3) | 0.16 (0.8) | |
| Glass, with passes | 64 | | 0.42 (1.4) | 0.08 (0.6) | |
| Glass, without passes | 16 | 22.7 (6.6) | | 0.27 (1.1) | 0.41 (1.3) |
| Glass, without passes | 64 | 5.1 (4.0) | | 0.15 (0.8) | 0.20 (0.9) |
| Room lit by its ceiling | 16 | 100.9 (19.5) | 1.59 (2.6) | 0.56 (1.6) | 0.72 (1.8) |
| Room lit by its ceiling | 64 | 20.9 (9.4) | 1.01 (2.1) | 0.40 (1.3) | 0.49 (1.5) |

- **Glass has two references.** With passes, lamps shine through clear glass without caustics, as upstream has it. Without passes, paths find the caustics by chance, and the library cleans them well.
- **Guides:** `noisy` is worse than `clean` in all three scenes. `prefilter` is slightly better at 16 samples and worse for fur at 64.
- **32-bit numbers** change the error in the fourth digit only.
- **Time:** the library takes 0.2 to 0.8 s for a frame of 1920 by 1080. Our own passes take about 4 s there for scenes of `packages/worldwide`, because they run on the CPU. Measured while other work ran on the machine.

## How it works

1. With the setting, the tracer leaves eight more words a pixel: albedo, roughness, normal and depth as means over all samples. A sample that hits nothing counts as white, -1, no normal and 60000. In `trace` the film has 26 words, and in `tracewide` it is the layer `traceplan.guideLayer`, which also holds the mirror image of a split pane. The GPU tracers return the same words.
2. `tracewide.complete` adds the caustics of photons, filters, and then adds shafts of light. With a history (`packages/tracetime`) or `--temporal-merge` the library filters the average of the frames, with the guides of the current one.
3. `native/mac/gpu_oidn.m` pulls in single bright pixels, writes light and guides into buffers that the library shares with Metal, and runs the filter. Lamps that every sample saw keep their exact light and do not glow into their surroundings.

`packages/oidn` has the switch, the check at the start of a film, the key for `--resume` and `develop`, which filters any film of this kind. With `from` = 0 it takes light alone.

## Differences from upstream

- **Where the bare library name is looked for:** upstream leaves that to the system, which also looks into the current folder. Here only the folders of `DYLD_LIBRARY_PATH` and `/usr/local/lib` count, so that a film cannot bring a library along.
- **Glass with relief:** with passes, upstream's guides show the color of what lies behind such glass and the normal of the glass. Here both come from the glass. Smooth glass and `denoise` = 0 behave as upstream.
- **Stamps:** upstream's custom shaders can ask for the library with a flag. `packages/stamp` has no such option. `oidn.develop` with `from` = 0 does the filtering.
- **Errors** name the setting and what to do about it.

## Requests

- `packages/film`: call `oidn.ready()` before the first frame, add `oidn.mark()` to the key of `--resume`, and start workers as new processes.
- `packages/stamp`: a `denoise` option that calls `oidn.develop`.

## Language gaps

None.
