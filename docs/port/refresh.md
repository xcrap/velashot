# Following Bloodshot on macOS

## Review incoming commits

```sh
./velashot upstream
./velashot upstream --check
./velashot upstream --all --json
```

The [tracker](../../tools/upstream.py) resolves the current Bloodshot HEAD and reads the GitHub compare API in pages. The [workflow](../../.github/workflows/upstream.yml) runs at 00:17, 06:17, 12:17 and 18:17 UTC, on demand, and when its files change on main. Read the job summary in Actions for the comparison link and commit list. The push check publishes the current list and checks tracker operation. On scheduled and manual runs, new commits give exit 1 so the workflow flags new work. Incomplete history, divergence and API errors give exit 2. The workflow has read-only access. It never executes new upstream code, changes branches or publishes a port.

[upstream-reference](../../tools/upstream-reference) records the last commit examined for incoming changes. After review, record unresolved work here, add tests for the changes brought across and move that file to the reviewed full SHA. Keep [frame-reference](../../tools/frame-reference) independent. It pins a historical **Velashot** build for CPU regression checks. `--all` compares against Bloodshot c3226e3, the source of the [historical coverage audit](../COVERAGE.md).

## Compare two installed renderers

Use a trusted local Bloodshot build containing the two compiled films in its target directory. Leave its fonts and assets in the parent directory. Run from the Velashot checkout on a Mac with Metal ray tracing, FFmpeg and the pinned Vela compiler.

```sh
./velashot compare --bloodshot /path/to/bloodshot/target --repeat 3 --max-mae 1 --max-temporal 1
```

Use `--film copper_relay` or `--film celadon` for one sequence, `--velashot DIR` to reuse compiled candidate films, and `--max-peak N` to constrain the worst individual channel difference. By default the tool builds local films, renders 1920 × 1080 frames with GPU acceleration and saves the PNGs, logs, `report.json` and `index.html` in a new `target/compare-*` directory. It rejects missing or mis-sized pictures, reported GPU fallback and a missing bright foreground in Copper Relay. Lower resolutions can change that film's layout.

Open index.html alongside the original folders. Drag the divider to compare frames, use the arrows to step through time and choose **Difference ×6** to reveal local changes. That view amplifies differences between the displayed images. For exact measurements use the numbers next to the frame. Pass `--bloodshot-revision SHA` to label the reference binary with its known source revision.

The report includes executable hashes and per-run measurements. Each repetition reverses the order. The median wall time includes launching the film and writing PNGs. The peak RSS from macOS time is per process. It cannot measure total worker and GPU memory. Pixel checks use the first pair of renders, decoded as 8-bit RGB. MAE averages absolute channel differences. Temporal MAE compares the two engines' changes between consecutive frames. It can expose movement differences even when individual pictures look close. Inspect peaks and individual frames too.

### M4 Pro example

Three repetitions at 1080p on 30 December 2026 against Bloodshot 3ee755a, using the default worker settings. Timings are for the complete sequence. These measurements cover two films only.

| Frames | Velashot | Bloodshot | Peak RSS in MiB, Vela / Blood | MAE | Temporal MAE | Peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Copper Relay 86–92 | 0.325 s | 0.231 s | 121.9 / 83.0 | 0.3884 | 0.0086 | 173 |
| Celadon 55–59 | 2.639 s | 8.373 s | 167.7 / 82.6 | 0.5265 | 0.3707 | 76 |

## Changes reviewed through 477f387

The tracker found 222 commits since the source audit. The following changes cover selected parts of that range.

- [Elastic simulation](elastic.md) adds guide hair, crowd coupling, deformable solids, moving collisions, cloth seams, tearing and pressure chambers. Rigid bodies use midpoint free rotation. Granular plastic volume and the direction and stability of wave propagation have regression tests.
- [Firelight](../../firelight.vel) demonstrates temperature, smoke, wind and blue flame controls. `pyrofire.style()` and `pyrofire.direct` control emission, density and shadows before stepping. The CPU and Metal refiners share the thermal table. The film recomputes its simulation at the requested time. A complex take may render slower than playback speed.
- The glTF path handles cutouts, blended coverage, unlit surfaces, scattering, dispersion, shared texture transforms and flat normals. GLB export packs alpha into base color using its sampler and resamples maps of different sizes. Simulation checks in [simqa](../../packages/simqa/simqa.vel) report mesh integrity, clearance, speed, stretch and suggested remedies as JSON.
- [Metal ray tracing](gpuwide.md) can split heavy image tiles into smaller batches and retry safe path-tracing work on timeout. Alpha cutouts are tested during acceleration structure traversal.
- [Linear compositing](linearview.md) supports a Metal stack of up to eight compatible layers. The [project window](../guide/editing.md) offers cached, silent playback and editable clip properties. It can skip frames to keep up. Movie handling includes alpha in WebM and PNG MOV, windowed audio and color conversion fixes. Constant-rate, untrimmed movies recover exact timing from samples when the edit clock rounds the duration by less than one tick.
- [Performance](../guide/performance.md) adds Vision input, reusable character settings, directed cameras, pose keys, local verification and edited exports. Caption, SVG, audio, skin, sync and motion checks also changed.

## Known differences

The mesh-based solid solver uses a damped iterative method. Upstream Newton/PCG, newer cloth barrier and friction models, exact intersection predicates and some light transport and GPU optimizations remain different or outstanding. The simulation checks use double-precision geometry. Per-vertex alpha, independent per-map UV transforms and arbitrary external glTF assets are outside this import path. The historical audit still describes additional Mac-specific substitutions and exclusions. These measurements do not establish numerical equivalence for all solvers, films or editing operations.
