# Following Bloodshot on macOS

## Review incoming commits manually

```sh
./velashot upstream
./velashot upstream --check
./velashot upstream --all --json
```

Run the [comparison](../../tools/upstream.py) manually when you want to review Bloodshot. It reads GitHub's compare API and prints a link and the incoming commits. No scheduled job or push runs this check.

The default command succeeds even when there are new commits. Add `--check` to return exit code 1 when changes are waiting. Incomplete history, divergence and API errors return 2. The command leaves the review reference and working tree unchanged.

[upstream-reference](../../tools/upstream-reference) records the last commit examined for incoming changes. After review, record unresolved work here, add tests for the changes brought across and move that file to the reviewed full SHA. Keep [frame-reference](../../tools/frame-reference) independent. It pins a historical **Velashot** build for CPU regression checks. `--all` compares against Bloodshot c3226e3, the source of the [historical coverage audit](../COVERAGE.md).

## Compare two installed renderers

Use a trusted local Bloodshot build containing the two compiled films in its target directory. Leave its fonts and assets in the parent directory. Run from the Velashot checkout on a Mac with Metal ray tracing, FFmpeg and the pinned Vela compiler.

```sh
./velashot compare --bloodshot /path/to/bloodshot/target --repeat 3 --max-mae 1 --max-temporal 1
```

Use `--film copper_relay` or `--film celadon` for one sequence, `--velashot DIR` to reuse compiled candidate films, and `--max-peak N` to constrain the worst individual channel difference. By default the tool builds local films, renders 1920 × 1080 frames with GPU acceleration and saves the PNGs, logs, `report.json` and `index.html` in a new `target/compare-*` directory. It rejects missing or mis-sized pictures, reported GPU fallback and a missing bright foreground in Copper Relay. Lower resolutions can change that film's layout.

Use `--min-speedup 1 --max-rss-ratio 1` to require that every selected film be at least as fast as Bloodshot and use no more peak process memory. Speedup divides Bloodshot median time by Velashot median time. The memory ratio divides Velashot peak RSS by Bloodshot peak RSS. A threshold failure returns status 1 and records the reasons in the report. An incomplete render returns status 2.

Open index.html alongside the original folders. Drag the divider to compare frames, use the arrows to step through time and choose **Difference ×6** to reveal local changes. That view amplifies differences between the displayed images. For exact measurements use the numbers next to the frame. Pass `--bloodshot-revision SHA` to label the reference binary with its known source revision.

On a busy display GPU, use `--cooldown 2` to leave two seconds idle before every launch. The delay is outside the measurement. The report includes the delay, executable hashes and per-run measurements. Each repetition reverses the order. The median wall time includes launching the film and writing PNGs. The peak RSS from macOS time is per process. It cannot measure total worker and GPU memory. Pixel checks use the first pair of renders, decoded as 8-bit RGB. MAE averages absolute channel differences. Temporal MAE compares the two engines' changes between consecutive frames. It can expose movement differences even when individual pictures look close. Inspect peaks and individual frames too.

### M4 Pro comparison with 900e9fd

Five repetitions on 30 December 2026 with no test workers running. The compiled films used the default worker settings at 1920 × 1080. The order alternated between runs. Times cover all frames, including process launch and PNG writes. The memory column shows the maximum RSS observed across repetitions for each engine.

```sh
./velashot compare --bloodshot /path/to/bloodshot/target --bloodshot-revision 900e9fd --repeat 5 --cooldown 1.5 --max-mae 1 --max-temporal 1 --min-speedup 1 --max-rss-ratio 1
```

| Frames | Velashot | Bloodshot | Speedup | Peak RSS in MiB, Vela / Blood | MAE | Temporal MAE | Peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Copper Relay 86–92 | 0.172 s | 0.231 s | 1.35× | 58.1 / 110.0 | 0.3884 | 0.0086 | 173 |
| Celadon 55–59 | 2.212 s | 9.573 s | 4.33× | 62.4 / 79.2 | 0.4482 | 0.3619 | 75 |

Velashot finished first in all ten pairs. Timing depends on load. A separate three-run comparison overlapping the wide GPU tests missed the Copper Relay speed target. These two examples do not predict performance on every scene.

### Earlier M4 Pro example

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

## Changes reviewed through bff3b01

The [next 105 commits](https://github.com/anomalyco/bloodshot/compare/477f3878b318c524ac750d498f76b01fb66d4981...bff3b01c24acaa8564f964c62149c5c6db4de633) include Mac features and fixes, new Linux and Windows backends, refactors and optimizations. The tracker records the review boundary. The changes here address the following areas.

- [Elastic simulation](elastic.md) adds Newton and preconditioned conjugate gradients on CPU and Metal, line search and adaptive subdivision. Contacts use swept triangles, moving surfaces and friction. Exact orientation and deterministic tie handling support [clearance checks](../../packages/verifyclearance/verifyclearance.vel).
- [Materials](matter.md), [tracing](tracer.md) and [Metal](gpuwide.md) now account for more coat, fuzz and metallic-map interactions, local light selection, finite lamp radius, HDR hue and smoke lighting. Depth of field influences automatic [denoiser](oidn.md) guide filtering.
- [glTF import](../../packages/meshio/meshio.vel) supports vertex alpha, source material names and indices, per-map UV transforms and linked files within the model directory. Resume checks cover file-backed assets and open video. Video QA can check the audio track with `--check-audio`.
- [Project preview](../guide/editing.md#work-from-a-program) accepts a guarded reload request. Film controls accept numeric booleans. `--layout-size` requests one pixel per layout point. Explicit `--size` wins. Matroska audio copies check the selected stream duration. On macOS 15 and later, AVFoundation tags sRGB-coded HEVC Main10 and ProRes frames accordingly. The linear project writer retains its Rec. 709 curve and tag.
- [GPU still sequences](gpu2d.md#gpu-still-sequences) reuse one rendering process, reduce readback and overlap bounded PNG compression with rendering. On this Mac all seven Copper Relay frames and five Celadon frames decoded to the same RGB bytes as the preceding Velashot build at `86fe5c1`.

## Changes reviewed through 900e9fd

[Seven more commits](https://github.com/anomalyco/bloodshot/compare/bff3b01c24acaa8564f964c62149c5c6db4de633...900e9fd7244f0d965a88a1beb9499527f0ea7fc8) add picture cuts to project landmarks and update the performance of several backends. `project landmarks` measures RGB scene changes alongside sound events. Use `--picture-threshold` to change the default 0.3 cutoff. The analysis uses the edit frame rate and original timestamps.

[Metal archive reuse](gpu2d.md#metal-pipeline-cache) includes the ray tracer, linked intersection functions and the sprite renderer. Packed occlusion, roughness and metallic maps share a lookup when they use the same texture coordinates. Transform diagnostics include axis lengths. Upstream adaptive tile tuning, individual CPU micro-optimizations and non-Mac backend changes are outside these checks.

## Changes reviewed through ebdbfdc

The [next eight commits](https://github.com/anomalyco/bloodshot/compare/900e9fd7244f0d965a88a1beb9499527f0ea7fc8...ebdbfdc2f299eb8f132ee9fafb476daedea45df1) include three changes relevant to the Mac renderer and editor.

- [Clip volume](../guide/editing.md) accepts signed, clip-local gain keys. Both renderers evaluate gain in dB at 48 kHz, after retiming and before fades. Use `project audio-keys` to duck a bed under speech. The command `./velashot project schema --section audio_gain` lists the limits.
- [Metal motion](gpuwide.md#motion-during-the-shutter) separates fixed placements from moving geometry. Instances that reuse the same mesh can share its acceleration structure.
- [Map and volume preparation](gpuwide.md#map-uploads-and-volume-bounds) and [frame conversion](native.md) take advantage of shared memory and parallel work on Apple Silicon.

The two Linux fixes concern the libavcodec packet skip during seeks and the CPU denoiser's fused multiply-add rounding. Neither implementation is in this port. The other changes affect Vulkan, Linux CPU traversal and file organization. This is a manual review through the commit above.

## Known differences

Paired renders are close in mean error but have visible local differences. In Copper Relay the largest channel differences occur on the two labels. The historical CPU pictures remain the regression reference. The comparisons do not establish equivalence for all films or solvers.

[Implicit hair rods](rods.md) and [mesh contacts](meshcontact.md) add twist and swept collision handling. The rod integrator, mesh projections and discrete strand contacts use the CPU. Virtual solid nodes can separate components at cell boundaries. Features inside a single occupied subcell still depend on grid resolution. Smoke shadow visibility is sampled per lighting cell at shutter center, and coupled smoke uses the existing solid-cell model. Some upstream groom, CPU traversal and simulation optimizations have no direct counterpart here. [Coverage](../COVERAGE.md) lists CPU substitutions, excluded platforms and unverified hardware paths.
