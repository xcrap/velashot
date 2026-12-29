# verify

The checks that find clipped text, overlaps, flicker, pops, bad sound and wrong pictures, and the commands `qa`, `measure`, `image`, `sheet`, `probe` and `trace_benchmark`.

Run `./velashot test $(ls tests | grep -E '^(verify|measure|qa).*\.vel$' | sed 's/.vel//')`. The tests make their own pictures and sounds, and read nothing from upstream. `measuresheetcli` needs ffmpeg and ffprobe, which make its test movies.

- **Same limits.** Rule names, limits and messages are upstream's. Where a message differs, "Differences" says so.
- **Checked twice.** The 29 tests with a `.py` file compute their numbers again with plain Python: error, structural similarity, color distance, percentiles, seams, flicker, flashes, loudness windows, chords, distances between meshes, fluid gates, transforms, camera fits and the noise of references.
- **Checked once.** The other tests use upstream's own numbers, or cases with a known answer: `verifycard`, `verifylimit`, `verifymotion`, `verifyspectrum`, `verifysync`, `verifytext`, `verifytrack`, `measureaov`, `measurecontour`, `measurefit`, `measureimage` and `measureexr`. `measurecli.py` repeats a camera fit and the area of an outline.
- **Not connected yet.** `--lint` in `packages/film` does not call the 2D checks. See "Requests".

## Times

On this Mac while other work ran on it. Pictures are 1920x1080 unless a size is given, sound is 60 seconds of stereo.

| Check | Milliseconds |
| --- | --- |
| All 2D rules, 200 items, 8 samples of the shutter | 0.5 a frame |
| 1,000 items: rules inside a frame, words, movement | 4.7, 2.2 and 0.25 a frame |
| Flash and picture scan | 6.8 a frame |
| Flicker of a pair, pops, seam, join | 209, 4, 64, 10 |
| `qaflicker` | 135 a frame |
| Deflicker, reading and writing a frame | 4 and 89 |
| Flash limiter by blending: a calm frame, a flash | 16 and 69 |
| Flash limiter by contrast: a calm frame, a flash | 83 and 115 |
| Difference in bytes, in linear light with two references | 15 and 82 |
| `measure.compare`, with a shift of up to 16 pixels | 158 and 291 |
| Structural similarity, color distance on pure noise | 88 and 951 |
| Statistics of a box, bytes and linear | 113 and 240 |
| Auxiliary outputs: audit, AgX on pure noise | 74 and 1573 |
| `verifyaudio`, `verifysections`, `verifysync`, `qavoice`, `qasync` | 375 to 897, 152, 21, 32, 8 |
| A picture of `trace_benchmark`, 160x90 with 8 samples | 152 to 549 |
| A 3D scene of 2,000 objects | 5 |
| Two meshes of 20,480 triangles that touch | 556 |

## Coverage

Paths start at `bloodshot/src`. Test files are listed with what they test.

| Upstream file | State | Notes |
| --- | --- | --- |
| verify/rules.blood, rules_tests | done | `verifyrules` |
| verify/check.blood | done | `verify`, report in `verifyrules` |
| verify/audit_view.blood | done | `verifytrack` |
| verify/audit_view_tests.blood | partial | Places, clips and fades of layers are in `tests/verifytrack`. The cases about packed GPU records and allocations do not apply |
| verify/visual.blood | partial | `verifyvisual`. No limits of GPU uploads |
| verify/audit_luminance.blood, clip_index_tests, bleed_tests, type_tests, registered_type_tests | done | `verifyvisual` |
| verify/visual_lens.blood | done | `verifylens` |
| verify/visual_text.blood | done | `verifytext` |
| verify/temporal.blood, temporal_blur, temporal_track | done | `verifymotion`, matching in `verifytrack` |
| verify/verify_tests.blood, verify_defects_tests, qa_tests | done | `tests/verify`, `verifymotion`, `verifyrules`, `verifyaudio`, `verifyflash` |
| verify/measure/compare.blood, measure_align, measure_image, measure_profile, measure_stats, measure_tests | done | `measure` |
| verify/measure/measure_aov.blood, measure_aov_tests | done | `measureaov` |
| verify/measure/measure_audit.blood | done | `measureaudit` |
| verify/measure/measure_contour.blood, measure_contour_tests | done | `measurecontour` |
| verify/measure/measure_viz.blood, measure_viz_draw, measure_viz_tests | done | `measuresheet` |
| verify/measure/measure_png.blood | done | Covered by the shared `png`, `zip` and `capturepng` |
| verify/picture/blood_ref_card.blood | done | `verifycard` |
| verify/picture/deflicker.blood, deflicker_tests | done | `verifydeflicker` |
| verify/picture/flash_qa.blood, picture_qa | done | `verifyflash` |
| verify/picture/flicker_qa.blood | done | `verifyflicker` |
| verify/picture/golden.blood | done | `verifygolden` |
| verify/picture/seam_qa.blood | done | `verifyseam` |
| verify/audio/audio_qa.blood, audio_qa_tests | done | `verifyaudio` |
| verify/audio/audio_sections.blood | done | `verifysections` |
| verify/audio/audio_spec.blood | done | `verifyspectrum` |
| verify/audio/audio_sync.blood, loop_seam_tests | done | `verifysync` |
| verify/scene/clearance3d.blood, clearance3d_pair, clearance3d_tests | done | `verifyclearance` |
| verify/scene/fluid_gates.blood | done | `verifyfluid` |
| verify/scene/scene3d_transform.blood, scene3d_transform_tests | done | `verifyscene` |
| verify/scene/scene3d_material.blood, scene3d_material_tests | partial | `verifyscene`, with the limits of `material.problem`. Cold jets, exhausts, steam boxes and cut-out boxes are checked by `pyrofield` when they are made. No limits on how many a scene may have, and no rules for coupled transport |
| verify/scene/scene3d_mat_ext.blood, scene3d_mat_ext_tests | partial | `verifyscene` checks the values. The checks of packed records and the warnings about what upstream's other GPU backends skip have no counterpart |
| verify/scene/scene3d_plume_lint_tests.blood | not started | Tests only those warnings |
| verify/scene/scene3d_spheres.blood, sphere_cloud_tests | done | `verifyscene`. The World replaces the packed buffers |
| host/measure/measure_cli.blood, measure_cli_args, measure_cli_geom, measure_audit_cli, measure_aov_cli | done | `measurecli`, texts in `measurereport` |
| host/measure/measure_io.blood | done | `measureio`, `measurereport`, `measurejson` |
| host/measure/measure_metrics.blood | done | `measurecolor` |
| host/measure/measure_fit.blood | done | `measurefit` |
| host/measure/measure_exr.blood | done | Covered by the shared `exr` through `measureio.plate` |
| host/measure/probe_cli.blood, probe_cli_sections | partial | `measureprobecli`: the same sections and names with the facts of this project. Pixel formats, record sizes and 34 variables of upstream do not apply |
| host/measure/sheet_cli.blood, sheet_cli_tests | done | `measuresheetcli` |
| host/measure/sheet_video.blood | done | `measurevideo` |
| host/measure/trace_benchmark.blood, trace_benchmark_scenes, trace_benchmark_tests | done | `measurebench`, `measurebenchscenes` |
| host/qa/qa_cli.blood, qa_cli_extra, qa_cli_tests | done | `qa` |
| host/qa/qa_stream.blood, qa_stream_tests | done | `qa`, `qaflash` |
| host/qa/qa_flicker.blood, qa_flicker_report, qa_flicker_tests | done | `qaflicker` |
| host/qa/qa_sync.blood | done | `qasync` |
| host/qa/qa_dialogue_snr.blood, qa_dialogue_snr_tests | done | `qavoice` |
| host/image/flash_limit.blood, flash_limit_contrast, both test files | done | `verifylimit` |
| host/image/image_cli.blood, image_deflicker_cli, image_flash_limit_cli | done | `measureimage` |
| host/image/image_diff_cli.blood, image_diff_pareto, image_diff_tests | done | `measurediff`, `measureimage` |
| host/image/image_probe.blood | done | `measureprobe` |
| host/tests/measure_cli_tests.blood | done | `tests/measurecli` |
| host/tests/measure_exr_tests.blood | partial | `tests/measureexr`. One case is not refused, see "Requests" |

## Functions

A picture is a packed `u8[]` of red, green and blue with its width. Linear light is a canvas or a plate of `packages/exr`. A track is that of `packages/audio`. Most reports are a `u64[]` of doubles, read with `get(report, Field.Name)`.

**2D films**

| Function | Use |
| --- | --- |
| `verifyrules.settings()`, `set(mut cfg, setting, x)` | the limits, and which rules run |
| `verifyrules.start(cfg, plan, cuts, whips) -> u64[]` | the report of a film |
| `verify.film(mut t, mut notes, mut ring, trunk, layout)` | check every frame. `layout` fills the item list of a frame |
| `verify.begin`, `verify.frame`, `verify.end` | the same frame by frame |
| `verify.status(t)`, `verify.json(t, notes, ring, sound)` | exit status and report |
| `verifyvisual.check`, `verifytext.check`, `verifylens.check`, `verifymotion.check` | one group of rules |

```vela
cfg = verifyrules.settings()
t = verifyrules.start(cfg, verifyrules.Plan(960.0, 540.0, durationNs, 60, 2.0, 8, 180.0), cuts, whips)
notes = stringVector()
ring = vectors(verifytrack.ROWS)
verify.begin(mut ring)
verify.film(mut t, mut notes, mut ring, trunk, layout)
if verify.status(t) != 0 { print(joinText(notes, "\n")) }
```

**Pictures**

| Function | Use |
| --- | --- |
| `measure.compare(reference, width, render, renderWidth, areas, line, options)` | error, outline, shift, worst tiles, patches, profile |
| `measure.probe`, `measure.relight`, `measureprobe` | a spot, two lights, the statistics of a box |
| `measurecolor.ssim`, `lab`, `distance` | structural similarity, CIE76 and CIEDE2000 |
| `measurediff.compare`, `linear`, `against`, `verdict` | what changed, and the error against noisy references |
| `measureaudit`, `measurecontour.fit`, `measurefit.land`, `measurefit.fit` | regions, outlines, cameras |
| `measureaov.audit`, `picture`, `tone` | auxiliary outputs |
| `measuresheet` | sheets, heat maps, grids, masks |
| `verifyflash.scanner`, `look`, `report` | flashes, black, crushed and frozen frames |
| `verifyflicker.flicker`, `motion`, `pops`; `qaflicker.start`, `look`, `end`, `report` | flicker beyond movement |
| `verifyseam.seam`, `join` | the ends of a loop and the two sides of a cut |
| `verifygolden.line`, `parse`, `compare` | golden stills |
| `verifydeflicker.take`, `give`; `verifylimit.step` | repair flicker and flashes |
| `verifycard` | the color of blood films |

**Sound**

| Function | Use |
| --- | --- |
| `verifyaudio.check(track, gate, rules)`, `passed`, `summary` | loudness, peaks, clicks, ends |
| `verifysections.section`, `stem`, `chroma`, `fit` | parts, stems, chords |
| `verifysync.loop`, `verifyspectrum` | loops, offsets, pictures of sound |
| `qavoice.check`, `qasync.check` | speech above its bed, cuts on their sounds |

**3D**

| Function | Use |
| --- | --- |
| `verifyscene.check(d, frame)`, `verifyscene.settings(plan, frame)` | what is wrong with a draft or a plan, or an empty text |
| `verifyclearance.check(a, poseA, b, poseB, least)` | the gap or the depth between two meshes |
| `verifyfluid.volume` and the other gates, `status`, `detail`, `audit` | measured numbers of a solver |

**Commands**

`qa.run`, `measurecli.run`, `measureimage.run`, `measuresheetcli.run`, `measureprobecli.run` and `measurebench.run` take `(args, mut out, mut err)` and return the exit status: 0, 1 for a failed check or a file that cannot be read, 2 for wrong arguments. `measureio` holds what they share.

## Differences

**Everywhere**

- Doubles instead of `f32`. A value exactly on a limit can fall on the other side.
- Pictures of different sizes stop the program. Upstream returns an empty report.
- Help starts with `usage: velashot NAME`. An unknown option is reported before a wrong value. Numbers that overflow are "invalid number", not "non-finite".
- Damaged pictures, EXR and JSON files carry the messages of this project's readers.

**2D rules**

- Items carry on from frame to frame by their kind, place and words, unless `stage.name` names them. A line that changes its words and jumps 60 points or more counts as a new line. A name that is missing for one frame pops out and in again.
- `stage.tag` declares groups and the boxes that text has to fit.
- There is no rule about GPU limits. Shapes that `stage` drops are `dropped_shapes`.
- `sibling_overlap` looks at controls that a viewer can press. Films have none, so it never fires.
- What lies behind text follows the paint order, and filled paths count. Grounds that a film declares lie under everything. Pictures under text are ignored, as upstream does.
- Three messages name functions of this project instead of upstream's, and a missing face is missing from the "trunk", not from "Scene.fonts".
- Numbers in reports have four decimals.
- "Reading time" and "safe area" are advice in upstream's guide and not rules in its code. The nearest rules are `cut`, with a margin of 4 points, and `outside`.

**Pictures**

- `verifygolden` packs its tiles with zlib, not zstd, so lines from upstream do not load. `capturegolden` makes new ones.
- The flash limiter refuses a folder that mixes 8 and 16 bits. A second contrast pass still changes a few frames, as upstream does.
- `splice` works on RGBA, not BGRA.
- Heat maps, spectrograms and seam pictures have no alpha.

**Sound**

- Tracks are always stereo and know their rate. WAV files with more than two channels are refused.
- `qa` adds stems to a mix one at a time and reads each file three times, instead of holding all of them.

**3D**

- `verifyscene` puts the messages of `material.problem` into upstream's "frame N: invalid Scene3D material (object K: ...)". Objects have the numbers that `worldwide.place` returns.

**Commands**

- `qa` checks all picture rules in one pass and reads the baseline first. `--join` knows no Windows drives.
- `image --cuts` has one message for malformed and for out-of-range numbers.
- `sheet` loads one tile at a time, so it reports a page that is too large before a later file that is missing. Its frames go to TMPDIR. A movie without frames "yielded 0 of N requested frames".
- `measure` prints `measure (velashot)` as its version.
- `trace_benchmark` always runs on the CPU, because the GPU renderer refuses these scenes. The clock counts whole milliseconds, so pictures that take less than 20 are drawn several times. Times include building the scene. Noise differs from upstream's, because the random numbers do.
- An EXR whose window does not start at 0, 0 is refused. Upstream reads it. Compressed and tiled files are read here directly.

## Requests

- **film:** split the paint function of a film into its layout and its drawing. Then `--lint` can call `verify.film` with the layout and fail on clipped text, pops and low contrast. Today nothing in `packages/film` calls these checks.
- **tracer:** `tracewide.shades` builds its table again for every picture. That takes about 55 ms, more than the light of a 16x12 picture. A film could build it once.
- **exr (optional):** `exr.decode` accepts a file whose rows overlap in the file, as long as each row comes once. Upstream refuses it as damaged. No memory is at risk.

## Language gaps

Checked with Vela 0.8 development on 29 December 2026. All three are small.

A constant takes its name away from every function of the file, so a new constant can break old code:

```vela
const size = 3
fn main() { size = 4 }                   // [read_only] 'size' is a constant and cannot change
```

The value of a result needs a name before its fields can be read:

```vela
r = make(1.0)                            // Result<P>, and P has a field x
print(r.value.x)                         // [nested_field] assign 'r.value' to a local before using its 'x'
```

`fail` ends the program, yet a function that ends with it still needs a return:

```vela
fn find(x: u64) -> u64 {                 // [missing_return] 'find' must return u64 on every path
    for i in 0..9 { if i == x { return i } }
    fail("not there")
}
```
