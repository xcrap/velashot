# tests-host

What the test files of Bloodshot's `src/host`, `src/project` and `tools` prove, case by case, and where Vela proves the same. Also the checks of bad input in those folders and in `src/verify`. [tests-sim.md](tests-sim.md) does the same for the other folders.

These files are not here because another report covers them:

- `src/verify`: every test file has a row in [verify.md](verify.md).
- `pathtrace_*` and `gpu_pathtrace*` in `src/host/tests`: [tracer.md](tracer.md). `pathtrace_gltf` is here. The other files with `linux`, `wgpu` or `oidn` in their names compare Bloodshot's renderers with each other, and there is one renderer here.

## Totals

| Folder | Files | Covered before | Added now | Not possible here |
| --- | --- | --- | --- | --- |
| src/host | 53 | 84 | 95 | 62 |
| src/project | 9 | 40 | 3 | 6 |
| tools | 14 | 45 | 0 | 22 |
| **All** | **76** | **169** | **98** | **90** |

"Added now" means that at least one part of the case was missing. A name in the tables is a test: `casesaudio` is `tests/casesaudio.vel`, and the word after a colon is the function in it. Expected numbers come from Bloodshot's tests, never from what our code returned.

## Finds

| What was wrong | Test | State |
| --- | --- | --- |
| `--resume` went on with stills or frames of other settings, with frames that were cut short, and with `-0` against `0` | `casesresume` | fixed |
| Flat brand colors changed in a GIF, because ffmpeg left them out of its palette | `casesencode` | fixed |
| `.rgb.mov` and GIF got rounded twice | `casesencode` | fixed |
| `--keyframes` was ignored for ProRes and other formats without keyframes | `casesencode` | fixed, an error now |
| `--crop` and `--still` across a hard cut mixed the exposures of both shots | `casesshutter` | fixed |
| Light below zero made the glow and the light meter darker | `casesplate` | fixed |
| `world.material` took impossible values without a word | `casesmaterial` | fixed |
| One broken pixel in one of several exposures spoiled the frame, and `--negative` stopped | `casesbroken` | fixed |
| A camera with a bank turned level as soon as it was moved | `casesplayer` | fixed |
| Lifting the camera of the preview ignored its distance | `casesplayer` | fixed |
| Shortcuts of the preview also fired with Option or Control | `casesplayer` | fixed |
| A filled path that covers nothing, such as a line there and back, was missing from a project without a word | `projecthostpath`: blanks | an error now |
| A layer bent by a puppet had empty pixels where two triangles meet: 12 of 65,536 in upstream's case | `casespuppet` | fixed |

These came from the error texts:

| Input | What happened | Test | State |
| --- | --- | --- | --- |
| An empty word among the options of a film, as from a variable without a value | The options after it were ignored, with status 0 | `casesoptions` | an error now |
| `--render ""`, or `--render` as the last word | Nothing was made, with status 0 | `casesoptions` | an error now |
| `--preset print --crf 0` | An error from inside x264 | `casesoptions` | an error of ours now |
| A font that is cut short | It stopped with "byte index out of bounds at font.vel:18", without the name of the file | `casesdamaged` | an error with the name now |
| A damaged .hdr or .ies file | The error did not name the file | `casesdamaged` | fixed |
| A film with clipped, overlapping or unreadable text, a faulty 3D scene or sound that is too loud or too quiet | `--render` painted it, where Bloodshot stops with "pre-render verify failed" | `filmverify` | the same check now. `--no-verify` and the preset `previs` skip it |

## Differences

No tolerance was loosened without a reason. These differ:

- **Vortex of the liquid solver.** Upstream's limits hold for all but 32 of 2304 particles. For those 32, on the outer edge, the limits are 1e-9 and 1e-3 in place of 1e-10 and 1e-6. Upstream's limits are those of its Metal solver. Its solver on the processor, which is the one ported here, fills nearly empty faces from their neighbors. This was read in the source and not measured there.
- **Color fringes beside a broken pixel.** Up to 8 pixels may move. Upstream's Metal grade skips the fringes there, while its Linux grade splits a black pixel, as ours does.
- **`--trace-detail 2`** paints the whole picture at twice the size, and upstream only its 3D part.
- **Escape** drops the selection first and then closes our window. Upstream's viewer also leaves the help, the drawing and the side panel one by one.
- **A camera movie in a linear project** must start each picture on a frame of the project, as upstream asks. Upstream also checks how long the last picture lasts.

## Error texts

The 3,136 error texts of these folders were compared with ours: 1,302 in `src/project`, 895 in `src/host`, 776 in `tools` and 163 in `src/verify`. A script paired them by their words. The 682 that matched badly were read, most of them with the condition around them, and the list of those that matched only fairly was looked through. Then more than 100 faulty command lines, 30 faulty projects and 80 damaged files were tried. The table above has what was missing.

Most of the 682 say the same in other words. These have no counterpart:

- Errors of Metal, of windows without a screen, and of moving pictures to and from the graphics card.
- Encoders and pipes of Linux and Windows.
- The protocol of the project preview, which is a second program there, and starting child programs.
- The number of triangles in a text or a filled path. This renderer fills outlines without them, so a path that is too dense for Bloodshot is painted here.

`casesdamaged` opens pictures, EXR, sounds, fonts, movies, lights, lamps, models and instruments that are missing, empty, cut short or full of noise. These still open, because nothing in the file gives the damage away:

- Noise in the second half of a WAV or of a flat .hdr file.
- Noise inside the tables of a font. This can still stop a film with a raw error.
- An instrument (.sfz) without a region, which is an empty instrument in Bloodshot too.

## Tests inside other files

These folders and `src/verify` have 231 more cases in 95 files that are not test files. A script compared their numbers and texts with our tests. The cases of `src/project` and about 30 of the others with few matches were read, and the rest of those were looked up by their subject. Six were missing:

| Case | Here |
| --- | --- |
| project/host/project_path.blood: path_fill rejects empty shapes | Added `projecthostpath`: blanks |
| project/host/project_capacity.blood: child rig peaks and resident isolation surfaces aggregate cleanly | Added `casescapacity`, through real projects |
| host/ffi/puppet.blood: 8192 triangles without shared-edge seams or seek history | Added `casespuppet` |
| host/ffi/gpu_host.blood: a half-pixel title stroke keeps its sharp crest until the focus pull | Added `casespicture`: stroke |
| host/ffi/gpu_host.blood: drop shadow preserves source ink and filters across a clipped corner | Added `casespicture`: shadows |
| host/ffi/particle_draw.blood: linear circles and trailing capsules on the camera-projected canvas | Added `casespicture`: particles |

Not possible here: the cases about the hash of a frame (`frame_hash.blood`), because held frames are found by comparing their pixels, about copying lists of shapes for the graphics card (`capture_post_bounds.blood`, `shutter_snap.blood`), and about headers shared with shaders (`tools/layouts`).

## src/host

### host/capture/blur_config_ext_tests.blood (1)

| Case | Here |
| --- | --- |
| external namespace constructs BlurConfig literals | Not here. It checks that Blood code outside the package can build the settings. Vela has no private structs |

### host/capture/capture_post_tests.blood (3)

| Case | Here |
| --- | --- |
| Metal canvas applies layer effects before scaling and opacity without leaking to the next layer | Added `caseslayer`: checkOrder |
| Metal canvas and frame hash agree on default, blend-only changes and layer order | Added `caseslayer`: checkBlends. The part about the frame hash has no counterpart: every frame is painted |
| prepend_transparent_clear inserts once, preserves order, and respects cap | Not here. It inserts a transparent clear into a Metal batch |

### host/image/flash_limit_contrast_tests.blood (4)

| Case | Here |
| --- | --- |
| mask stays smooth across HD cell boundaries and honors feather 0 | `verifylimit`: feather |
| single flashing bright and red cells leave no hard tile edge on flat frame | `verifylimit`: smooth |
| mixed highlight and red cell preserves redness instead of slamming to grey | `verifylimit`: mixedCell |
| moving flashing blocks, 4:2:0 headroom, and bit-identical clean frames | `verifylimit`: moving |

### host/image/flash_limit_tests.blood (7)

| Case | Here |
| --- | --- |
| clean sequence (static, smooth pan, single cut) is byte-identical | `verifylimit`: whole |
| damps 8 Hz general and 6 Hz saturated-red strobes, passes qa --strict-peak, feathers smoothly | `verifylimit`: whole |
| feather mask ramps smoothly without weakening core or leaking past radius | `verifylimit`: feather |
| declared --cuts prevents cross-cut ghosting and resets history | `verifylimit`: cuts |
| preserves 16-bit PNG fidelity, supports --dry-run, rejects invalid args | `measureimage` |
| --mode contrast leaves zero ghost trail on moving bright bar and dot | `verifylimit`: trails |
| --mode contrast damps full-frame and localized 8-bit/16-bit strobes and keeps clean frames identical | `verifylimit`: whole, moving |

### host/tests/audio_copy_tests.blood (5)

| Case | Here |
| --- | --- |
| --audio-copy command shape and CLI validation | `mediacopy`: commands |
| --render --audio-copy stream-copies AAC .m4a with identical packets and PCM | `mediacopy` with its `.py` |
| --audio-copy preserves all video frames for short, equal, and long audio | `mediacopy` with its `.py` |
| --audio-copy rejects range starting at or after short audio ends | `mediacopy` with its `.py` |
| --audio-copy trims uncompressed PCM sample-exactly without leaking past --to | `mediacopy` with its `.py` |

### host/tests/audio_delivery_tests.blood (8)

| Case | Here |
| --- | --- |
| a silent 24 kHz clip cannot turn 18 kHz into 6 kHz in either order | `mix`: recordings |
| high-rate sources keep the passband and reject frequencies above the new Nyquist | `mix`: rates |
| pre-roll before a trim cannot ring through the slice boundary | `mix`: trims |
| default AudioClip stays bit-identical to audio.mix_resampled across rates | `mix`: windows |
| AudioClip trims [src_in_ns, src_out_ns) cleanly at 48 kHz and 44.1 kHz | `mix`: trims |
| AudioClip edge fades hit zero, midpoint, and scale overlaps without jumps | `mix`: clipFades |
| AudioClip gain_keys interpolate in dB, step on ties, guard non-finite, and shift cleanly | `mix`: gains |
| shaped excerpts match full mix across verify, --audio-out, and FFmpeg Encoder | `mix`: windows. Added `casesaudio`: the sound of a whole movie and of a part of it against `--audio-out`. `mix.load` refuses a clip that is no WAV file |

### host/tests/canvas_film_tests.blood (8)

| Case | Here |
| --- | --- |
| float canvas: thin washes add up as they should, and a frame repeats byte for byte | Added `casesproject` |
| float canvas: a child composition reaches its parent before it is rounded | Added `casesproject` |
| float canvas: shader stamps on the ground and in a layer land as they do on the 8-bit one | Not here. It compares two canvases of Metal. There is one canvas here, and it holds doubles |
| float canvas: a filtered layer sees nothing of the layer drawn before it | Added `caseslayer`: checkFiltered, `casesproject` |
| float canvas: movies store the codec's own layout with the right colour, tags and keyframes | Added `casesproject` with its `.py` |
| float canvas: an encoder and its canvas must agree | Not here. There is one canvas, so an encoder cannot be given the other |
| float canvas: CinemaGrade grades a dark-red gradient in linear light and matches 8-bit | Not here. The 8-bit canvas of the comparison does not exist here. The grade itself is in `casescinema` and `casesplate` |
| float canvas: Scene3D scene-linear plate grades with CinemaGrade and matches 8-bit | Not here. As above |

### host/tests/capture_session_tests.blood (4)

| Case | Here |
| --- | --- |
| BLAS cache serves static prefix without aliasing rewound transient mesh at same MeshId | Not here. It tests a cache of Metal's acceleration structures |
| RenderSession streams rewound windows without stale frame dedup | Not here. Frames are not left out by a hash here |
| sphere clouds invalidate frame dedup hash when moving and keep 0-sphere identity | Not here. As above |
| clipped render verifies only [start_frame, end_frame) | `capturelint` with its `.py` |

### host/tests/capture_tests.blood (4)

| Case | Here |
| --- | --- |
| render_crop rejects empty and overflowing bounds before opening a window | Added `casesshutter` with its `.py` |
| shuttered render_crop centers fixed and auto exposures on crop.t_ns across a cut | Added `casesshutter` with its `.py`. This was a find |
| small 2D layer beside a shader stamp survives 4-sample shutter | Not here. It tests how Metal batches the layers of several exposures. Every exposure is painted whole here |
| triangle-only layer survives 16-sample shutter batch | Not here. As above |

### host/tests/deep_png16_tests.blood (4)

| Case | Here |
| --- | --- |
| deep canvas writes true 16-bit RGBA PNG for --stills, --resume, and --still | `capture`. Added `casespng16` |
| canvas_read_rgba16 unpremultiplies translucent pixels in linear light | Added `casespng16`. The sizes of the read buffer do not exist here |
| paeth_u8x16 matches scalar paeth_sample across boundary and mixed triples | Added `casespng16`: paeth |
| write_rgba16_le_png_in_place matches write_rgba16_png across widths and filters | Added `casespng16`: sized |

### host/tests/encode_tests.blood (13)

| Case | Here |
| --- | --- |
| ffmpeg args drop -shortest, tag bt709+colr, mix multi-audio, honor audio_skip_ns | `encode`. Added `casesencode`: arguments |
| av_last_error reports failure detail on invalid open | `encode` |
| platform encoder encodes H264/HEVC/ProRes4444 with multi-WAV mix and audio_skip_ns | `encode`. Added `casesencode`: the sound to the sample |
| 10-bit HEVC and AV1 formats infer from paths and emit bt709 10-bit ffmpeg args | Added `casesencode`: arguments |
| headless non-Aqua Backend.Auto falls back to FfmpegPipe and direct C WAV feeder rejects bad RIFF | Not here. Choosing another encoder without a screen, and a WAV reader in C |
| GPU yuv420p eligibility and ffmpeg args skip CPU swscale | Not here. Handing 4:2:0 pictures of the GPU to ffmpeg is only a shortcut |
| Backend.Nvenc rejects invalid formats and MediaFoundation stays Windows-only | Not here. NVENC and MediaFoundation do not exist on a Mac |
| draft and bitrate backend errors match the target OS | Added `casesencode`: settings |
| Encoder.open reports OS-specific draft and bitrate backend errors | Added `casesencode`: settings |
| AV_CAPTURE_YUV420P rejects odd dims and converts BT.709 TV-range deterministically | Added `casesencode`: codes |
| ProRes 4444 tags BT.709 setparams and writes colr atom | Added `casesencode`: arguments |
| ffmpeg_stderr_tail bounds output on a UTF-8 boundary | Not here. ffmpeg writes to the terminal here |
| write_frame failure preserves FFmpeg stderr and reaps child | `encode`: a missing folder and an aborted movie. The words of ffmpeg go to the terminal |

### host/tests/exr_plate_tests.blood (2)

| Case | Here |
| --- | --- |
| linear_exr: RLE scanline and tiled beauty FLOAT32 decode matches exact values and rejects truncated streams | `mediaexr`: patterns. `exr` |
| exr_plate: Metal stream_plate preserves scene-linear EXR beneath a half4 custom shader | `mediaexr`: sequences. The shader on top has no counterpart |

### host/tests/gpu_cinema_math_tests.blood (2)

| Case | Here |
| --- | --- |
| cinema_math: linear and non-linear CPU grade matches live Metal within 1/255 | Added `caseslook`: checkGrade |
| measure_png: RGB8 and RGBA8 PNGs round-trip byte-exact through decode_image_rgba | Added `casestone`: pictures |

### host/tests/gpu_cinema_tests.blood (13)

| Case | Here |
| --- | --- |
| CinemaGrade.none is a byte-exact pass-through, in Blood and in the Metal host | Added `casescinema`: checkNothing |
| Metal bloom and halation radiate warm light off a crimson bar and a white bar into the dark | `gradefilm`: checkGlow |
| Metal chromatic dispersion splits red outward and blue inward at the corners, never at the centre | `gradefilm`: checkDispersion |
| Metal film grain is deterministic per seed, zero-mean, monochrome and gone at white | `gradegrain`. Added `casescinema`: checkGrain |
| Metal vignette is cosine-fourth at the corners and the ambient key light lifts the void, not the highlights | `gradefilm`: checkKey, `grade` |
| a warm 1080p CinemaGrade pass with everything on stays inside its 0.6 ms GPU budget | Not here. A time limit for the GPU. The grade runs on the processor |
| Metal print tooth specks crimson ink and lifts black stock, pinned to the frame, and is off at zero | Added `casescinema`: checkTooth |
| a lost Metal encoder fails CinemaGrade loudly and never downloads a stale frame | Not here. A lost Metal encoder |
| anamorphic bloom gains horizontal wings without stretching halation | Added `casescinema`: checkWings |
| cinema_post_slice rejects dimensions above 16384 without touching output | Not here. A limit of Metal textures |
| 35mm clumped RGB grain, bit-identical zero defaults, and halation_spread | Added `casescinema`: checkClumps |
| 35mm dye-cloud grain is stationary across seeds and spatial phases | Added `casescinema`: checkSteady |
| 2D Gaussian halation_spread > 32 qpx is untruncated, symmetric on odd qw, and continuous | Added `casescinema`: checkFar |

### host/tests/gpu_cloud_tests.blood (1)

| Case | Here |
| --- | --- |
| relighting changes cloud self-shadow without moving mass or retaining another seed | Added `caseslook`: checkCloud |

### host/tests/gpu_daylight_tests.blood (1)

| Case | Here |
| --- | --- |
| the extracted disk lights the front of the chart once, then rotates behind it | Added `caseslook`: checkDay |

### host/tests/gpu_field_tests.blood (8)

| Case | Here |
| --- | --- |
| separate ground and cover survive derive, gather, view changes and an out-of-order replay | Not here. A field is a Metal program that a film brings along. Films are Vela code here, so there is no bake, handle or index to test |
| a zero-step tape or one over the memory or dispatch budget is rejected before Metal allocates | Not here. As above |
| scatter resolves collisions, clears between exposures and replays on both capture paths | Not here. As above |
| a view reading a scatter plane without a producer is rejected at registration | Not here. As above |
| a baked lookup sees completed histories, follows the model and survives switching views | Not here. As above |
| a missing index fails registration even if only the scatter uses it | Not here. As above |
| scatter and resolve see the same look, changing exposure keeps the handle, changing look does not | Not here. As above |
| neither a bake nor an index can depend on the view and missing view data fails early | Not here. As above |

### host/tests/gpu_hdr_post_tests.blood (3)

| Case | Here |
| --- | --- |
| a linear plate sees diffraction once and resetting the grade clears its tail | Added `casesplate`: checkRays |
| NaN and Inf pixels do not poison HDR bloom, aperture, diffusion or CA | `gradefilm`: checkBroken. Added `casesplate`: checkBroken. Up to 8 pixels move beside a broken one, see "Differences" |
| HDR shutter integration drops non-finite samples, rejects non-finite weight, and handles odd sizes | Added `casesbroken`, `casesplate`: checkFilm, checkSoft. This was a find |

### host/tests/gpu_hdr_tests.blood (7)

| Case | Here |
| --- | --- |
| linear shutter, AgX shoulder, broad bloom and directional aperture preserve superwhite light | Added `casesplate`: checkLamp |
| selecting a byte kernel alongside a half4 kernel preserves every BGRA code and alpha | Not here. Both kernels are Metal programs of a film |
| display ink can meter the current superwhite plate before the shoulder | Not here. As above |
| hdr_film agx_ocio matches Blender 5.2 OCIO on Metal while default agx stays byte-exact | `gradetone`: checkBlender, with Blender's own numbers |
| AgX and AgX OCIO non-unit slopes pivot at 0.18 and preserve monotonicity | `gradetone`: checkInverses. Added `casestone`: slopes |
| CinemaGrade slots 21..23 select agx_ocio, isolate halation_threshold, and decouple star_intensity | Added `casesplate`: checkSlots |
| CustomShaderSpec.denoise runs OIDN on linear half4 plates and rejects uchar4 | Not here. It cleans the output of a Metal program with OIDN |

### host/tests/gpu_history_guides_tests.blood (3)

| Case | Here |
| --- | --- |
| a private scrim cannot steer a moving reflection in another set | Added `caseshistory`: cloths |
| a new dome, secondary albedo or lamp ends the entire radiance window | Added `caseshistory`: relights |
| camera movement across a static shadow keeps lit receiver samples | Added `caseshistory`: shadows |

### host/tests/gpu_history_phase_tests.blood (1)

| Case | Here |
| --- | --- |
| four temporal phases keep independent measurements across a reverse seek | Added `caseshistory`: the last part |

### host/tests/gpu_lens_tests.blood (1)

| Case | Here |
| --- | --- |
| Metal MacroLens keeps the focal plane sharp, melts the far field, floats the HUD | Added `caseslook`: checkLens. The writing on top is in `stagelens` |

### host/tests/gpu_linear_camera_tests.blood (1)

| Case | Here |
| --- | --- |
| 10-bit HEVC open, rate match, preferredTransform rotation, and GOP preroll seek | `projecthostlinear`, `videoincolor`. Added `casescamera`: rate, size, turn and order of reading |

### host/tests/gpu_liquid_surface_tests.blood (8)

| Case | Here |
| --- | --- |
| liquid surface routes isolated particles in order, including empty input | Added `casessurface`: spray |
| spherical liquid kernel is outward CCW with radial analytic normals | Added `casessurface`: single |
| one-particle sheet stays connected, with no holes or spray contamination | Added `casessurface`: sheet |
| distant meshed drops occupy a sparse 512 voxel domain without smoothing | Added `casessurface`: distant |
| liquid surface rejects invalid input, draft mode and exceeded budgets | Added `casessurface`: spray |
| filled spherical drop retains smooth normals and interpolated motion | Added `casessurface`: filled |
| 128 cubed APIC splash has repeatable welded surface and CPU volume | Not here. It compares two solvers of upstream. There is one here |
| 256 cubed APIC splash has repeatable welded surface and CPU volume | Not here. As above |

### host/tests/gpu_liquid_tests.blood (14)

| Case | Here |
| --- | --- |
| bit-identical liquid replay across bricks, substeps, affine rows and stats | Added `casesliquid`: checkReplay |
| quadratic APIC reproduces an affine vortex across brick boundaries | Added `casesliquid`: checkVortex. Two limits differ, see "Differences" |
| isolated drops keep constant velocity across empty air | Added `casesliquid`: checkDrops |
| surface tension produces a positive pressure jump on a spherical drop | Added `casesliquid`: checkTension |
| 32 cubed tank matches CPU and analytic hydrostatic head within one percent | Added `casesliquid`: checkTank |
| sealed tank removes the constant pressure mode | Added `casesliquid`: checkSealed |
| 32 cubed dam break agrees with CPU on moving particle positions and velocities | Not here. It compares two solvers of upstream |
| high-speed particles cannot tunnel through a sub-cell cup wall or floor | Added `casesliquid`: checkCup |
| translating wall carries particles on a sparse 512 cubed domain | Not here. Walls that move within a step exist only in the Metal solver |
| custom SDF is rejected before particle mutation | Not here. The solver on the processor takes any distance field |
| moving sub-cell solids cannot pass through a stationary particle | Not here. Walls that move within a step |
| invalid input preserves the full particle packet | `liquid`, `liquidsolver` |
| a submerged cut cell does not become free air | Added `casesliquid`: checkBall |
| open faces discard only outflow, keeping the other particles in order | Added `casesliquid`: checkOpen |

### host/tests/gpu_mac_canvas_fault_tests.blood (5)

| Case | Here |
| --- | --- |
| failed 4x first-sample recording does not replay stale prior raster | Not here. Faults of a Metal canvas and of its window |
| failed 4x replay encode reports error and drops partial batch across handle switch | Not here. As above |
| canvas_mesh_complete rejects missing draw without mutating recovery | Not here. As above |
| dropped UI offscreen flush fails canvas_finish and readback, then recovers | Not here. As above |
| SceneReader.read_bgra names the failing frame and recovers | Not here. The reader names the failing frame in `worker`. The fault itself cannot be planted here |

### host/tests/gpu_mac_hardening_tests.blood (7)

| Case | Here |
| --- | --- |
| recovery_matches rejects null homography when nh == 8 | `mediarecovery` |
| av_open_with_bitrate rejects oversized bitrate and dimensions | Added `casesencode`: settings |
| shutter_step_slice rejects zero and oversized dimensions | Not here. Arguments of a Metal call. `film` refuses bad shutters itself |
| shader_compile_mapped and canvas_card_source reject null slices | Not here. Null pointers of a C call |
| canvas_arm_base rejects NaN scale and text_offsets rejects invalid UTF-8 without mutating state | Not here. Arguments of a Metal call |
| canvas_arm_base and shader_apply_bgra reject dimensions above 16384 | Not here. A limit of Metal textures |
| canvas_arm_base rejects unsupported scales without mutating state | Not here. Arguments of a Metal call |

### host/tests/gpu_map_tests.blood (2)

| Case | Here |
| --- | --- |
| an immutable mapped stamp preserves code values, mip and wrap at texel centres | Not here. A Metal program of a film |
| mapped stamp rejects strips with either axis above 16384 | The limit of 16384 is in `material.mapFault` |

### host/tests/gpu_negative_tests.blood (2)

| Case | Here |
| --- | --- |
| a shuttered EXR negative keeps scene light apart from transparent ink and round-trips | `capture`. Added `casesnegative`: 4, 1 and 0.25 to the last bit |
| Scene3D material validator reports exact failing object and field | Added `casesmaterial` with its `.py`. This was a find |

### host/tests/gpu_rapids_tests.blood (1)

| Case | Here |
| --- | --- |
| a wave outruns its foam, reflects off a dry wall and replays on an independent clock | `riverrapids` |

### host/tests/gpu_track_tests.blood (4)

| Case | Here |
| --- | --- |
| surface_step tracks shift, rejects truncated slices, and fails closed on weak seeds/frames | `mediasurface`: shifts |
| cylinder_step tracks shift, rejects truncated slices, and stops after weak seed or max_gap | `mediacylinder`: shifts |
| plane_step tracks shift, rejects truncated and overlapping slices, and handles weak seeds/frames | `mediaplane`: shifts |
| plane_step stays in bounds on minimum, border-touching, and odd-dimension frames | `mediaplane`: bounds |

### host/tests/history3d_tests.blood (5)

| Case | Here |
| --- | --- |
| temporal history follows the output cadence, dolly and shutter phase up to the cut | A film calls `tracetime` itself, so the capture has no history of its own. Pans, slides and cuts are in `tracetime` |
| temporal reader replays a moving pose after live light, pose, tint, view and clock edits | Not here. As above. There are no live edits of a scene behind a history |
| a late shutter phase cannot borrow an outgoing frame across a sub-frame cut | Cuts between two frames are in `tracewindow` |
| append_previous rejects short params slices and respects CAM_MAX_HISTORY | Not here. Slices of a C call |
| history_window_into matches history_window across cuts and reuses scratch | Not here. A buffer that is used again |

### host/tests/host_validation_tests.blood (6)

| Case | Here |
| --- | --- |
| rejects zero rate components and non-1x or reverse ramps | `projecthostclock` |
| project_encoder guards end < start and project_runs skips expired clips | `projectrender` for the one frame of a PNG. Added `casesschedule`: runs |
| project_emitter_ns handles reverse clock and static_gradient checks matte/blend | Added `casesschedule`: backwards. The shortcut for still gradients does not exist here |
| rejects zero, oversized, and buffer-exceeding output before draw_linear_plate | `projectclipreview` for the size. The buffer is made to measure |
| avwriter rejects unsupported codec_id and truncated WAV data chunk | `wav`. The codec is an enum here |
| ink_trail cool_alpha=0 tail, distortion_wave dispersion=0, and blood_rain run cleanly | Added `casesstamp` |

### host/tests/performance_cli_tests.blood (5)

| Case | Here |
| --- | --- |
| perf cli: help, bad args, and json codec helpers | `commandsperformance`: arguments |
| perf cli: benchmark with --motion and capture on tiny BVH | `commandsperformance`: clips |
| perf cli: segment and compile publish library and refuse overwrite | `commandsperformance`, `commandscarry`: lengths |
| perf cli: mocap on synthetic film publishes capture assets | `commandsmocap`, `commandstake` |
| perf cli: mannequin hand chains, from-fbx, lift codec, and preview-mesh | `commandsperformance`: lift, `skinfit`, `skin` |

### host/tests/player_common_tests.blood (4)

| Case | Here |
| --- | --- |
| frame clamp, step bounds, overflow, and scrubber math | `preview` for the scrubber. Added `casesplayer`: frames |
| note typing and single-line text edit decoding | The text field of the window types. Added `casesplayer`: notes |
| shortcut mapping, modifiers, R split, and beat pick | Added `casesplayer`: beats, modifiers. This was a find |
| preview key handler guards total_frames <= 1 and replays beat on R | Added `casesplayer`: frames, beats |

### host/tests/preview_tests.blood (5)

| Case | Here |
| --- | --- |
| stateless adaptive probe and pure CPU dump_layout_json | `film`: adaptive, `commandslayout` |
| paired EV_KEY and EV_TEXT printable events do not double-fire | Not here. A key arrives as one event here |
| pv_scrub_frame matches pv_draw_scrubber across widths and bounds | `preview` |
| dump_layout_json resolves clip-indexed and banded text runs | `commandslayout`: rotated, rest. Upstream also tests how it packs a clip into a record |
| scene_dump_text measures registered font with exact FaceTable advance | `capturelayout`, `commandslayout`. The layout always measures the real font, as `font` checks in Python |

### host/tests/project_preview_tests.blood (6)

| Case | Here |
| --- | --- |
| it holds exactly the frames asked for, as one segment, and reads back in the right colour | Not here. Upstream's preview is a second program behind a pipe. Here `projectclipreview` draws in its own process, so nothing sends these requests. See docs/port/project.md |
| the next one after an edit shows the edit | Not here. As above |
| an input that changes while it is drawn refuses it | Not here. As above |
| when the front end leaves, the piece stops and nothing is left of it | Not here. As above |
| an early request is kept, and the end of the requests says the front end has left | Not here. As above |
| what it can't do is refused by name, before anything is written | Not here. As above |

### host/tests/recording_tests.blood (3)

| Case | Here |
| --- | --- |
| audio.audio_bridge: an audio Score loop bounces seam-clean into a motion WAV | Added `casessound`: checkLoop |
| the default kit loads six real 48 kHz stereo recordings and mixes them | Added `casessound`, `mix`: kit |
| add_cinema_impact is one crisp, weighty, calibrated hit with no release click | Added `casessound` |

### host/tests/render_resume_env_tests.blood (3)

| Case | Here |
| --- | --- |
| --stills --resume rejects changed renderer env overrides and ignores non-pixel vars | Added The variables that change the renderer do not exist here. `BLOODSHOT_PARAMS` and `--spp` are in `casesresume` |
| --render --resume rejects changed renderer env overrides and legacy v2 stamps | Added As above, and stamps of an old version |
| resume env override list is sorted, covers GPU headers, and formats canonically | Not here. The list of those variables |

### host/tests/render_resume_mix_tests.blood (2)

| Case | Here |
| --- | --- |
| mixing plain --stills or --still with --stills --resume fails closed | Added `casesresume` with its `.py` |
| --render --resume rejects unstamped staged frames without meta.json | Added `casesresume` with its `.py` |

### host/tests/render_resume_params_tests.blood (2)

| Case | Here |
| --- | --- |
| --stills --resume rejects mismatched --set and --params-json and accepts equivalent resolved params | Added `casesresume` with its `.py`. This was a find |
| --render --resume rejects mismatched --set and legacy stamps without params | Added `casesresume` with its `.py` |

### host/tests/render_resume_stage_tests.blood (3)

| Case | Here |
| --- | --- |
| stage PNG codec round-trips unaligned widths, alpha, and reused scratch | Added `casesresume`, `casespng16` |
| resume deduplicates holds across fresh, mid-hold, mid-motion, and full replay | Added `casesresume`. Frames that repeat are painted again here, with the same pixels |
| resume preserves transparent alpha frame hashes across hold and move | Added `casesresume` with its `.py` |

### host/tests/render_resume_tests.blood (6)

| Case | Here |
| --- | --- |
| resume staged PNG round-trips BGRA8 bit-exactly and rejects corruption | Added `casesresume` with its `.py` |
| render --resume skips valid frames, replaces stale .tmp and corrupt PNG, and matches fresh render | Added `casesresume` with its `.py` |
| resume rejects mismatched settings, corrupt metadata, and deep video | Added `casesresume` with its `.py`. This was a find |
| encode_png_rgba16 writes valid big-endian 16-bit RGBA PNG and deep resume accepts it | Added `casesresume` with its `.py` |
| resume stamp omits empty shutter_ranges and fails closed on schedule or alpha mismatch | Added `casesresume` with its `.py` |
| --shutter-range drives per-frame taps in render and resume, and 2D --still/--stills --transparent keeps alpha | Added `casesresume` with its `.py` |

### host/tests/session_tests.blood (3)

| Case | Here |
| --- | --- |
| protocol, strict FilmParams validation, atomic set, bounded undo, and EOF/quit | `commandssession`: protocol, requests |
| diff_bgra8_splice matches full diff_rgba8 and leaves outside bytes untouched | `commandssession`: differences |
| partial object and rect re-render, exactness, staleness, and auto-promotion | `commandssession` with its `.py` |

### host/tests/shot_install_tests.blood (1)

| Case | Here |
| --- | --- |
| deduplicates shared image slots, seals silk, wraps maps, and rewinds on failure | See docs/port/tracer.md: ported without the files that it reads |

### host/tests/temporal_merge_tests.blood (6)

| Case | Here |
| --- | --- |
| ordered merge stops in both directions, wraps short films and honors seam cuts | `tracewindow` |
| both merge radii reduce raw and prefiltered OIDN error and QA shimmer | `tracemerge` |
| disocclusion and the moving image in a stationary mirror leave no trail | `tracemerge` |
| visible lamp protects both footprints and the one pixel rim | `tracemerge` |
| a moving target behind glass and an abrupt relight keep the center | `tracemerge` |
| exact cyclic f0 equals fN across seeks, cache rotation and cut resets | `tracewindow`, `tracemerge` |

### host/tests/trace_detail_tests.blood (3)

| Case | Here |
| --- | --- |
| trace detail defaults to one, accepts two and rejects other budgets | `captureflags` with its `.py` |
| a 2x HDR plate keeps the native overlay and grade on both canvases | `captureflags` with its `.py`. Here the whole picture is painted at twice the size, see "Differences" |
| 2x resolves linear RGBA after raw trace or merge and OIDN, with exact replay | `captureflags` with its `.py` |

### host/tests/viewer_app_tests.blood (6)

| Case | Here |
| --- | --- |
| search space key, paired events, R reload, and empty playlist_set refresh | `viewer`, `workersteer` |
| env spp, poll wait, non-progressive vs progressive tick, and immediate input aborts | Not here. The pace of its refinement. Ours is another one and is tested in `previewcamera` |
| modifiers survive unmodified move, drag threshold preserves selection, Escape unwinds the UI | Added `casesplayer`: drags, `preview`. Escape differs, see "Differences" |
| CLI parsing, layout scrubber auto-hide, modes and state JSON | `commandsviewer`, `workercontrol` |
| hover EV_MOVE, playlist_scroll, fit_a stroke, and latest.txt export | `viewer`, `workersteer`. How the list scrolls belongs to the window |
| select cancels active build and film resolution requires ident and repo checkout | `workercontrol`, `viewer` |

### host/tests/viewer_camera_tests.blood (4)

| Case | Here |
| --- | --- |
| orbit_camera extracts basis with roll, round-trips JSON, and rejects invalid payloads | Added `casesplayer`: banked, `worker`. This was a find |
| orbit_pan tracks viewport 1:1 on reframed basis and uses yaw/elev fallback | Added `casesplayer`: slides |
| orbit_focus centers pivot on hit with modest zoom and orbit_reset clears all | Added `casesplayer`: approaches |
| floor guard holds across pan, dolly, focus and Scene3D unless Option free | Added `casesplayer`: grounds |

### host/tests/viewer_ipc_tests.blood (2)

| Case | Here |
| --- | --- |
| corrupt PNG after valid PNG drops prior pixels and state emits build_detail | `workercontrol`. Added `casesviewer` with its `.py` |
| opens MP4 as video, seeks, closes on switch, and reports decode errors | `viewer` with its `.py`. Added `casesviewer`: a broken movie |

### host/tests/viewer_orbit_tests.blood (6)

| Case | Here |
| --- | --- |
| dynamic draft EMA hysteresis, quantization, and clamp | Not here. Another design: our preview halves the size when a picture takes too long. No test measures that |
| progressive target, reset/add ramp, budget clamp, adaptive edge, and abort | Not here. Another design: 16, 64 and then all samples, in `previewcamera` |
| drag wrap, elevation clamp, ground guard, zoom bounds, lift and three-stage settle | Added `casesplayer`: drags, lifts. This was a find |
| per-stage render size keeps aspect, caps the long edge, and picks spp | Not here. Another design, as above |
| ground guard keeps the eye above y = 0 for a raised hero camera | Added `casesplayer`: guarded |
| draft clamp enforces spp 1, five bounces, adaptive/lens/temporal off | Not here. Another design: drafts take at most 4 samples and one exposure here. No test measures that |

### host/tests/viewer_worker_tests.blood (3)

| Case | Here |
| --- | --- |
| arg check, resize bounds, frame clamp, and spp/draft overrides | `worker` with its `.py` |
| line reader handles framing, CRLF, EOF, and oversized lines | `worker` with its `.py` |
| CPU protocol round-trip (info, pick, export_glb, errors, quit) | `worker` with its `.py` |

### host/tests/pathtrace_gltf_tests.blood (10)

| Case | Here |
| --- | --- |
| GLB material overrides share geometry only for matching streams | `meshio`: testLinked |
| a glTF parent turns both the child origin and its local axes | `meshio`: testLinked |
| an external BIN shares the GLB draw order and binds by document URI | `meshio`: testLinked |
| embedded GLB views share dense map IDs and malformed later primitives roll back | `meshio`: testEmbedded |
| embedded PNG albedo, normal, G/B roughness and metalness plus JPEG emission reach Scene3D | `meshio`: testEmbedded, testDecode |
| GLB export/import round-trips KHR_materials_clearcoat and KHR_materials_volume | `meshio`: testVolume |
| KHR_materials_clearcoat normal map, defaults, and invalid extension rejection | `meshio`: testExtensions |
| GLB export/import preserves flip_normal_y and clearcoatNormalTexture | `meshio`: testFlips |
| glTF imports clearcoat scale/roughness, occlusionTexture, and KHR_materials_specular | `meshio`: testExtensions |
| glTF imports KHR_materials_sheen | `meshio`: testExtensions |

## src/project

### project/doc/cli_verbs_tests.blood (4)

| Case | Here |
| --- | --- |
| in-process 3D LUT probe, invalid LUT, and missing file | `projectcli`: tables |
| strict validate on custom-font fixtures, measure, and overflow | `projectcli`: words |
| nested comp, matte_visible dedup, and bounds | `projectcli`: scenes |
| project.init, apply, undo, and diff: full round-trip and guards | `projectcli`: editing |

### project/doc/json_tests.blood (6)

| Case | Here |
| --- | --- |
| Python-exact float formatting and exponent rules | `projectdocnum` |
| integers, arbitrary-precision BigInt, and -0 normalization | `projectdoc` |
| ensure_ascii escaping, DEL, and UTF-16 surrogate pairs | `projectdoc` |
| Unicode code-point key sorting, BOM, and pretty/encode modes | `projectdoc` |
| rejects duplicate keys, NaN/Infinity, overflow, and malformed syntax | `projectdoc` |
| SHA-256 revision matches CPython document.revision | `projectdoc` |

### project/doc/packaging_dispatch_tests.blood (7)

| Case | Here |
| --- | --- |
| os_bridge nlink, anchored dir, and exclusive rename | `projectdocpack`, `mediafolder`, `projectdocsave` |
| fonts and fit-text and captions CLI | `projecttextfit`, `projecttextcaption` |
| package write, verify-package, and external hardlink rejection | `projectdocpack` |
| pure-Blood scopes and linear EXR header | `projectrenderpreview`, `exr` |
| plate_wire BKU1 encode and freeze/import-take validation | `medialive` with its `.py`, `projectcli`: parcels |
| occlude, holdout, match, qualify, and preview error/validation dispatch | `projectcli`: parcels, `projectclipreview` |
| preview and scopes surface renderer launch errors instead of missing ack | Not here. It starts no second program for a preview |

### project/doc/project_tests.blood (11)

| Case | Here |
| --- | --- |
| frame_at handles frames, durations, markers, and drop-frame timecode | `projectdoccheck` |
| ratio, scalar_speed, region, and optical_glow | `projectdoccheck` |
| accepts valid generators, paths, particles, effects, groups, mattes, events | `projectdocvalid` |
| catches overlaps, group cycles, interleaved isolation, and bad effects | `projectdocvalid` |
| fingerprint, validate, inspect, diff --frame-hashes, and not_implemented errors | `projectcli`: reading |
| pinned revisions match committed assets/pictures projects | `projectdoc`, `projectcli`: scenes |
| publish with replace=false refuses to overwrite an existing file | `projectdocsave` |
| host-flavored helpers, bash shim filter, and disk-free check | Folders and take paths: `projectdocsave`, `platetake`. Added `casesprojectcli`: the free space of a disk. The rest is about Windows |
| every registered verb prints usage and exits 0 on --help and -h | `projectcli`: help |
| known verbs return usage errors on missing or invalid arguments | `projectcli`: asking |
| media and binary files passed as PROJECT return usage error | `projectcli`: strangers |

### project/doc/schema_proof_tests.blood (5)

| Case | Here |
| --- | --- |
| schema index, sections, pretty output, and flag conflicts | `projectdocschema`, `projectcli`: asking |
| apply error messages match Python for missing ops file and bad JSON | Added `casesprojectcli` |
| ICC v4 profile, CRC-32, and BGRA proof PNG writer | `projectrenderproof` with its `.py` |
| camera solves a homography track and rejects other models | `projectdoccamera` |
| svg rejection, verify-package missing dir, proof-bg, and silent delegation | `projecttextsvg`. Added `casesprojectcli` |

### project/ops/ops_tests.blood (4)

| Case | Here |
| --- | --- |
| split rebinds end-anchored markers to the right half and undoes cleanly | `projectops`: splitMarkers |
| lift rebinds end-anchored markers with and without ripple and undoes cleanly | `projectops`: liftMarkers |
| insert rebinds end-anchored markers to the shifted right half and undoes cleanly | `projectops`: insertMarkers |
| inverse handles adding a matte and its source clip with an isolated group | `projectops`: addedMatte |

### project/schema/ramp_tests.blood (5)

| Case | Here |
| --- | --- |
| held segment keeps outgoing speed and matches edit.SpeedRamp | `projectdocramp` |
| held segment accepts next key with non-dividing denominator | `projectdocramp` |
| multi-segment hold-linear-hold stays continuous and matches edit.SpeedRamp | `projectdocramp` |
| linear hold:false stays unchanged and zero speed is rejected by schema | `projectdocramp` |
| pack checks held source_bounds in both directions | `projectdocramp` |

### project/text/fit_text_tests.blood (3)

| Case | Here |
| --- | --- |
| negative left and right side bearings fit in ink and box modes | `projecttextfit` |
| Segoe UI descenders fit the widened TextRun box with exact baseline | Not here. A font of Windows. The rows and boxes are in `projecttext` |
| faces taller than the single-line TextRun cap still report run_clip | `projecttextfit`, `projecttext` |

### project/text/font_list_tests.blood (4)

| Case | Here |
| --- | --- |
| unicode breaks and properties | Not here. Linux only, the test returns on a Mac. Line breaks are in `projecttextfit` |
| font catalog is deterministic, sorted, valid UTF-8, and sizes cleanly | Not here. Linux only |
| fonts, fit-text, and captions CLI end to end | Not here. Linux only |
| font fallback check reports covered, missing, and invalid inputs | Not here. Linux only |

## tools

### tools/bench_render.blood (5)

| Case | Here |
| --- | --- |
| parses render, psnr and loadavg lines | Not here. Left out on purpose, see docs/COVERAGE.md |
| stats, rounding and timestamp match Python formatting | Not here. As above |
| CLI flags, defaults and error handling | Not here. As above |
| JSON matches Python key order, spacing and ASCII escaping | Not here. As above |
| benchmarks a stub binary and rejects bad lint JSON | Not here. As above |

### tools/farm/farm_cas_tests.blood (4)

| Case | Here |
| --- | --- |
| farm: strict PNG and EXR validation and sidecar sha256 | `farm`: frames as files |
| farm: CAS manifest diff, incompressible skip, cache path, and ControlMaster | `farm`: store, ssh, `farmssh` |
| farm: manifest, asset-dir, and auto-assets enforce secret deny-list | `farm`: assets |
| farm: ensure_ssh_control_dir reuses only owned mode-0700 non-symlink dirs | `farm`: folders |

### tools/farm/farm_e2e_tests.blood (10)

| Case | Here |
| --- | --- |
| farm: queue work stealing favors fast worker | `farmrun`: a fast and a slow worker |
| farm: weighted failover to healthy worker | `farmssh`: a Mac that does not answer |
| farm: single worker retries and exhaustion | `farmrun`: a worker that fails |
| farm: setup failure hands off without consuming retry | `farmssh`: no failed try |
| farm: dry run does not touch network or create out | `farmrun`: the plan alone |
| farm: local end-to-end resume and cleanup | `farmrun`: one worker |
| farm: CLI validation and queue dry run | `farmrun`: the help and mistakes |
| farm: local failure exits nonzero and cleans up | `farmrun`: one worker that fails again and again |
| farm: keep_remote skips cleanup | `farmrun`: `--keep-remote` |
| farm: remote RealTransport end-to-end with mocked ssh | `farmssh` |

### tools/farm/farm_resume_tests.blood (4)

| Case | Here |
| --- | --- |
| farm: CAS delta sync, exec-prefix isolation, and EXR over mocked ssh | `farmssh`: the store |
| farm: local single-output still, crop, pick, and truncated-PNG resume | `farmrun`, `farmfilm`: one still, a crop and a pixel |
| farm: resume rerenders stale frames after interrupted job change or rebuild | `farmrun`: frames of another job |
| farm: mux writes sibling temp atomically and preserves prior movie on failure | `farmrun`: a movie, and one that fails |

### tools/farm/farm_unit_tests.blood (17)

| Case | Here |
| --- | --- |
| farm: valid frame specs | `farm`: frameLists |
| farm: invalid frame specs rejected | `farm`: frameLists |
| farm: parse worker specs | `farm`: workers |
| farm: invalid worker specs rejected | `farm`: workers |
| farm: fleet JSON and duplicates | `farm`: workers |
| farm: fleet validation errors | `farm`: workers |
| farm: weighted exact partition and ratios | `farm`: shareOut |
| farm: asset validation | `farm`: assets |
| farm: remote root validation | `farm`: folders |
| farm: shell quoting and env validation | `farm`: quoting, nasty |
| farm: tar extraction rejects traversal, non-file, and bad PNG | `farm`: archives |
| farm: tar extraction skips binary PAX xattr records and keeps path checks | `farm`: archives |
| farm: Mach-O and preflight parsing | `farm`: the program and the Mac |
| farm: resume skips valid matching job and rerenders corrupt or stale | `farmrun`: frames of another job |
| farm: ssh base args and mux command | `farm`: ssh |
| farm: flags match bloodshot CLI source | `farmfilm`: the flags are flags of films |
| farm: exec-prefix, audio mux, single-output modes, and passthrough args | `farm`: ssh, `farmrun`: a movie, one still |

### tools/fetch_materials_tests.blood (6)

| Case | Here |
| --- | --- |
| repo manifest checks clean and lists empty | Not here. Left out on purpose, see docs/COVERAGE.md |
| refuses pending installs, bad checksums, bad slugs and URLs | Not here. As above |
| decodes all 16-bit PNG filters, rejects bad CRC, installs and verifies | Not here. As above |
| failed download leaves existing pack intact and reports oversize | Not here. As above |
| refuses wrapping integers and invalid TOML table shapes | Not here. As above |
| resolves symlink parents via fs, passes -q/-g, blocks symlink escape | Not here. As above |

### tools/film_layout_tests.blood (1)

| Case | Here |
| --- | --- |
| multi-file films allow nested subdirectories and keep main.blood at root | Not here. It checks the folders of a Blood film |

### tools/frames/frames_tests.blood (5)

| Case | Here |
| --- | --- |
| frames: use absolute half-open sample boundaries | `commandsframes`: choosing |
| frames: peak across planes, exclusive end, and gaps remain silent | `commandsframes`: times |
| frames: center survives clipping and a sparse step | `commandsframes`: times |
| frames: review geometry and a full-size still | `commandsframes`: sheets |
| frames: captions round exact half units to even | `commandsframes`: sheets |

### tools/linux_compute_tests.blood (1)

| Case | Here |
| --- | --- |
| noncompliant adapter flag is strictly opt-in | Not here. Linux only |

### tools/linux_proof.blood (4)

| Case | Here |
| --- | --- |
| EXR header and plate match native writer bytes | Not here. Linux only. EXR files and half numbers are in `exr` |
| f16 decoding handles normals, subnormals, signed zero and inf | Not here. As above |
| parses frame-sha256 lines and ignores malformed tokens | Not here. As above |
| write_edit_json emits valid edit document with in=0 | Not here. As above |

### tools/pipes.blood (1)

| Case | Here |
| --- | --- |
| the renderer survives a helper that is slow, wrong or gone | Not here. Left out on purpose, see docs/COVERAGE.md |

### tools/python_files.blood (3)

| Case | Here |
| --- | --- |
| the first line counts only when it starts Python | Not here. Left out on purpose, see docs/COVERAGE.md |
| inline Python via -c or heredoc is caught | Not here. As above |
| every file git would commit is checked, and no other | Not here. As above |

### tools/viewer_tests.blood (5)

| Case | Here |
| --- | --- |
| bool, float, suffix and spaced JSON helpers | `commandsviewer`: helpers |
| payloads match contract across commands and flags | `commandsviewer`: payloads |
| usage errors and cached state | `commandsviewer`: mistakes, cached |
| IPC timeout cleans up cmd file and reply parser unlinks replies | `commandsviewer`: talking |
| steer formats body with sibling txt and validates inputs | `commandsviewer`: steering |

### tools/wrapper_dir_tests.blood (1)

| Case | Here |
| --- | --- |
| target/qa and target/sheet directories never trigger exit 126 or get clobbered | Not here. It tests upstream's shell script |
