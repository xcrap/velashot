# Performance playback and verification

[Usage and examples](../guide/performance.md#watch-and-check-a-take)

## Coverage

| Bloodshot 379bb47 | State | Velashot |
| --- | --- | --- |
| `scripts/performance/bundle.mjs` | done | `commandsweb.viewer` embeds every take, JSON analysis, GLB and Three.js runtime in one HTML file before publishing the directory |
| `scripts/performance/viewer.html` | done | `tools/performance/viewer.html`, with desktop and narrow layouts |
| `scripts/performance/viewer.js` | done | `tools/performance/viewer.js` plays, compares, directs and exports takes |
| `scripts/performance/verify.mjs` | done | `tools/performance/verify.mjs` checks GLBs with Khronos and samples the actual skin and animation with Three.js |
| `scripts/performance/package.json` and `package-lock.json` | done | Same pinned versions under `tools/performance` |
| `src/host/character/performance_studio.blood` | done | `commandsstudio` serves the same page with live controls on loopback and answers `POST /direct` |

## Functions

- `commandsweb.viewer(root, folder, names)` writes `index.html` for the named takes or for a direct capture when the list is empty.
- `commandsweb.take(glb, report)` builds a page entry and a live response in the same format.
- `commandsweb.verify(root, args, mut out)` returns the JSON report and the exit status for a list of GLBs and directories.

## Differences

The player is also available on `mocap --viewer`. Direct captures preserve their recorded clock and show joint confidence and, where available, contact intervals and foot clearance. Live direction applies only to a score compiled with `compile --viewer`.

The offline editor in `tools/performance/editor.js` saves character presets, shot direction, lighting and upper-body pose keys. It rewrites the built-in GLB's skin attributes and animation accessors, records key and rim lights with `KHR_lights_punctual` and samples a camera track on the rig's own clock. Motion exports retain flat-foot masks separately from toe support.

`performance live` uses AVFoundation and Vision 3D on macOS 14+. The Swift helper captures a camera preview or reads a local movie, returning landmarks to the Vela solver. `commandsmocap.recorded` publishes observations, replay and solve files together.

The verifier validates the requested travel distance and resolves weighted foot and carton joints against each mesh’s own skeleton. It merges adjacent contact spans before testing the midpoint and anchor. It checks all skin weights for direct foot and toe contacts. The Godot support check also merges unsorted, adjacent and overlapping spans. BVH position channels replace the offset only on the supplied axes. During segmentation, hidden shoulders interpolate between reliable measurements.

Both the player and verifier load the same bundled Three.js 0.187.0. Verification requires Node.js and uses the bundled Khronos gltf-validator 2.0.0-dev.3.10. Velashot emits self-contained GLBs. Verification rejects external resources and reports broken assets without dropping later results. No browser server, CDN or package manager is required to play an exported page.

Maintainers can regenerate the two runtime files with `npm ci --ignore-scripts && npm run build` inside `tools/performance` using esbuild 0.28.2. The generated runtimes include their license texts. The viewer template includes the upstream MIT notice for exported pages.

## Tests

`./velashot test commandsperformance commandsmocap commandsstudio commandscarry` exercises both exports, all five carry presets, the runtime verifier, a changed contact mask, failed publication, the live HTTP socket and a new take. With Playwright and Google Chrome available, follow with `node tests/performance/browser.cjs` to exercise playback, frame stepping, a mobile viewport, phase comparison, live direction and both downloads.

`node tests/performance/film.cjs` also needs FFmpeg and macOS 14+. It animates a synthetic subject into a movie, runs Vision through `--movie`, checks for wrist movement and replays the result offline. It tests character persistence and import, edit round-tripping, an animated camera, changed geometry and selected rotation keys, then verifies the exported GLB and motion pair. This test never uses a camera.

## Requests and language gaps

None.
