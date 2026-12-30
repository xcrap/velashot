# Handover: 2D drawing, effects and the film look on the GPU

Updated 30 December 2026. Work directly on `main`.

See the [upstream review and comparison guide](docs/port/refresh.md) for manual checks, open work and real Bloodshot measurements. The reviewed Bloodshot commit is separate from the local frame baseline.

Velashot ports the Bloodshot film renderer to Vela for Apple Silicon Macs. The CPU is the reference. Metal now supports [granular materials](docs/port/gpumpm.md), [long text runs](docs/port/gputext.md), [wide scene lighting and filters](docs/port/gpuwide.md) and [linear preview conversion](docs/port/linearview.md). See the [coverage report](docs/COVERAGE.md) for CPU-only steps.

The [performance viewer](docs/guide/performance.md) ships with local browser dependencies. Node 20 or newer runs the verifier and is required for the full suite. The [installer and release guide](docs/guide/install.md) covers signing, automatic updates and rollback. A public release feed and signing key are publisher choices.

`tools/frame-reference` pins the original renderer at `42de227`. Local and hosted checks use that commit so that a release on `main` never compares its CPU frames against itself.

The [hosted Mac results](docs/port/gpu2d.md#mac-validation) cover Metal compute and the 2D comparisons. The hosted GPU cannot trace rays. Use a physical Mac for the full check and speed measurements.

## Ship from a physical Mac

On the owner's Apple Silicon Mac, stage the files on an up-to-date `main` and run
`bash tools/ship-mac.sh "Commit message"` with GitHub CLI signed in. The command
checks the pinned compiler, Metal readback, the full suite, frame comparisons and
private viewer permissions before committing and pushing. Only the test summary
and tree ID go to GitHub. Logs stay in `.build`.

Actions checks the generated shaders and motion exports on every push. It accepts
the owner's physical Mac status only for the pushed commit and matching tree.
Ordinary pushes without that result still use a hosted Mac. Include `[xcode-27]`
or `[suite]` in the message to request the extra hosted run explicitly.

## Run on a physical Mac

Use a native Apple Silicon terminal in a logged-in desktop session. Have Git, Python 3, Rust, Xcode with the Metal compiler, FFmpeg and ffprobe available. FFmpeg needs libx264, libx264rgb, libx265 with 10-bit support, libsvtav1, libvpx-vp9 and libopus. Allow at least 25 GiB free on the project volume at each check, plus room for the Desktop output.

From a Velashot checkout run:

```sh
git fetch origin main && git show FETCH_HEAD:Velashot.command | bash -s -- --copy
```

The launcher uses a dedicated checkout in `~/Velashot-Mac-check/velashot`. It updates only `main` and can move a clean dedicated checkout from the old GPU branches once their commits are in `main`. It stops on local changes or divergence. Each run creates a new Desktop folder. Recover the summary with `pbcopy < summary.txt` in that folder.

For SSH delivery, use `--ssh velashot --copy` with the profile for the intended workspace. To use the signed-in Codex CLI directly, use `--cloud ENV_ID ED25519_BASE64 --copy` with the environment ID and verified public host key from that workspace. Keep both out of Git. Only the short summary goes over SSH, including on failure. Paths, full logs, source and movies stay on the Mac. Reports arrive under `/workspace/velashot-reports/`, outside Git. To retry just the transfer, append `--send` and the report folder to the same command.

After a failed local suite, the dedicated checkout can resume with:

```sh
cd "$HOME/Velashot-Mac-check/velashot" && git pull --ff-only && ./mac-check --resume --copy
```

This verifies the previous full run's Git index, test manifest, stage files and logs. A failed or changed batch runs again. Changes to the renderer or missing history cause a fresh run. The same GPU skip checks, frame comparisons and timings apply. A resumed result has a separate marker and cannot replace a fresh staged check before integration.

With `--copy`, the Mac copies the short summary to the clipboard. If you also specify an SSH destination before `--copy`, the clipboard is used only if delivery fails. The cloud option checks installed Codex CLIs and both standard Codex.app locations for the required tunnel option. With an older CLI, use a configured SSH profile or paste the summary. No upgrade is required for local testing.

For an existing clean test checkout with local `main`, use `./mac-check` directly. It runs `bash tools/check-mac.sh` and prepares the same summary.

The script verifies Metal compute and ray tracing. It uses the same [compiler setup](tools/checkout-vela.sh) as GitHub Actions to fetch Vela commit `b79c94c54eda233a4d210d2919b6ad81de41c09b` directly into a new sibling folder and initialize the submodules recursively. An existing sibling must already have this revision and all 14 pinned submodules. It installs no system software, changes no branches and publishes nothing.

- `bash tools/check-mac.sh --preflight` checks the machine, setup and generated shaders.
- The default runs `sh tools/check.sh base`, then a fresh named check of all tests and 14 frames. It rejects missing tests, skipped GPU or movie checks, CPU differences, GPU fallback and changed source trees. It also compares four individual 1080p 2D frames and 14 sequence frames against CPU output. Each sequence uses one worker so that a previous frame can affect the next one.
- After those checks, it measures the three films below at 1, 2, 4, 6 and 10 workers. Each run keeps its report, comparison frames, logs, 15 silent benchmark clips and timings in a new `Velashot-check-*` directory on the Desktop. Detailed build logs stay under `.build/check`.
- `--check-only` leaves out the timings. After a successful full check, use `python3 -B tools/bench2d.py --out "$HOME/Desktop" --repeat 3` for repeated measurements. The tool takes the median time per film and suggests the fewest workers within 2% of the fastest rate. It does not change the default.

If a check fails, keep the first failing log. Report the test name and relevant error without private paths. A failed or partial run cannot qualify new binaries for timing.

Vela needs Rust and builds itself the first time. Newer versions of Vela, up to at least 857cc90, cannot link very small programs that have a C file beside them (`_vx_retain` or `_vx_release` is undefined), and the tests `guide` and `launcher` fail with them. So stay with b79c94c until that is repaired.

For Bloodshot's own shaders, clone it into `.upstream/bloodshot` and check out `c3226e3`. Use it as reference only.

## Read first

1. [docs/port/gpu2d.md](docs/port/gpu2d.md): the plan, the rules, the numbers of the buffers, how a canvas is shared
2. The section "State" in [gpupaint.md](docs/port/gpupaint.md), [gpulook.md](docs/port/gpulook.md), [gpueffect.md](docs/port/gpueffect.md) and [gpustamp.md](docs/port/gpustamp.md): done, half done, next steps, what we learned
3. [docs/PORT.md](docs/PORT.md) and [ARCHITECTURE.md](ARCHITECTURE.md): rules for every package
4. [docs/port/gpusolve.md](docs/port/gpusolve.md) and the head of `native/mac/shaders/solve.py`: how loops of our packages become Metal kernels
5. `docs/primer.md` of Vela. The language is new, so trust it over habit

## What remains

Release Day reached 70.15 fps, up from 14.16. The target is 100. Four workers gave 115.44 fps across the three films and remain the default.

On an M4 Pro, `5c066cf` passed all 593 tests, 12 exact CPU frames, two ray frames, four full HD stills and 14 sequence comparisons. The largest channel difference was 1 out of 255. The table shows frames per second at 1920x1080 with eight shutter samples, one timed run per worker count, including encoding. The stop frame is excluded.

| Film | Frames | 1 | 2 | 4 | 6 | 10 | Goal |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Write It Plain | 60–180 | 61.26 | 104.79 | 148.61 | 155.56 | 100.72 | 100 |
| Release Day | 60–180 | 52.44 | 67.66 | 70.15 | 70.11 | 56.07 | 100 |
| Copper Relay | 0–150 | 97.55 | 150.34 | 174.38 | 164.42 | 145.98 | 60 |

## Rules

- The CPU stays the default. Without `--gpu` every byte of a picture stays as it is. With it, no channel is off by more than 1 of 255. Write down each exception with its reason.
- A GPU test can return success after printing `skipped` or `not checked`. Check the logs before counting passes.
- Commit a part when it is finished and tested. Name the files, no `git add -A`: Vela's compiler sometimes leaves files in the folder for a moment.
- Before a commit, stage the files and run `sh tools/check.sh NAME`. It tests exactly what is staged: all tests, the shaders against the packages, and 14 frames of the films. The 12 without `--gpu` must stay the same. `gpu_big.png` and `gpu_fur.png` previously differed from the reference by one in 96 of 6,220,800 and 6 of 921,600 values respectively. Measure both again on this candidate.
- If several agents work at once, no two change the same files.

## Decisions for the owner

- Steam under a sky is about 5% too dark in our test, as probably in Bloodshot. A finer grid repairs most of it but differs from Bloodshot.
- Should the calmer water, `liquid.calm`, be on by default?

Manual listening, mouse-driven preview, a two-Mac farm and interactive Blender still need verification. See the [paired film checks](docs/port/refresh.md) for comparisons with a local Bloodshot build.
