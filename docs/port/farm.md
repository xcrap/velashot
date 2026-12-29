# The render farm

`./velashot farm` shares the frames of one film between several Macs, checks every frame that comes back, tries again elsewhere when one fails, and joins the movie. It is a port of `tools/farm` and `scripts/farm` of Bloodshot.

```sh
./velashot build copper_relay
./velashot farm --binary .build/copper_relay --frames 0..239 \
  --worker local --worker render@mac-01.example:3 \
  --out .build/frames --mux .build/copper_relay.mp4 --fps 60 --extra-args "--size 1920x1080 --fps 60"
```

`./velashot farm --help` lists all flags. `--dry-run` prints the plan without a connection or a new folder.

## What the other Macs need

The farm sends the built film, and the fonts and assets that `--asset`, `--manifest` or `--auto-assets` name. The other Macs need neither Vela nor Rust nor this checkout.

- **Checked:** a built film runs in an empty folder with only its font beside it, and gives the same files. It links only to libraries of macOS.
- **macOS 13.0 or later.** The farm reads the lowest version from the film and refuses an older Mac before it sends anything. See [The oldest macOS](#the-oldest-macos).
- **Apple silicon**, `sh`, `zsh` or `bash` as the login shell, and a login by SSH key. The user sets up Remote Login and the key. The farm never changes a setting.
- **The same macOS is best.** `font.system()` reads a font of macOS. The farm warns when the Macs have different versions of it, or different major versions of macOS.
- **With `BLOODSHOT_DENOISE=oidn`: the library of Intel's denoiser**, in the same version on all Macs. See [Intel's denoiser](#intels-denoiser).

No real second Mac took part in the tests. A stand-in for `ssh` played it.

## The check before the start

`--render` of a film checks the layout and the 3D scenes before the first frame, and stops on a finding. The workers use `--stills`, which never checks. So the farm lets the film check itself once, on this Mac and in the folder of `--root`, before it sends anything:

```sh
FILM --lint --no-pixels --from f0 --to f240 ...   # with the flags of --extra-args, --set and --params-json
```

- **The frames** are all from the first to the last one asked for, also with `0..239:2`, because the rules compare neighbors.
- **A finding** ends the farm with status 1 and "pre-render verify failed". No worker has started, and the output folder stays as it was.
- **`--no-verify`** goes without the check, and so do `--previs` and `--preset previs` in `--extra-args`, as in a film. `--still`, `--crop`, `--pick`, `--dry-run`, and `--resume` with nothing left to do never check.
- **The sound** is not checked, because the farm passes `--no-audio`. The environment is that of `--env`, without the one of a single Mac in a fleet file.

## The oldest macOS

Vela names no version when it links (`packages/vela/src/main.rs`, the call of `/usr/bin/clang -arch arm64`), so clang takes the one of this Mac. `velashot` and `tools/run.sh` therefore set `MACOSX_DEPLOYMENT_TARGET` to 13.0. Another value in the environment wins:

```sh
MACOSX_DEPLOYMENT_TARGET=15.0 ./velashot build copper_relay
./velashot farm --binary .build/copper_relay --frames 0 --worker local --out .build/frames --dry-run   # "macos_needed": "15.0"
```

13.0 is the lowest that works. With `-Wunguarded-availability`, clang finds no newer call in `native/` for 13.0, and 11 for 12.0, among them `gpuResourceID` and `gpuAddress` of Metal. The shaders compile as Metal 3.0, the language of macOS 13, and give the same pictures as with 4.0.

**No film has run on an older macOS yet.** We only know that films link for 13.0, use nothing newer, and still give the same frames on macOS 27.2.

## Layers

`--aov albedo,depth` goes to the film with every batch. A frame then has one more file for each layer, `frame_000012_albedo.exr`, beside `frame_000012.png`. A frame without one of its layers is not done: the batch fails, and `--resume` renders it again. The flag works only with `--frames`.

`packages/traceaov` says what each layer holds. A scene of `packages/trace` gives only `albedo`, `normal`, `roughness`, `depth`, `diffuse`, `specular` and `id`. A layer that the scene cannot give ends the batch with the message of the film, "frame 3 has no sky layer".

`BLOODSHOT_AOV_DIR` would send the layers to a folder that the farm does not know. So `--env` and a fleet file may not set it, and the workers on this Mac do not get it from the environment of the farm.

## Switches of the renderer

`BLOODSHOT_SPP`, `BLOODSHOT_BOUNCES`, `BLOODSHOT_ADAPTIVE_ERROR`, `BLOODSHOT_FILTER_GLOSSY`, `BLOODSHOT_LIGHT_TREE`, `BLOODSHOT_DENOISE`, `BLOODSHOT_PARAMS`, `BLOODSHOT_TRACE_DETAIL`, `BLOODSHOT_TEMPORAL_MERGE` and `VELASHOT_NO_GPU` change pictures. They go from the environment of the farm to every worker, unless `--env` has another value. The farm refuses a fleet in which the workers have different ones, and `--resume` renders frames again that were made with others.

## Intel's denoiser

`--oidn-lib PATH` turns it on for all workers with the library at PATH on each Mac, and `oidn_lib` in a fleet file names another path for one Mac. `BLOODSHOT_DENOISE=oidn` alone, in the environment of the farm or in `--env`, lets each Mac look in the usual places, such as Blender. The five variables of [oidn.md](oidn.md) go from the environment of the farm to every worker.

Two versions of the library give different pictures, so the farm checks before the first frame:

- **Settings:** a fleet in which only some workers use the library, or use it with another quality, is refused.
- **The library:** the farm sends itself to every Mac and lets it load the library there, in the way a film does. No frame starts before all Macs have answered.
- **Different versions** stop the farm. The message names the version and the path on each Mac.
- **No library:** that Mac is left out, and the others do its work.
- **The same version with other files** gives a warning, because the last bits can differ.
- **`--resume`** renders frames again that were made with another filter. `manifest.json` has the version for each worker.

## Coverage

| Upstream file | State | Here |
| --- | --- | --- |
| `text.blood` | done | `farmtext` |
| `spec.blood` | done | `farmspec` |
| `fleet.blood` | done | `farmfleet` |
| `integrity.blood` | done | `farmcheck` |
| `assets.blood` | done | `farmassets` |
| `tar.blood` | done | `farmtar` |
| `sys.blood` | done | `farmcall` |
| `plan.blood`, `plan_cmd.blood` | done | `farmplan` |
| `cas.blood` | done | `farmstore` |
| `transport.blood` | done | `farmwork` |
| `transport_ssh.blood` | done | `farmssh`, `farmplan.sshWords` |
| `execute.blood` | done | `farm`, `farmqueue`, `farmmux` |
| `json_out.blood` | done | `farm.manifest`, `farmplan.dryRun` |
| `main.blood` | done | `farmcli`, `tools/farm.vel` |
| `package.blood`, `workspace.blood` | not needed | names of the Blood build |
| `scripts/farm/render_macs` | done | `tools/run.sh`, which was there |
| `scripts/farm/README.md` | done | this file |
| `test_fixtures.blood` | done | `farmsample`, `tests/farmkit.py` |
| `farm_unit_tests.blood`, `farm_cas_tests.blood` | done | `tests/farm.vel`, `tests/farmssh.py` |
| `farm_e2e_tests.blood`, `farm_resume_tests.blood` | done | `tests/farmrun.py`, `tests/farmssh.py` |

`tests/farmssh.py` plays Macs with different versions of Intel's denoiser. Small libraries that only name a version stand in for it, so the test needs no Blender. By hand, six frames of the film of `tests/filmswitch.vel` with 16 layers each were the same from three workers and from a normal render, 102 files with each of the two denoisers. Four frames of Celadon with Blender's real library were the same from two workers and from a normal render, too.

One upstream test has no counterpart: the one for a shared SSH control folder that is used again. The folder here is new for each run.

`tests/farmfilm.py` is new. It renders a small film with 3D, a font and text, alone and on the farm:

- Three local workers give the same files as a normal render, byte for byte. So do they when the film of one worker is killed halfway, and when a whole worker process is killed.
- The joined movie has the right codec, size, rate and number of frames.
- The plan names the oldest macOS that the launcher sets.
- The layers of two workers, one of them behind the stand-in for `ssh`, are the same files as from a normal render.
- `--still`, `--crop`, `--pick`, `--negative` and `--format exr` work with a real film.

## Functions

Only the command uses these packages today. Other packages may call:

```vela
farmcli.run(checkout: string, args: stringVector) -> u64          // the whole command, gives the exit status
farmtext.quote(s: string) -> string                               // one word for a shell
farmtext.unpacked(s: string, mut out: stringVector) -> Result<u64>  // the words of a shell line
farmcall.run(argv: stringVector, env: stringVector, c: Call) -> Result<Done>  // with a time limit
farmcheck.wholePng(b: u8[]) -> bool                               // structure and all checksums
farmcheck.wholeExr(b: u8[]) -> bool
farmassets.discover(root: string, source: string, sound: bool, mut out: stringVector) -> Result<bool>
farmassets.leastSystem(path: string) -> string                    // the macOS that a program needs
```

The exit status is 0 when all is done, 1 when frames or the movie failed, and 2 for a wrong command. Standard output has only the JSON of the run, which also stands in `manifest.json` of the output folder. The log goes to standard error.

## Safety

- **Shell:** every value goes through `farmtext.quote`, and each command for another Mac is one word for `/bin/sh -c`. Host names, users, folders and variable names are also checked against short lists of allowed letters. The tests use spaces, quotes, semicolons, `$(...)`, backticks, line feeds and leading dashes in host names, worker names, keys, films, assets, folders and values, with `zsh`, `bash` and `sh` as the login shell.
- **Answers of another Mac** are data. Frames come as an archive in which only the expected names count, and each has to be a whole file. Letters that move the cursor do not reach the terminal.
- **Removing:** the farm removes a folder on another Mac only when a file in it names this worker of this run. It refuses a link, a folder of somebody else and a folder with other files.
- **A movie** is written beside the old one and replaces it at the end. A failed or stopped farm leaves the old one alone.
- **Stopping:** Ctrl-C, SIGTERM and SIGHUP end the running films on all Macs, and clean up. When the farm itself is killed, its workers notice within about two seconds and do the same.

## Differences

- **Names:** errors start with `farm: error:`. The variables are `VELASHOT_FARM_CAS` and `VELASHOT_FARM_EXEC_PREFIX`, the store is `~/.cache/velashot/cas`, and a stage is `/tmp/velashot-farm-RUN`.
- **Workers** are processes, not threads, at most 60. Several entries of a fleet file may be `local` when they have different names. Upstream refuses that.
- **A stop** ends running batches at once. Upstream waits for them. A film on another Mac that passes `--timeout-s` is ended there too.
- **The store** checks the sum of a stored file before each use, and sends a damaged one again.
- **The check before the start** is new, with `--no-verify`. Upstream's farm sends a film unchecked.
- **The preflight** also checks the lowest macOS for the film.
- **The movie** goes through `encode`, so the file name chooses the format, and `ffmpeg` is not called by the farm. All frames need the same size. Transparency in a PNG is ignored.
- **`--mux`** refuses to replace the film, the sound or an asset.
- **`--still` with `--format exr`** gives linear light. The still of a film is always a PNG, also in upstream, so the farm takes it from `--stills --negative`.
- **`--pick`** renders on the worker, and the tool `pick` of this Mac answers.
- **`--auto-assets`** also finds `fonts/`. Films are at the root of the checkout, so it looks there for `FILM.vel`.
- **PNG files** are checked with all their checksums. Upstream looks at the frame of the file.
- **Local assets** are clones, not links, so a film cannot change the original.
- **A batch** has at most 50,000 frames, and fewer with layers.
- **`--aov`** checks the names, and the layers come back. Upstream only passes the flag on.
- **`--oidn-lib`** needs a full path. Upstream does not compare the versions.
- **The JSON** has `macos_needed` in the plan and `oidn_version` for each worker in `manifest.json`. The plan names the encoder instead of an `ffmpeg` command.

## Requests

None.

## Language gaps

One that is not in [LANGUAGE_GAPS.md](../LANGUAGE_GAPS.md): a text cannot go over several lines.

```vela
const script = "one
two"             // [unterminated_string] Expected a closing quote before the end of the line
```

The shell scripts for the other Macs are therefore functions that push one line after another and join them.
