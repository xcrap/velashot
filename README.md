# Velashot

A port of the core of [Bloodshot](https://github.com/anomalyco/bloodshot), the code-first film studio written in Blood, to [Vela](../vela). A film is a Vela program that turns a time into a picture. The same program renders stills, writes a movie with sound and checks every frame.

```sh
./velashot build copper_relay
./.build/copper_relay --still target/contact.png --at f92
./velashot render copper_relay target/copper_relay.mp4
```

It needs an Apple Silicon Mac, the Vela checkout in `../vela` (or set `VELA`) and the Xcode command line tools. Movies also need `ffmpeg`.

## Films

| Film | What it shows |
| --- | --- |
| [copper_relay.vel](copper_relay.vel) | 2.5 s of 2D motion. One contact drives a lamp and the soundtrack. |
| [celadon.vel](celadon.vel) | 2 s of path-traced 3D. A camera rises over a glazed cup. |
| [write_it_plain.vel](write_it_plain.vel) | 40 s about the Vela language, with its real code, diagnostics, assembly and benchmark results. An original film, not a port. |

```sh
./.build/celadon --params
./.build/celadon --stills target/look --at f0,f57,f119 --size 640x360 --spp 16
./.build/celadon --still target/wide.png --at f57 --size 640x360 --spp 16 --set key_width=4.8
./.build/copper_relay --lint
./.build/copper_relay --audio-out target/relay.wav
```

`f57` is a frame. `1.5s`, `300ms` and a bare `300` are times. `--help` lists every option. Run `write_it_plain` from this directory, because it reads its typefaces from `fonts/`. Its full render keeps about 15 GB of temporary frames beside the output until the movie is encoded.

## What is ported

Bloodshot is about 427,000 lines of Blood plus its native hosts. This is a small part of it.

| Area | Here | Not ported |
| --- | --- | --- |
| Time | Beat grid, ramps, eases, Hann shutter over 180° | Springs, keyframe tracks, sequences, adaptive shutter |
| 2D | Panels, discs, system font at the medium weight, linear-light blending | Layers, masks, strokes, SVG, type effects, tracking |
| 3D | Lathe, ring, cyclorama, BVH, path tracing with depth of field and motion blur | glTF, SDFs, textures, hair, subsurface, dispersion |
| Look | Bloom, vignette, AgX, the `apple_dark` finish | LUTs, film stocks, EXR |
| Sound | Six synthesized voices, BS.1770 loudness, true-peak limiter | Samples, music, speech, reverb |
| Delivery | PNG, H.264 through `ffmpeg`, 16-bit WAV | HEVC, ProRes, HDR |
| Tools | Stills, ranges, `--set`, `--lint` | Preview window, project editor, layout checks, GPU rendering |
| Simulation | None | Fluids, cloth, smoke, fracture, characters |

All rendering runs on the CPU, split between processes. Pictures do not depend on the number of processes.

## Write a film

Copy [copper_relay.vel](copper_relay.vel) to a new name. A film passes six functions to `film.run`:

- `controls` declares parameters for `--set`.
- `assets` loads one file into bytes, such as a font.
- `setup` builds the rig, a flat array that every frame reads.
- `paint` draws the picture at `shot.ns`.
- `finish` applies the grade once, after the shutter.
- `sound` returns the finished mix, or `array(0)` for a silent film.

[ARCHITECTURE.md](ARCHITECTURE.md) lists the packages and data layouts.

## Tests

```sh
./velashot test
```

[tests/published.vel](tests/published.vel) checks both films against the numbers Bloodshot publishes for them. The other tests port upstream's expectations or compare with an independent calculation. Bloodshot itself was not built or run, so no picture has been compared with an upstream frame pixel by pixel.

## Where Vela falls short

[docs/LANGUAGE_GAPS.md](docs/LANGUAGE_GAPS.md) ranks the language features this port needed and did not find.

## License

MIT, like Bloodshot and Blood. Their notices are in [LICENSE.bloodshot](LICENSE.bloodshot) and [LICENSE.blood](LICENSE.blood). The fonts in `fonts/` are under the SIL Open Font License, with their notices beside them. [LICENSE.third-party.md](LICENSE.third-party.md) has the notices of other work that Bloodshot includes, such as the Apache-licensed cloth sheen table.
