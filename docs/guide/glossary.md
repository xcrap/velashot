# Glossary

One word for one thing. Use these words in code, comments and messages. Bloodshot's words are kept where a file or a command contains them.

## A film

| Word | Meaning | Where |
| --- | --- | --- |
| film | a program that gives a picture for every time, with its sound | `packages/film` |
| shot | what `paint` gets for one picture: the frame, its time in nanoseconds, the shutter, the path samples and how many processes it may use | `film.Shot` |
| moment, tap, sample | one of the times inside a frame that are mixed into motion blur | `--samples` |
| shutter | how much of a frame the moments cover, 180 degrees for half | `--shutter-deg` |
| knob, parameter, control | a number that can be changed from outside | `film.control`, `--set` |
| beat | a named part of a film, from its start to the next one. In music, a beat of the measure | `film.beat`, `clock.beatNs` |
| action, cue | something that a parameter starts and that lasts a known time | `film.action`, `--around` |
| rig (of a film) | the numbers that `setup` prepares for every frame | `setup` |
| subject | the thing that has to stay in the frame | `film.subject`, `scout` |

## Pictures

| Word | Meaning | Where |
| --- | --- | --- |
| point | a unit of the stage, which is 960 by 540 points at any size | |
| canvas | a picture in linear light, without transparency | `packages/canvas` |
| plate | a picture with transparency. In a project, also pictures from outside, such as Blender | `packages/layer`, `packages/plate*` |
| stage | a list of things to draw in one frame, with a camera, layers and checks | `packages/stage` |
| trunk | what a stage keeps for all frames: faces, pictures, drawings | `packages/stagetrunk` |
| layer | a group of things that is drawn apart and then put on the frame | `packages/layer`, `packages/stage` |
| mask | a shape that cuts a layer | `packages/layer`, `packages/stage` |
| matte | a picture that says how much of another one is visible | `packages/stage`, project clips |
| grade | the last change of light and color: contrast, bloom, grain | `packages/grade*` |
| stamp | a finished ink, glass or light effect for one place in the frame | `packages/stamp*` |

## 3D

| Word | Meaning | Where |
| --- | --- | --- |
| mesh | triangles with their normals | `packages/mesh` |
| world | everything that rays can hit, with materials and lights | `packages/world` |
| material | how a surface answers light | `packages/material` |
| tracer | the part that follows light paths | `packages/trace*` |
| path sample, spp | one light path through a pixel | `--spp` |
| grid | values in the cells of a box | `packages/sdf`, `packages/fluid*` |
| cloud | particles or balls in one buffer | `packages/particle*` |
| rig (of a character) | the 22 joints | `packages/rig` |
| take | recorded motion, one row of joints for each picture | `packages/rigtake`, `.motion` |

## Editing

| Word | Meaning | Where |
| --- | --- | --- |
| project | the JSON file with the timeline | `packages/projectdoc` |
| media, source | a file or a generator that clips use | `media` |
| clip | a part of a source at a place on the timeline | `clips` |
| track (of a timeline) | a row of clips. Higher ones cover lower ones | `track` |
| track (from a tracker) | where something was in every picture of a movie | `./velashot track` |
| pin | ties a clip to a track from a tracker | `pin` |
| op | one edit, such as `trim` or `split` | `packages/projectops` |
| revision | the checksum of a project. An edit may demand it | `base`, `guard` |
| handle, spare frames | frames of a source beyond its cut, which a dissolve needs | `transition` |
| marker | a named time, written `@name` | `markers` |
| preflight | opening every source before a render | `--preflight` |
| engine | who draws a project: `metal` is the usual painter, `linear` works in linear light, `ffmpeg` uses that program | `--engine` |

## Sound

| Word | Meaning | Where |
| --- | --- | --- |
| track (of sound) | a stereo recording in memory | `packages/sfx` |
| bus | a place where voices meet to be treated together | `packages/mix` |
| stem | one group of the mix as its own file | `qa --stem` |
| LUFS | how loud people hear something | `packages/loudness` |
| dBTP, true peak | the highest level between the samples | `packages/loudness` |

## Words for functions

| Beginning or form | Meaning |
| --- | --- |
| a noun, `width`, `height` | gives a value and changes nothing |
| `...At` | the value at a time |
| `...Text`, `...Json` | the same as text |
| `begin`, `add...`, `pack` | fill a list step by step, then close it |
| `mut out` as the last argument | is filled by the function |

Say `Options`, `Settings` or a plain noun for a struct, and write words in full.
