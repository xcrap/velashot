# audio

WAV files, resampling, mixing, effects, synthesizers, instruments, the score, sampled instruments, analysis and metering.

Run `./velashot test sfx loudness wav audio mix music published`, then the same with `audiodsp audiofx audiodrums audiovoice`, `audiosynth audioanalog audiostudio audioensemble` and `audiosfz audioscope audioqa audiospeech audiovoices`.

- **Existing soundtracks.** Copper Relay and Write It Plain are identical in every sample to the files made before this work.
- **Speed.** Ten seconds of a full mix (drums, bass, plucks, Reese, choir, strings, chips, swell, boom and braam) take about 1.4 seconds of CPU time on one core. That includes loudness and true peak, but not mastering.
- **Measured, not heard.** `tests/audiovoices.py` measures 64 voices one at a time: level, spectrum, decay to -40 dB, silence before the onset and clicks. All are silent before their onset. Level and decay limits are ranges around this port's own output, so they catch later changes, not errors that were there from the start. No one has listened to any of it.

## Coverage

Paths start at `blood/pkg/audio`, then at `bloodshot/src`.

| Upstream file | State | Notes |
| --- | --- | --- |
| core/buffer.blood | done | `wav`, `audio` |
| core/fast_math.blood | partial | `audio`. No four-lane versions (`_x4`) |
| core/fft.blood, foley_sync, groove, harmony, resample, ring | done | `audio` |
| dsp/automation.blood, dynamics, level, voice_pick | done | `audiodsp`, with loudness and limiting in `loudness` |
| dsp/filters.blood | partial | `audiodsp`. No `flush_denorm` |
| dsp/osc.blood | partial | `audiodsp`. No `poly_blep_x4` |
| dsp/fx/convolve.blood | partial | `audiofx`. Whole tracks only, not `process_block` |
| dsp/fx/grit.blood, modfx, space | done | `audiofx` |
| dsp/fx/saturate.blood | partial | `audiodsp`. No `flush_denorm` |
| dsp/console.blood | partial | `audiostudio`. No `rewind`, and no new events in a running studio. Every render starts with a new one |
| dsp/events.blood | done | `audiostudio` |
| dsp/kernel.blood | partial | `audiostudio`. Plays forward from the start in parts of any size. No seeking in a live studio |
| dsp/speech/declick.blood, pause, vad, vocoder | done | `audiospeech` |
| dsp/synth/analog_poly.blood, analog_presets | done | `audioanalog` |
| dsp/synth/braam.blood, cinema_drum, reese, riser, swell | done | `audiosynth` |
| dsp/synth/chiptune.blood, fm, formant, modal, pluck | done | `audiovoice` |
| dsp/synth/drums.blood | done | `audiodrums` |
| sample/sfz.blood, voice | done | `audiosfz` |
| score/bounce.blood, dark, rack, score, specs, voices | done | `music`. `render_wav` is `bounce`, then a `wav` encoder |
| sfx/cinema_sfx.blood, foley, grains, modal, sampler, synth, track, velvet | done | `sfx` |
| verify/critic.blood, qa | done | `audioqa` |
| package.blood, sfx/package.blood | done | No code to port |
| audio/audio_analysis.blood, audio_analysis_beats, partial_tracker | done | `audioscope` |
| audio/audio_analysis_levels.blood | partial | `audioscope.pictureLevels` returns the keys. It does not add them to a timeline |
| audio/clip_mix.blood, mix, mix_duck, mix_reverb, sampler | done | `mix` |
| audio/ensemble.blood | done | `audioensemble` |
| audio/meter.blood | partial | `wav`, `loudness`, `audioqa`. No `synthesize_sine_stereo`, which only makes test tones |
| host/io/audio_files.blood | partial | `mix`. `mix_delivery` is a loop over `load` and `addClip`. `verify_audio_clips` is that loop, then `audioqa.check` |
| host/io/sfz_loader.blood | done | `audiosfz.open` and `load` |

Upstream's test files. None of the checks on heap allocations, denormal numbers or counters at the largest integer are ported, except those of the beat grid.

| Upstream file | State | Notes |
| --- | --- | --- |
| tests/analog_poly, automation, bounce, braam, buffer, chiptune, cinema_drum, convolve, drums, dynamics, events, fft, filters, fm_env_glide, foley_sync, fx_grit, groove, harmony, level, modal, modfx, plugin_host, pluck, rack, reese, resample, riser, score, score_dark, score_voices, sfz, space, specs, speech_dsp, swell, synths_upgrade, vocoder, wav | done | |
| sfx/sampler_tests, sfx_tests, sfx_bounds_tests | done | |
| audio/mix_tests, and the tests inside the source files | done | |
| tests/signals | done | Test signals, written again where needed |
| tests/console, kernel | partial | No rewinding and no seeks |
| tests/critic, qa | partial | The JSON is written and checked, but not read back |
| tests/fast_math, osc, saturate | partial | No four-lane checks. For `saturate`, also not the 2x tape's own alias drop. The check of 4x against 2x is ported |
| tests/fm, formant | partial | No checks that write a voice's private state. `set_vowel` and `set_morph` are only tested through the singing voice |
| tests/zero_alloc | not started | Counts heap allocations. Vela has no such counter |

## Functions

Tracks use the layout in ARCHITECTURE.md. Times named `...Ns` are nanoseconds and others are seconds, unless a name says otherwise.

### wav

16-bit files keep upstream's dither. `decode` reads one or two channels of 8, 16, 24 or 32-bit PCM or 32-bit float, also in the extensible format.

```
inspect(data: u8[]) -> Result<Wave>
decode(data: u8[]) -> u64[]
decodeMono(data: u8[]) -> u64[]
encode16(t: u64[]) -> u8[]
encode24(t: u64[]) -> u8[]
encodeFloat(t: u64[]) -> u8[]
encodeMono16(x: u64[], rate: u64) -> u8[]
encodeMono24(x: u64[], rate: u64) -> u8[]
encodeMonoFloat(x: u64[], rate: u64) -> u8[]
encodePcm16(steps: u64[], rate: u64, channels: u64) -> u8[]
```

### audio

Tracks, rates, notes, chords, the beat grid, FFT and a ring.

```
silent(rate: u64, frames: u64) -> u64[]
cut(t: u64[], first: u64, end: u64) -> u64[]
mono(t: u64[]) -> u64[]
stereo(x: u64[], rate: u64) -> u64[]
channel(t: u64[], c: u64) -> u64[]
convert(t: u64[], rate: u64) -> u64[]
mixResampled(mut t: u64[], source: u64[], startNs: u64, first: u64, end: u64, db: f64, inMs: f64, outMs: f64)
resampler(from: u64, to: u64) -> u64[]
nextResampled(mut r: u64[]) -> f64
stream(mut r: u64[], x: u64[], at: u64, count: u64, mut out: u64[], to: u64, room: u64) -> Counts
drain(mut r: u64[], mut out: u64[], to: u64, room: u64) -> u64
nsToFrame(ns: u64, rate: u64) -> u64
frameToNs(frame: u64, rate: u64) -> u64
onsetFrame(t: u64[]) -> u64
gain(db: f64) -> f64
level(amplitude: f64) -> f64
Key { root: u64, scale: Scale }
enum Scale { Minor, Major, Dorian, Pentatonic, Phrygian, Locrian, HarmonicMinor, Diminished }
Groove { bpm: f64, beats: u64, steps: u64, swing: f64, humanize: f64, seed: u64 }
straight(bpm: f64) -> Groove
mpc(bpm: f64, swing: f64) -> Groove
humanized(g: Groove, ms: f64) -> Groove
beatNs(g: Groove) -> u64
stepNs(g: Groove) -> u64
barNs(g: Groove) -> u64
barsNs(g: Groove, count: u64) -> u64
barBeatNs(g: Groove, bar: u64, beat: f64) -> u64
barStepNs(g: Groove, bar: u64, step: u64) -> u64
stepTimeNs(g: Groove, step: u64, track: u64) -> u64
degreeMidi(key: Key, degree: i64, octave: i64) -> u64
midiToHz(note: f64) -> f64
openChord(key: Key, degree: i64, octave: i64) -> Chord
syncFrame(t: u64[], anchor: Anchor) -> Result<u64>
startFor(beatMs: f64, offsetS: f64) -> Start
forward(p: u64[], mut re: u64[], mut im: u64[])
inverse(p: u64[], mut re: u64[], mut im: u64[])
ring(least: u64) -> u64[]
ringPush(mut r: u64[], x: u64[], at: u64, count: u64) -> u64
ringDrain(mut r: u64[], mut out: u64[], at: u64, room: u64) -> u64
table(numbers: string) -> u64[]
```

### mix

```
load(path: string) -> u64[]
problem(path: string) -> string
addClip(mut t: u64[], source: u64[], c: Clip, keys: u64[], window: u64)
Clip { startNs: u64, db: f64, inNs: u64, outNs: u64, fadeInNs: u64, fadeOutNs: u64 }
clip(startNs: u64, db: f64) -> Clip
clipEnd(source: u64[], c: Clip, rate: u64) -> u64
addRegion(mut t: u64[], source: u64[], r: Region)
duckBy(mut t: u64[], side: u64[], d: Duck)
duckAhead(mut t: u64[], side: u64[], d: Duck)
levelActive(mut t: u64[], target: f64)
reverberate(t: u64[], r: Room, s: Sends) -> u64[]
convolved(t: u64[], response: u64[], tail: bool) -> u64[]
bounce(voice: u64[], music: u64[], effects: u64[], response: u64[], durationNs: u64, rate: u64, over: Duck, under: Duck, r: Room, s: Sends, m: Master, seed: u64) -> u64[]
bounceTwo(voice: u64[], effects: u64[], over: Duck, m: Master, seed: u64) -> u64[]
measureStems(voice: u64[], music: u64[], effects: u64[], m: Master) -> Stems
cinema() -> Master
Master { lufs: f64, ceiling: f64, roomTone: f64, reflections: f64 }
enum Sound { Thock, Click, Shutter, Swoosh, Confirm, Send }
sound(folder: string, which: Sound) -> u64[]
impact(mut t: u64[], thock: u64[], click: u64[], hitS: f64, pitch: f64, db: f64)
```

### sfx

New functions only. A seed of 0 is upstream's default. Functions with a seed return the next one.

```
tap(mut t: u64[], atS: f64, freq: f64, drop: f64, ms: f64, click: f64, pan: f64, gain: f64, seed: u64) -> u64
sweep(mut t: u64[], atS: f64, ms: f64, f0: f64, f1: f64, q: f64, pan0: f64, pan1: f64, gain: f64, seed: u64) -> u64
brush(mut t: u64[], atS: f64, ms: f64, hz: f64, pan: f64, gain: f64, seed: u64) -> u64
glideTone(mut t: u64[], atS: f64, ms: f64, f0: f64, f1: f64, pan0: f64, pan1: f64, gain: f64)
subLock(mut t: u64[], atS: f64, f0: f64, f1: f64, ms: f64, gain: f64)
clack(mut t: u64[], atS: f64, count: u64, spanMs: f64, pan: f64, gain: f64, seed: u64) -> u64
friction(mut t: u64[], atS: f64, ms: f64, low: f64, high: f64, pan0: f64, pan1: f64, gain: f64, seed: u64) -> u64
keyTick(mut t: u64[], atS: f64, pan: f64, gain: f64, seed: u64) -> u64
stampThunk(mut t: u64[], atS: f64, pan: f64, gain: f64, seed: u64) -> u64
wipeZip(mut t: u64[], atS: f64, ms: f64, pan: f64, gain: f64, seed: u64) -> u64
modalPop(mut t: u64[], atS: f64, gain: f64, seed: u64) -> u64
tabSwitch(mut t: u64[], atS: f64, pan: f64, gain: f64, seed: u64) -> u64
tickerTick(mut t: u64[], atS: f64, pitch: f64, gain: f64, seed: u64) -> u64
chaChing(mut t: u64[], atS: f64, gain: f64, seed: u64) -> u64
pageFlip(mut t: u64[], atS: f64, pan: f64, gain: f64, seed: u64) -> u64
highlighterSwipe(mut t: u64[], atS: f64, ms: f64, pan0: f64, pan1: f64, gain: f64, seed: u64) -> u64
lockHit(mut t: u64[], atS: f64, hz: f64, pan: f64, gain: f64, seed: u64) -> u64
cascadeTick(mut t: u64[], atS: f64, step: u64, pan: f64, gain: f64, seed: u64) -> u64
proofStamp(mut t: u64[], atS: f64, gain: f64, seed: u64) -> u64
verifyChime(mut t: u64[], atS: f64, gain: f64)
keyPress(mut t: u64[], atS: f64, pan: f64, gain: f64, seed: u64) -> u64
roomTone(mut t: u64[], dbfs: f64, seed: u64) -> u64
earlyReflections(mut t: u64[], mix: f64)
grains(mut t: u64[], source: u64[], atS: f64, scan: Scan, grain: Grain, seed: u64) -> u64
studioBed(mut t: u64[], seconds: f64, root: f64, db: f64)
cinemaImpactWith(mut t: u64[], body: u64[], edge: u64[], hitS: f64, pitch: f64, db: f64)
harmonicTick(mut t: u64[], hitS: f64, freq: f64, pan: f64, db: f64)
bronzeGong(mut t: u64[], atS: f64, gain: f64)
velvetSwell(mut t: u64[], atS: f64, cue: Swell)
sample(mut t: u64[], clip: u64[], atS: f64, db: f64, pan: f64, pitch: f64)
sampleHit(mut t: u64[], clip: u64[], hitS: f64, db: f64, pan: f64, pitch: f64)
```

### music

A score is a vector that you create. Every function adds to it, and `bounce` renders and masters it.

```
begin(mut s: vector, g: audio.Groove, key: audio.Key, ns: u64)
pump(mut s: vector, db: f64)
target(mut s: vector, lufs: f64, ceilingDbtp: f64)
roomAir(mut s: vector, clip: u64, db: f64)
space(mut s: vector, decay: f64, predelayMs: f64, damp: f64, size: f64)
monoBelow(mut s: vector, hz: f64)
tailFade(mut s: vector, startNs: u64)
drums(mut s: vector, rack: Rack, pad: audiodrums.Pad, first: u64, last: u64, steps: string, velocities: string)
drumHit(mut s: vector, rack: Rack, pad: audiodrums.Pad, atNs: u64, velocity: f64, semitones: f64, pan: f64)
cue(mut s: vector, rack: Rack, pad: audiodrums.Pad, atNs: u64, db: f64, semitones: f64, pan: f64)
modalHit(mut s: vector, atNs: u64, midi: f64, velocity: f64, pan: f64, body: Body)
bass(mut s: vector, rack: Rack, first: u64, last: u64, steps: string, velocities: string, octave: i64, glideMs: f64)
bassNote(mut s: vector, rack: Rack, atNs: u64, forNs: u64, midi: f64, velocity: f64, glideMs: f64)
pluck(mut s: vector, rack: Rack, first: u64, last: u64, steps: string, velocities: string, octave: i64)
pluckChord(mut s: vector, rack: Rack, atNs: u64, chord: audio.Chord, velocity: f64, staggerMs: f64)
glass(mut s: vector, rack: Rack, atNs: u64, midi: f64, velocity: f64, pan: f64, bloom: Bloom)
glassChord(mut s: vector, rack: Rack, atNs: u64, chord: audio.Chord, velocity: f64, attackMs: f64, longer: f64, spreadCents: f64, staggerMs: f64)
reese(mut s: vector, rack: Rack, first: u64, last: u64, steps: string, velocities: string, octave: i64, glideMs: f64, tone: audiosynth.Tone, layers: audiosynth.Layers)
reeseNote(mut s: vector, rack: Rack, atNs: u64, forNs: u64, midi: f64, velocity: f64, glideMs: f64, tone: audiosynth.Tone, layers: audiosynth.Layers, dive: f64)
riser(mut s: vector, rack: Rack, startNs: u64, endNs: u64, db: f64)
pulse(mut s: vector, atNs: u64, velocity: f64)
swell(mut s: vector, endNs: u64, forNs: u64, midi: f64, db: f64, bright: f64, breath: f64, decay: f64)
boom(mut s: vector, atNs: u64, midi: f64, velocity: f64, decayMs: f64, punch: f64, grit: f64, room: f64)
braam(mut s: vector, atNs: u64, forNs: u64, midi: f64, velocity: f64, swellMs: f64, grit: f64, rub: f64, room: f64)
sing(mut s: vector, atNs: u64, forNs: u64, midi: f64, velocity: f64, pan: f64, how: audiovoice.Singing, v: audiovoice.Vibrato, slide: audiovoice.Slide, room: f64)
choir(mut s: vector, atNs: u64, forNs: u64, chord: audio.Chord, from: audiovoice.Vowel, to: audiovoice.Vowel, velocity: f64, staggerMs: f64)
strings(mut s: vector, first: u64, last: u64, steps: string, velocities: string, octave: i64, how: Plucked)
stringNote(mut s: vector, atNs: u64, midi: f64, velocity: f64, pan: f64, how: Plucked)
chips(mut s: vector, wave: audiovoice.Wave, duty: audiovoice.Duty, first: u64, last: u64, steps: string, velocities: string, octave: i64)
chipNote(mut s: vector, atNs: u64, forNs: u64, midi: f64, velocity: f64, pan: f64, how: Chip, arp: audiovoice.Arpeggio, e: audiovoice.Envelope, slide: audiovoice.Slide)
grit(mut s: vector, g: Grit)
automate(mut s: vector, p: audiodsp.Param, startNs: u64, endNs: u64, from: f64, to: f64, curve: audiodsp.Curve)
lockSteps(mut s: vector, p: audiodsp.Param, first: u64, last: u64, steps: string, least: f64, most: f64, glideMs: f64)
raw(s: vector, kit: u64[]) -> u64[]
bounce(s: vector, kit: u64[]) -> u64[]
loop(s: vector, kit: u64[], l: Loop) -> u64[]
bars(g: audio.Groove, count: u64, tail: u64) -> Loop
whole(s: vector) -> Loop
seam(t: u64[]) -> f64
stems(s: vector, kit: u64[]) -> u64[]
stem(all: u64[], which: audiostudio.Stem) -> u64[]
edges(mut t: u64[], first: u64, last: u64)
breathOut(mut t: u64[], from: u64)
```

### audioensemble

Each adds to a track.

```
Swell { startS: f64, crestS: f64, endS: f64, hz: f64, db: f64, pan: f64, slide: f64 }
swell(startS: f64, crestS: f64, endS: f64, hz: f64, db: f64) -> Swell
bow(mut t: u64[], n: Swell, seed: u64) -> u64
sing(mut t: u64[], n: Swell, from: audiovoice.Vowel, to: audiovoice.Vowel)
singPart(mut t: u64[], n: Swell, part: audiovoice.Part, from: audiovoice.Vowel, to: audiovoice.Vowel)
brass(mut t: u64[], n: Swell, interval: f64, grit: f64)
drum(mut t: u64[], atS: f64, hz: f64, decayS: f64, db: f64)
bronze(mut t: u64[], n: Swell, seed: u64) -> u64
hall(t: u64[], decayS: f64, db: f64, ring: bool) -> u64[]
recorded(t: u64[], response: u64[], db: f64, ring: bool) -> u64[]
```

### audiosfz

`open` reads an instrument and its includes, `load` its samples.

```
open(path: string, strict: bool, mut def: vector, mut names: stringVector, mut refused: stringVector, mut missing: stringVector) -> Result
load(path: string, names: stringVector) -> u64[]
noteOn(mut p: u64[], def: vector, bank: u64[], n: Note) -> u64
plain(key: u64, velocity: u64) -> Note
Note { key: u64, velocity: u64, db: f64, pan: f64, cc1: f64, cents: f64 }
noteOff(mut p: u64[], key: u64)
allOff(mut p: u64[])
setCc1(mut p: u64[], x: f64)
setBend(mut p: u64[], semitones: f64)
player(rate: u64, voices: u64, seed: u64) -> u64[]
playing(p: u64[]) -> u64
render(mut p: u64[], def: vector, bank: u64[], mut t: u64[], from: u64, frames: u64)
regions(def: vector) -> u64
parse(source: string, mut def: vector, mut names: stringVector) -> u64
```

### audiodrums

A kit is a buffer. Pads without a recording play their synthetic body.

```
noKit() -> u64[]
withClip(kit: u64[], clip: u64[], onset: u64) -> u64[]
withSound(kit: u64[], clip: u64[]) -> u64[]
enum Pad { Kick, ClosedHat, OpenHat, Rim, Clap, Flip, Lock, Switch, Ratchet, Tick, Slide, Wave, Thock, Shutter, Swoosh, Roll }
```

### audiofx

State lives in a `u64[]` that the maker returns.

```
reverb(decay: f64, predelayMs: f64, damp: f64) -> u64[]
setSpace(mut r: u64[], decay: f64, predelayMs: f64, damp: f64)
setSize(mut r: u64[], size: f64)
setInputCut(mut r: u64[], hz: f64)
setEarly(mut r: u64[], level: f64)
setLowDecay(mut r: u64[], ratio: f64, hz: f64)
setMotion(mut r: u64[], samples: f64)
reverbStep(mut r: u64[], l: f64, right: f64) -> audio.Frame
pingPong(delayMs: f64, feedback: f64) -> u64[]
pingPongStep(mut d: u64[], l: f64, r: f64) -> audio.Frame
grit(bits: f64, downsample: f64, drive: f64, chorusMix: f64) -> u64[]
gritStep(mut g: u64[], l: f64, r: f64) -> audio.Frame
gritTrack(mut g: u64[], mut t: u64[])
ensemble(mode: Ensemble, mix: f64, hzRate: f64) -> u64[]
setEnsemble(mut c: u64[], mode: Ensemble)
ensembleStep(mut c: u64[], l: f64, r: f64) -> audio.Frame
drift(wow: f64, flutter: f64, hzRate: f64, seed: u64) -> u64[]
setDrift(mut d: u64[], wow: f64, flutter: f64, slow: f64, stereo: f64)
driftStep(mut d: u64[], l: f64, r: f64) -> audio.Frame
convolve(x: u64[], ir: u64[], count: u64, block: u64) -> u64[]
convolveTrack(t: u64[], ir: u64[], tail: bool) -> u64[]
convolveTrue(t: u64[], ll: u64[], lr: u64[], rl: u64[], rr: u64[], tail: bool) -> u64[]
```

### audioanalog

```
plain() -> u64[]
lead() -> u64[]
brass() -> u64[]
strings() -> u64[]
drone() -> u64[]
synth(patch: u64[], voices: u64, hzRate: f64, seed: u64) -> u64[]
noteOn(mut s: u64[], hz: f64, velocity: f64)
noteOnMidi(mut s: u64[], midi: f64, velocity: f64)
noteOff(mut s: u64[], hz: f64)
noteOffMidi(mut s: u64[], midi: f64)
allOff(mut s: u64[])
setWheel(mut s: u64[], x: f64)
setBend(mut s: u64[], semitones: f64)
render(mut s: u64[], mut t: u64[], from: u64, frames: u64)
```

### audioscope

```
spectrum(t: u64[], centre: u64, changes: bool, plan: u64[], window: u64[]) -> u64[]
spectrumAt(t: u64[], ns: u64, plan: u64[], window: u64[]) -> u64[]
logBands(power: u64[], binHz: f64, lowHz: f64, highHz: f64, count: u64) -> u64[]
envelope(t: u64[], attackMs: f64, releaseMs: f64) -> u64[]
level(e: u64[], t: u64[], ns: u64) -> Loud
pictureLevels(t: u64[], fps: u64, over: u64) -> u64[]
beatNs(g: Grid, beat: u64) -> u64
onsets(t: u64[]) -> u64[]
pitch(x: u64[], rate: u64, lowHz: f64, highHz: f64) -> f64
partials(x: u64[], rate: u64, f0: f64, most: u64, s: Tracking) -> u64[]
```

### audioqa

```
check(t: u64[], lufs: f64, slack: f64, ceiling: f64) -> u64[]
checkLoop(t: u64[], lufs: f64, slack: f64, ceiling: f64, seam: f64) -> u64[]
deliverable(t: u64[]) -> bool
json(r: u64[]) -> string
table(r: u64[]) -> string
transients(t: u64[]) -> u64
punch(t: u64[]) -> Result<f64>
criticJson(t: u64[], bar: u64) -> string
```

### audiospeech

```
declick(mut x: u64[], rate: u64, strength: Strength) -> Result<u64>
listener(p: Pauses) -> u64[]
findCuts(mut s: u64[], x: u64[], from: u64, count: u64, mut out: u64[], room: u64) -> u64
dictation() -> Pauses
meeting() -> Pauses
detection() -> Detection
speech(probs: u64[], samples: u64, frame: u64, d: Detection) -> u64[]
endpoint(threshold: f64, negative: f64, frameMs: u64) -> Endpoint
next(e: Endpoint, p: f64) -> Endpoint
pitch(x: u64[], at: u64, y: Yin) -> Result<Pitch>
marks(x: u64[], period: f64) -> u64[]
repitched(x: u64[], at: u64[], period: f64, ratio: f64) -> u64[]
stretched(x: u64[], amount: f64) -> u64[]
transposed(x: u64[], semitones: f64) -> u64[]
```

### loudness

New functions only.

```
masterLoop(mut t: u64[], lufs: f64, ceilingDbtp: f64, prerollMs: f64)
momentary(t: u64[]) -> f64
range(t: u64[]) -> f64
clipped(t: u64[]) -> u64
```

`audiodsp`, `audiovoice`, `audiosynth` and `audiostudio` hold the parts that `music` plays. Films should not need them. Their state is a range of a `u64[]` that starts at `b`, so the calls read `step(mut s, b, x)`.

## Differences

- **Double precision.** Upstream computes in `f32`. The synthesizers and effects here use `f64` with upstream's approximations of sine, exponential and tanh, so samples differ in their last digits. `sfx`, `loudness` and `wav` round to `f32` where upstream does.
- **Ensemble.** Its oscillators call sine and cosine directly. Upstream turns a vector and corrects its length from time to time.
- **Start of an effect.** `sfx` takes seconds and rounds once to a frame. Upstream goes through nanoseconds, so a start can differ by one frame.
- **Unknown notes.** `audiosfz.note` gives 255 for a name that is not a note, where upstream has an empty option.
- **Damaged files.** `mix.load` stops the program. Call `mix.problem` first to handle the error.

These follow upstream and may surprise:

- **Swell.** The sound that feeds its reverb stops after 200 ms while still at a tenth of its level. Played backwards, that leaves a step in the swell about 28 dB below its peak.
- **Drum pads.** `Slide`, `Wave`, `Swoosh` and `Roll` are silent without a kit.
- **Loud voices.** A rim at velocity 0.9 peaks at +8.7 dB and a braam at +3.2 dB before mastering. `music.raw` returns them like that. `music.bounce` masters.

## Requests

- **ARCHITECTURE.md:** add the packages above to the table.
- **Recordings:** the six sounds for `mix.sound` are only in `.upstream/bloodshot/assets/sfx`. A film that uses them needs a copy inside the project. `tests/mix.vel` skips that check when they are missing.
- **Timeline:** a function in `seq` that turns the rows of `audioscope.pictureLevels` into three linear tracks would complete `convert_audio_to_keyframes`.

## Language gaps

No miscompile found and nothing blocked the work. The gaps already on file that cost the most here: vectors cannot be returned, structs hold eight plain fields, and a function cannot take part of a buffer, so all processor state is addressed by offsets.

One small addition. A loop cannot reuse a name that an earlier statement of the block assigned:

```vela
i = 5.0
for i in 0..2 { print(i) }   // [shadow] loop variable 'i' already exists
```
