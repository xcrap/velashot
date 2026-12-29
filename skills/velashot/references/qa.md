# Checks

## Find the first bad frame

```sh
./velashot verify copper_relay
./velashot run copper_relay --lint
```

`verify` paints every frame at a small size and measures the mix. 3D gets 4 samples a pixel there, and two seconds of `still_life` still took 3 minutes with 2 jobs. `./velashot run NAME --lint --no-pixels` checks only the rules, in seconds. `--lint` also reads the text and boxes of films that use a stage. Status 0 means that nothing was found. The first bad frame is the interesting one. The others often follow from it.

| Message is about | Look at |
| --- | --- |
| a pixel that is not a number | a division by 0, a root of a negative number, a pose without a size |
| one frame that is different | something that remembers the last frame, or a seed that changes |
| text that is cut off or overlaps | `./velashot run release_day --dump-layout f120 --json` |
| contrast | the color of the text and what is behind it at that moment |
| clipping | the master, see [sound](sound.md#master-once) |

`./velashot render` first runs the rules for the layout, the 3D scenes and the sound by itself, without painting. A finding stops it before there is a file: "pre-render verify failed". The mix has to lie between -24 and -12 LUFS with a true peak below -1 dBTP. `--no-verify` and `--preset previs` go without the check. Broken pixels are only found by `verify`.

## Pick the format

| For | Use |
| --- | --- |
| The web, most programs | `--preset master` |
| Social media | `--preset social-x` |
| More steps in dark skies | `--preset master-10bit` |
| Another editing program | `--preset prores` |
| Over other pictures | `--transparent` with `--format prores4444`, or `web-vp9` |
| A loop in a chat | a file that ends with `.gif` |

## Look at the movie itself

Not at the frames before the encoder:

```sh
./velashot render copper_relay target/final.mp4
./velashot project probe target/final.mp4
./velashot sheet --in target/final.mp4 --count 12 --cols 4 --tile-w 480 --labels --out target/final.png
./velashot qa --video target/final.mp4 --flicker
```

Check size, rate, length and sound in the first answer. Look for steps in dark areas, blocks around fast edges and a wrong brightness. A movie that is too large gets a higher `--crf` before it gets a smaller size.

## Flashes

Flashing light can cause seizures. **At most three flashes in any second,** also for a part of the frame of a quarter of its size. Saturated red counts more.

```sh
./velashot qa --video target/final.mp4 --flash-map target/flashes.png
```

Status 1 means that there are too many. Make the flash smaller, slower or less bright. Do not raise `--max-flashes`.

## Sound

```sh
./velashot run copper_relay --audio-out target/final.wav
./velashot qa --video target/final.mp4 --audio target/final.wav --cues contact:1.5 --spec-out target/final-sound.png
./velashot score_sync target/final.wav target/final.mp4 --at 0.5 1.5
```

`qa` measures loudness, peak and clicks. With `--cues` it needs the picture too, and says how far picture and sound lie apart at 1.5 seconds. Here it is one frame. `score_sync` compares the sound in the movie with the mix that went into it, around the times that you name.

## Keep it right

```sh
./velashot golden copper_relay --update
./velashot golden copper_relay
```

The first line records the beats of a film, the second compares them later. Look at the pictures before you record them. A wrong picture stays wrong otherwise.

## Report

Say what you ran, what you opened and looked at, and what is open. For example: "`verify` has status 0. I looked at 12 frames of the finished movie. Nobody has listened to the sound."
