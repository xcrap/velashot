# A first film

Two films in the main folder teach the most. Read [copper_relay.vel](../../../copper_relay.vel) for 2D and [celadon.vel](../../../celadon.vel) for 3D.

## Study a contact

```sh
./velashot run copper_relay --stills target/relay --at f30,f60,f89,f90,f91,f94
./velashot sheet --in target/relay/f30.png,target/relay/f60.png,target/relay/f89.png,target/relay/f90.png,target/relay/f91.png,target/relay/f94.png --cols 3 --tile-w 480 --out target/relay.png
./velashot run copper_relay --audio-out target/relay.wav
./velashot project landmarks target/relay.wav --rate 60 --from 0 --to 2s
```

- At frame 89 the pin still moves, and its edge is soft. At 90 it touches, and the receiver is dark. At 91 the light comes up, and at 94 it is bright.
- The sound has its hit at frame 90 too. In the source, the pin, the light and the tick read one value.
- The pin stops at the edge of the ring and not at its middle. Put the distance of the two surfaces into the sum, and never guess it.

## Study a light

```sh
./velashot params celadon
./velashot frame celadon f60 target/narrow.png --set key_width=1.2 --gpu
./velashot frame celadon f60 target/wide.png --set key_width=4.8 --gpu
./velashot frame celadon f60 target/rough.png --set glaze=0.6 --gpu
```

A wider light makes the change from light to dark on the cup longer. A rougher glaze spreads its highlights and leaves the shadow where it was. Change one thing at a time, and put the pictures side by side.

## Start your own in 2D

The [films guide](../../../docs/guide/films.md#write-your-own) builds a whole film of 50 lines, with a parameter, a beat and a sound. [latch.vel](../examples/latch.vel) is the next step: a timeline drives the picture and the sound.

## Start your own in 3D

```sh
cp skills/velashot/examples/still_life.vel .
./velashot frame still_life f0 target/still.png --size 960x540
./velashot frame still_life f0 target/small.png --size 960x540 --set key=0.3
```

`still_life` has the parts of every 3D film, in this order:

1. `d = vectors(worldwide.rows)` starts a scene.
2. `material.spec()` and `worldwide.surface` make a surface, `worldwide.place` puts a mesh with it into the scene.
3. `light.silk` and `light.area` light it, and `worldwide.build` returns the scene. It is built in `setup`, because nothing in it moves.
4. `paint` makes a camera and a plan, and calls `tracewide.render`.
5. `finish` turns linear light into a picture for a screen.

If things move, build the scene in `paint` for every frame, as [topple.vel](../examples/topple.vel) does.

## Check

- The subject is readable at the size of a stamp.
- The frame of the contact, and the one before and after it, are right.
- `./velashot verify still_life` ends with status 0.
