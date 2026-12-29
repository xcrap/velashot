# Acting

Give the figure one verb: it notices, doubts, pushes, gives up. Draw three silhouettes for it: the decision, the most extreme pose and the result. If those three cannot be told apart in black, more detail will not help.

## A heavy button

```sh
cp skills/velashot/examples/press.vel .
./velashot strip press target/press.png --to f120 --frames 12
```

[press.vel](../examples/press.vel) expects a light button and meets a heavy one:

| Time | What changes | What stays |
| --- | --- | --- |
| 0 to 160 ms | The head and the eye turn | The hand |
| 120 to 420 ms | The hand comes on an arc | The feet |
| 440 to 860 ms | The body leans in, the shoulder drops, the cap gives 3 points | The hand on the cap |
| 900 ms | The cap goes down and lights up | Everything else |
| until 1500 ms | Nothing. The result needs time | |

What makes it work:

- **The eyes go first,** then the head, then the hand.
- **A contact belongs to the thing that is touched.** From the touch on, the hand is computed from the cap. Two separate animations always slide.
- **Feet do not slide.** The hip moves, and the legs are solved from hip to foot.
- **Weight shows in the support:** knees, shoulder and spine. The hand alone shows nothing.

## Choose the smallest rig

| Need | Use |
| --- | --- |
| One hinge | `layer.about(x, y)` and `layer.turned`, with [stage layers](graphics.md) |
| An arm or a leg | `rigbones.reach(root, target, upper, lower, how, mut list)`. `Bend.Positive` and `Bend.Negative` choose the side of the elbow |
| A chain of bones | `rigbones.add` and `rigbones.forward` |
| A drawing that bends | `rigpuppet.bind` and `deform`, or `stagepuppet` for a picture on the stage |
| A walking or carrying person | `./velashot performance`, see below |
| Lips and blinks for spoken words | `rigspeech.build` gives a mouth shape and a blink for each frame |

A `softness` of a few points in `rigbones.Reach` slows a limb before it is straight. Without it, the elbow snaps.

## Play a recorded person

`performance` makes a `.motion` file from a video, a motion capture or a directed box carry. The [guide](../../../docs/guide/performance.md) makes `target/transfers`. Then:

```sh
cp skills/velashot/examples/take.vel .
./velashot performance sample target/transfers/light.motion 1000000000
./velashot run take --stills target/take --at f0,f60,f120,f200 --size 960x540 --spp 32 --gpu
```

[take.vel](../examples/take.vel) loads the file with `commandstake.load` and reads joints with `rigtake.jointAt(take, joint, ns)`. The joints are points in meters, y up. `rig.Joint` names the first 18. After that come the root (18), the shoulders (19, 20) and the box (21). `rigtake.holds(take, rig.Contact.Grip, ns)` tells whether the hands hold it.

`performance` also writes a `.glb` with a finished character for other programs.

## Eyes and speech

- Aim both eyes at one point in space. Move them before the head.
- A blink takes 2 to 3 frames to close, 1 closed and 4 to 6 to open, at 60 frames a second.
- Lips close on M, B and P. Look at those frames first.

## Usual mistakes

- An elbow or a knee that bends backwards. Look at the first strip for this alone.
- Every joint starts on the same frame. Let the wrist and the tail follow a few frames later.
- A pose that only the numbers know. Look at it as a silhouette.
