# Camera

```sh
cp skills/velashot/examples/rack.vel .
./velashot frame rack 0ms target/near.png --size 960x540 --gpu
./velashot frame rack 2000ms target/far.png --size 960x540 --gpu
```

[rack.vel](../examples/rack.vel) moves a camera slowly and pulls the focus from a near thing to a far one.

## Make a camera

`camera.photograph(eye, target, focus, sensorHeight, focal, stop)` works like a real one. Everything is in meters:

```vela
import camera
import vec

fn product() -> u64[] {
    eye = vec.V3(0.3, 0.2, 0.9)
    aim = vec.V3(0.0, 0.05, 0.0)
    // Full frame is 0.024 high, 0.070 is a 70 mm lens, 8.0 is f/8.
    return camera.photograph(eye, aim, vec.length(vec.sub(aim, eye)), 0.024, 0.070, 8.0)
}
```

`camera.view(eye, target, degrees, focus, radius)` takes the vertical angle and the radius of the lens instead. A radius of 0 keeps everything sharp. `camera.roll(mut cam, 3.0)` tilts the horizon.

| Subject | Lens | Stop |
| --- | --- | --- |
| A thing on a table | 60 to 100 mm | f/8 to f/16. Small things blur fast |
| A person | 50 to 85 mm | f/2.8 to f/5.6 |
| A room | 20 to 35 mm | f/8 |

`./velashot shot lens --focal 85 --depth 900 --detail 2` tells how many pixels a detail gets and what the blur does to it, before you trace anything.

## Pull the focus

- `focus` is the distance **along the view axis**. It is not the straight line to the point: use `vec.dot(vec.sub(point, eye), forward)`.
- Mix `1 / distance` and not the distance. The blur then changes evenly.
- Start the pull when the viewer has a reason to look over there. 0.4 to 0.8 seconds is usual.

## Move

- Give `tracewide.render` the camera when the shutter opens and the one when it closes: `view(t)` and `view(t + shot.shutter)`. That is the motion blur.
- Move the eye on a curve and ease both ends with `clock.cubicInOut`. `packages/cameracrane` and `camerasupport` move like a crane, a dolly or a hand.
- `cameraframe.pin(cam, point, aspect, u, v)` shifts the lens so that a point stays in one place of the frame.
- `cameraframe.include` collects the corners of a thing, and `zoomTo` tells how far to zoom so that it fills the frame.
- `camera.project(cam, aspect, point)` gives the place of a point in the picture. Use it to draw a label on a 3D thing.

Lens effects sit in the plan: `traceplan.blades` for the shape of blurred lamps, `catsEye`, `squeeze` for an anamorphic lens, `shiftY` for upright walls.

## A flat picture in a room

`stagecamera` moves a camera through flat layers at several depths. For a screen inside a 3D scene, put the picture on a mesh as a map. [model.vel](../examples/model.vel) does it, see [materials](materials.md#pictures).

## Usual mistakes

- The camera moves although nothing changes. Keep it still, or let it follow something.
- The horizon cuts through the subject.
- A cut in which exposure, lens and light all change. Keep one exposure for a scene.

## Check

`./velashot scout celadon` prints where the subject is and how fast it moves across the frame. Look at the first and last frame of each move at full size, and check that the sharp part is the one you mean.
