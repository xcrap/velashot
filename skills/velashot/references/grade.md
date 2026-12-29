# Grade

Films paint **linear light**, where 1 is white paper and a lamp can be 20. `finish` turns that into a picture for a screen. A film that paints flat graphics needs no `finish` at all: colors from `color.srgb` come out as they were.

## Choose a look

```sh
cp skills/velashot/examples/chart.vel .
./velashot run chart --stills target/look2 --at f0 --size 960x540 --set look=2
./velashot run chart --stills target/look7 --at f0 --size 960x540 --set look=7
./velashot sheet --in target/look2/f0.png,target/look7/f0.png --cols 2 --tile-w 640 --out target/looks.png
```

[chart.vel](../examples/chart.vel) sends ten steps of gray, four colors and a small lamp through a look. Try a look here before you put it on a film.

| Look | Use it for |
| --- | --- |
| `grade.cinemaBy(film.jobs(), mut c, 1.0, 1.4, 0.03, 16.0, 0.1)` | 3D without a wish for film. The second number is the exposure |
| 2 `studio_neutral` | products, and to judge light. No glow |
| 1 `apple_dark`, 4 `neon_dark` | screens and light on black. They glow, and put stars on lamps |
| 3 `crimson_halation`, 5 `crimson_cinema` | dark and red |
| 6 `editorial_print` | calm, like paper |
| 7 to 10, `kodak_…` | film stocks. They deepen strong colors |
| 11 `super16_grain`, 13 `film_35mm` | grain that you can see |
| 12 `clean_digital` | almost nothing |

In a film:

```vela
import film
import gradefilm
import gradelook

fn finish(rig: u64[], mut c: u64[]) {
    look = gradelook.preset("studio_neutral")
    gradelook.put(mut look, gradelook.vignette, 0.1)
    none = array(0)
    gradefilm.developBy(film.jobs(), mut c, look, none, none)
}
```

## Hold a brand color

A look changes colors. Ask what light gives the color you want:

```sh
./velashot measure solve-color '#c8643c' --grade studio_neutral
./velashot measure solve-color '#ff7e3d' --grade studio_neutral
```

`scene_radiance` is the light to paint. The first color can be reached: `rt_err` is near 0. The second one cannot, and `rt_err=46` says by how much it misses. Then draw the logo after the look, or take a look that does less.

## Keep a negative

```sh
./velashot run chart --stills target/negative --at f0 --size 960x540 --negative
```

This also writes an EXR file with the light before the look. You can grade it again elsewhere without a new render.

## Usual mistakes

- **A look on a dark picture to save it.** Fix the light first. A look only makes noise and mud visible.
- **Two looks,** one in `finish` and one in a project.
- **Glow on everything.** If white text glows, its light is above 1.
- **Grain before a hard compression.** It turns into blocks. Leave it out for small files.
- **Judging a look on one frame.** Take a dark, a bright and a colorful one.

## Check

`./velashot project scopes FILE.json --at f42` measures brightness and clipping of a project. For films, `./velashot measure audit REFERENCE.png PICTURE.png` compares light and dark parts of two pictures. Skin, paper and gray should still look like skin, paper and gray.
