# Graphics

Cards, screens, diagrams and drawings are made on a **stage**: a list that you fill in the order of painting, and show at the end. `--lint` can then find text that is cut off, overlaps or is hard to read.

```sh
cp skills/velashot/examples/card.vel .
./velashot params card
./velashot frame card f150 target/card.png
./velashot frame card f150 target/ebb.png --set 'title=Ebb at the old harbor wall' --set accent=#ffa64d --set label=below
./velashot run card --lint
```

## Let boxes find their places

`packages/stagelayout` shares out room as a web page does. The tree is built anew for each frame:

```vela
import stage
import stagelayout

fn panel(mut s: vector, title: string, u: f64) {
    ink = stage.ink(240, 241, 245, 1.0)
    v = vector()
    stagelayout.column(mut v, 8.0)
    stagelayout.size(mut v, stagelayout.fixed(340.0), stagelayout.hug())
    stagelayout.pad(mut v, 24.0, 22.0)
    stagelayout.panel(mut v, 20.0, stage.ink(38, 41, 50, 1.0))
    stagelayout.write(mut v, title, stage.style(26.0, stage.SEMIBOLD, ink))
    stagelayout.row(mut v, 8.0)
    stagelayout.write(mut v, "Low 06:45", stage.style(14.0, stage.MEDIUM, ink))
    stagelayout.space(mut v)
    stagelayout.write(mut v, "High 12:58", stage.style(14.0, stage.MEDIUM, ink))
    stagelayout.end(mut v)
    stagelayout.end(mut v)
    stagelayout.show(mut v, mut s, stage.rect(100.0, 80.0, 760.0, 400.0))
}
```

- `row`, `column`, `stack`, `grid`, `list` and `scroll` open a part, and `end` closes it. `size`, `pad`, `align` and `panel` belong to the part that was opened or added last.
- `fixed(points)`, `fill()`, `share(n)` and `hug()` are the sizes. `space` pushes its neighbors apart.
- `name(mut v, 1)` names a part, and `where(v, 1)` returns its box after `show`. Draw a curve or a pointer from there, so that it follows a longer text.

## Draw

| Need | Call |
| --- | --- |
| Box, card with shadow, pill, dot | `stage.panel`, `card`, `pill`, `dot` |
| Line, arrow, ring | `stage.line`, `curve`, `arc` with `stage.pen(width)`, `stagesketch.arrowHead`, `ripple` |
| Any outline | build it with `shape.moveTo`, `lineTo`, `cubicTo`, `finish`, then `stage.path` or `stage.trace` |
| A line that writes itself | `shape.trim(path, 0.0, 100.0 * u, 0.0, shape.Trim.Simultaneously)`. The numbers are **percent** |
| A label with a pointer | `stage.callTo` for an item, `stage.callAt` for a place |
| SVG, pictures, movies | `stagetrunk.addImage` and its neighbors in `setup`, then `stage.drawing`, `image`, `movie` |
| Code, terminal, chart, dialog, pointer | the `kit` packages, as [release_day](../../../release_day.vel) uses them |
| Light and texture on a box | `stage.surface`, `beam`, `causticBar`, `inkWater`, `hatch` |

## Move things together

`stage.layerBegin` and `groupBegin` move, turn and scale what follows, until `layerEnd` or `groupEnd`. `stage.groupWhole` also fades and blurs its content as one object. Without it, a card and its text show through each other while they fade.

## Usual mistakes

- **Knobs in `paint`.** It gets the rig and not the knobs. Put the values in a list with `stagetrunk.addList` in `setup`. The first list, picture or curve gets slot 32, the next one 33.
- **A dark accent on a callout.** Its chip is always dark, so give it a light color. The lint reports it.
- **Text drawn from one long string.** `stage.write` does not wrap. `stagelayout.write` does.
- **Too much at once.** One frame should have one thing to read.

## Check

`./velashot run NAME --lint` should say `CLEAN`. `--dump-layout f120 --json` prints every box and line of text with its place. All functions are in [stage.md](../../../docs/port/stage.md).
