# Type

```sh
cp skills/velashot/examples/headline.vel .
./velashot run headline --stills target/head --at f18,f26,f90,f100,f150 --size 960x540
```

[headline.vel](../examples/headline.vel) has letters that rise one after another, a number that rolls and captions.

## A line that arrives

`reveal.line(face, "Agile 2059", 72.0)` sets a line. An **arrival** says how it comes:

| Arrival | Look | Good for |
| --- | --- | --- |
| `letterRise(start, lag, spring)` | Letters rise out of a soft floor, one after another | titles |
| `rollUp(start, spring, lift)` | The whole line rises out of a slot | subtitles, lists |
| `inkSweep(start, dur, hot)` | A glowing front writes it from left to right | one word that matters |
| `kerningSnap(start, dur, wide, hot)` | Letters start wide and snap together | short names |
| `springPop(start, spring, lift, hot)` | It pops up with a glint | rewards, prices |
| `odometer(start, dur, stagger)` | Digits spin into place | numbers |

`reveal.draw(mut c, line, reveal.at(x, y), ink, alpha, arrival, accent, ns)` paints it. The accent is `reveal.calm()`, or for example `reveal.glint(at, hot, dur)`. `reveal.settled(arrival, letters)` tells when a line stands still. Start the next thing there.

On a [stage](graphics.md), `stage.rise` lifts a line into place, `stage.roll` changes one text into another, and `stagelayout.rise` does it in a layout.

## Captions

`caption.cue` adds a line with its time, and `caption.word` the time of each word in it. `caption.show` marks the spoken one. The cue has to come before its words.

## Letters as shapes

`lettering` moves, turns and scatters single letters. `font.outline` and `shape` make outlines out of type, for lines that draw themselves. [text.md](../../../docs/port/text.md) lists all of it.

## Good defaults

- 60 to 90 points for a title, 24 to 32 for a line below it, never less than 14.
- 15 to 30 ms between letters. A title has to be readable after half a second.
- One effect for each title. Give the rest a plain fade.
- A title stays for as long as it takes to read it aloud twice.

## Usual mistakes

- **Two units in one call.** `start` and `dur` are nanoseconds, written `clock.ms(200)`. `lag` and `stagger` are plain milliseconds, written `24`. With `clock.ms(24)` there, only the first letter ever arrives.
- **`font.system()` for a bold title.** `font.builtin(font.Slot.Semibold)` loads another weight. Do that in `assets`, not in `paint`.
- **Counting numbers with a proportional face.** The digits jump. `font.Slot.TabularMono` keeps them in columns, and so does the odometer.

## Check

`./velashot strip headline target/s.png --from f12 --to f40 --frames 8`. Every frame should show a line that you could stop at.
