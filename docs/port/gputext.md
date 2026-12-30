# Long text runs on Metal

With `--gpu`, [font](text.md) uses Metal for two independent parts of
line layout. Ordinary short titles stay on the CPU. Sending those strings
and a whole font to the GPU costs more than measuring them locally.

| Call | Work done on Metal | Minimum run |
| --- | --- | ---: |
| `font.layout`, also used by plain `advance` and `write` | Map characters through cmap format 4 or 12, fetch hmtx advances and apply horizontal GPOS pair kerning for fixed faces with pair tables. | 16,384 visible characters |
| `font.shape`, also used by `measure` and `render` | Apply an independent horizontal GPOS pair lookup after substitutions. This also handles variable faces by returning the offset of each variation record. | 65,536 glyphs after substitution |

The Vela functions `glyphOf`, `kerning`, `covered` and `classOf` are
translated into the shader. The font stays packed in buffer 224, with
bounds checked on each byte read. Buffers 225–228 hold character codes,
glyphs, pair tables and results. Signed 16-bit pair deltas sum exactly in
a float for up to 512 subtables. The CPU applies variation records and
moves the pen in the original order in double precision.

The CPU continues to handle direction, composition, substitutions,
attachment, marks, contextual rules and the scripts delegated to Core
Text. Joined runs use GPU pair positioning only when no glyph is marked,
the rule has flags 0 or 8, the first value record adjusts horizontal
advance alone and there is no second value record. Other rules use the
existing CPU implementation. Fonts larger than 16 MiB and runs longer than
16,777,216 entries use the CPU.

## Checks

`./velashot test gputext font` compares the complete binary layouts from
three processes, one using the CPU, one requesting Metal, and one with
Metal disabled despite the request. The test checks dispatch separately.
The cases include accented letters, controls, missing glyphs, an added
format 12 table, fixed faces with and without kerning, and a long WakaSans
line with ligatures and variable kerning. On the M4 Pro all three layouts
matched bit for bit. The existing font test also compared 211 lines with
Core Text.

On that Mac the median of three timing runs for plain Anton at 16,384
characters was 1.17 ms on CPU and 0.71 ms on Metal. At 65,536 characters
the corresponding times were 5.26 and 2.50 ms. For joined WakaSans at
65,536 glyphs, end-to-end shaping times were close, 92.06 and 91.91 ms.
The benefit varies with the face, lookups and other GPU activity.
