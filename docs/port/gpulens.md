# Lens cards on the GPU

The public calls in `layer` still use the CPU by default. With `--gpu`, they use the effect library for pictures of at least 65,536 pixels. A smaller canvas or plate already on the GPU can also qualify inside a guarded film. Development checks the source size and projection checks the destination size.

| Call | Work on the GPU |
| --- | --- |
| `layer.fromTexture` | Read one to four channels, decode sRGB when requested and premultiply by alpha. |
| `layer.addLight` | Convert a pass over black to radiance and add it over the earlier passes. |
| `layer.develop` | Light the screen, cut rounded corners, apply bevel, shadow and feathered light, then filter all six smaller copies. |
| `layer.pupils` | Make the six blurred levels with the round filters in [gpueffect](gpueffect.md). |
| `layer.photograph` | Sample up to 16 times along the longer axis, interpolate between levels, mix the sharp and blurred pictures with the red and blue fringes, then composite onto a canvas or plate. |

## Precision

The radius of a rounded cut can be thousands of pixels. Subtracting it from a nearly equal distance in floats can change several sRGB codes. The CPU supplies two one-dimensional tables. Each stores the distance to a straight side and two parts of its contribution to the squared distance at a corner. The shader divides the difference of squares by the sum of the distance and radius.

The CPU still checks the camera and computes the inverse transform and bounds. It also chooses the sampling direction and count in doubles. A tie must choose the first axis. A tiny change in the ratio of lengths can add an entire tap.

- A card without tilt needs one sampling decision. The GPU adds the two axes of the projected position with 32 fractional bits per coordinate.
- With tilt, the CPU computes the depth, visible texel, fractions, radius, direction and tap count per destination pixel in the projected box. It sends these in blocks. The GPU table costs 28 bytes per pixel of that box. Keeping the integer texel separate preserves the bilinear weights on large screens.

## Storage and failure

Slots 150–152 hold the target, source and lights outside a guarded film. Inside one, `gpucanvas` can keep the pixels between passes. Slots 153–154 hold the sharp and blurred pyramids. Their 16-word headers differ from a canvas header. The pyramids return to the CPU for reuse. Slot 155 holds the cut edges or the projection table.

For a flat card the whole picture has one focus radius. At radius 1 or below the GPU needs no blurred pixels. A single centred sample with a zero axis reads only the first sharp level. At radius 4 or above the GPU needs only the sharp header and the blurred pyramid. If no blurred pyramid exists, the sharp levels supply the blur too.

For a 1920 × 1080 source, the gutter and padding make the largest level 2304 × 1408. With both pyramids available, these are the exact bytes uploaded for them per projection. They exclude the destination and coordinate table. The solver can reuse a larger allocation.

| Projection | Bytes uploaded | Bytes saved |
| --- | ---: | ---: |
| Tilted or mixed focus | 138,391,040 | 0 |
| Sharp with reduction | 69,201,856 | 69,189,184 |
| Sharp with one centred sample | 51,904,576 | 86,486,464 |
| Fully blurred | 69,189,248 | 69,201,792 |

A guarded film can redraw a failed frame on the CPU. Outside a guard the caller keeps the original pixels until the command succeeds. Unsupported layouts and coordinates outside the fixed-point range use the CPU.

## Checks

Run `./velashot test gpulens gpueffect layer` on Apple Silicon. Look for skips in the test logs. The lens test checks actual GPU work, all texture channel counts, multiple lights, every level and gutter, a 4096-pixel corner, tilted and grazing views, focus and color fringes, both kinds of destination, and CPU fallback after a failed projection. Encoded comparisons allow at most one code per channel and require a mean below 0.02.

The Linux check generated the effect library in memory and exercised the five card kernel bodies with C++ vector substitutes against double-precision references. Across 8,698,004 channel comparisons the largest sRGB difference was one code. Five million additional corner samples at radii from 100 to 16,384 also stayed within one code.

A separate check under address and undefined behaviour sanitizers compared the projection kernel with full and shortened buffers. All 176 cases gave identical bits across 41,310,808 channels, including values immediately around radii 1 and 4. The [Mac run](gpu2d.md#mac-validation) passed the Metal, Vela and pixel comparisons. Measure the cost of the tilted-card table and pyramid transfers on a physical Mac.
