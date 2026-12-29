# Check a character in Godot

`godot-check` loads a `.glb` from [`mocap`](performance.md) into Godot 4 without a window, plays it and compares every joint with the solved motion. It answers one question: does the character move in a game engine as it does here?

## Godot

Get Godot 4 for macOS from its [releases](https://github.com/godotengine/godot/releases). Velashot looks for it in this order: `--godot PATH`, the variable `GODOT_BIN`, then `godot` in your `PATH`.

## Run it

Give one or more folders with `capture.glb`, or a folder that contains such folders:

```sh
./velashot performance godot-check target/swing
```

Status 0 means that every case passed. The reports lie in `.build/godot/reports`, and the joints that Godot measured in `.build/godot/raw`. Without Godot, the command says so and ends with status 1.

## What it checks

| Check | What it proves |
| --- | --- |
| `clock` | the length, the number of keys and the pace are the same, and the clip does not loop |
| `skeleton` | the joints have the same order, parents and lengths |
| `world` | every joint is at the same place in every frame, and the pose is not frozen |
| `travel` | the root stays on the floor, does not turn and follows the path |
| `support` | feet that stand do not slide |

The check for the floor uses the joints and not the soles of the shoes.

When you import the file yourself, set the frame rate of the clip. Godot reads glTF at 30 frames a second otherwise, and feet that stand start to slide a little. If `world` fails, look for an import that mirrors the character: the files are right-handed, with Y up and the character looking along +Z.

## Never tried with a real Godot

On this Mac the command has only met scripts that play Godot. If your Godot disagrees with it, trust Godot and report it.
