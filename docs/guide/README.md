# Velashot guides

Start with [setup](setup.md), then write a film with [films](films.md). Every guide is meant to be followed from top to bottom, and makes the pictures and movies that it needs itself.

| You want to | Read |
| --- | --- |
| Install signed releases, update or roll back | [install.md](install.md) |
| Build Velashot and check that it works | [setup.md](setup.md) |
| Render a film, change it and write your own | [films.md](films.md) |
| Cut movies together, add titles and sound, send the result | [editing.md](editing.md) |
| Put a print on moving cloth or a wall | [cloth.md](cloth.md) |
| Turn a filmed or recorded person into an animated character | [performance.md](performance.md) |
| Check a character in the Godot game engine | [performance-godot.md](performance-godot.md) |
| Write Vela code that fits in with the rest | [style.md](style.md) |
| Look up a word | [glossary.md](glossary.md) |

There is also a [skill for agents](../../skills/velashot/SKILL.md), with a short reference for each craft: camera, light, sound, type, liquids and more. People can read those too.

## Where the facts are

The guides teach. These documents define:

- [ARCHITECTURE.md](../../ARCHITECTURE.md) says how the packages fit together and how pictures, meshes and sound lie in memory.
- [docs/port](../port) has a report for each area, with every function and every difference from Bloodshot.
- [COVERAGE.md](../COVERAGE.md) lists what is still missing.
- `./velashot help`, `./velashot run FILM --help` and `./velashot project schema --index` describe the commands of your copy.
- `./velashot catalog WORD...` finds a function with its signature and an example.

## How the examples stay true

Every command in the guides was run, and every example compiled. `./velashot test guide` compiles all Vela examples again, reads all JSON examples, and checks that each command, flag and link still exists. Run it after a change to a guide or to a function that one of them uses.

## Origin

The guides follow the structure of [Bloodshot's documentation](https://github.com/anomalyco/bloodshot) (MIT, © 2026 Anomaly, see [LICENSE.bloodshot](../../LICENSE.bloodshot)): the same subjects in the same order. The text, the commands and the examples are about Velashot.
