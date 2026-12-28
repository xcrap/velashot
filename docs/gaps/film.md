# Gaps met in the film runner and the films

Each row was confirmed by compiling a minimal program on 2026-12-28 with Vela 0.7.0-dev.

| Needed | Program | Diagnostic or behavior | Workaround | Cost |
| --- | --- | --- | --- | --- |
| Records inside records | `struct Ray { origin: V }` | `[field_type] use a Blob, string, number or bool for a field` | Flat `u64[]` layouts with documented offsets | Costly |
| A buffer in a record | `struct Mesh { points: u64[] }` | `[field_type]` | Pass every buffer separately through every call | Costly |
| More than eight fields | nine `f64` fields | `[field_limit] a struct must have between one and eight fields` | Split records or use an arena | Costly |
| Float arrays | `a = array(2)` then `a[0] = 1.5` | `[type_mismatch] expected u64, found f64` | `floatBits` and `fromBits` on every access | Costly |
| Float array literals | `[0.5, 1.25]` | `[type_mismatch] expected u64, found f64` | One `push` per value | Costly |
| Constants | `const PORT = 36.0` | `[syntax_error] Expected fn or struct, found 'const'` | A function without parameters | Minor |
| Enums and `match` | `enum Ease { In }` | `[syntax_error] Expected fn or struct, found 'enum'` | Numbers or strings, checked by hand | Costly |
| Callbacks in a record | `struct Film { draw: fn(u64) -> u64 }` | `[syntax_error] Expected a name, found 'fn'` | `film.run` takes ten positional arguments | Costly |
| Closures that read a buffer | `fn[pixels](i) { ... }` | `[capture_type] capture text, numbers or booleans only` | Named functions with the buffer as an argument | Costly |
| Return a vector | `fn build() -> vector` | `[buffer_escape] a dictionary or vector cannot escape its function` | Copy into `array(n)` and return that | Costly |
| Pass part of a buffer | `total(a[2..4])` | `[syntax_error] Expected ']', found '..'` | Pass the buffer, a start and a count | Costly |
| Write a binary file | `writeBytes("out.bin", b)` | `[unknown_function]` | C adapter | Blocker without C |
| Read a binary file | `readFile` on bytes `ff 00 78` | `expected NUL-free UTF-8 text` at run time | C adapter | Blocker without C |
| Start a program | none found in the built-in list | not available | C adapter around `posix_spawnp` | Blocker without C |
| Share memory between workers | `net.spawn` callbacks receive only a socket | child cannot see the caller's buffers | `fork` in the C adapter | Costly |
| Pass a fresh buffer straight on | `size(make())` | `[buffer_argument] expected a named u8[] argument` | Bind it to a name first | Minor |
| Read a field of a call | `f().ok` | `[syntax_error] Expected '{', found '.'` | Bind it to a name first | Minor |
| Change a number parameter | `x = x * 2.0` | `[read_only] cannot reassign 'x'` | Copy to a local | Minor |
| Text values in a dictionary | `d["a"] = "b"` | `[type_mismatch] expected u64, found string` | A dictionary of indices into a `stringVector` | Minor |
| Name a package function `clear` | `fn clear(...)` in `canvas` | `[reserved] 'clear' is a built-in function` | Another name | Minor |
| Count the arguments | `arg(1)` for an empty argument | Empty and absent arguments both read as `""` | Stop at the first empty argument | Minor |
| Tests in their own folder | `import num` from `tests/t.vel` | `[module_path] 'num' must resolve to a sibling .vel file or a local package entry` | The launcher copies each test beside `packages/` | Minor |
| Import a film that has a `main` using `?` | `import celadon` | `[propagation] use ? in main or a function returning Result` | Report the error inside the runner | Minor |
| 32-bit floats | `f32(1.5)` | `[unknown_function] undefined function 'f32'` | `f64` everywhere, twice the memory | Minor |
| Float remainder | `-1.5 % 1.0` | `[operator] f64 supports +, -, *, / and comparisons` | `num.floor` | Minor |
