# Install and update Velashot

A signed release includes the Vela compiler, films, packages, fonts, browser assets and tools. Use an Apple Silicon Mac with Xcode or the Command Line Tools for Python 3 and Clang. The [optional tools](setup.md#what-you-need) depend on the kind of film you make. Rust and a Vela checkout are needed only to make a release or build from source.

## Install for one account

Get `install.py` from a trusted copy of Velashot. Ask the publisher for the release folder or HTTPS address and confirm their public PEM key separately. The installer uses that key to verify every release. There is no built-in public feed. To make a local one, follow [Build a signed release](#build-a-signed-release).

With the release files in `$HOME/Downloads/velashot-release` and the trusted key in `$HOME/velashot-public.pem`, run the following in the folder containing `install.py`.

```sh
/usr/bin/python3 -I install.py --source "$HOME/Downloads/velashot-release" --key "$HOME/velashot-public.pem"
export PATH="$HOME/.local/bin:$PATH"
velashot version
velashot list
velashot frame write_it_plain f165 example.png --size 640x360
```

From a checkout, `./velashot install` takes the same arguments. To use a network feed, replace the local folder with the publisher's HTTPS directory. Keep a local feed in place for future updates. Pass `--prefix DIR` to install in `DIR/bin` and `DIR/lib/velashot`. Pass `--no-auto` for manual updates only. The installer never edits your shell profile. Add the PATH line to your profile to keep it between sessions.

## Make your own film

```sh
velashot init my-film
cd my-film
./velashot list
```

The new folder has its own compiler, engine, fonts and examples. Add your [film](films.md) there and run the project's `./velashot`. Updates to the installed command leave that folder alone. To move to a newer engine, initialize another folder and copy your films and assets into it.

## Updates and rollback

```sh
velashot update --check
velashot update
velashot rollback
velashot update --auto on
velashot update --auto off
```

Once a day, the next normal launch starts an update in the background. The active command keeps using its original version. Later commands use the new release once the archive passes signature and checksum checks and the example film compiles. A failed check leaves the current release in place. `velashot update --check` verifies the signed manifest without downloading the archive. A manual update works even when daily checks are off.

Rollback switches to the previous copy and pauses automatic updates. The updater refuses older releases from the feed and refuses a changed archive under the same version. Source checkouts never update themselves.

Under the default prefix, `~/.local/lib/velashot/install.json` records the release folder, version, public key, source and update setting. `update.log` records the last background check. Older folders under `versions/` stay available to running commands. When all commands have exited, you may remove folders other than the current and previous entries in the receipt. To uninstall, remove the installed `bin/velashot` and `lib/velashot` under your chosen prefix. Keep your separate project folders.

## Build a signed release

From a full Velashot checkout on a Mac with Rust, use a sibling Vela Git repository with its submodules initialized. The release tool reads the pinned Vela commit `b79c94c` and the MIT notices added in `a598104` from local Git history. With another repository location, pass `--vela-repo DIR`. Neither checkout changes.

Generate a signing key once. Keep the private key outside both repositories and the release directory. Use a new directory so an existing key cannot be overwritten.

```sh
umask 077
mkdir "$HOME/velashot-signing" &&
  /usr/bin/openssl genrsa -out "$HOME/velashot-signing/private.pem" 3072 &&
  /usr/bin/openssl rsa -in "$HOME/velashot-signing/private.pem" -pubout -out "$HOME/velashot-public.pem"
```

Build from the current commit. For local testing, add `--staged` to package the Git index instead. Use a new three-part version number for each release.

```sh
python3 -B tools/release.py 1.0.0 --key "$HOME/velashot-signing/private.pem" --out "$HOME/Downloads/velashot-release"
```

The tool writes `velashot-1.0.0-macos-arm64.tar.gz`, `release.json` and `release.sig`. It publishes nothing. Test the files with a temporary prefix. To run a feed, serve all three files from one HTTPS directory. Place the new archive there before replacing the signed manifest and signature. Keep the same signing key. These signatures authenticate the manifest and its archive checksum. Apple's Developer ID signing and notarization are separate distribution steps.
