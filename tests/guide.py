"""The guides in docs/guide, the skill in skills/velashot and README.md still fit the code.

Every Vela example has to compile, every JSON example has to parse, and each command,
flag, schema section and link in them has to exist. An example that comes after
"Save this as `NAME`" gets that name, so a later one can import it. One without `main`
is checked with an empty one, because the compiler also reads functions that nothing calls.
The films in skills/velashot/examples have to compile too.
"""
import json
import os
import re
import shutil
import subprocess
import sys

stage = sys.argv[1]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
vela = os.path.abspath(os.environ.get('VELA') or os.path.join(root, '../vela/vela'))
folders = [os.path.join(root, 'docs/guide'), os.path.join(root, 'skills/velashot')]
wrong = []


def read(path):
    with open(path, encoding='utf-8') as f:
        return f.read()


pages = sorted(os.path.join(at, name) for top in folders for at, _, names in os.walk(top) for name in names if name.endswith('.md'))
assert len(pages) >= 9, pages
pages.append(os.path.join(root, 'README.md'))

# What exists: the commands of the launcher and of tools/, and every flag that a message
# or a help text of the program spells out.
launcher = read(os.path.join(root, 'velashot'))
known = {name[:-4] for name in os.listdir(os.path.join(root, 'tools')) if name.endswith('.vel')}
known |= set(re.findall(r'^    ([a-z][a-z_-]*)\) ', launcher, re.M)) | set(re.findall(r'^  ([a-z_]+) ', launcher, re.M)) | {'help'}
code = launcher + read(os.path.join(root, 'tools/film.sh')) + read(os.path.join(root, 'tools/run.sh'))
for at, _, names in os.walk(os.path.join(root, 'packages')):
    code += ''.join(read(os.path.join(at, name)) for name in names if name.endswith('.vel'))
flags = set(re.findall(r'--[a-z0-9][a-z0-9-]*', code))
for tool in ('compare.py', 'upstream.py'):
    flags_source = read(os.path.join(root, 'tools', tool))
    flags.update(re.findall(r'add_argument\("(--[a-z0-9-]+)"', flags_source))
sections = set(re.findall(r'\\"([a-z_]+)\\":', code))
samples = os.path.join(root, 'skills/velashot/examples')
shown = sorted(name for name in os.listdir(samples) if name.endswith('.vel'))
films = {name[:-4] for name in os.listdir(root) + shown if name.endswith('.vel')}
takes_film = {'build', 'run', 'render', 'check', 'params', 'inspect', 'frame', 'strip', 'beats', 'verify', 'scout', 'proof', 'golden'}


def anchors(page):
    """The names that GitHub gives to the headings of a page."""
    text = re.sub(r'```.*?```', '', read(page), flags=re.S)
    return {re.sub(r'[^\w\- ]', '', h.strip().lower()).replace(' ', '-') for h in re.findall(r'^#+ (.*)$', text, re.M)}


def command(where, line, own):
    words = line.split()
    at = next((i for i, w in enumerate(words) if w.endswith('./velashot')), None)
    if at is None or at + 1 == len(words):
        return
    name = words[at + 1]
    if name not in known:
        wrong.append(f'{where}: no command {name}: {line}')
    elif name in takes_film:
        film = next((w for w in words[at + 2:] if not w.startswith('-')), '')
        if film not in films | own and film.isidentifier():
            wrong.append(f'{where}: no film {film}: {line}')
    for flag in re.findall(r'(?<!\S)--[a-z0-9][a-z0-9-]*', line):
        if flag not in flags:
            wrong.append(f'{where}: no flag {flag}: {line}')


def check(place, name):
    p = subprocess.run([vela, 'check', name], cwd=stage, capture_output=True, text=True, timeout=60)
    if p.returncode:
        wrong.append(f'{place}: {name} does not compile\n{p.stdout}{p.stderr}')


# The pages tell readers to copy these into the main folder, so none may have the name of a
# film that is there. A page has to name each of them, or nobody finds it.
told = ''.join(read(page) for page in pages)
for name in shown:
    if os.path.exists(os.path.join(root, name)):
        wrong.append(f'skills/velashot/examples/{name}: the main folder has a {name} already')
    if f'examples/{name}' not in told:
        wrong.append(f'skills/velashot/examples/{name}: no page names it')
    shutil.copy(os.path.join(samples, name), stage)
    check('skills/velashot/examples', name)

compiled = 0
for page in pages:
    text = read(page)
    where = os.path.relpath(page, root)
    here = os.path.dirname(page)
    own = {os.path.basename(name)[:-4] for name in re.findall(r'`([\w/]+\.vel)`', text)}
    for link in re.findall(r'\]\(([^)\s]+)\)', re.sub(r'```.*?```', '', text, flags=re.S)):
        if re.match(r'[a-z]+:', link):
            continue
        path, _, mark = link.partition('#')
        target = os.path.normpath(os.path.join(here, path)) if path else page
        if not os.path.exists(target):
            wrong.append(f'{where}: no such file: {link}')
        elif mark and mark not in anchors(target):
            wrong.append(f'{where}: no such heading: {link}')
    for part in re.findall(r'--section ([a-z_]+)', text):
        if part not in sections:
            wrong.append(f'{where}: no section {part} in the schema')
    # Commands inside a sentence or a table.
    for line in re.findall(r'`(\./velashot [^`]+)`', text):
        if '...' not in line and not re.search(r'\b[A-Z]{3,}\b', line):
            command(where, line, own)
    made = []
    for block in re.finditer(r'^```(\w*)[^\n]*\n(.*?)^```', text, re.M | re.S):
        kind, body = block.group(1), block.group(2)
        line = text.count('\n', 0, block.start()) + 1
        place = f'{where}:{line}'
        if kind == 'sh':
            for row in body.replace('\\\n', ' ').splitlines():
                command(place, row, own)
        elif kind == 'json' or kind == 'jsonl':
            for piece in body.splitlines() if kind == 'jsonl' else [body]:
                try:
                    json.loads(piece)
                except ValueError as problem:
                    wrong.append(f'{place}: {problem}')
        elif kind == 'vela':
            before = text[:block.start()].rstrip().rsplit('\n\n', 1)[-1]
            named = re.search(r'Save this as `([\w/]+\.vel)`', before)
            name = named.group(1) if named else f'example_{compiled}.vel'
            if not re.search(r'^fn main\(', body, re.M) and not name.startswith('packages/'):
                body += '\nfn main() {}\n'
            if name.startswith('tests/'):
                name = 'check_' + name[6:]
            out = os.path.join(stage, name)
            # An example must not replace a package or a film that is really there.
            if os.path.exists(os.path.join(root, name)) and name not in made:
                wrong.append(f'{place}: {name} exists already')
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out, 'w', encoding='utf-8') as f:
                f.write(body)
            made.append(name)
            compiled += 1
            if name.startswith('packages/'):
                # A package is read through a program that imports it.
                word = os.path.basename(name)[:-4]
                name = f'example_{compiled}_{word}.vel'
                with open(os.path.join(stage, name), 'w', encoding='utf-8') as f:
                    f.write(f'import {word}\n\nfn main() {{}}\n')
            check(place, name)
        elif kind not in ('text', ''):
            wrong.append(f'{place}: a block of {kind} is checked by nobody')

print(f'{len(pages)} pages, {len(shown)} films and {compiled} Vela examples')
if wrong:
    print('\n'.join(wrong))
    sys.exit(1)
