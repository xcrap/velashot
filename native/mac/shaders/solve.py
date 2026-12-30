"""Turns loops of the solvers in packages/ into Metal kernels.

The Vela packages are the reference. A loop over cells or particles becomes a
kernel with one thread for each pass, and every formula in it comes from the same
lines. LIBRARIES below names the loops, and so does LOOPS in solve_NAME_loops.py for a
library that has such a file. What needs another method on the GPU, such
as sums over all cells, sorting and the pressure solver, is written by hand in
solve_core.metal and solve_NAME_core.metal. The effect library also includes
solve_effect_lens_core.metal for the card lens.

    python3 native/mac/shaders/solve.py

writes solve_NAME.metal for each library, and translate.py calls it as well. Where
a package has code that cannot be translated, the file says so in its first line,
and that solver then stays on the CPU. `--check` writes nothing and fails if a
file is not what the packages give.

A kernel is found by its name, and so are its arguments. The comment in front of
each one lists them for native/mac/gpu_solve.m:

    // kernel pull: w=buffer axis=whole dt=real
"""
import os
import re
import sys

import translate
from translate import Translator, statements, walk


class Loop:
    """A loop of a package that becomes a kernel.

    source   'module.function'
    loop     which `for` of the function, counted from 0 in the order of the text
    deep     how many loops inside each other become one range of threads
    temps    local arrays that the caller gives as buffers, with `name=real` for doubles
    given    local numbers that another kernel left in a register, with their kind
    reduce   numbers that the loop adds up: 'sum', 'count', 'max', 'min' or 'any'
    pushes   for a local vector: the place of the pushed word, in Metal
    change   replacements in the Metal text, each of which must fit exactly once
    more     arguments for those replacements, as 'name=kind'
    drop     local numbers that the kernel has no use for: nothing sets them
    own      temps that every thread has for itself, as 'name=words'
    inside   replacements in functions that the loop calls: {'module.function': [...]}
    stop     end the loop body before it first sets this local. A later kernel does the rest
    whole    sizes for a full grid when the CPU only visits a smaller box in it
    layer    for a function that fills one layer: its arguments with the number of the
             layer and with the first word. The kernel then does many layers at once and
             takes their first number, the threads and words of each, and the first word
    """
    def __init__(self, source, loop=0, deep=1, temps='', given=None, reduce=None, pushes=None, change=(), more='', drop='', own='', inside=None, layer='', stop='', whole=''):
        self.module, self.function = source.split('.')
        self.loop, self.deep, self.temps = loop, deep, [n.split('=')[0] for n in temps.split()]
        self.real = {n.split('=')[0] for n in temps.split() if n.endswith('=real')}
        self.given, self.reduce, self.pushes = given or {}, reduce or {}, pushes or {}
        self.change, self.more, self.drop = change, more.split(), set(drop.split())
        self.own = dict(o.split('=') for o in own.split())
        self.temps += self.own
        self.inside = inside or {}
        self.layer = layer.split()
        self.stop, self.whole = stop, whole.split()
        if self.whole and len(self.whole) != deep:
            raise SystemExit(f'{source}: expected {deep} dimensions of the grid')


def name(n):
    return ('name', n, 0)


def whole(n):
    return ('num', str(n), 0)


def names_in(node):
    return {e[1] for e in walk(node) if e[0] == 'name'}


def assigned(stmts):
    """Names and local arrays that these statements change."""
    out = set()
    for s in statements(stmts):
        if s[0] == 'set':
            t = s[1]
            while t[0] in ('index', 'field', 'paren'):
                t = t[1]
            out.add(t[1])
        for e in walk([s]):
            if e[0] == 'call' and e[1][:2] == ('name', 'push'):
                out.add(e[2][0][1])
    return out


# Words of a plan of packages/particle that need 64 bits: the seed and times in nanoseconds.
LONG = {'SEED', 'START', 'BURST', 'RATE', 'LIFE', 'SHORTEN', 'STOPS', 'FIRST', 'ELAPSED'}


# Functions that must be inlined, because the GPU compiler gives some of their calls the
# arguments of another one. farcalls.py finds them and says why.
NEAR = {('river', 'sample'), ('river', 'channel'), ('liquidtension', 'gap')}


class Solve(Translator):
    def full(self, mod, n):
        return 'u64[]' if n == 'vector' else super().full(mod, n)

    def type_of(self, mod, env, e):
        if e[0] == 'call' and e[1][:2] == ('name', 'vector'):
            return 'u64[]'
        if e[0] == 'call' and self.enum(mod, e[1]):
            return 'u64'
        return super().type_of(mod, env, e)

    # A case of an enum is its number, so making one from a number changes nothing.
    def enum(self, mod, e):
        r = self.resolve(mod, e)
        return bool(r) and r[0] == 'enum'

    # A vector that a function fills is something of ours with solve_push and solve_clear.
    def call(self, key, env, e):
        if self.enum(key[0], e[1]):
            return f'({self.text(key, env, e[2][0])})'
        if e[1][:2] in (('name', 'push'), ('name', 'clear')) and not self.resolve(key[0], e[1]):
            return f'solve_{e[1][1]}({", ".join(self.text(key, env, a) for a in e[2])})'
        return super().call(key, env, e)

    # Every array here is plain words, but for the long numbers in the plan of sprites.
    # packages/gpusprite puts their upper halves behind the plan.
    def element(self, key, env, e):
        a, at = self.text(key, env, e[1], 11), self.text(key, env, e[2])
        if self.slot(key[0], e) is None:
            return f'{a}[{at}]'
        behind = self.module('particle')['consts']['EVERY_WORDS'][1]
        return f'word64({a}, {at}, {behind}u + {at})'

    def slot(self, mod, e):
        return 0 if mod == 'particle' and e[1][:2] == ('name', 'p') and names_in(e[2]) & LONG else None

    def apart(self):
        return {k for k in super().apart() - NEAR if not k[1].startswith('k_')}

    # ---- A loop as a function of its own ----

    def path(self, body, count):
        """The statements around loop number `count`: (block, place in it) from the outside in."""
        seen = [-1]

        def find(block):
            for at, s in enumerate(block):
                if s[0] == 'for':
                    seen[0] += 1
                    if seen[0] == count:
                        return [(block, at)]
                    inner = find(s[4])
                    if inner:
                        return [(block, at)] + inner
                elif s[0] == 'if':
                    inner = find(s[2]) or find(s[3] or [])
                    if inner:
                        return [(block, at)] + inner
                elif s[0] == 'while':
                    inner = find(s[2])
                    if inner:
                        return [(block, at)] + inner
            return None
        return find(body)

    def handed(self, stmts, mod):
        """Names that these statements hand to functions which change them."""
        out = set()
        for s in statements(stmts):
            for e in walk([s]):
                r = self.resolve(mod, e[1]) if e[0] == 'call' else None
                if r and r[0] == 'fn':
                    for p, a in zip(self.module(r[1])['fns'][r[2]]['params'], e[2]):
                        if p[2]:
                            out |= names_in(a)
        return out

    def changed(self, stmts, mod):
        return assigned(stmts) | self.handed(stmts, mod)

    def local(self, s, arrays, mod):
        """Whether a statement only changes local numbers and small arrays."""
        if s[0] == 'do':
            r = self.resolve(mod, s[1][1]) if s[1][0] == 'call' else None
            return bool(r) and r[0] == 'fn' and not self.handed([s], mod) & arrays
        if s[0] in ('return', 'break', 'continue', 'while'):
            return False
        if s[0] == 'set':
            t = s[1]
            while t[0] in ('index', 'field', 'paren'):
                t = t[1]
            if t[1] in arrays:
                return False
            for e in walk([s]):
                if e[0] == 'call' and e[1][:2] == ('name', 'push'):
                    return False
                r = self.resolve(mod, e[1]) if e[0] == 'call' else None
                if r and r[0] == 'fn':
                    for p, a in zip(self.module(r[1])['fns'][r[2]]['params'], e[2]):
                        if p[2] and names_in(a) & arrays:
                            return False
            return True
        if s[0] == 'if':
            return all(self.local(x, arrays, mod) for x in s[2] + (s[3] or []))
        if s[0] == 'for':
            return s[3] is not None and s[3][0] == 'num' and all(self.local(x, arrays, mod) for x in s[4])
        return False

    def make(self, kernel, spec):
        """Add the loop to its module as the function k_KERNEL. Returns its arguments."""
        where = f'{kernel} ({spec.module}.{spec.function})'
        f = self.module(spec.module)['fns'].get(spec.function)
        if not f:
            raise SystemExit(f'{where}: no such function')
        chain = self.path(f['body'], spec.loop)
        if not chain:
            raise SystemExit(f'{where}: no loop {spec.loop}')
        types = {p: self.full(spec.module, t) for p, t, _ in f['params']}
        arrays = {p for p, t in types.items() if t.endswith('[]')} | set(spec.temps)
        # What stands before the loop, without what has an effect outside.
        before, outer, lost, defined = [], [], set(), set()
        for block, at in chain:
            for s in block[:at]:
                plain = s[0] == 'set' and s[1][0] == 'name'
                if self.local(s, arrays, spec.module):
                    before.append(s)
                    if plain:
                        lost.discard(s[1][1])
                elif plain:
                    lost |= {s[1][1]} - arrays
                else:
                    lost |= self.changed([s], spec.module) & defined - arrays
                if plain:
                    defined.add(s[1][1])
            if block[at][0] == 'for' and (block, at) != chain[-1]:
                outer.append(block[at][1])
        loop = chain[-1][0][chain[-1][1]]
        # The loops that become the range of the threads.
        ranges, between, body = [], [], [loop]
        for d in range(spec.deep):
            inner = [s for s in body if s[0] == 'for']
            last = next((i for i, s in enumerate(body) if s[0] == 'for'), None)
            if last is None:
                raise SystemExit(f'{where}: no {spec.deep} loops inside each other')
            between += body[:last]
            after = body[last + 1:]
            if after:
                raise SystemExit(f'{where}: line {after[0][-1]}: a statement behind the inner loop')
            _, n, low, high, body, _ = body[last]
            if spec.whole:
                low, high = whole(0), name(spec.whole[d])
            ranges.append((n, low, high))
        fixed = {n for n, _, _ in ranges} | {s[1][1] for s in between if s[0] == 'set' and s[1][0] == 'name'}
        for n, low, high in ranges:
            if names_in(low) & fixed or names_in(high) & fixed:
                raise SystemExit(f'{where}: the range of {n} depends on another loop')
        head = []
        rest = name('at_')
        self_index = []
        for d in range(spec.deep - 1, -1, -1):
            n, low, high = ranges[d]
            zero = low[0] == 'num' and int(low[1], 0) == 0
            span = high if zero else ('bin', '-', ('paren', high, 0), ('paren', low, 0), 0)
            value = rest if d == 0 else ('bin', '%', rest, ('paren', span, 0), 0)
            if not zero:
                value = ('bin', '+', ('paren', low, 0), ('paren', value, 0), 0)
            self_index.append(('set', name(n), value, 0))
            if d:
                self_index.append(('set', name('at_'), ('bin', '/', name('at_'), ('paren', span, 0), 0), 0))
        def cut(stmts):
            out = []
            for s in stmts:
                if s[0] == 'set' and s[1][0] == 'name' and s[1][1] in spec.drop:
                    continue
                if s[0] == 'if':
                    s = ('if', s[1], cut(s[2]), cut(s[3]) if s[3] else s[3], s[4])
                    if not s[2] and not s[3]:
                        continue
                out.append(s)
            return out
        body = cut(body)
        # A number that goes up by a fixed number of words at the end of each pass follows from the index.
        inner = list(body)
        known = {s[1][1] for s in before if s[0] == 'set' and s[1][0] == 'name'}
        while inner and inner[-1][0] == 'set' and inner[-1][1][0] == 'name' and inner[-1][1][1] in known and inner[-1][1][1] not in spec.reduce:
            n, v = inner[-1][1][1], inner[-1][2]
            if v[:2] != ('bin', '+') or v[2][:2] != ('name', n):
                break
            stride = v[3]
            if not (stride[0] == 'num' and stride[1].isdigit() or
                    stride[0] == 'name' and stride[1] in self.module(spec.module)['consts']):
                break
            if any(low[:2] != ('num', '0') for _, low, _ in ranges):
                raise SystemExit(f'{where}: {n} counts passes that do not start at 0')
            offset = name('index_')
            if stride[1] != '1':
                offset = ('bin', '*', offset, stride, 0)
            head.append(('set', name(n), ('bin', '+', name(n), offset, 0), 0))
            inner.pop()
        if spec.stop:
            at = next((i for i, s in enumerate(inner) if s[0] == 'set' and s[1][:2] == ('name', spec.stop)), None)
            if at is None:
                raise SystemExit(f'{where}: the loop does not set {spec.stop}')
            inner = inner[:at]
        if any(s[0] == 'return' for s in statements(inner)):
            raise SystemExit(f'{where}: the loop returns from the function')
        # Everything else that the body changes outside itself must be known here.
        loose = set()
        for s in statements(inner):
            if s[0] == 'set' and s[1][0] == 'name' and s[1][1] in known | lost and s[1][1] not in spec.reduce:
                loose.add(s[1][1])
        if loose:
            raise SystemExit(f'{where}: the loop changes {", ".join(sorted(loose))} from outside')
        # Vectors that the loop fills take their words at a known place.
        def filled(stmts):
            out = []
            for s in stmts:
                if s[0] == 'do' and s[1][0] == 'call' and s[1][1][:2] == ('name', 'push') and s[1][2][0][1] in spec.pushes:
                    t = s[1][2][0]
                    out.append(('set', ('index', t, name(f'push_{t[1]}'), 0), s[1][2][1], s[2]))
                elif s[0] == 'if':
                    out.append(('if', s[1], filled(s[2]), filled(s[3]) if s[3] else s[3], s[4]))
                else:
                    out.append(s)
            return out
        inner = filled(inner)
        # Only what the body needs, from the last statement back.
        keep, need = [], names_in(inner) | names_in(between) | names_in(self_index) | set(spec.reduce) | {n for s in head for n in names_in([s])}
        for s in reversed(before):
            if s[0] == 'set' and s[1][0] == 'name' and s[1][1] in arrays:
                continue
            if self.changed([s], spec.module) & need and not self.changed([s], spec.module) <= set(spec.given):
                keep.insert(0, s)
                need |= names_in([s])
        missing = (lost & need) - set(spec.given) - set(spec.reduce)
        if missing:
            raise SystemExit(f'{where}: {", ".join(sorted(missing))} comes from another loop')
        # The numbers that the loop adds up start from nothing in each thread.
        fresh = {}
        for n, kind in spec.reduce.items():
            starts = [s for s in before if s[0] == 'set' and s[1][:2] == ('name', n)]
            if not starts:
                raise SystemExit(f'{where}: {n} has no first value')
            keep = [s for s in keep if s not in starts]
            fresh[n] = starts[0][2]
        end = []
        for lane, (n, kind) in enumerate(spec.reduce.items()):
            spot = ('index', name('sums_'), ('bin', '+', ('bin', '*', whole(lane), name('total_'), 0), name('index_'), 0), 0)
            if kind == 'any':
                end.append(('if', name(n), [('set', spot, whole(1), 0)], [('set', spot, whole(0), 0)], 0))
            elif kind == 'count':
                end.append(('set', spot, name(n), 0))
            else:
                end.append(('set', spot, ('call', name('floatBits'), [name(n)], 0), 0))
        start = [('set', name(n), v, 0) for n, v in fresh.items()]
        inside = self_index + between + inner
        if any(s[0] == 'continue' for s in statements(inner)):
            inside = self_index + between + [('for', 'once_', whole(0), whole(1), inner, 0)]
        text = keep + [('set', name('at_'), name('index_'), 0)] + head + start + inside + end
        used = names_in(text)
        params = [(p, t, m) for p, t, m in f['params'] if p in used and types[p].endswith('[]') and p not in spec.temps]
        params += [(t, 'f64[]' if t in spec.real else 'u64[]', True) for t in spec.temps]
        if spec.reduce:
            params.append(('sums_', 'u64[]', True))
        given = [(n, {'real': 'f64', 'whole': 'u64'}[k], False) for n, k in spec.given.items()]
        params += [(p, t, m) for p, t, m in f['params'] if p in used and not types[p].endswith('[]')]
        params += [(n, 'u64', False) for n in outer if n in used] + given
        params += [(f'push_{n}', 'u64', False) for n in spec.pushes]
        params += [(m.split('=')[0], {'real': 'f64', 'whole': 'u64'}[m.split('=')[1]], False) for m in spec.more]
        params += [('index_', 'u64', False)] + ([('total_', 'u64', False)] if spec.reduce else [])
        self.module(spec.module)['fns'][f'k_{kernel}'] = {'params': params, 'ret': None, 'body': text, 'line': 0}
        listed = []
        for p, t, _ in params:
            if p in ('index_', 'total_') or p.startswith('push_') or p in spec.own:
                continue
            full = self.full(spec.module, t)
            kind = 'floats' if full == 'f64[]' else 'buffer' if full.endswith('[]') else 'real' if t == 'f64' else 'flag' if t == 'bool' else 'vector' if full == 'vec.V3' else 'whole'
            listed.append((p, ('held-' if p in spec.given else '') + kind))
        return listed, [p for p, _, _ in params]


def wrapper(kernel, call, listed, order, extra, own={}, layer=()):
    """The kernel around a function. `order` names its parameters."""
    binds, args, buffers, words = [], {}, 0, 0
    if layer:
        listed = [x for x in listed if x[0] not in layer] + [(n, 'whole') for n in ('first', 'per', 'size', 'base')]
    for p, kind in listed:
        if kind in ('buffer', 'floats'):
            binds.append(f'device uint *buffer{buffers} [[buffer({buffers})]]')
            args[p] = f'buffer{buffers}' if kind == 'buffer' else f'(device float *)buffer{buffers}'
            buffers += 1
            continue
        if kind == 'vector':
            args[p] = f'float3({", ".join(f"real_of(words_[{words + k}])" for k in range(3))})'
            words += 3
            continue
        w = f'words_[{words}]'
        words += 1
        if kind.startswith('held-'):
            w = f'held_[{w}]'
        args[p] = f'real_of({w})' if kind.endswith('real') else f'{w} != 0u' if kind.endswith('flag') else w
    args |= {'index_': 'index_', 'total_': 'total_', 'held_': 'held_', **extra, **{n: f'own_{n}' for n in own}}
    if layer:
        at = f'({args["first"]} + index_ / {args["per"]})'
        args |= {'index_': f'index_ % {args["per"]}', layer[0]: at, layer[1]: f'{args["base"]} + {at} * {args["size"]}'}
    # gpu_solve.m reads this signature into MOST_ARGS names of NAME bytes.
    signature = ' '.join(f'{p}X=real {p}Y=real {p}Z=real' if k == 'vector' else f'{p}={"buffer" if k == "floats" else k}' for p, k in listed)
    names = [arg.split('=')[0] for arg in signature.split()]
    if len(names) > 32 or any(len(n) >= 24 for n in names) or len(set(names)) != len(names):
        raise SystemExit(f'{kernel}: arguments do not fit gpu_solve.m: {signature}')
    out = [f'// kernel {kernel}: {signature}'.rstrip()]
    top = binds + ['constant uint *words_ [[buffer(29)]]', 'device uint *held_ [[buffer(30)]]', 'uint index_ [[thread_position_in_grid]]', 'uint total_ [[threads_per_grid]]']
    out.append(f'kernel void {kernel}({", ".join(top)}) {{')
    out.append('    if (words_[63] && held_[words_[63] - 1u]) return;')
    out += [f'    uint own_{n}[{size}];' for n, size in own.items()]
    out.append(f'    {call}({", ".join(args[p] for p in order)});')
    out.append('}')
    return '\n'.join(out)


HAND = re.compile(r'^// @kernel (\w+):(.*)\n((?:template <.*>\n)?)static void (\w+)\(([^{]*)\) \{', re.M)


def hand_sources(here, library):
    """Keep the order of the hand-written parts the same in the shader and its stamp."""
    core = f'{here}/solve_{library}_core.metal'
    if library == 'effect':
        return [core, f'{here}/solve_effect_lens_core.metal']
    return [core] if os.path.exists(core) else []


def build(library, loops, root, here):
    core = open(f'{here}/solve_core.metal').read()
    hand = '\n'.join(open(p).read() for p in hand_sources(here, library))
    t = Solve(root, translate.natives(core + '\n' + hand))
    made, roots = {}, []
    for kernel, spec in loops.items():
        made[kernel] = t.make(kernel, spec)
        roots.append((spec.module, f'k_{kernel}'))
    asked = set()
    for mod, n in sorted(set(re.findall(r'\b([a-z]+\d*)_(\w+)', re.sub('//.*', '', core + hand)))):
        try:
            m = t.module(mod)
        except FileNotFoundError:
            continue
        if f'{mod}_{n}' not in t.native:
            if n in m['consts']:
                asked.add((mod, n))
            if n in m['fns']:
                roots.append((mod, n))
    consts, structs, fns = t.write(roots, asked)
    # Of a sprite's number the kernel keeps 32 bits, and packages/gpusprite writes all of it.
    known = [n for n in t.notes if n.startswith('particle.sample ')][:1]
    if t.notes != known:
        raise SystemExit('; '.join(t.notes))
    texts = dict(zip(t.order, fns))
    kernels = []
    for kernel, spec in loops.items():
        key = (spec.module, f'k_{kernel}')
        for where, changes in [(key, spec.change)] + [(tuple(n.split('.')), c) for n, c in spec.inside.items()]:
            for old, new in changes:
                if texts[where].count(old) != 1:
                    raise SystemExit(f'{kernel}: {old!r} is there {texts[where].count(old)} times')
                texts[where] = texts[where].replace(old, new)
        listed, order = made[kernel]
        # A replacement can leave a buffer without use.
        head, body = texts[key].split('{', 1)
        for p, kind in listed[:]:
            if kind == 'buffer' and not re.search(rf'\b{p}\b', body):
                kinds = re.search(rf'(\w+) {p}\b', head)[1]
                head = re.sub(rf',? ?\b{kinds} {p}\b', '', head, count=1).replace('(, ', '(')
                head = re.sub(rf'(, )?typename {kinds}\b', '', head, count=1).replace('<, ', '<')
                listed.remove((p, kind))
                order.remove(p)
        texts[key] = head + '{' + body
        extra = {f'push_{n}': p for n, p in spec.pushes.items()}
        kernels.append(wrapper(kernel, f'{spec.module}_k_{kernel}', listed, order, extra, spec.own, spec.layer))
    # The kernels written by hand get the same wrapper.
    names = set(loops)
    for m in HAND.finditer(core + '\n' + hand):
        kernel, args, fn = m[1], m[2].split(), m[4]
        if kernel in names:
            raise SystemExit(f'{library}: duplicate kernel {kernel}')
        names.add(kernel)
        order = [p.strip().split(' ')[-1].lstrip('*&') for p in m[5].split(',')]
        kernels.append(wrapper(kernel, fn, [tuple(a.split('=')) for a in args], order, {}))
    first, last = hand.split(translate.MARK) if translate.MARK in hand else ('', hand)
    body = [core, '\n'.join(consts), first, '\n\n'.join(structs), '\n\n'.join(texts[k] for k in t.order), last, '\n\n'.join(kernels)]
    print(f'solve_{library}.metal: {len(kernels)} kernels, {len(loops)} of them from the packages')
    return sorted(t.modules), '\n\n'.join(b.strip('\n') for b in body if b.strip()) + '\n'


def sources(here, library):
    out = [__file__, translate.__file__, f'{here}/solve_core.metal', *hand_sources(here, library), f'{here}/solve_{library}_loops.py']
    return [p for p in out if os.path.exists(p)]


def separate(here):
    """The libraries that list their loops in a file of their own, solve_NAME_loops.py."""
    out = {}
    for file in sorted(os.listdir(here)):
        m = re.fullmatch(r'solve_(\w+)_loops\.py', file)
        if m:
            space = {'Loop': Loop}
            exec(compile(open(f'{here}/{file}').read(), file, 'exec'), space)
            out[m[1]] = space['LOOPS']
    return out


def main(check=False):
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.join(here, '..', '..', '..', 'packages')
    bad = 0
    # Some tests have the shaders without the packages.
    if not os.path.isdir(root):
        return 0
    for library, loops in {**LIBRARIES, **separate(here)}.items():
        needs = {s.module for s in loops.values()}
        if not all(os.path.exists(f'{root}/{m}/{m}.vel') for m in needs):
            continue
        out = f'{here}/solve_{library}.metal'
        old = open(out).read() if os.path.exists(out) else ''
        line = re.search(r'^// from (\w+): (.*)$', old[:20000], re.M)
        stale = old.startswith('// stale: ')

        def stamp(names):
            return translate.stamp(root, here, names, sources(here, library))
        if line and line[1] == stamp(line[2].split()) and not (stale and check):
            continue
        if check:
            print(f'solve_{library}.metal is older than the packages: run python3 native/mac/shaders/solve.py')
            bad = 1
            continue
        try:
            names, text = build(library, loops, root, here)
            parts = ', '.join(os.path.basename(p) for p in hand_sources(here, library))
            text = f'// Made by solve.py from solve_core.metal, {parts} and the\n// packages below. Do not edit: change those and run it again.\n// from {stamp(names)}: {" ".join(names)}\n{text}'
        except (SystemExit, Exception) as e:
            if '--trace' in sys.argv:
                raise
            why = ' '.join(str(e).split()) or type(e).__name__
            print(f'native/mac/shaders/solve.py: {library}: {why}', file=sys.stderr)
            text = f'// stale: {why}\n' + re.sub(r'^// stale: .*\n', '', old)
            if line:
                text = text.replace(line[0], f'// from {stamp(line[2].split())}: {line[2]}', 1)
        if text != old:
            translate.replace(root, out, text)
    return bad


# ---- The loops ----

LIBRARIES = {
    'liquid': {
        # liquidsolid
        'solidNodes': Loop('liquidsolid.update', 2, 3),
        'solidCells': Loop('liquidsolid.update', 5, 3),
        'solidFaces': Loop('liquidsolid.update', 9, 3),
        # liquidgrid
        'advect': Loop('liquidgrid.advect', 0, 3, 'out'),
        'average': Loop('liquidgrid.average', 0, change=[('carried.len', 'carries')], more='carries=whole'),
        'below': Loop('liquidgrid.below', 1, 3),
        'levelCarried': Loop('liquidgrid.surface', 7),
        'soak': Loop('liquidgrid.soak', 1, 3, 'before'),
        'distanceEdge': Loop('liquidgrid.distances', 0, 3, 'frozen d'),
        'distanceEnd': Loop('liquidgrid.distances', 7, 1, 'd'),
        'remember': Loop('liquidgrid.remember', 1),
        'pull': Loop('liquidgrid.pull', 2, 3),
        'reachFind': Loop('liquidgrid.reach', 1, 3, 'todo', pushes={'todo': '0u'}, change=[
            ('uint near = 0u;', 'uint near = todo[c] = 0u;'), ('todo[push_todo] = c;', 'todo[c] = 1u;'),
            ('todo[push_todo] = word_of(', 'todo[sx * sy * sz + c] = word_of(')]),
        'extendChange': Loop('liquidgrid.extend', 1, 1, 'change', pushes={'change': 'index_'}),
        'extendKeep': Loop('liquidgrid.extend', 3, 1, 'change'),
        'extendSolid': Loop('liquidgrid.extend', 4),
        # A particle stays in its own place. `kept` then says whether it is still there.
        'carry': Loop('liquidgrid.carry', 0, reduce={'kept': 'count'}, change=[('uint into = liquid_word(w, kept);', 'uint into = at;')]),
        # liquidtension
        'adhereField': Loop('liquidtension.adhere', 0, 3, 'push3'),
        'adhereFaces': Loop('liquidtension.adhere', 5, 3, 'push3'),
        'tensionDry': Loop('liquidtension.smooth', 1, 3, 's'),
        'tensionSmooth': Loop('liquidtension.smooth', 6, 3, 's t'),
        'tensionNormals': Loop('liquidtension.normals', 0, 3, 'out'),
        'tensionCurve': Loop('liquidtension.curvatureOf', 0, 3, 'out'),
        # liquidviscosity
        'wetShare': Loop('liquidviscosity.apply', 0, 1, 'fill', reduce={'wet': 'any'}),
        'viscosityEven': Loop('liquidviscosity.cellViscosity', 0, 1, 'out'),
        'viscosityCells': Loop('liquidviscosity.cellViscosity', 1, 3, 'out'),
        'faceKinds': Loop('liquidviscosity.classify', 1, 3, 'out', more='base=whole', change=[
            ('liquidsystem_add(sys, ', 'liquid_unknown(sys, base + f, ')]),
        'cellSprings': Loop('liquidviscosity.apply', 2, 3, 'fill mu u v s sys pairs', change=[
            (f'liquidsystem_pair(sys, pairs, {n}[', f'liquidsystem_pair(sys, pairs + SPRING * (3u * index_ + {a}u), {n}[') for a, n in enumerate('uvs')]),
        'edgeSprings': Loop('liquidviscosity.shear', 0, 3, 'springs', more='from=whole', change=[
            ('liquidsystem_quad(sys, quads, ', 'liquidsystem_quad(sys, springs + SPRING * (from + index_), '),
            ('liquidsystem_pair(sys, pairs, ', 'liquidsystem_pair(sys, springs + SPRING * (from + index_), '),
            ('liquidsystem_pin(sys, first[2u * (fs + row * p[liquidviscosity_firstB] + a * p[liquidviscosity_firstA])], 0.0f, ',
             'liquid_wall(springs + SPRING * (from + index_), b == nb ? 1u : 0u, first[2u * (fs + row * p[liquidviscosity_firstB] + a * p[liquidviscosity_firstA])], '),
            ('liquidsystem_pin(sys, second[2u * (gs + b * p[liquidviscosity_secondB] + row * p[liquidviscosity_secondA])], 0.0f, ',
             'liquid_wall(springs + SPRING * (from + index_), a == na ? 3u : 2u, second[2u * (gs + b * p[liquidviscosity_secondB] + row * p[liquidviscosity_secondA])], ')]),
        'faceSpeeds': Loop('liquidviscosity.writeFaces', 0),
        'linkFaces': Loop('liquidtension.applyAxis', 1, 3, 'codes spike norm sys', change=[
            ('liquidsystem_add(sys, ', 'liquid_unknown(sys, f, ')]),
        'linkSprings': Loop('liquidtension.applyAxis', 4, 3, 'codes spike norm sys pairs', change=[
            (f'liquidtension_link(sys, pairs, codes, spike, norm, f, f + {n}, ', f'liquidtension_link(sys, pairs + SPRING * (3u * index_ + {a}u), codes, spike, norm, f, f + {n}, ') for a, n in enumerate(['1u', 'sx', 'sx * sy'])]),
        'linkSpeeds': Loop('liquidtension.applyAxis', 7, 1, 'codes sys'),
        # liquidpressure
        'curveSmooth': Loop('liquidpressure.curvature', 2, 3, 's t'),
        'curve': Loop('liquidpressure.curvature', 6, 3, 's out'),
        'pressureSystem': Loop('liquidpressure.project', 1, 3, 'a kappa', reduce={'openAir': 'any', 'total': 'count', 'sum': 'sum'}, drop='first'),
        'pressureMean': Loop('liquidpressure.project', 7, 1, 'a', given={'mean': 'real'}),
        'pressureWrite': Loop('liquidpressure.project', 8, 1, 'a'),
        'pressurePush': Loop('liquidpressure.push3', 1, 3),
        'divergence': Loop('liquidpressure.project', 10, 3, 'a', reduce={'worst': 'max'}),
        # liquidsheet and liquidsolver
        'bridgePairs': Loop('liquidsheet.bridge', 0, 1, 'counts pairs', more='fill=whole', change=[
            ('n + fresh.len / liquid_particleWords < room && ', ''), ('own < 2u && n + fresh.len / liquid_particleWords < room', 'true'),
            ('liquidsheet_bridgePair(w, list, fresh, q, ', 'liquid_bridge(w, list, counts, pairs, fill, q, '), ('0.42f * split))', '0.42f * split, own))')]),
        'seedsWanted': Loop('liquidsheet.maintain', 1, 3, 'counts', reduce={'added': 'count'}),
        'measure': Loop('liquidsolver.measure', 0, reduce={'wet': 'count', 'sum': 'sum'}),
        'fastest': Loop('liquidsolver.fastest', 0, reduce={'top': 'max'}),
    },
    'surface': {
        # The neighbors of a particle are too many to keep, so the second loop finds them again.
        'ellipsoids': Loop('fluidsurface.prepare', 2, 1, 'near h kernels', own='list=1 a=9 v=9', reduce={'far': 'max'}, inside={'fluidsurface.kernel': [
            ('near.len / 4u - 1u', 'near[0] - 1u'),
            ('for (uint n = 0u, n_end = others + 1u; n < n_end; n++) {\n            float w = real_of(near[n * 4u + 3u]) / sum;',
             '''for (uint t = 0u; t < 27u; t++) for (uint one = fluid_first(h, x + int(t % 3u), y + int(t / 3u % 3u), z + int(t / 9u)); one != 0u; one = fluid_after(h, one, x + int(t % 3u), y + int(t / 3u % 3u), z + int(t / 9u))) {
            float3 d = vec_sub(fluid_position(c, one - 1u), p);
            float d2 = vec_dot(d, d);
            if (!(d2 < far * far)) continue;
            float q = sqrt(d2) / far;
            float w = (1.0f - q * q * q) / sum;'''),
            ('real_of(near[n * 4u])', 'd.x'), ('real_of(near[n * 4u + 1u])', 'd.y'), ('real_of(near[n * 4u + 2u])', 'd.z')]}),
        'balls': Loop('fluidsurface.prepare', 3, 1, 'near kernels'),
        'speeds': Loop('fluidsurface.prepare', 12, 1, 'near s'),
        'splat': Loop('fluidsurface.prepare', 16, 1, 's', inside={'fluidsurface.splat': [
            ('s[to] = word_of(real_of(s[to]) + weight * w)', 'coat_add(s, to, weight * w)'),
            ('s[to] = word_of(real_of(s[to]) + w)', 'coat_add(s, to, w)'),
            ('s[to + 1u] = word_of(real_of(s[to + 1u]) - w * rx)', 'coat_add(s, to + 1u, -w * rx)'),
            ('s[to + 2u] = word_of(real_of(s[to + 2u]) - w * ry)', 'coat_add(s, to + 2u, -w * ry)'),
            ('s[to + 3u] = word_of(real_of(s[to + 3u]) - w * rz)', 'coat_add(s, to + 3u, -w * rz)'),
            ('s[to + 4u] = word_of(real_of(s[to + 4u]) + w * r)', 'coat_add(s, to + 4u, w * r)')]}),
        'laplacian': Loop('fluidsurface.laplacian', 0, change=[('ring[k]', 'ring[k + listAt]')], more='listAt=whole'),
        'finish': Loop('fluidsurface.finish', 0, 1, 'out', own='sums=40'),
    },
    'burst': {
        # tracesmokebrick
        'link': Loop('tracesmokebrick.link', 3, 3, change=[
            ('uint near = ', 's = index_ / m;\n    uint near = '), ('uint at_ = index_;', 'uint at_ = index_ % m;'),
            ('b > tracesmokebrick_NONE', 'b >= burst_none'), ('b - tracesmokebrick_NONE - 1u', 'b - burst_none')]),
        'residual': Loop('tracesmokebrick.solve', 2),
        'product': Loop('tracesmokebrick.solve', 5, reduce={'sum': 'sum'}),
        'prolong': Loop('tracesmokebrick.cycle', 6, 2),
        # tracesmokeburst
        'rush': Loop('tracesmokeburst.rush', 0, reduce={'most': 'max'}),
        'feed': Loop('tracesmokeburst.feed', 0),
        'note': Loop('tracesmokeburst.note', 1, change=[
            ('uint spare = a[tracesmokebrick_EXTRA] + tracesmokespray_OUTSIDE;', 'uint outside_[8] = {};\n    uint spare = burst_outside;'),
            ('a[spare + q] = value;', 'outside_[q] = value;'),
            ('cross(a, speed, rate, inside,', 'cross(Beside{a, outside_}, speed, rate, inside,'),
            ('cross(a, speed, rate, spare,', 'cross(Beside{a, outside_}, speed, rate, spare,')]),
        'transport': Loop('tracesmokeburst.transport', 0, 2, reduce={'water': 'sum', 'heat': 'sum'}, change=[
            ('uint spare = e + tracesmokespray_AIR;', 'uint outside_[8] = {};\n    uint spare = e + tracesmokespray_AIR;'),
            ('spare = e + tracesmokespray_OUTSIDE;', 'spare = burst_outside;'),
            ('tracesmokeburst_edge(v, c,', 'tracesmokeburst_edge(outside_, c,'),
            ('cross(v, real_of(', 'cross(Beside{v, outside_}, real_of('),
            ('cross(v, tracesmokeburst_positive(', 'cross(Beside{v, outside_}, tracesmokeburst_positive(')]),
        'momentum': Loop('tracesmokeburst.momentum', 0, 2),
        'feedIn': Loop('tracesmokeburst.feedIn', 0, 2, reduce={'water': 'sum', 'heat': 'sum'}, change=[
            ('t.volume - 1.0f', 't.volume - real_of(k[burst_rest])')]),
        'curls': Loop('tracesmokeburst.vortices', 0),
        'vortices': Loop('tracesmokeburst.vortices', 1),
        'force': Loop('tracesmokeburst.force', 0),
        'gather': Loop('tracesmokeburst.gather', 0, 2),
        'projectFaces': Loop('tracesmokeburst.project', 0),
        'projectSpeeds': Loop('tracesmokeburst.project', 3),
    },
    'fire': {
        # pyrofire. `taps` holds the streams of all ticks, one after the other.
        'predict': Loop('pyrofire.predict', 0, 3),
        'react': Loop('pyrofire.react', 2, 3, 'taps', more='tapsAt=whole', change=[
            ('taps[0u] > 0u', 'taps[tapsAt] > 0u'), ('pyrofire_streams(f, taps,', 'pyrofire_streams(f, taps + tapsAt,')]),
        'divergence': Loop('pyrofire.divergence', 0, 3),
        'relax': Loop('pyrofire.relax', 0, 3),
        'project': Loop('pyrofire.project', 0, 3),
        # pyroair
        'trace': Loop('pyroair.trace', 0, 3),
        'carryOut': Loop('pyroair.carry', 0, 3),
        'carryBack': Loop('pyroair.carry', 5, 3, own='s=12 o=4 e=4'),
        'mirror': Loop('pyroair.mirror', 0, 3),
        'stir': Loop('pyroair.stir', 0, 3),
        # A thread for each column of cells.
        'settle': Loop('pyroair.settle', 0, 2, own='line=512'),
        'places': Loop('pyroair.shove', 0, 1, 'now'),
        'shove': Loop('pyroair.shove', 1, 1, 'now'),
        'coarsen': Loop('pyroair.coarsen', 2),
        'sides': Loop('pyroair.pressure', 0, 3),
        'smooth': Loop('pyroair.smooth', 0, 3),
        'restrict': Loop('pyroair.restrict', 0, 3),
        'prolong': Loop('pyroair.prolong', 0, 3),
        'ends': Loop('pyroair.pressure', 4, 3),
        'collect': Loop('pyroair.collect', 0, 3),
        # The detail and the light.
        'flame': Loop('pyroflame.refineOn', 0, 3, 'g'),
        'scatter': Loop('pyroflame.scatterOn', 1, 1, 'g keys fires', change=[('fires.len / pyroflame_ROW', 'keys[9u]')]),
        'smoke': Loop('pyroflare.layer', 0, 2),
        'droplets': Loop('pyroflare.wetLayer', 0, 2),
    },
    'sprite': {
        'every': Loop('particle.every'),
    },
    'river': {
        # The planes of a chart, a row for each layer.
        'ground': Loop('riverrock.row', 0, own='c=14', layer='y to'),
        'stones': Loop('riverstone.coverRow', 0, own='s=24', layer='y to'),
        'light': Loop('riverlight.lightRow', 0, own='c=14', layer='y to'),
        'bounce': Loop('riverlight.bounceRow', 0, layer='y to', own='c=1'),
        # The recordings. Their words have 64 bits, and solve_river_core.metal reads them.
        'still': Loop('riverflood.fixed', 0, 2, temps='out'),
        'flood': Loop('riverflood.step', 0, 2),
        'rapids': Loop('riverrapids.step', 0, 2),
        'picture': Loop('riverview.row', 0, own='s=24', layer='y to', inside={
            'riverflood.observe': [
                ('uint c = a[w];', 'uint2 c = river_packed(a, w);'), ('(c != 0u)', 'any(c != 0u)'),
                ('(real_of((c & 0x7fffu) << 42u) * real_of(0x7EF0000000000000ul))', 'river_ofHalf(c.x & 0x7fffu)'),
                ('river_ofHalf((c >> 16u) & 0xffffu)', 'river_ofHalf(c.x >> 16u)'),
                ('river_ofHalf((c >> 32u) & 0xffffu)', 'river_ofHalf(c.y & 0xffffu)'), ('river_ofHalf(c >> 48u)', 'river_ofHalf(c.y >> 16u)')],
            'riverrapids.layer': [('uint w = a[at] >> shift;', 'uint w = river_packed(a, at)[k % 2u];')]}),
    },
    'steam': {
        # Light in dense smoke: cones, then orders.
        'direct': Loop('tracesmokecone.direct', 0, layer='iz to'),
        'cascade': Loop('tracesmokecone.cascade', 1, change=[('extra.len', 'many')], more='many=whole', layer='iz to'),
        'orderFirst': Loop('tracesmokeorder.first', 0, change=[('blocked.len', 'many')], more='many=whole', layer='iz to'),
        'orderGather': Loop('tracesmokeorder.gather', 0, layer='iz to'),
        'orderSky': Loop('tracesmokeorder.sky', 0, layer='iz to'),
        # Light in coupled steam.
        'first': Loop('tracesmokesolve.first', 0, layer='iz to'),
        'gather': Loop('tracesmokesolve.gather', 0, layer='iz to'),
        'packet': Loop('tracesmokesolve.batch', 1, inside={'tracesmokesolve.born': [('1.0f - 1e-12f', '0.99999994f')]}),
        'collect': Loop('tracesmokesolve.collect', 0),
        'spreadStart': Loop('tracesmokesolve.diffuse', 0, temps='tag dark=real far=real rhs=real phi=real'),
        'spreadCoarsen': Loop('tracesmokesolve.coarsen', 1),
        'spreadSmooth': Loop('tracesmokesolve.smooth', 1),
        'spreadProlong': Loop('tracesmokesolve.prolong', 0),
        'pack': Loop('tracesmokesolve.packOn', 0),
        'given': Loop('tracesmokesolve.givenOn', 0, temps='out'),
    },
}

if __name__ == '__main__':
    sys.exit(main('--check' in sys.argv))
