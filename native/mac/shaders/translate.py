"""Turns the path tracer of packages/tracewide into Metal source.

The CPU packages are the reference, so the shader is their translation: every
formula, branch and random number comes from the same lines. Only what single
precision or Metal's ray tracing needs another way is written by hand, in
wide_core.metal. Run this again after a change in one of the packages:

    python3 native/mac/shaders/translate.py

It writes wide.metal beside this file and does nothing while that is up to date.
Where a package does something that this cannot translate, wide.metal says so in
its first line, and the GPU then leaves such scenes to the CPU. `--check` writes
nothing and fails if wide.metal is not what the packages give.
"""
import hashlib
import os
import re
import sys
import tempfile

TOKEN = re.compile(r'''
    (?P<space>[ \t]+|//[^\n]*)|(?P<line>\n)|
    (?P<num>0x[0-9A-Fa-f_]+|\d[\d_]*\.\d+(?:[eE][-+]?\d+)?|\d[\d_]*[eE][-+]?\d+|\d[\d_]*)|
    (?P<name>[A-Za-z_]\w*)|(?P<char>'(?:\\.|[^'])')|(?P<str>"(?:\\.|[^"])*")|
    (?P<op>\.\.|->|==|!=|<=|>=|&&|\|\||<<|>>|[-+*/%<>=!&|^~()\[\]{},.:?])
''', re.X)
LEVEL = {'||': 1, '&&': 2, '==': 3, '!=': 3, '<': 3, '<=': 3, '>': 3, '>=': 3, '|': 4, '^': 5, '&': 6,
         '<<': 7, '>>': 7, '+': 8, '-': 8, '*': 9, '/': 9, '%': 9}


def tokens(text, path):
    out, at, line, depth = [], 0, 1, 0
    while at < len(text):
        m = TOKEN.match(text, at)
        if not m:
            raise SystemExit(f'{path}:{line}: cannot read {text[at:at + 20]!r}')
        kind, word = m.lastgroup, m.group()
        at = m.end()
        if kind == 'line':
            line += 1
            if depth == 0 and out and out[-1][0] != 'line':
                out.append(('line', '\n', line))
        elif kind != 'space':
            if word in '([' and kind == 'op':
                depth += 1
            if word in ')]' and kind == 'op':
                depth -= 1
            out.append((kind, word, line))
    out.append(('end', '', line))
    return out


class Parser:
    def __init__(self, text, path):
        self.t, self.i, self.path = tokens(text, path), 0, path

    def peek(self, k=0):
        return self.t[min(self.i + k, len(self.t) - 1)]

    def at(self, word):
        return self.peek()[1] == word and self.peek()[0] in ('op', 'name')

    def take(self, word=None):
        t = self.peek()
        if word is not None and t[1] != word:
            raise SystemExit(f'{self.path}:{t[2]}: expected {word!r}, found {t[1]!r}')
        self.i += 1
        return t[1]

    def lines(self):
        while self.peek()[0] == 'line':
            self.i += 1

    def file(self):
        m = {'imports': [], 'consts': {}, 'structs': {}, 'enums': {}, 'fns': {}}
        self.lines()
        while self.peek()[0] != 'end':
            word = self.take()
            if word == 'import':
                m['imports'].append(self.take())
            elif word == 'const':
                name = self.take()
                self.take('=')
                m['consts'][name] = self.expr()
            elif word == 'struct':
                name, fields = self.take(), []
                self.take('{')
                self.lines()
                while not self.at('}'):
                    field = self.take()
                    self.take(':')
                    fields.append((field, self.type()))
                    if self.at(','):
                        self.take()
                    self.lines()
                self.take('}')
                m['structs'][name] = fields
            elif word == 'enum':
                name, cases = self.take(), []
                self.take('{')
                self.lines()
                while not self.at('}'):
                    cases.append(self.take())
                    if self.at(','):
                        self.take()
                    self.lines()
                self.take('}')
                m['enums'][name] = cases
            elif word in ('fn', 'extern'):
                outside = word == 'extern'
                if outside:
                    self.take('fn')
                line = self.peek()[2]
                name, params, ret = self.take(), [], None
                self.take('(')
                while not self.at(')'):
                    mut = self.at('mut')
                    if mut:
                        self.take()
                    p = self.take()
                    self.take(':')
                    params.append((p, self.type(), mut))
                    if self.at(','):
                        self.take()
                self.take(')')
                if self.at('->'):
                    self.take()
                    ret = self.type()
                body = [] if outside else self.block()
                m['fns'][name] = {'params': params, 'ret': ret, 'body': body, 'line': line}
            else:
                raise SystemExit(f'{self.path}:{self.peek()[2]}: unexpected {word!r}')
            self.lines()
        return m

    def type(self):
        if self.at('mut') or self.at('scoped'):
            self.take()
        name = self.take()
        if name == 'fn':
            self.take('(')
            while not self.at(')'):
                self.type()
                if self.at(','):
                    self.take()
            self.take(')')
            if self.at('->'):
                self.take()
                self.type()
            return 'callback[]'
        if self.at('.'):
            self.take()
            name += '.' + self.take()
        if self.at('['):
            self.take()
            self.take(']')
            name += '[]'
        if self.at('<'):
            self.take()
            name += '<' + self.type() + '>'
            self.take('>')
        return name

    def block(self):
        self.take('{')
        out = []
        self.lines()
        while not self.at('}'):
            out.append(self.statement())
            self.lines()
        self.take('}')
        return out

    def statement(self):
        line = self.peek()[2]
        if self.at('if'):
            self.take()
            test, yes, no = self.expr(), self.block(), None
            if self.at('else'):
                self.take()
                no = [self.statement()] if self.at('if') else self.block()
            return ('if', test, yes, no, line)
        if self.at('while'):
            self.take()
            return ('while', self.expr(), self.block(), line)
        if self.at('for'):
            self.take()
            if self.at('mut'):
                self.take()
            name = self.take()
            self.take('in')
            low = self.expr()
            high = None
            if self.at('..'):
                self.take()
                high = self.expr()
            return ('for', name, low, high, self.block(), line)
        if self.at('return'):
            self.take()
            return ('return', None if self.peek()[0] == 'line' or self.at('}') else self.expr(), line)
        if self.at('break') or self.at('continue'):
            return (self.take(), line)
        if self.at('match'):
            self.take()
            what, arms = self.expr(), []
            self.take('{')
            self.lines()
            while not self.at('}'):
                names = [self.take()]
                while self.at(','):
                    self.take()
                    names.append(self.take())
                arms.append((names, self.block()))
                self.lines()
            self.take('}')
            return ('match', what, arms, line)
        left = self.expr()
        if self.at('='):
            self.take()
            return ('set', left, self.expr(), line)
        return ('do', left, line)

    def expr(self, level=1):
        left = self.unary()
        while True:
            t = self.peek()
            if t[0] != 'op' or LEVEL.get(t[1], 0) < level:
                return left
            op = self.take()
            left = ('bin', op, left, self.expr(LEVEL[op] + 1), t[2])

    def unary(self):
        t = self.peek()
        if t[0] == 'op' and t[1] in '-!~':
            self.take()
            return ('un', t[1], self.unary(), t[2])
        return self.postfix()

    def postfix(self):
        kind, word, line = self.peek()
        self.i += 1
        if kind == 'num':
            e = ('num', word, line)
        elif kind == 'char':
            e = ('num', str(ord(word[1:-1])), line)
        elif kind == 'str':
            e = ('str', word, line)
        elif word == '(':
            e = self.expr()
            self.take(')')
            e = ('paren', e, line)
        elif word == '[':
            items = []
            while not self.at(']'):
                items.append(self.expr())
                if self.at(','):
                    self.take()
            self.take(']')
            e = ('list', items, line)
        elif kind == 'name' and word in ('mut', 'move'):
            return self.postfix()
        elif kind == 'name':
            e = ('name', word, line)
        else:
            raise SystemExit(f'{self.path}:{line}: unexpected {word!r}')
        while True:
            if self.at('('):
                self.take()
                args = []
                while not self.at(')'):
                    args.append(self.expr())
                    if self.at(','):
                        self.take()
                self.take(')')
                e = ('call', e, args, line)
            elif self.at('['):
                self.take()
                i = self.expr()
                self.take(']')
                e = ('index', e, i, line)
            elif self.at('.'):
                self.take()
                e = ('field', e, self.take(), line)
            elif self.at('?'):
                self.take()
            else:
                return e


# ---- Meaning ----

# Words of the path state that hold 64-bit random keys, and where the upper half goes.
# Each goes behind the words that the package counts, which grow by one.
WIDE_SLOTS = {('traceplan', 'seed'): 'size', ('tracepath', 'key'): 'size', ('tracevolume', 'key'): 'walkSize'}
GROWS = {('tracepath', 'size'): 1, ('tracevolume', 'walkSize'): 1}
# How far the corners behind a surface point reach. A ray that leaves the point
# starts that much further out, because a float is as coarse as its corners are far.
TOUCH = {('tracesurface', 'read'): 'max(peak(abs(b)), peak(abs(c)))', ('tracesurface', 'ball'): 'radius'}
# The loop over the samples of a pixel. The GPU adds them in batches, so this
# function becomes three, NAME_start, NAME_step and NAME_finish. What it knows
# before the loop, but for arrays, goes from one to the next in a struct.
CUT = ('tracewide', 'pixel')
# Its array of sums needs no more than the layers do.
TIGHT = {('tracewide', 'arena'): "tracewide_extra + 40u"}
RESERVED = set('''half float short char long double int uint bool thread device constant kernel vertex fragment sampler
    texture access and or not xor new this class template operator using namespace union signed unsigned static register
    auto default case switch do goto public private protected ushort uchar ulong size_t metal raytracing packed_float3
    ray constexpr const volatile inline try catch throw delete friend virtual typedef typename enum struct void float2
    float3 float4 sizeof extern mutable export explicit asm'''.split())
BUILTIN = {'sqrt': 'f64', 'fromBits': 'f64', 'floatBits': 'u64', 'f64': 'f64', 'u64': 'u64', 'i64': 'i64'}
ARRAYS = {'array': 'u64[]', 'floats': 'f64[]'}
HUGE, TINY = 3.0e38, 1.2e-38


class Translator:
    def __init__(self, root, native):
        self.root, self.modules, self.native = root, {}, native
        self.notes, self.fails = [], []

    def module(self, name):
        if name not in self.modules:
            path = f'{self.root}/{name}/{name}.vel'
            self.modules[name] = Parser(open(path).read(), path).file()
        return self.modules[name]

    # What a name of the source means in a module: ('const', mod, name), ('fn', ...), ('struct', ...), ('case', number).
    def resolve(self, mod, e):
        m = self.module(mod)
        if e[0] == 'name':
            for kind, table in (('const', 'consts'), ('fn', 'fns'), ('struct', 'structs'), ('enum', 'enums')):
                if e[1] in m[table]:
                    return (kind, mod, e[1])
            return ('module', e[1]) if e[1] in m['imports'] else None
        if e[0] == 'field':
            left = self.resolve(mod, e[1])
            if left and left[0] == 'module':
                return self.resolve(left[1], ('name', e[2]))
            if left and left[0] == 'enum':
                return ('case', self.module(left[1])['enums'][left[2]].index(e[2]))
        return None

    def full(self, mod, name):
        if name.endswith('[]') or name in ('f64', 'u64', 'i64', 'bool', None):
            return name
        if '.' not in name:
            name = f'{mod}.{name}'
        owner, short = name.split('.')
        return 'u64' if short in self.module(owner)['enums'] else name

    # ---- Types ----

    def type_of(self, mod, env, e):
        kind = e[0]
        if kind == 'num':
            return 'f64' if re.search(r'[.]|^\d[\d_]*[eE]', e[1]) else 'u64'
        if kind == 'paren':
            return self.type_of(mod, env, e[1])
        if kind == 'un':
            t = self.type_of(mod, env, e[2])
            return 'bool' if e[1] == '!' else 'i64' if e[1] == '-' and t == 'u64' else t
        if kind == 'bin':
            if e[1] in ('&&', '||') or LEVEL[e[1]] == 3:
                return 'bool'
            a, b = self.type_of(mod, env, e[2]), self.type_of(mod, env, e[3])
            return 'i64' if 'i64' in (a, b) else a
        if kind == 'name' and e[1] in env:
            return env[e[1]]
        if kind == 'name' and e[1] in ('true', 'false'):
            return 'bool'
        if kind == 'index':
            return 'f64' if self.type_of(mod, env, e[1]) == 'f64[]' else 'u64'
        r = self.resolve(mod, e) if kind in ('name', 'field') else None
        if r and r[0] == 'const':
            return self.type_of(r[1], {}, self.module(r[1])['consts'][r[2]])
        if r and r[0] == 'case':
            return 'u64'
        if kind == 'field':
            t = self.type_of(mod, env, e[1])
            if t.endswith('[]') and e[2] == 'len':
                return 'u64'
            owner, short = t.split('.')
            return self.full(owner, dict(self.module(owner)['structs'][short])[e[2]])
        if kind == 'call':
            if e[1][0] == 'name' and e[1][1] in BUILTIN:
                return BUILTIN[e[1][1]]
            if e[1][0] == 'name' and e[1][1] in ARRAYS:
                return ARRAYS[e[1][1]]
            r = self.resolve(mod, e[1])
            if r and r[0] == 'fn':
                return self.full(r[1], self.module(r[1])['fns'][r[2]]['ret'])
            if r and r[0] == 'struct':
                return f'{r[1]}.{r[2]}'
        raise SystemExit(f'{mod}: no type for {e}')

    # ---- Which functions ----

    def reach(self, roots):
        self.order, state = [], {}

        def visit(key):
            if state.get(key) == 2 or f'{key[0]}_{key[1]}' in self.native:
                return
            if state.get(key) == 1:
                raise SystemExit(f'{key} calls itself')
            state[key] = 1
            for e in walk(self.module(key[0])['fns'][key[1]]['body']):
                if e[0] == 'call':
                    r = self.resolve(key[0], e[1])
                    if r and r[0] == 'fn':
                        visit(r[1:])
            state[key] = 2
            self.order.append(key)

        for key in roots:
            visit(key)

    def environment(self, key):
        mod, f = key[0], self.module(key[0])['fns'][key[1]]
        env = {p: self.full(mod, t) for p, t, _ in f['params']}

        def body(stmts, env):
            for s in stmts:
                if s[0] == 'set' and s[1][0] == 'name' and s[1][1] not in env:
                    env[s[1][1]] = self.type_of(mod, env, s[2])
                    self.scopes[id(s)] = env[s[1][1]]
                elif s[0] == 'if':
                    body(s[2], dict(env))
                    body(s[3] or [], dict(env))
                elif s[0] == 'while':
                    body(s[2], dict(env))
                elif s[0] == 'for':
                    body(s[4], {**env, s[1]: 'u64'})
                elif s[0] == 'match':
                    for _, arm in s[2]:
                        body(arm, dict(env))
                self.envs[id(s)] = dict(env)
        body(f['body'], env)

    # ---- Which whole numbers need 64 bits ----

    def wide(self, key, e):
        mod, kind = key[0], e[0]
        if kind == 'num':
            return self.type_of(mod, {}, e) == 'u64' and int(e[1].replace('_', ''), 0) > 0xFFFFFFFF
        if kind == 'paren':
            return self.wide(key, e[1])
        if kind == 'un':
            return e[1] == '~' and self.wide(key, e[2])
        if kind == 'bin':
            if LEVEL[e[1]] <= 3:
                return False
            a, b = self.wide(key, e[2]), self.wide(key, e[3])
            if e[1] == '>>' and e[3][0] == 'num' and int(e[3][1]) >= 32:
                return False
            return a and b if e[1] == '&' else b if e[1] == '%' else a if e[1] in ('<<', '>>') else a or b
        if kind == 'name' and (key, e[1]) in self.wides:
            return True
        if kind == 'index':
            return self.slot(mod, e) is not None
        if kind in ('name', 'field'):
            r = self.resolve(mod, e)
            return bool(r and r[0] == 'const' and self.wide((r[1], ''), self.module(r[1])['consts'][r[2]]))
        if kind == 'call':
            r = self.resolve(mod, e[1])
            return bool(r and r[0] == 'fn' and (r[1:], '=') in self.wides)
        return False

    def slot(self, mod, e):
        i = e[2]
        while i[0] == 'paren':
            i = i[1]
        r = self.resolve(mod, i) if i[0] in ('name', 'field') else None
        if not r or r[0] != 'const' or r[1:] not in WIDE_SLOTS:
            return None
        return int(self.module(r[1])['consts'][WIDE_SLOTS[r[1:]]][1])

    def widths(self):
        self.wides = {(k, '=') for k in (('num', 'hash'), ('num', 'hash2'), ('num', 'mix64'))}
        self.wides |= {(('tracepick', fn), 'seed') for fn in ('lamp', 'sky', 'paths')}
        self.wides |= {(('trace', 'draw'), 'key'), (('num', 'unit'), 'bits')}
        while True:
            before = len(self.wides)
            for key in self.order:
                f = self.module(key[0])['fns'][key[1]]
                for s in statements(f['body']):
                    if s[0] == 'set' and s[1][0] == 'name' and self.wide(key, s[2]):
                        self.wides.add((key, s[1][1]))
                    if s[0] == 'return' and s[1] and self.wide(key, s[1]):
                        self.wides.add((key, '='))
                    for e in walk([s]):
                        if e[0] == 'call':
                            r = self.resolve(key[0], e[1])
                            if r and r[0] == 'fn':
                                for p, a in zip(self.module(r[1])['fns'][r[2]]['params'], e[2]):
                                    if self.wide(key, a):
                                        self.wides.add((r[1:], p[0]))
            if len(self.wides) == before:
                return

    # ---- Metal ----

    def metal_type(self, t, wide=False):
        if t == 'u64':
            return 'ulong' if wide else 'uint'
        return {'f64': 'float', 'i64': 'int', 'bool': 'bool', 'vec.V3': 'float3', None: 'void'}.get(t) or t.replace('.', '_')

    held, quits, touched = set(), '', set()

    def name(self, n):
        return ('z_.' if n in self.held else '') + (n + '_' if n in RESERVED else n)

    def number(self, text, line, mod):
        if re.search(r'[.]|^\d[\d_]*[eE]', text):
            x = float(text.replace('_', ''))
            if x > HUGE:
                x = HUGE
            if 0.0 < x < TINY:
                x = TINY
            s = repr(x)
            return (s if '.' in s or 'e' in s else s + '.0') + 'f'
        n = int(text.replace('_', ''), 0)
        if n > 0xFFFFFFFF:
            return f'0x{n:X}ul'
        return (text if text.startswith('0x') else str(n)) + 'u'

    def text(self, key, env, e, level=0):
        mod, kind = key[0], e[0]
        if kind == 'num':
            return self.number(e[1], e[2], mod)
        if kind == 'paren':
            return f'({self.text(key, env, e[1])})'
        if kind == 'un':
            inner = self.text(key, env, e[2], 10)
            return e[1] + (inner.rstrip('u') if e[1] == '-' and e[2][0] == 'num' else inner)
        if kind == 'bin':
            n = LEVEL[e[1]]
            a, b = self.text(key, env, e[2], n), self.text(key, env, e[3], n + 1)
            if self.type_of(mod, env, e[2]) == 'i64' and e[3][0] == 'num':
                b = b.rstrip('u')
            narrow = e[1] in ('&', '%', '>>') and (self.wide(key, e[2]) or self.wide(key, e[3])) and not self.wide(key, e)
            if narrow:
                return f'uint({a} {e[1]} {b})'
            # Metal gives these operators another order than Vela, so spell it out.
            s = f'{a} {e[1]} {b}'
            return f'({s})' if level > n or level and e[1] in ('&', '|', '^', '<<', '>>', '==', '!=', '&&') else s
        if kind == 'name' and e[1] in env:
            return self.name(e[1])
        if kind == 'name' and e[1] in ('true', 'false'):
            return e[1]
        if kind in ('name', 'field'):
            r = self.resolve(mod, e)
            if r and r[0] == 'const':
                self.used.add(r[1:])
                return f'{r[1]}_{r[2]}'
            if r and r[0] == 'case':
                return f'{r[1]}u'
            return f'{self.text(key, env, e[1], 11)}.{self.name(e[2])}'
        if kind == 'index':
            return self.element(key, env, e)
        if kind == 'call':
            return self.call(key, env, e)
        raise SystemExit(f'{key}: cannot write {e}')

    def element(self, key, env, e):
        mod, base = key[0], self.text(key, env, e[1], 11)
        high = self.slot(mod, e)
        at = self.text(key, env, e[2])
        if high is not None:
            return f'word64({base}, {at}, {high}u)'
        i = e[2]
        if e[1] == ('name', 'w', e[1][-1]):
            if i[0] == 'num':
                return f'scene_word({base}, {at})'
            if i[0] == 'bin' and i[1] == '+' and i[3][0] in ('name', 'field'):
                r = self.resolve(mod, i[3])
                if r and r[0] == 'const' and (r[1] == 'material' or r[1:] in LOOK_WORDS):
                    return f'look_word({base}, {self.text(key, env, i[2])}, {self.text(key, env, i[3])})'
                if r and r[0] == 'const' and r[1] in ('light', 'lightstar') and r[2].endswith('At'):
                    return f'lamp_word({base}, {self.text(key, env, i[2])}, {self.text(key, env, i[3])})'
        if e[1] == ('name', 'o', e[1][-1]) and i[0] in ('name', 'field'):
            r = self.resolve(mod, i)
            if r and r[0] == 'const' and r[1] == 'traceplan':
                return f'plan_word({base}, {at})'
        return f'{base}[{at}]'

    def call(self, key, env, e):
        mod, f, args = key[0], e[1], e[2]
        if f[0] == 'name' and f[1] in ('sqrt', 'fromBits', 'floatBits', 'f64', 'u64', 'i64'):
            a = self.text(key, env, args[0])
            if f[1] == 'u64' and self.type_of(mod, env, args[0]) == 'u64':
                return a if args[0][0] in ('name', 'field', 'num') else f'({a})'
            return {'sqrt': 'sqrt', 'fromBits': 'real_of', 'floatBits': 'word_of', 'f64': 'float', 'u64': 'uint', 'i64': 'int'}[f[1]] + f'({a})'
        r = self.resolve(mod, f)
        if not r:
            raise SystemExit(f'{key}: line {e[3]}: unknown function {f}')
        if r[0] == 'struct':
            t = self.metal_type(f'{r[1]}.{r[2]}')
            inner = ', '.join(self.text(key, env, a) for a in args)
            return f'float3({inner})' if t == 'float3' else f'{t}{{{inner}}}'
        target = self.module(r[1])['fns'][r[2]]
        # `real` reads one number everywhere, so write the word itself.
        b = target['body']
        if len(b) == 1 and len(args) == 2 and b[0][0] == 'return' and b[0][1][0] == 'call' and b[0][1][1][:2] == ('name', 'fromBits') and args[0][0] == 'name':
            x = b[0][1][2][0]
            ps = [p[0] for p in target['params']]
            if x[0] == 'index' and x[1][:2] == ('name', ps[0]) and x[2][:2] == ('name', ps[1]):
                return f'real_of({self.element(key, env, ("index", args[0], args[1], e[3]))})'
        out = ['w'] if f'{r[1]}_{r[2]}' in ('traceskin_off', 'tracelamp_offHair') else []
        for p, a in zip(target['params'], args):
            s = self.text(key, env, a)
            if self.wide(key, a) and (r[1:], p[0]) not in self.wides:
                s = f'uint({s})'
            out.append(s)
        return f'{r[1]}_{r[2]}({", ".join(out)})'

    def cut(self, key):
        mod, f = key[0], self.module(key[0])['fns'][key[1]]
        at = next(i for i, s in enumerate(f['body']) if s[0] == 'while')
        env = {p: self.full(mod, t) for p, t, _ in f['params']}
        arrays = [f'typename {p.upper()}_' for p, t, _ in f['params'] if t.endswith('[]')]
        params = [f'{p.upper()}_ {self.name(p)}' if t.endswith('[]') else f'{self.metal_type(self.full(mod, t), (key, p) in self.wides)} {self.name(p)}' for p, t, _ in f['params']]
        kind = f'{mod}_{key[1].capitalize()}'
        before, held, fresh = dict(env), [], []
        for s in f['body'][:at]:
            if s[0] == 'set' and s[1][0] == 'name' and s[1][1] not in before:
                n, x = s[1][1], self.type_of(mod, before, s[2])
                before[n] = x
                (fresh if x.endswith('[]') else held).append((n, x, s))
        out = [f'struct {kind} {{'] + [f'    {self.metal_type(x, (key, n) in self.wides)} {self.name(n)};' for n, x, _ in held] + ['};', '']
        self.held = {n for n, _, _ in held}
        top = f'template <{", ".join(arrays)}>'

        def part(name, ret, more, lines):
            out.extend([top, f'static {ret} {mod}_{key[1]}_{name}({", ".join(params + [f"thread {kind} &z_"] + more)}) {{'] + lines + ['}', ''])
        self.quits, lines, known = ' false', [], dict(env)
        self.body(key, f['body'][:at], known, lines, 1)
        part('start', 'bool', [], lines + ['    return true;'])
        self.quits, again = '', []
        self.body(key, [s for _, _, s in fresh], dict(env), again, 1)
        loop, lines = f['body'][at], []
        self.body(key, loop[2], dict(known), lines, 2)
        part('step', 'void', ['uint stop_'], again + [f'    while ({self.text(key, known, loop[1])} && z_.n < stop_) {{'] + lines + ['    }'])
        lines = []
        self.body(key, f['body'][at + 1:], dict(known), lines, 1)
        part('finish', 'void', [], again + lines)
        self.held = set()
        return '\n'.join(out[:-1])

    def function(self, key):
        if key == CUT:
            return self.cut(key)
        mod, f = key[0], self.module(key[0])['fns'][key[1]]
        arrays, params = [], []
        for p, t, mut in f['params']:
            t = self.full(mod, t)
            if t.endswith('[]'):
                arrays.append(f'typename {p.upper()}_')
                params.append(f'{p.upper()}_ {self.name(p)}')
            else:
                params.append(f'{self.metal_type(t, (key, p) in self.wides)} {self.name(p)}')
        given = self.given(key)
        if given:
            arrays.append('typename GIVEN_')
            params.append(f'GIVEN_ {self.name(given)}')
        out = []
        if arrays:
            out.append(f'template <{", ".join(arrays)}>')
        ret = self.metal_type(self.full(mod, f['ret']) if f['ret'] and not given else None, (key, '=') in self.wides)
        out.append(f'{"far_call " if key in self.far else ""}static {ret} {mod}_{key[1]}({", ".join(params)}) {{')
        env = {p: self.full(mod, t) for p, t, _ in f['params']}
        self.body(key, f['body'], env, out, 1)
        out.append('}')
        return '\n'.join(out)

    # The array that a function returns, or None.
    def given(self, key):
        f = self.module(key[0])['fns'][key[1]]
        if not (f['ret'] or '').endswith('[]'):
            return None
        names = {s[1][1] for s in statements(f['body']) if s[0] == 'return'}
        if len(names) != 1 or key not in ROOM:
            raise SystemExit(f'{key}: returns an array without room for it in ROOM')
        return names.pop()

    def body(self, key, stmts, env, out, depth):
        pad = '    ' * depth
        mod = key[0]
        for s in stmts:
            if s[0] == 'set':
                target, value = s[1], s[2]
                if target[0] == 'name' and target[1] not in env:
                    n, t = target[1], self.type_of(mod, env, value)
                    r = self.resolve(mod, value[1]) if value[0] == 'call' else None
                    if t.endswith('[]') and r and r[0] == 'fn' and r[1:] in ROOM:
                        m, most, each, more = ROOM[r[1:]]
                        self.used |= {(m, most), (m, each)}
                        out.append(f'{pad}{"uint" if t == "u64[]" else "float"} {self.name(n)}[{m}_{most} * {m}_{each} + {more}];')
                        call = self.text(key, env, value)
                        out.append(f'{pad}{call[:-1]}, {"thread uint *" if t == "u64[]" else "thread float *"}({self.name(n)}));'.replace(', thread', ', (thread').replace('*(', '*)('))
                    elif t.endswith('[]') and n == self.given(key):
                        size = self.text(key, env, value[2][0])
                        out.append(f'{pad}for (uint i_ = 0; i_ < {size}; i_++) {{')
                        out.append(f'{pad}    {self.name(n)}[i_] = 0;')
                        out.append(f'{pad}}}')
                    elif t.endswith('[]'):
                        size = '1' if value[0] == 'call' and value[2][:1] and value[2][0][:2] == ('num', '0') else self.text(key, env, value[2][0]) if value[0] == 'call' and value[1][1] in ARRAYS else None
                        if not size:
                            raise SystemExit(f'{key}: line {s[3]}: an array that is no fresh one')
                        out.append(f'{pad}Empty {self.name(n)};' if size == '1' else f'{pad}{"uint" if t == "u64[]" else "float"} {self.name(n)}[{size}] = {{}};')
                    else:
                        kind = '' if n in self.held else self.metal_type(t, (key, n) in self.wides) + ' '
                        out.append(f'{pad}{kind}{self.name(n)} = {self.text(key, env, value)};')
                    env[n] = t
                elif target[0] == 'index' and self.slot(mod, target) is not None:
                    out.append(f'{pad}set_word64({self.text(key, env, target[1])}, {self.text(key, env, target[2])}, {self.slot(mod, target)}u, {self.text(key, env, value)});')
                else:
                    v = self.text(key, env, value)
                    if target[0] == 'index':
                        if self.wide(key, value):
                            self.notes.append(f'{key[0]}.{key[1]} line {s[3]}: a 64-bit number goes into a 32-bit word')
                            v = f'uint({v})'
                        left = f'{self.text(key, env, target[1], 11)}[{self.text(key, env, target[2])}]'
                    else:
                        left = self.text(key, env, target, 11)
                    out.append(f'{pad}{left} = {v};')
            elif s[0] == 'if':
                self.branch(key, s, env, out, depth, 'if')
            elif s[0] == 'while':
                out.append(f'{pad}while ({self.text(key, env, s[1])}) {{')
                self.body(key, s[2], dict(env), out, depth + 1)
                out.append(f'{pad}}}')
            elif s[0] == 'for':
                if s[3] is None:
                    raise SystemExit(f'{key}: line {s[5]}: a loop over a list')
                i, stop = self.name(s[1]), self.text(key, env, s[3], 4)
                fixed = s[3][0] == 'num' or self.resolve(mod, s[3]) if s[3][0] in ('num', 'name', 'field') and not (s[3][0] == 'name' and s[3][1] in env) else None
                head = f'uint {i} = {self.text(key, env, s[2])}'
                if not fixed:
                    head += f', {i}_end = {stop}'
                    stop = f'{i}_end'
                out.append(f'{pad}for ({head}; {i} < {stop}; {i}++) {{')
                self.body(key, s[4], {**env, s[1]: 'u64'}, out, depth + 1)
                out.append(f'{pad}}}')
            elif s[0] == 'return' and self.given(key):
                out.append(f'{pad}return;')
            elif s[0] == 'return':
                out.append(f'{pad}return{" " + self.text(key, env, s[1]) if s[1] else self.quits};')
            elif s[0] in ('break', 'continue'):
                out.append(f'{pad}{s[0]};')
            elif s[0] == 'do':
                if s[1][0] == 'call' and s[1][1][:2] == ('name', 'fail'):
                    if 'w' not in env:
                        raise SystemExit(f'{key}: line {s[2]}: a fail() that cannot reach the host')
                    self.fails.append(f'{key[0]}.{key[1]}')
                    out.append(f'{pad}w.fail({len(self.fails)}u);')
                    continue
                out.append(f'{pad}{self.text(key, env, s[1])};')
                if key in TOUCH and s[1][0] == 'call' and self.resolve(mod, s[1][1]) == ('fn', 'vec', 'store') and self.resolve(mod, s[1][2][1]) == ('const', 'bsdfwide', 'point'):
                    self.touched.add(key)
                    out.append(f'{pad}w.touch(vec_load(s, bsdfwide_point), {TOUCH[key]});')
            else:
                raise SystemExit(f'{key}: cannot write {s[0]}')

    def branch(self, key, s, env, out, depth, word):
        pad = '    ' * depth
        out.append(f'{pad}{word} ({self.text(key, env, s[1])}) {{')
        self.body(key, s[2], dict(env), out, depth + 1)
        if not s[3]:
            out.append(f'{pad}}}')
        elif len(s[3]) == 1 and s[3][0][0] == 'if':
            self.branch(key, s[3][0], env, out, depth, '} else if')
        else:
            out.append(f'{pad}}} else {{')
            self.body(key, s[3], dict(env), out, depth + 1)
            out.append(f'{pad}}}')

    # Metal copies a function to every place that calls it, which makes 400 times
    # the code and minutes of compiling. A large one that has more than one caller
    # stays a call.
    def apart(self):
        sites, size, far = {}, {}, set()
        for key in self.order:
            calls = [r[1:] for r in self.calls(key)]
            for c in calls:
                sites[c] = sites.get(c, 0) + 1
        for key in self.order:
            own = sum(1 for e in walk(self.module(key[0])['fns'][key[1]]['body']) if e[0] in ('bin', 'index', 'call'))
            size[key] = own + sum(size[r[1:]] for r in self.calls(key) if r[1:] in size and r[1:] not in far)
            if sites.get(key, 0) > 1 and size[key] > COPY or size[key] > WHOLE:
                far.add(key)
        return far - {CUT}

    def calls(self, key):
        for e in walk(self.module(key[0])['fns'][key[1]]['body']):
            if e[0] == 'call':
                r = self.resolve(key[0], e[1])
                if r and r[0] == 'fn':
                    yield r

    def write(self, roots, asked):
        self.scopes, self.envs, self.used = {}, {}, set(asked)
        self.reach(roots)
        self.widths()
        self.far = self.apart()
        # Auxiliary kernels have their own call sites. Counting them in the
        # path kernel changes its inlining, rounding and sometimes the ray
        # that wins a nearly tied intersection on fine hair.
        if CUT in roots:
            all_functions = self.order
            self.reach([CUT])
            self.far = (self.far - set(self.order)) | self.apart()
            self.order = all_functions
        fns = [self.function(k) for k in self.order]
        structs, seen = [], set()

        def struct(t):
            if t in seen or t in ('vec.V3', None) or '.' not in t or t.replace('.', '_') in self.native:
                return
            seen.add(t)
            owner, short = t.split('.')
            fields = self.module(owner)['structs'][short]
            for _, x in fields:
                struct(self.full(owner, x))
            inner = ''.join(f'    {self.metal_type(self.full(owner, x))} {self.name(n)};\n' for n, x in fields)
            structs.append(f'struct {owner}_{short} {{\n{inner}}};')
        for key in self.order:
            mod, f = key[0], self.module(key[0])['fns'][key[1]]
            for _, t, _ in f['params']:
                struct(self.full(mod, t))
            struct(self.full(mod, f['ret']) if f['ret'] else None)
            for e in walk(f['body']):
                if e[0] == 'call':
                    r = self.resolve(mod, e[1])
                    if r and r[0] == 'struct':
                        struct(f'{r[1]}.{r[2]}')
        consts, done = [], set()

        def const(c):
            if c in done or f'{c[0]}_{c[1]}' in self.native:
                return
            done.add(c)
            e = self.module(c[0])['consts'][c[1]]
            whole, self.used = self.used, set()
            t = self.metal_type(self.type_of(c[0], {}, e), self.wide((c[0], ''), e))
            v = self.text((c[0], ''), {}, e)
            if c in TIGHT:
                v = TIGHT[c]
                self.used = {(c[0], v.split(' ')[0].split('_')[1])}
            if c in GROWS:
                v = f'{v} + {GROWS[c]}u'
            needs, self.used = sorted(self.used), whole | self.used
            for x in needs:
                const(x)
            consts.append(f'constant {t} {c[0]}_{c[1]} = {v};')
        for c in sorted(self.used):
            const(c)
        return consts, structs, fns


LOOK_WORDS = {('worldwide', n) for n in ('derived', 'rock', 'surveyMap')}
# Metal has no arrays of a size that data decides, so a function that returns one
# fills an array of its caller, with room for the most it can ask for.
ROOM = {('tracesmokejet', 'poses'): ('tracesmokejet', 'MOST', 'POSE', 1)}
COPY, WHOLE = 120, 2500    # The most operations that are worth a copy, and that one function may have.


def statements(body):
    for s in body:
        yield s
        if s[0] == 'if':
            yield from statements(s[2])
            yield from statements(s[3] or [])
        elif s[0] == 'while':
            yield from statements(s[2])
        elif s[0] == 'for':
            yield from statements(s[4])
        elif s[0] == 'match':
            for _, arm in s[2]:
                yield from statements(arm)


def walk(node):
    if isinstance(node, tuple):
        if node and isinstance(node[0], str):
            yield node
        for x in node:
            yield from walk(x)
    elif isinstance(node, list):
        for x in node:
            yield from walk(x)


def natives(text):
    names = set(re.findall(r'^(?:template <[^>]*> )?(?:far_call )?static [\w ]*?(\w+)\(', text, re.M))
    names |= set(re.findall(r'^struct (\w+)', text, re.M)) | set(re.findall(r'^constant \w+ (\w+) =', text, re.M))
    names |= set(re.findall(r'^#define (\w+)', text, re.M))
    return names


MARK = '// @translated\n'

def translate(root, core):
    t = Translator(root, natives(core))
    # What the hand-written part names of the packages comes along.
    asked, roots = set(), [CUT]
    for mod, name in sorted(set(re.findall(r'\b([a-z]+\d*)_(\w+)', re.sub('//.*', '', core)))):
        try:
            m = t.module(mod)
        except FileNotFoundError:
            continue
        if f'{mod}_{name}' not in t.native:
            if name in m['consts']:
                asked.add((mod, name))
            if name in m['fns']:
                roots.append((mod, name))
    consts, structs, fns = t.write(roots, asked)
    if t.touched != set(TOUCH):
        raise SystemExit(f'{set(TOUCH) - t.touched}: no longer store the surface point as TOUCH expects')
    if t.notes:
        raise SystemExit('; '.join(t.notes))
    a, b = core.split(MARK)
    # The host looks up these lines when a pixel stops with a number.
    fails = ''.join(f'// fail {i + 1}: {n}\n' for i, n in enumerate(t.fails))
    print(f'wide.metal: {len(fns)} functions, {len(t.far)} of them calls, {len(consts)} constants')
    return sorted(t.modules), fails + '\n' + a + '\n'.join(consts) + '\n\n' + '\n\n'.join(structs) + '\n\n' + '\n\n'.join(fns) + '\n' + b


HEAD = '// Made by translate.py from wide_core.metal and the packages below. Do not edit:\n// change those and run it again.\n'


# What the shader comes from: this file, the hand-written part and these packages
# without their comment lines.
def stamp(root, here, names, own=None):
    h = hashlib.sha256()
    for path in (own or [__file__, f'{here}/wide_core.metal']) + [f'{root}/{n}/{n}.vel' for n in names]:
        text = open(path, 'rb').read() if os.path.exists(path) else b'-'
        h.update(re.sub(rb'(?m)^\s*(//.*)?\n', b'', text) if path.endswith('.vel') else text)
        h.update(b'\0')
    return h.hexdigest()[:40]


# Other builds may be reading: they see the old file or the new one. The half-written
# one stays out of this folder, which they list.
def replace(root, out, text):
    build = os.path.join(root, '..', '.build')
    os.makedirs(build, exist_ok=True)
    half, name = tempfile.mkstemp(dir=build)
    with open(half, 'w') as f:
        f.write(text)
    os.chmod(name, 0o644)
    os.replace(name, out)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.join(here, '..', '..', '..', 'packages')
    out = f'{here}/wide.metal'
    # A folder with the native part alone uses the shader as it is.
    if not os.path.exists(f'{root}/{CUT[0]}/{CUT[0]}.vel'):
        if '--check' in sys.argv:
            print(f'there is no packages/{CUT[0]} to compare wide.metal with')
        return int('--check' in sys.argv)
    old = open(out).read() if os.path.exists(out) else ''
    line = re.search(r'^// from (\w+): (.*)$', old[:20000], re.M)
    stale = old.startswith('// stale: ')
    if line and line[1] == stamp(root, here, line[2].split()) and not (stale and '--check' in sys.argv):
        return 0
    if '--check' in sys.argv:
        print('wide.metal is older than the packages: run python3 native/mac/shaders/translate.py')
        return 1
    try:
        names, text = translate(root, open(f'{here}/wide_core.metal').read())
        text = f'{HEAD}// from {stamp(root, here, names)}: {" ".join(names)}\n{text}'
    except (SystemExit, Exception) as e:
        why = ' '.join(str(e).split()) or type(e).__name__
        print(f'native/mac/shaders/translate.py: {why}', file=sys.stderr)
        text = f'// stale: {why}\n' + re.sub(r'^// stale: .*\n', '', old)
        # Not again before something changes.
        if line:
            text = text.replace(line[0], f'// from {stamp(root, here, line[2].split())}: {line[2]}', 1)
    if text != old:
        replace(root, out, text)
    return 0


if __name__ == '__main__':
    # The solvers on the GPU come from packages in the same way.
    import solve
    first = main()
    sys.exit(solve.main('--check' in sys.argv) or first)
