"""Finds calls that the GPU compiler of macOS 27.2 gets wrong.

A `far_call` function is not inlined. When all of its calls in a kernel give an
argument either one value that is the same for every thread or a constant, and the
value comes first, the compiler gives that value to all of them:

    float a = far(s, level), b = far(s, 2.f);    // b becomes far(s, level)

A second value, a constant in the first call, or a function that is not `far_call`
makes it right again. This looks for such calls in the code that `xcrun metal` makes:

    python3 native/mac/shaders/farcalls.py [--wide]

lists them and fails if there are any, for the solvers or for the path tracer. The cure is a line in NEAR of solve.py. A call
behind a branch often works all the same, but nothing promises that.
"""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CONSTANT = re.compile(r'-?[\d.]+(e[+-]?\d+)?$|0x[0-9A-Fa-f]+$|true$|false$|undef$|null$|zeroinitializer$|<[^%]*>$')
# Results that differ between threads, or that nobody can follow.
OWN = re.compile(r'phi |alloca |atomicrmw |cmpxchg ')


def pieces(text):
    out, depth, start = [], 0, 0
    for i, c in enumerate(text):
        depth += (c in '(<[{') - (c in ')>]}')
        if c == ',' and not depth:
            out.append(text[start:i])
            start = i + 1
    return [p.strip() for p in out + [text[start:]] if p.strip()]


def value(piece):
    vector = re.search(r'<[^<>]*>$', piece)
    return vector.group() if vector and '%' not in vector.group() else piece.split(' ')[-1]


def inside(line, start):
    """What the parentheses at `start` hold."""
    depth = 0
    for i in range(start, len(line)):
        depth += (line[i] == '(') - (line[i] == ')')
        if not depth:
            return pieces(line[start + 1:i])


def functions(code):
    out, now = {}, None
    apart = set(re.findall(r'^attributes (#\d+) = \{[^}]*\bnoinline\b', code, re.M))
    for line in code.split('\n'):
        if line.startswith('define'):
            m = re.search(r'@([\w.$]+)\(', line)
            given = inside(line, m.end() - 1)
            now = {'names': [value(p) for p in given], 'types': given, 'kernel': 'internal' not in line[:m.start()].split(),
                   'far': bool(apart & set(re.findall(r'#\d+', line[m.end():]))), 'sets': {}, 'calls': []}
            out[m.group(1)] = now
        elif line.startswith('}'):
            now = None
        elif now:
            line = line.strip()
            m = re.match(r'(%[\w.]+) = (.*)', line)
            if m:
                now['sets'][m.group(1)] = m.group(2)
            m = re.search(r'\bcall\b[^@]*@([\w.$]+)\(', line)
            if m:
                now['calls'].append((m.group(1), [value(a) for a in inside(line, m.end() - 1)]))
    return out


def found(code):
    all_ = functions(code)
    for kernel in [n for n, f in all_.items() if f['kernel']]:
        sites, seen, todo = {}, set(), [kernel]
        while todo:
            n = todo.pop(0)
            if n in seen:
                continue
            seen.add(n)
            for to, given in all_[n]['calls']:
                if to in all_:
                    sites.setdefault(to, []).append((n, given))
                    todo.append(to)
        memo = {}

        def shared(n, v):
            """A name for the value if all threads have the same one."""
            if CONSTANT.match(v):
                return v
            if (n, v) in memo:
                return memo[n, v]
            memo[n, v] = None
            f = all_[n]
            if v in f['names']:
                i = f['names'].index(v)
                if f['kernel']:
                    same = {v if 'addrspace(' in f['types'][i] else None}
                else:
                    same = {shared(a, given[i]) for a, given in sites.get(n, [])}
                memo[n, v] = same.pop() if len(same) == 1 else None
                return memo[n, v]
            how = re.sub(r'!.*', '', f['sets'].get(v, 'phi '))
            call = re.search(r'\bcall\b[^@]*@([\w.$]+)\(', how)
            if OWN.match(how) or how.startswith('load') and 'addrspace' not in how or call and (call.group(1) in all_ or 'atomic' in how or 'simd' in how):
                return None
            for part in re.findall(r'%[\w.]+', how):
                if (part in f['sets'] or part in f['names']) and shared(n, part) is None:
                    return None
            memo[n, v] = f'{n}:{v}'
            return memo[n, v]

        for to, calls in sites.items():
            for i in range(len(all_[to]['names']) if all_[to]['far'] else 0):
                values = [given[i] for _, given in calls]
                fixed = [bool(CONSTANT.match(v)) for v in values]
                if any(fixed) and not fixed[0]:
                    others = {shared(n, given[i]) for (n, given), c in zip(calls, fixed) if not c}
                    if len(others) == 1 and None not in others:
                        yield f'{kernel}: argument {i + 1} of {subprocess.run(["c++filt", "_" + to], capture_output=True, text=True).stdout.split("(")[0].strip()} gets {", ".join(values[:6])}'


def libraries(wide_too):
    """Every library as the programs compile it."""
    for file in sorted(os.listdir(HERE)) if not wide_too else ():
        if file.startswith('solve_') and file.endswith('.metal') and not file.endswith('_core.metal'):
            yield file, open(f'{HERE}/{file}').read()
    if not wide_too:
        return
    abi, wide = open(f'{HERE}/../wide_abi.h').read(), open(f'{HERE}/wide.metal').read()
    # The transform and primitive bits in wide_abi.h vary independently.
    for moves in range(4):
        for tests in (0, 1):
            for mode in range(2, 10):
                name = f'wide_aux_{mode}_{moves}{tests}'
                yield name, f'#define WIDE_PASS {mode}\n#define WIDE_NAME {name}\n#define WIDE_MOVES {moves}\n#define WIDE_TESTS {tests}\n{abi}\n{wide}'
            # gpu_wide.m says which words of a scene are always 0. Here no group is, or one, or all.
            for zero in ('', 'HEADER', 'LOOKS', 'LAMPS', 'PLAN', 'HEADER LOOKS LAMPS PLAN'):
                name = f'wide_paths_{moves}{tests}'
                known = ''.join(f'#define WIDE_{n} {", ".join(["0ul" if n in zero else "~0ul"] * 3)}\n' for n in ('HEADER', 'LOOKS', 'LAMPS', 'PLAN'))
                yield f'{name} without {zero or "nothing"}', f'#define WIDE_NAME {name}\n#define WIDE_MOVES {moves}\n#define WIDE_TESTS {tests}\n{known}{abi}\n{wide}'


def compiled(text, folder):
    with open(f'{folder}/one.metal', 'w') as f:
        f.write(text)
    r = subprocess.run(['xcrun', 'metal', '-S', '-emit-llvm', '-O2', '-w', f'{folder}/one.metal', '-o', f'{folder}/one.ll'], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr)
    return open(f'{folder}/one.ll').read()


def main(wide_too=False):
    bad = 0
    with tempfile.TemporaryDirectory() as folder:
        for name, text in libraries(wide_too):
            for line in found(compiled(text, folder)):
                bad += 1
                print(f'{name}: {line}')
    print(f'{bad} calls that the GPU compiler may get wrong')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main('--wide' in sys.argv))
