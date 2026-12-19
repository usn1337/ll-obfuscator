import random
import re
import zlib
from typing import Callable, List, Optional, Tuple

import llvmlite.binding as llvm


MBA_OPS = ("add", "sub", "and", "or", "xor")
LOCAL_RE = re.compile(r"%[-A-Za-z$._0-9]+")
META_CHUNK_RE = re.compile(r"^![-\w.$]+\s+!")
ASSIGN_RE = re.compile(r'^(?P<indent>\s*)(?P<res>%[-A-Za-z$._0-9]+)\s*=\s*(?P<rest>.*)$')
VEC_TYPE_RE = re.compile(r"^<\s*(\d+)\s*x\s*i(\d+)\s*>$")
SCALAR_TYPE_RE = re.compile(r"^i(\d+)$")
BINOP_RE = re.compile(
    r"^(?P<op>add|sub|and|or|xor)"
    r"(?P<flags>(?:\s+(?:nuw|nsw|exact|nneg|disjoint))+)?"
    r"\s+(?P<ty><\s*\d+\s*x\s*i\d+>|i\d+)\s+(?P<a>.+)$"
)
FUNC_NAME_RE = re.compile(r'@(?:"((?:\\.|[^"])*)"|([-\w.$]+))')
DEFAULT_SEED = 0xC0FFEE


def split_top_commas(text: str) -> List[str]:
    chunks: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in text:
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            chunks.append("".join(cur))
            cur = []
            continue
        cur.append(ch)
    chunks.append("".join(cur))
    return chunks


class MbaExpander:
    def __init__(self, ty: str, lanes: int, width: int, prng: random.Random, used: set):
        self.ty = ty
        self.lanes = lanes
        self.width = width
        self.prng = prng
        self.used = used
        self.lines: List[str] = []

    def _elem_const(self, value: int) -> str:
        if self.width == 1:
            return "true" if (value & 1) else "false"
        return str(value)

    def _fmt_vec(self, vals: List[int]) -> str:
        if self.lanes == 1:
            return self._elem_const(vals[0])
        return "<" + ", ".join(f"i{self.width} {self._elem_const(v)}" for v in vals) + ">"

    def c(self, value: int) -> str:
        return self._fmt_vec([value] * self.lanes)

    def _rand_elem(self, allow_zero: bool = True) -> int:
        if self.width == 1:
            return self.prng.randrange(0, 2) if allow_zero else 1
        bits = max(1, min(self.width - 1, 30))
        limit = 1 << bits
        while True:
            v = self.prng.randrange(-limit, limit)
            if allow_zero or v != 0:
                return v

    def rand_vec(self, allow_zero: bool = True) -> str:
        while True:
            vals = [self._rand_elem(allow_zero) for _ in range(self.lanes)]
            if allow_zero or any(v != 0 for v in vals):
                return self._fmt_vec(vals)

    def fresh(self) -> str:
        while True:
            name = f"v{self.prng.getrandbits(32):08x}"
            if name not in self.used:
                self.used.add(name)
                return name

    def gen(self, op: str, a: str, b: str, depth: int, result: Optional[str] = None) -> str:
        all_ones = self.c(-1)
        if result is None:
            if op == "and" and a == all_ones:
                return b
            if op == "and" and b == all_ones:
                return a
            if op == "or" and (a == all_ones or b == all_ones):
                return all_ones
            if a == b and op in ("xor", "sub"):
                return self.c(0)
            if a == b and op in ("and", "or"):
                return a
            if a == b and op == "add":
                if self.width == 1:
                    return self.c(0)
                res = self.fresh()
                self.lines.append(f"%{res} = shl {self.ty} {a}, {self.c(1)}")
                return f"%{res}"
        if depth <= 0:
            res = result or self.fresh()
            if op == "xor" and (a == all_ones or b == all_ones):
                other = b if a == all_ones else a
                if other == all_ones:
                    self.lines.append(f"%{res} = {op} {self.ty} {a}, {b}")
                elif self.prng.random() < 0.5:
                    self.lines.append(f"%{res} = xor {self.ty} {other}, {all_ones}")
                else:
                    self.lines.append(f"%{res} = sub {self.ty} {all_ones}, {other}")
                return f"%{res}"
            self.lines.append(f"%{res} = {op} {self.ty} {a}, {b}")
            return f"%{res}"
        res = result or self.fresh()
        template = self.prng.choice(TEMPLATES[op])
        return template(self, a, b, depth - 1, res)

    def neg(self, x: str, depth: int, result: Optional[str] = None) -> str:
        if self.prng.random() < 0.5:
            return self.gen("xor", x, self.c(-1), depth, result)
        return self.gen("sub", self.c(-1), x, depth, result)

    def inc(self, x: str, depth: int, result: Optional[str] = None) -> str:
        if self.prng.random() < 0.5:
            return self.gen("add", x, self.c(1), depth, result)
        return self.gen("sub", x, self.c(-1), depth, result)

    def wrap_operand(self, value: str) -> str:
        if self.prng.random() > 0.8:
            return value
        k = self.rand_vec(allow_zero=False)
        t1 = self.fresh()
        t2 = self.fresh()
        if self.prng.random() < 0.5:
            self.lines.append(f"%{t1} = xor {self.ty} {value}, {k}")
            self.lines.append(f"%{t2} = xor {self.ty} %{t1}, {k}")
        else:
            self.lines.append(f"%{t1} = add {self.ty} {value}, {k}")
            self.lines.append(f"%{t2} = sub {self.ty} %{t1}, {k}")
        return f"%{t2}"

    def crypt_roundtrip(self, value: str, result: str) -> None:
        k1 = self.rand_vec(allow_zero=False)
        k2 = self.rand_vec(allow_zero=False)
        t1 = self.fresh()
        t2 = self.fresh()
        t3 = self.fresh()
        if self.prng.random() < 0.5:
            self.lines.append(f"%{t1} = xor {self.ty} {value}, {k1}")
            self.lines.append(f"%{t2} = add {self.ty} %{t1}, {k2}")
            self.lines.append(f"%{t3} = sub {self.ty} %{t2}, {k2}")
            self.lines.append(f"%{result} = xor {self.ty} %{t3}, {k1}")
        else:
            self.lines.append(f"%{t1} = sub {self.ty} {value}, {k1}")
            self.lines.append(f"%{t2} = xor {self.ty} %{t1}, {k2}")
            self.lines.append(f"%{t3} = xor {self.ty} %{t2}, {k2}")
            self.lines.append(f"%{result} = add {self.ty} %{t3}, {k1}")

    def expand_root(self, op: str, a: str, b: str, depth: int, result: str) -> List[str]:
        a2 = self.wrap_operand(a)
        b2 = self.wrap_operand(b)
        tmp = self.fresh()
        self.gen(op, a2, b2, depth, tmp)
        self.crypt_roundtrip(f"%{tmp}", result)
        return self.lines


def t_add_sub(e: MbaExpander, a: str, b: str, d: int, r: str) -> str:
    o = e.gen("or", a, b, d)
    twice = e.gen("add", o, o, d)
    xr = e.gen("xor", a, b, d)
    return e.gen("sub", twice, xr, d, r)


def t_add_not_sub(e: MbaExpander, a: str, b: str, d: int, r: str) -> str:
    na = e.neg(a, d)
    inner = e.gen("sub", na, b, d)
    return e.neg(inner, d, r)


def t_add_keyed(e: MbaExpander, a: str, b: str, d: int, r: str) -> str:
    k = e.rand_vec(allow_zero=False)
    ka = e.gen("add", a, k, d)
    kb = e.gen("add", b, k, d)
    kk = e.gen("add", k, k, d)
    s = e.gen("add", ka, kb, d)
    return e.gen("sub", s, kk, d, r)


def t_sub_add(e: MbaExpander, a: str, b: str, d: int, r: str) -> str:
    nb = e.neg(b, d)
    x = e.gen("xor", a, nb, d)
    an = e.gen("and", a, nb, d)
    twice = e.gen("add", an, an, d)
    s = e.gen("add", x, twice, d)
    return e.inc(s, d, r)


def t_sub_not_add(e: MbaExpander, a: str, b: str, d: int, r: str) -> str:
    na = e.neg(a, d)
    s = e.gen("add", na, b, d)
    return e.neg(s, d, r)


def t_and_add_or(e: MbaExpander, a: str, b: str, d: int, r: str) -> str:
    s = e.gen("add", a, b, d)
    o = e.gen("or", a, b, d)
    return e.gen("sub", s, o, d, r)


def t_and_or_xor(e: MbaExpander, a: str, b: str, d: int, r: str) -> str:
    o = e.gen("or", a, b, d)
    xr = e.gen("xor", a, b, d)
    return e.gen("sub", o, xr, d, r)


def t_and_not_or(e: MbaExpander, a: str, b: str, d: int, r: str) -> str:
    na = e.neg(a, d)
    nb = e.neg(b, d)
    o = e.gen("or", na, nb, d)
    return e.neg(o, d, r)


def t_or_xor_and(e: MbaExpander, a: str, b: str, d: int, r: str) -> str:
    xr = e.gen("xor", a, b, d)
    an = e.gen("and", a, b, d)
    return e.gen("add", xr, an, d, r)


def t_or_add_and(e: MbaExpander, a: str, b: str, d: int, r: str) -> str:
    s = e.gen("add", a, b, d)
    an = e.gen("and", a, b, d)
    return e.gen("sub", s, an, d, r)


def t_or_not_and(e: MbaExpander, a: str, b: str, d: int, r: str) -> str:
    na = e.neg(a, d)
    nb = e.neg(b, d)
    an = e.gen("and", na, nb, d)
    return e.neg(an, d, r)


def t_xor_sub(e: MbaExpander, a: str, b: str, d: int, r: str) -> str:
    o = e.gen("or", a, b, d)
    an = e.gen("and", a, b, d)
    return e.gen("sub", o, an, d, r)


def t_xor_sub_sum(e: MbaExpander, a: str, b: str, d: int, r: str) -> str:
    s = e.gen("add", a, b, d)
    an = e.gen("and", a, b, d)
    twice = e.gen("add", an, an, d)
    return e.gen("sub", s, twice, d, r)


def t_xor_and_not(e: MbaExpander, a: str, b: str, d: int, r: str) -> str:
    o = e.gen("or", a, b, d)
    an = e.gen("and", a, b, d)
    nan = e.neg(an, d)
    return e.gen("and", o, nan, d, r)


Template = Callable[[MbaExpander, str, str, int, str], str]
TEMPLATES = {
    "add": [t_add_sub, t_add_not_sub, t_add_keyed],
    "sub": [t_sub_add, t_sub_not_add],
    "and": [t_and_add_or, t_and_or_xor, t_and_not_or],
    "or": [t_or_xor_and, t_or_add_and, t_or_not_and],
    "xor": [t_xor_sub, t_xor_sub_sum, t_xor_and_not],
}


def rewrite_instruction(line: str, rounds: int, seed: int, used: set, index: int) -> Optional[List[str]]:
    m = ASSIGN_RE.match(line)
    if not m:
        return None
    indent = m.group("indent")
    result = m.group("res")[1:]
    chunks = split_top_commas(m.group("rest"))
    if len(chunks) < 2:
        return None
    first = chunks[0].strip()
    bm = BINOP_RE.match(first)
    if not bm:
        return None
    op = bm.group("op")
    ty = bm.group("ty")
    if op not in MBA_OPS:
        return None
    vm = VEC_TYPE_RE.match(ty)
    if vm:
        lanes = int(vm.group(1))
        width = int(vm.group(2))
    else:
        sm = SCALAR_TYPE_RE.match(ty)
        if not sm:
            return None
        lanes = 1
        width = int(sm.group(1))
    a = bm.group("a").strip()
    b = chunks[1].strip()
    if not a or not b:
        return None
    meta: List[str] = []
    for chunk in chunks[2:]:
        s = chunk.strip()
        if META_CHUNK_RE.match(s):
            meta.append(s)
        else:
            return None
    rng = random.Random((seed ^ ((index + 1) * 2654435761)) & 0xFFFFFFFF)
    expander = MbaExpander(ty, lanes, width, rng, used)
    lines = expander.expand_root(op, a, b, rounds, result)
    if meta:
        lines[-1] += ", " + ", ".join(meta)
    return [indent + ln for ln in lines]


def mba_pass_text(ir: str, rounds: int = 2, seed: int = DEFAULT_SEED) -> Tuple[str, int]:
    lines = ir.splitlines()
    out: List[str] = []
    total = 0
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if not line.startswith("define "):
            out.append(line)
            i += 1
            continue
        func_lines: List[str] = []
        while i < n:
            func_lines.append(lines[i])
            if lines[i].startswith("}"):
                i += 1
                break
            i += 1
        fn_match = FUNC_NAME_RE.search(func_lines[0])
        fn_name = (fn_match.group(1) or fn_match.group(2)) if fn_match else ""
        func_seed = (zlib.crc32(fn_name.encode("utf-8")) ^ seed) & 0xFFFFFFFF
        used = {m[1:] for m in LOCAL_RE.findall("\n".join(func_lines))}
        new_func: List[str] = []
        for j, fl in enumerate(func_lines):
            if j == 0 or fl.startswith("}"):
                new_func.append(fl)
                continue
            rewritten = rewrite_instruction(fl, rounds, func_seed, used, j)
            if rewritten is None:
                new_func.append(fl)
            else:
                new_func.extend(rewritten)
                total += 1
        out.extend(new_func)
    return "\n".join(out) + ("\n" if ir.endswith("\n") else ""), total


def run_mba_pass(mod: llvm.ModuleRef, rounds: int = 2, seed: int = DEFAULT_SEED) -> Tuple[llvm.ModuleRef, int]:
    text = str(mod)
    new_text, count = mba_pass_text(text, rounds=rounds, seed=seed)
    out = llvm.parse_assembly(new_text)
    out.verify()
    return out, count
