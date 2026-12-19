import random
import re
import zlib
from typing import List, Optional, Tuple

import llvmlite.binding as llvm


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
SUBST_OPS = ("add", "sub", "and", "or", "xor")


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


def format_const(value: int, lanes: int, width: int) -> str:
    elem = ("true" if (value & 1) else "false") if width == 1 else str(value)
    if lanes == 1:
        return elem
    return "<" + ", ".join([f"i{width} {elem}"] * lanes) + ">"


def parse_type(ty: str) -> Tuple[int, int]:
    vm = VEC_TYPE_RE.match(ty)
    if vm:
        return int(vm.group(1)), int(vm.group(2))
    sm = SCALAR_TYPE_RE.match(ty)
    if sm:
        return 1, int(sm.group(1))
    raise ValueError(ty)


def fresh_name(used: set, prng: random.Random) -> str:
    while True:
        name = f"u{prng.getrandbits(32):08x}"
        if name not in used:
            used.add(name)
            return name


def subst_sequence(op: str, ty: str, lanes: int, width: int, a: str, b: str,
                   result: str, fresh, prng: random.Random) -> List[str]:
    def c(v: int) -> str:
        return format_const(v, lanes, width)

    lines: List[str] = []
    if op == "add":
        t = fresh()
        lines.append(f"%{t} = sub {ty} {c(0)}, {b}")
        lines.append(f"%{result} = sub {ty} {a}, %{t}")
    elif op == "sub":
        t1, t2 = fresh(), fresh()
        lines.append(f"%{t1} = xor {ty} {b}, {c(-1)}")
        lines.append(f"%{t2} = add {ty} %{t1}, {c(1)}")
        lines.append(f"%{result} = add {ty} {a}, %{t2}")
    elif op == "and":
        t1, t2 = fresh(), fresh()
        lines.append(f"%{t1} = xor {ty} {a}, {b}")
        lines.append(f"%{t2} = or {ty} {a}, {b}")
        lines.append(f"%{result} = xor {ty} %{t1}, %{t2}")
    elif op == "or":
        t1, t2 = fresh(), fresh()
        lines.append(f"%{t1} = xor {ty} {a}, {b}")
        lines.append(f"%{t2} = and {ty} {a}, {b}")
        lines.append(f"%{result} = xor {ty} %{t1}, %{t2}")
    elif op == "xor":
        if width == 1:
            t1, t2 = fresh(), fresh()
            lines.append(f"%{t1} = or {ty} {a}, {b}")
            lines.append(f"%{t2} = and {ty} {a}, {b}")
            lines.append(f"%{result} = sub {ty} %{t1}, %{t2}")
        else:
            t1, t2, t3 = fresh(), fresh(), fresh()
            lines.append(f"%{t1} = add {ty} {a}, {b}")
            lines.append(f"%{t2} = and {ty} {a}, {b}")
            lines.append(f"%{t3} = shl {ty} %{t2}, {c(1)}")
            lines.append(f"%{result} = sub {ty} %{t1}, %{t3}")
    return lines


def rewrite_line(line: str, used: set, prng: random.Random) -> Optional[List[str]]:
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
    if op not in SUBST_OPS:
        return None
    ty = bm.group("ty")
    lanes, width = parse_type(ty)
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
    def fresh() -> str:
        return fresh_name(used, prng)
    lines = subst_sequence(op, ty, lanes, width, a, b, result, fresh, prng)
    if meta:
        lines[-1] += ", " + ", ".join(meta)
    return [indent + ln for ln in lines]


def subst_text(ir: str, seed: int = DEFAULT_SEED) -> Tuple[str, int]:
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
        fm = FUNC_NAME_RE.search(func_lines[0])
        fn = (fm.group(1) or fm.group(2)) if fm else ""
        func_seed = (zlib.crc32(fn.encode("utf-8")) ^ seed) & 0xFFFFFFFF
        used = {m[1:] for m in LOCAL_RE.findall("\n".join(func_lines))}
        new_func: List[str] = []
        for j, fl in enumerate(func_lines):
            if j == 0 or fl.startswith("}"):
                new_func.append(fl)
                continue
            prng = random.Random((func_seed ^ ((j + 1) * 2246822519)) & 0xFFFFFFFF)
            rewritten = rewrite_line(fl, used, prng)
            if rewritten is None:
                new_func.append(fl)
            else:
                new_func.extend(rewritten)
                total += 1
        out.extend(new_func)
    return "\n".join(out) + ("\n" if ir.endswith("\n") else ""), total


def run_subst_pass(mod: llvm.ModuleRef, seed: int = DEFAULT_SEED) -> Tuple[llvm.ModuleRef, int]:
    text, count = subst_text(str(mod), seed=seed)
    out = llvm.parse_assembly(text)
    out.verify()
    return out, count
