import re
from typing import Dict, List, Optional, Tuple

import llvmlite.binding as llvm


LOCAL_RE = re.compile(r"%[-A-Za-z$._0-9]+")
META_CHUNK_RE = re.compile(r"^![-\w.$]+\s+!")
ASSIGN_RE = re.compile(r'^(?P<indent>\s*)(?P<res>%[-A-Za-z$._0-9]+)\s*=\s*(?P<rest>.*)$')
SCALAR_BINOP_RE = re.compile(
    r"^(?P<op>add|sub|and|or|xor)"
    r"(?P<flags>(?:\s+(?:nuw|nsw|exact|nneg|disjoint))+)?"
    r"\s+(?P<ty>i(?P<bits>\d+))\s+(?P<a>.+)$"
)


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


def parse_scalar_binop(line: str) -> Optional[Dict[str, object]]:
    am = ASSIGN_RE.match(line)
    if not am:
        return None
    chunks = split_top_commas(am.group("rest"))
    if len(chunks) < 2:
        return None
    first = chunks[0].strip()
    bm = SCALAR_BINOP_RE.match(first)
    if not bm:
        return None
    b = chunks[1].strip()
    a = bm.group("a").strip()
    if not a or not b:
        return None
    meta: List[str] = []
    for chunk in chunks[2:]:
        s = chunk.strip()
        if META_CHUNK_RE.match(s):
            meta.append(s)
        else:
            return None
    return {
        "indent": am.group("indent"),
        "res": am.group("res")[1:],
        "op": bm.group("op"),
        "ty": bm.group("ty"),
        "bits": int(bm.group("bits")),
        "a": a,
        "b": b,
        "meta": meta,
    }


def vectorize_scalar_text(ir: str) -> Tuple[str, int]:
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
        used = {m[1:] for m in LOCAL_RE.findall("\n".join(func_lines))}
        counter = [0]

        def fresh() -> str:
            while True:
                counter[0] += 1
                name = f"x{counter[0]:x}{len(func_lines):x}"
                if name not in used:
                    used.add(name)
                    return name

        new_func: List[str] = []
        j = 0
        while j < len(func_lines):
            fl = func_lines[j]
            if j == 0 or fl.startswith("}"):
                new_func.append(fl)
                j += 1
                continue
            info = parse_scalar_binop(fl)
            if info is None:
                new_func.append(fl)
                j += 1
                continue
            bits = int(info["bits"])
            lanes = 4 if bits <= 32 else 2
            group = [info]
            k = j + 1
            while len(group) < lanes and k < len(func_lines):
                nxt = parse_scalar_binop(func_lines[k])
                if not nxt or nxt["op"] != info["op"] or nxt["ty"] != info["ty"]:
                    break
                if any(nxt["a"] == g["res"] or nxt["b"] == g["res"] for g in group):
                    break
                group.append(nxt)
                k += 1
            indent = str(info["indent"])
            ty = str(info["ty"])
            op = str(info["op"])
            vec_ty = f"<{lanes} x {ty}>"
            va_prev: Optional[str] = None
            vb_prev: Optional[str] = None
            for lane, g in enumerate(group):
                idx = f"i32 {lane}"
                base_a = "zeroinitializer" if lane == 0 else f"%{va_prev}"
                base_b = "zeroinitializer" if lane == 0 else f"%{vb_prev}"
                va = fresh()
                vb = fresh()
                new_func.append(f"{indent}%{va} = insertelement {vec_ty} {base_a}, {ty} {g['a']}, {idx}")
                new_func.append(f"{indent}%{vb} = insertelement {vec_ty} {base_b}, {ty} {g['b']}, {idx}")
                va_prev, vb_prev = va, vb
            vo = fresh()
            new_func.append(f"{indent}%{vo} = {op} {vec_ty} %{va_prev}, %{vb_prev}")
            for lane, g in enumerate(group):
                meta = g["meta"]
                suffix = ", " + ", ".join(meta) if meta else ""
                new_func.append(f"{indent}%{g['res']} = extractelement {vec_ty} %{vo}, i32 {lane}{suffix}")
                total += 1
            j = k
        out.extend(new_func)
    return "\n".join(out) + ("\n" if ir.endswith("\n") else ""), total


def run_vectorize_pass(mod: llvm.ModuleRef) -> Tuple[llvm.ModuleRef, int]:
    text, count = vectorize_scalar_text(str(mod))
    out = llvm.parse_assembly(text)
    out.verify()
    return out, count
