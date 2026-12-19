import random
import re
import zlib
from typing import Dict, List, Optional, Tuple

import llvmlite.binding as llvm


LOCAL_RE = re.compile(r"%[-A-Za-z$._0-9]+")
QUOTED_LOCAL_RE = re.compile(r'%(?:"(?:\\.|[^"])*"|[-A-Za-z$._0-9]+)')
LABEL_RE = re.compile(r'^(?P<label>"(?:\\.|[^"])*"|[-A-Za-z$._0-9]+)\s*:(?:\s*;.*)?$')
ALLOCA_RE = re.compile(r'^\s*(?P<res>' + QUOTED_LOCAL_RE.pattern + r')\s*=\s*alloca\b')
RET_RE = re.compile(r'^\s*ret\b')
FUNC_NAME_RE = re.compile(r'@(?:"((?:\\.|[^"])*)"|([-\w.$]+))')
SECTION_RE = re.compile(r'section\s+"\.text\.merge"')

SKIP_CONSTRUCTS = (
    " invoke ", " landingpad", " resume ", " catchswitch", " catchpad",
    " cleanuppad", " cleanupret", " phi ", " musttail ", " naked",
    " coro.", " gc.statepoint", " llvm.localescape", " llvm.localrecover",
    " stacksave", " stackrestore", " va_arg", " asm ",
)
DEFAULT_SEED = 0xC0FFEE


def is_label_line(s: str) -> bool:
    st = s.strip()
    if not st or st.startswith(("%", "!", "@", ";")):
        return False
    return bool(LABEL_RE.match(st))


def fresh_local(used: set, prng: random.Random, prefix: str) -> str:
    while True:
        name = f"%{prefix}{prng.getrandbits(32):08x}"
        if name[1:] not in used:
            used.add(name[1:])
            return name


def fresh_label(labels: set, prng: random.Random, prefix: str) -> str:
    while True:
        name = f"__{prefix}_{prng.getrandbits(32):08x}"
        if name not in labels:
            labels.add(name)
            return name


def process_function(lines: List[str], used: set, labels: set, prng: random.Random,
                     stats: Dict[str, int], allow_canary: bool) -> List[str]:
    if len(lines) < 2:
        return lines
    header = lines[0]
    body = lines[1:-1]
    closing = lines[-1]
    full = "\n".join(lines)

    entry_start = 1 if (body and is_label_line(body[0])) else 0
    first_label_after_entry = None
    for idx in range(entry_start, len(body)):
        if is_label_line(body[idx]):
            first_label_after_entry = idx
            break
    entry_end = first_label_after_entry if first_label_after_entry is not None else len(body)

    alloca_flags = [bool(ALLOCA_RE.match(body[idx])) for idx in range(len(body))]
    k = 0
    while k < len(body):
        if not alloca_flags[k] or not (entry_start <= k < entry_end):
            k += 1
            continue
        run = [k]
        j = k + 1
        while j < entry_end and alloca_flags[j]:
            run.append(j)
            j += 1
        movable = []
        for idx in run:
            m = ALLOCA_RE.match(body[idx])
            if m and not re.fullmatch(r"%\d+", m.group("res")):
                movable.append(idx)
        if len(movable) > 1:
            lines_to_shuffle = [body[idx] for idx in movable]
            prng.shuffle(lines_to_shuffle)
            for idx, ln in zip(movable, lines_to_shuffle):
                body[idx] = ln
        k = j

    prelude: List[str] = []
    pad_count = prng.randint(1, 3)
    for _ in range(pad_count):
        pad = fresh_local(used, prng, "pad_")
        size = prng.randint(8, 96)
        prelude.append(f"  {pad} = alloca [{size} x i8], align 16")
        prelude.append(f"  store volatile i8 0, ptr {pad}, align 1")
        stats["padding"] += 1

    canary_slot: Optional[str] = None
    canary_value: Optional[int] = None
    has_ret = any(RET_RE.match(ln) for ln in body)
    if allow_canary and has_ret:
        canary_slot = fresh_local(used, prng, "can_")
        canary_value = prng.randrange(-(1 << 61), 1 << 61)
        prelude.append(f"  {canary_slot} = alloca i64, align 8")
        prelude.append(f"  store i64 {canary_value}, ptr {canary_slot}, align 8")
        stats["canaries"] += 1

    body = body[:entry_start] + prelude + body[entry_start:]

    if canary_slot is not None and canary_value is not None:
        new_body: List[str] = []
        for ln in body:
            if RET_RE.match(ln):
                ld = fresh_local(used, prng, "cld_")
                ok = fresh_local(used, prng, "cok_")
                pass_lbl = fresh_label(labels, prng, "canpass")
                fail_lbl = fresh_label(labels, prng, "canfail")
                new_body.append(f"  {ld} = load i64, ptr {canary_slot}, align 8")
                new_body.append(f"  {ok} = icmp eq i64 {ld}, {canary_value}")
                new_body.append(f"  br i1 {ok}, label %{pass_lbl}, label %{fail_lbl}")
                new_body.append(f"{pass_lbl}:")
                new_body.append(ln if ln.startswith("  ") else "  " + ln.strip())
                new_body.append(f"{fail_lbl}:")
                new_body.append("  call void @llvm.trap()")
                new_body.append("  unreachable")
            else:
                new_body.append(ln)
        body = new_body

    stats["functions"] += 1
    return [header] + body + [closing]


def stacklayout_text(ir: str, seed: int = DEFAULT_SEED, include_all: bool = False) -> Tuple[str, Dict[str, int]]:
    lines = ir.splitlines()
    stats = {"functions": 0, "padding": 0, "canaries": 0}
    out: List[str] = []
    needs_trap = False
    had_trap = "@llvm.trap" in ir
    i = 0
    n = len(lines)
    plus_idx = 0
    while i < n:
        line = lines[i]
        if line.startswith("define "):
            func_lines = [line]
            i += 1
            while i < n:
                func_lines.append(lines[i])
                if lines[i].startswith("}"):
                    i += 1
                    break
                i += 1
            header = func_lines[0]
            fm = FUNC_NAME_RE.search(header)
            fname = (fm.group(1) or fm.group(2)) if fm else ""
            selected = include_all or bool(SECTION_RE.search(header)) or fname in ("main", "__merge_dispatch") or fname.startswith("__merge_dispatch_")
            body_text = "\n".join(func_lines)
            blocked = any(bad in body_text for bad in SKIP_CONSTRUCTS) or "optnone" in header
            if selected and not blocked:
                used = set(LOCAL_RE.findall(body_text))
                used = {u[1:] for u in used}
                labels = set()
                for fl in func_lines[1:-1]:
                    lm = LABEL_RE.match(fl.strip())
                    if lm:
                        labels.add(lm.group("label").strip('"'))
                func_seed = (zlib.crc32(fname.encode("utf-8")) ^ seed ^ (plus_idx * 2654435761)) & 0xFFFFFFFF
                prng = random.Random(func_seed)
                before_can = stats["canaries"]
                processed = process_function(func_lines, used, labels, prng, stats, allow_canary=True)
                if stats["canaries"] > before_can:
                    needs_trap = True
                out.extend(processed)
                plus_idx += 1
            else:
                out.extend(func_lines)
            continue
        out.append(line)
        i += 1
    if needs_trap and not had_trap:
        out.append("declare void @llvm.trap()")
    return "\n".join(out) + ("\n" if ir.endswith("\n") else ""), stats


def run_stacklayout_pass(mod: llvm.ModuleRef, seed: int = DEFAULT_SEED, include_all: bool = False) -> Tuple[llvm.ModuleRef, Dict[str, int]]:
    text, stats = stacklayout_text(str(mod), seed=seed, include_all=include_all)
    out = llvm.parse_assembly(text)
    out.verify()
    return out, stats
