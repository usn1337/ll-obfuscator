import re
from typing import Callable, Dict, List, Optional, Tuple

import llvmlite.binding as llvm


LOCAL_TOKEN = r'%(?:"(?:\\.|[^"])*"|[-A-Za-z$._0-9]+)'
LOCAL_RE = re.compile(LOCAL_TOKEN)
ASSIGN_RE = re.compile(r'^(?P<res>' + LOCAL_TOKEN + r')\s*=\s*(?P<rest>.+)$')
LABEL_RE = re.compile(r'^(?P<label>"(?:\\.|[^"])*"|[-A-Za-z$._0-9]+)\s*:(?:\s*;.*)?$')
SCAN_RE = re.compile(r'"(?:\\.|[^"\\])*"|' + LOCAL_TOKEN)
META_TAIL_RE = re.compile(r'(?:,\s*![-\w.$]+\s+![-\w.$"]+)+$')
FUNC_NAME_RE = re.compile(r'@(?:"((?:\\.|[^"])*)"|([-\w.$]+))')
SECTION_RE = re.compile(r'section\s+"\.text\.merge"')
TYPE_SIMPLE_RE = re.compile(r'^(?:i\d+|ptr|half|bfloat|float|double)$')
TYPE_SIMPLE_OR_VOID_RE = re.compile(r'^(?:i\d+|ptr|half|bfloat|float|double|void)$')

BINOP_OPS = {
    "add", "sub", "mul", "sdiv", "udiv", "srem", "urem", "shl", "lshr", "ashr",
    "and", "or", "xor", "fadd", "fsub", "fmul", "fdiv", "frem", "fneg",
}
CAST_OPS = {
    "zext", "sext", "trunc", "ptrtoint", "inttoptr", "bitcast", "addrspacecast",
    "fptrunc", "fpext", "fptoui", "fptosi", "uitofp", "sitofp",
}
OP_FLAGS = {
    "nuw", "nsw", "exact", "nneg", "disjoint", "fast", "nnan", "ninf", "nsz",
    "arcp", "contract", "afn", "reassoc",
}
BAD_SUBSTRINGS = (
    " invoke ", " landingpad", " catchswitch", " catchpad", " cleanuppad",
    " cleanupret", " resume ", " indirectbr ", " callbr ", " musttail ",
    " va_arg", " va_start", " va_end", " va_copy", " coro.", " gc.statepoint",
    " llvm.eh.", " asm ", " phi ", " switch ", " blockaddress", " extractvalue",
    " insertvalue", " shufflevector", " extractelement", " insertelement",
    " llvm.localescape", " llvm.localrecover", " stacksave", " stackrestore",
)
FORBIDDEN_PARAM_ATTRS = ("byval", "byref", "sret", "inalloca", "preallocated", "swifterror", "nest")


class Unsupported(Exception):
    pass


class Slot:
    def __init__(self, type_: str, id_: int):
        self.type = type_
        self.id = id_
        self.offset = 0
        self.ptr_name = f"%__mfp_{id_}"


class Block:
    def __init__(self, label: Optional[str]):
        self.label = label
        self.lines: List[str] = []


class Plan:
    def __init__(self, name: str, header: str):
        self.name = name
        self.header = header
        self.ret_type: str = "void"
        self.params: List[Dict[str, str]] = []
        self.blocks: List[Block] = []
        self.arg_slots: Dict[str, Slot] = {}
        self.value_slots: Dict[str, Slot] = {}
        self.ret_slot: Optional[Slot] = None
        self.slot_order: List[Slot] = []
        self.alloca_map: Dict[str, str] = {}
        self.alloca_lines: List[Tuple[str, str]] = []
        self.label_to_state: Dict[str, int] = {}
        self.block_states: List[int] = []
        self.entry_state = 0
        self.result_types: Dict[str, str] = {}


def strip_meta_tail(text: str) -> str:
    return META_TAIL_RE.sub("", text).strip()


def norm_label(text: str) -> str:
    t = text.strip()
    if t.startswith("%"):
        t = t[1:]
    if len(t) >= 2 and t[0] == '"' and t[-1] == '"':
        t = t[1:-1]
    return t


def scan_local_refs(text: str) -> List[str]:
    refs: List[str] = []
    for m in SCAN_RE.finditer(text):
        s = m.group(0)
        if s.startswith("%"):
            refs.append(s)
    return refs


def type_layout(ty: str) -> Tuple[int, int]:
    if ty == "ptr":
        return 8, 8
    if ty == "half":
        return 2, 2
    if ty == "bfloat":
        return 2, 2
    if ty == "float":
        return 4, 4
    if ty == "double":
        return 8, 8
    m = re.match(r"^i(\d+)$", ty)
    if m:
        bits = int(m.group(1))
        size = max(1, (bits + 7) // 8)
        align = 1
        while align < size and align < 8:
            align *= 2
        return size, align
    raise Unsupported(f"layout of type {ty} is unsupported")


def simple_type(tok: str) -> Optional[str]:
    tok = tok.strip(",()[]")
    if TYPE_SIMPLE_RE.match(tok):
        return tok
    return None


def parse_header(header: str) -> Tuple[str, str, List[Dict[str, str]]]:
    fm = FUNC_NAME_RE.search(header)
    if not fm:
        raise Unsupported("function name not found")
    name = fm.group(1) or fm.group(2)
    prefix = header[: fm.start()]
    suffix_start = fm.end()
    paren = header.find("(", suffix_start)
    if paren < 0:
        raise Unsupported("parameter list not found")
    depth = 0
    close = -1
    for idx in range(paren, len(header)):
        if header[idx] == "(":
            depth += 1
        elif header[idx] == ")":
            depth -= 1
            if depth == 0:
                close = idx
                break
    if close < 0:
        raise Unsupported("unterminated parameter list")
    ret_type = "void"
    for tok in re.findall(r'[A-Za-z$._0-9]+|\{[^}]*\}|<[^>]*>|\[[^\]]*\]', prefix):
        if TYPE_SIMPLE_OR_VOID_RE.match(tok):
            ret_type = tok
        elif tok.startswith(("{", "<", "[")):
            raise Unsupported("aggregate/vector return type")
    if ret_type == "void":
        pass
    elif not TYPE_SIMPLE_RE.match(ret_type):
        raise Unsupported(f"unsupported return type {ret_type}")
    inner = header[paren + 1 : close]
    param_chunks = split_top_commas(inner) if inner.strip() else []
    params: List[Dict[str, str]] = []
    for chunk in param_chunks:
        c = chunk.strip()
        if not c:
            continue
        if c == "..." or "..." in c:
            raise Unsupported("variadic function")
        for bad in FORBIDDEN_PARAM_ATTRS:
            if re.search(r"\b" + bad + r"\b", c):
                raise Unsupported(f"parameter attribute {bad}")
        cleaned = re.sub(r"\([^)]*\)", " ", c)
        ptype = None
        for tok in cleaned.split():
            st = simple_type(tok)
            if st:
                ptype = st
                break
            if tok.startswith(("{", "<", "[")):
                raise Unsupported("aggregate/vector parameter")
        if ptype is None:
            raise Unsupported(f"cannot parse parameter type: {c}")
        names = [t for t in cleaned.split() if t.startswith("%")]
        if not names:
            raise Unsupported(f"unnamed parameter: {c}")
        pname = names[-1]
        params.append({"type": ptype, "name": pname})
    return name, ret_type, params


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


def parse_result_type(opcode: str, rest: str) -> str:
    tokens = rest.split()
    if opcode in BINOP_OPS:
        idx = 1
        while idx < len(tokens) and tokens[idx] in OP_FLAGS:
            idx += 1
        if idx >= len(tokens):
            raise Unsupported(f"cannot parse result type for {opcode}")
        st = simple_type(tokens[idx])
        if not st:
            raise Unsupported(f"unsupported result type for {opcode}: {tokens[idx]}")
        return st
    if opcode in ("icmp", "fcmp"):
        return "i1"
    if opcode == "getelementptr":
        return "ptr"
    if opcode == "load":
        idx = 1
        while idx < len(tokens) and tokens[idx] in ("volatile", "atomic"):
            idx += 1
        if idx >= len(tokens):
            raise Unsupported("cannot parse load type")
        st = simple_type(tokens[idx])
        if not st:
            raise Unsupported(f"unsupported load type {tokens[idx]}")
        return st
    if opcode == "select":
        body = rest.strip()[len("select"):].strip()
        chunks = split_top_commas(body)
        if len(chunks) < 2:
            raise Unsupported("cannot parse select")
        toks = chunks[1].strip().split()
        if not toks:
            raise Unsupported("cannot parse select type")
        st = simple_type(toks[0])
        if not st:
            raise Unsupported(f"unsupported select type {toks[0]}")
        return st
    if opcode == "call":
        for tok in tokens[1:]:
            if tok in ("void",):
                raise Unsupported("assigned void call")
            if tok.startswith(("{", "<", "[")):
                raise Unsupported("aggregate/vector call return")
            st = simple_type(tok)
            if st:
                return st
        raise Unsupported("cannot parse call return type")
    if opcode in CAST_OPS:
        idx = None
        for i, tok in enumerate(tokens):
            if tok == "to":
                idx = i + 1
                break
        if idx is None or idx >= len(tokens):
            raise Unsupported(f"cannot parse cast type for {opcode}")
        st = simple_type(tokens[idx])
        if not st:
            raise Unsupported(f"unsupported cast type {tokens[idx]}")
        return st
    if opcode == "freeze":
        if len(tokens) < 2:
            raise Unsupported("cannot parse freeze type")
        st = simple_type(tokens[1])
        if not st:
            raise Unsupported("unsupported freeze type")
        return st
    raise Unsupported(f"unsupported result-producing opcode {opcode}")


def parse_terminator(text: str, plan: Plan) -> Dict[str, object]:
    ts = strip_meta_tail(text)
    if ts == "unreachable":
        return {"kind": "unreachable"}
    if ts.startswith("ret "):
        rest = ts[4:].strip()
        if rest == "void":
            if plan.ret_type != "void":
                raise Unsupported("ret void in non-void function")
            return {"kind": "ret_void"}
        toks = rest.split(None, 1)
        if len(toks) < 2:
            raise Unsupported("malformed ret")
        st = simple_type(toks[0])
        if not st:
            raise Unsupported("unsupported ret type")
        if st != plan.ret_type:
            raise Unsupported("ret type mismatch")
        return {"kind": "ret", "type": st, "value": toks[1].strip()}
    if ts.startswith("br "):
        m = re.match(r'^br\s+label\s+' + LOCAL_TOKEN + r'$', ts)
        if m:
            return {"kind": "br", "target": norm_label(m.group(0).split()[-1])}
        m = re.match(
            r'^br\s+i1\s+(?P<cond>.+?),\s*label\s+(?P<a>' + LOCAL_TOKEN + r'),\s*label\s+(?P<b>' + LOCAL_TOKEN + r')$',
            ts,
        )
        if m:
            return {
                "kind": "cbr",
                "cond": m.group("cond").strip(),
                "a": norm_label(m.group("a")),
                "b": norm_label(m.group("b")),
            }
        raise Unsupported(f"unsupported branch: {ts}")
    raise Unsupported(f"missing terminator: {ts}")


def analyze_function(header: str, body: List[str]) -> Plan:
    name, ret_type, params = parse_header(header)
    plan = Plan(name, header)
    plan.ret_type = ret_type
    plan.params = params

    current: Optional[Block] = None
    for raw in body:
        s = raw.strip()
        if not s:
            continue
        lm = LABEL_RE.match(s)
        if lm and not s.startswith(("%", "!", "@")):
            label = norm_label(lm.group("label"))
            current = Block(label)
            plan.blocks.append(current)
            continue
        if current is None:
            current = Block(None)
            plan.blocks.append(current)
        current.lines.append(raw)
    if not plan.blocks:
        raise Unsupported("empty function")

    full_body = "\n".join(body)
    for bad in BAD_SUBSTRINGS:
        if bad in full_body:
            raise Unsupported(f"contains unsupported construct {bad.strip()}")

    label_keys = {b.label for b in plan.blocks if b.label is not None}
    defined: Dict[str, str] = {}
    for p in plan.params:
        defined[p["name"]] = p["type"]
    alloca_names = set()
    terminators: List[Tuple[int, Dict[str, object]]] = []
    slot_specs: List[Tuple[str, str]] = []
    for p in plan.params:
        slot_specs.append((p["name"], p["type"]))
    if ret_type != "void":
        slot_specs.append(("__ret__", ret_type))
    slot_seen = {k for k, _ in slot_specs}

    for bi, block in enumerate(plan.blocks):
        if not block.lines:
            raise Unsupported("empty block")
        for li, raw in enumerate(block.lines):
            s = raw.strip()
            if not s or s.startswith(";"):
                continue
            ts = strip_meta_tail(s)
            is_term = (
                ts == "unreachable"
                or ts.startswith("ret ")
                or ts.startswith("br ")
            )
            if is_term:
                if li != len(block.lines) - 1:
                    raise Unsupported("terminator in middle of block")
                term = parse_terminator(ts, plan)
                if term["kind"] in ("br",):
                    if term["target"] not in label_keys:
                        raise Unsupported(f"unknown label {term['target']}")
                elif term["kind"] == "cbr":
                    for key in ("a", "b"):
                        if term[key] not in label_keys:
                            raise Unsupported(f"unknown label {term[key]}")
                    for ref in scan_local_refs(str(term["cond"])):
                        if ref not in defined and ref not in alloca_names:
                            raise Unsupported(f"unknown local {ref}")
                elif term["kind"] == "ret":
                    for ref in scan_local_refs(str(term["value"])):
                        if ref not in defined and ref not in alloca_names:
                            raise Unsupported(f"unknown local {ref}")
                terminators.append((bi, term))
                continue
            am = ASSIGN_RE.match(s)
            if am:
                res = am.group("res")
                rest = am.group("rest").strip()
                opcode = rest.split()[0]
                if opcode == "alloca":
                    if bi != 0:
                        raise Unsupported("alloca outside entry block")
                    if res in defined or res in alloca_names:
                        raise Unsupported(f"duplicate local {res}")
                    if scan_local_refs(rest):
                        raise Unsupported("dynamic alloca count")
                    new_tok = f"%__ma_{len(plan.alloca_lines)}"
                    plan.alloca_lines.append((new_tok, rest))
                    plan.alloca_map[res] = new_tok
                    alloca_names.add(res)
                    continue
                if res in defined:
                    raise Unsupported(f"duplicate local {res}")
                rtype = parse_result_type(opcode, rest)
                defined[res] = rtype
                plan.result_types[res] = rtype
                if res not in slot_seen:
                    slot_specs.append((res, rtype))
                    slot_seen.add(res)
                for ref in scan_local_refs(rest):
                    if ref not in defined and ref not in alloca_names:
                        raise Unsupported(f"unknown local {ref}")
                continue
            opcode = s.split()[0]
            if opcode not in ("store", "call", "fence"):
                raise Unsupported(f"unsupported instruction {opcode}")
            for ref in scan_local_refs(s):
                if ref not in defined and ref not in alloca_names:
                    raise Unsupported(f"unknown local {ref}")
        last_s = strip_meta_tail(block.lines[-1].strip()) if block.lines else ""
        if not (
            last_s == "unreachable"
            or last_s.startswith("ret ")
            or last_s.startswith("br ")
        ):
            raise Unsupported("block does not end in terminator")

    if len(terminators) != len(plan.blocks):
        raise Unsupported("missing terminators")

    for key, ty in slot_specs:
        slot = Slot(ty, -1)
        plan.slot_order.append(slot)
        if key == "__ret__":
            plan.ret_slot = slot
        elif key in alloca_names:
            pass
        elif any(p["name"] == key for p in plan.params):
            plan.arg_slots[key] = slot
        else:
            plan.value_slots[key] = slot
    return plan


def assign_layout(plans: List[Plan]) -> int:
    next_slot = 0
    next_state = 1
    offset = 0
    for plan in plans:
        for slot in plan.slot_order:
            slot.id = next_slot
            slot.ptr_name = f"%__mfp_{next_slot}"
            size, align = type_layout(slot.type)
            offset = (offset + align - 1) // align * align
            slot.offset = offset
            offset += size
            next_slot += 1
        for block in plan.blocks:
            plan.block_states.append(next_state)
            if block.label is not None:
                plan.label_to_state[block.label] = next_state
            next_state += 1
        plan.entry_state = plan.block_states[0]
    total = (offset + 15) // 16 * 16
    return max(total, 16)


class NameGen:
    def __init__(self, prefix: str):
        self.prefix = prefix
        self.n = 0

    def __call__(self) -> str:
        self.n += 1
        return f"%{self.prefix}{self.n}"


def rewrite_with_loads(
    text: str,
    plan: Plan,
    emit: List[str],
    fresh: Callable[[], str],
    cache: Dict[str, str],
    indent: str = "  ",
) -> str:
    out_parts: List[str] = []
    pos = 0
    for m in SCAN_RE.finditer(text):
        out_parts.append(text[pos : m.start()])
        pos = m.end()
        tok = m.group(0)
        if not tok.startswith("%"):
            out_parts.append(tok)
            continue
        if tok in plan.alloca_map:
            out_parts.append(plan.alloca_map[tok])
            continue
        slot = plan.value_slots.get(tok) or plan.arg_slots.get(tok)
        if slot is None:
            raise Unsupported(f"unresolved local {tok} in {text}")
        if tok not in cache:
            tmp = fresh()
            emit.append(f"{indent}{tmp} = load {slot.type}, ptr {slot.ptr_name}")
            cache[tok] = tmp
        out_parts.append(cache[tok])
    out_parts.append(text[pos:])
    return "".join(out_parts)


def emit_term(term: Dict[str, object], plan: Plan, state_slot: str, dispatch: str,
              fresh: Callable[[], str]) -> List[str]:
    lines: List[str] = []
    kind = term["kind"]
    if kind == "unreachable":
        return ["  unreachable"]
    if kind == "ret_void":
        lines.append(f"  store i32 0, ptr {state_slot}")
        lines.append(f"  br label %{dispatch}")
        return lines
    if kind == "ret":
        cache: Dict[str, str] = {}
        val = rewrite_with_loads(str(term["value"]), plan, lines, fresh, cache)
        if plan.ret_slot is None:
            raise Unsupported("missing return slot")
        lines.append(f"  store {plan.ret_type} {val}, ptr {plan.ret_slot.ptr_name}")
        lines.append(f"  store i32 0, ptr {state_slot}")
        lines.append(f"  br label %{dispatch}")
        return lines
    if kind == "br":
        target = str(term["target"])
        if target not in plan.label_to_state:
            raise Unsupported(f"unknown label {target}")
        sid = plan.label_to_state[target]
        lines.append(f"  store i32 {sid}, ptr {state_slot}")
        lines.append(f"  br label %{dispatch}")
        return lines
    if kind == "cbr":
        cache = {}
        cond = rewrite_with_loads(str(term["cond"]), plan, lines, fresh, cache)
        a = plan.label_to_state.get(str(term["a"]))
        b = plan.label_to_state.get(str(term["b"]))
        if a is None or b is None:
            raise Unsupported("unknown branch label")
        tmp = fresh()
        lines.append(f"  {tmp} = select i1 {cond}, i32 {a}, i32 {b}")
        lines.append(f"  store i32 {tmp}, ptr {state_slot}")
        lines.append(f"  br label %{dispatch}")
        return lines
    raise Unsupported(f"unknown terminator kind {kind}")


def emit_state_block(block: Block, block_id: int, plan: Plan, state_slot: str,
                     dispatch: str, fresh: Callable[[], str]) -> List[str]:
    lines: List[str] = [f"__ms_{block_id}:"]
    for raw in block.lines:
        s = raw.strip()
        if not s or s.startswith(";"):
            continue
        ts = strip_meta_tail(s)
        is_term = ts == "unreachable" or ts.startswith("ret ") or ts.startswith("br ")
        if is_term:
            term = parse_terminator(ts, plan)
            lines.extend(emit_term(term, plan, state_slot, dispatch, fresh))
            continue
        am = ASSIGN_RE.match(s)
        if am:
            res = am.group("res")
            rest = am.group("rest").strip()
            if res in plan.alloca_map:
                continue
            cache: Dict[str, str] = {}
            loads: List[str] = []
            new_rest = rewrite_with_loads(rest, plan, loads, fresh, cache)
            lines.extend(loads)
            tmp = fresh()
            lines.append(f"  {tmp} = {new_rest}")
            slot = plan.value_slots[res]
            lines.append(f"  store {slot.type} {tmp}, ptr {slot.ptr_name}")
            continue
        cache = {}
        loads = []
        new_line = rewrite_with_loads(s, plan, loads, fresh, cache)
        lines.extend(loads)
        lines.append(f"  {new_line}")
    return lines


def emit_thunk(plan: Plan, dispatcher: str, frame_size: int) -> List[str]:
    lines = [plan.header]
    lines.append(f"  %__mf = alloca [{frame_size} x i8], align 16")
    for i, p in enumerate(plan.params):
        slot = plan.arg_slots[p["name"]]
        lines.append(f"  %__mp{i} = getelementptr inbounds i8, ptr %__mf, i32 {slot.offset}")
        lines.append(f"  store {p['type']} {p['name']}, ptr %__mp{i}")
    lines.append(f"  call void @{dispatcher}(ptr %__mf, i32 {plan.entry_state})")
    if plan.ret_type != "void":
        assert plan.ret_slot is not None
        lines.append(f"  %__mrp = getelementptr inbounds i8, ptr %__mf, i32 {plan.ret_slot.offset}")
        lines.append(f"  %__mrv = load {plan.ret_type}, ptr %__mrp")
        lines.append(f"  ret {plan.ret_type} %__mrv")
    else:
        lines.append("  ret void")
    lines.append("}")
    return lines


def emit_dispatcher(plans: List[Plan], dispatcher: str, frame_size: int) -> List[str]:
    fresh = NameGen("__mk")
    state_slot = "%__mst_slot"
    lines = [f"define internal void @{dispatcher}(ptr %__mframe, i32 %__mstate) {{"]
    lines.append("__mentry:")
    lines.append(f"  {state_slot} = alloca i32, align 4")
    lines.append(f"  store i32 %__mstate, ptr {state_slot}")
    seen_slots = set()
    for plan in plans:
        for slot in plan.slot_order:
            if slot.id in seen_slots:
                continue
            seen_slots.add(slot.id)
            lines.append(f"  {slot.ptr_name} = getelementptr inbounds i8, ptr %__mframe, i32 {slot.offset}")
    for plan in plans:
        for new_tok, rest in plan.alloca_lines:
            lines.append(f"  {new_tok} = {rest}")
    lines.append("  br label %__mdispatch")
    lines.append("__mdispatch:")
    lines.append(f"  %__mst = load i32, ptr {state_slot}")
    lines.append("  switch i32 %__mst, label %__mtrap [")
    lines.append("    i32 0, label %__mexit")
    for plan in plans:
        for block, sid in zip(plan.blocks, plan.block_states):
            lines.append(f"    i32 {sid}, label %__ms_{sid}")
    lines.append("  ]")
    lines.append("__mexit:")
    lines.append("  ret void")
    lines.append("__mtrap:")
    lines.append("  unreachable")
    for plan in plans:
        for block, sid in zip(plan.blocks, plan.block_states):
            lines.extend(emit_state_block(block, sid, plan, state_slot, "__mdispatch", fresh))
    lines.append("}")
    return lines


def merge_text(ir: str) -> Tuple[str, int, int, List[str]]:
    lines = ir.splitlines()
    records: List[Tuple[str, object, List[str]]] = []
    plans: List[Plan] = []
    skipped: List[str] = []
    i = 0
    n = len(lines)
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
            if SECTION_RE.search(header):
                body = func_lines[1:-1]
                try:
                    plan = analyze_function(header, body)
                    plans.append(plan)
                    records.append(("plan", plan, func_lines))
                except Unsupported as exc:
                    skipped.append(f"{header.split('{')[0].strip()}: {exc}")
                    records.append(("raw", None, func_lines))
            else:
                records.append(("raw", None, func_lines))
            continue
        records.append(("raw", None, [line]))
        i += 1

    if not plans:
        return ir, 0, 0, skipped

    # Ensure alloca names and per-function token names are globally unique in dispatcher
    idx = 0
    for plan in plans:
        idx += 1
        new_alloca_map: Dict[str, str] = {}
        for ai, (tok, rest) in enumerate(plan.alloca_lines):
            nt = f"%__ma_{idx}_{ai}"
            new_alloca_map[tok] = nt
        for old, nt in plan.alloca_map.items():
            plan.alloca_map[old] = new_alloca_map[nt]
        plan.alloca_lines = [(new_alloca_map[tok], rest) for tok, rest in plan.alloca_lines]

    frame_size = assign_layout(plans)
    dispatcher = "__merge_dispatch"
    suffix = 1
    while re.search(r'@' + re.escape(dispatcher) + r'\b', ir):
        suffix += 1
        dispatcher = f"__merge_dispatch_{suffix}"

    out: List[str] = []
    for kind, obj, func_lines in records:
        if kind == "plan":
            out.extend(emit_thunk(obj, dispatcher, frame_size))
        else:
            out.extend(func_lines)
    out.extend(emit_dispatcher(plans, dispatcher, frame_size))
    text = "\n".join(out) + ("\n" if ir.endswith("\n") else "")
    merged_blocks = sum(len(p.blocks) for p in plans)
    return text, len(plans), merged_blocks, skipped


def run_merge_pass(mod: llvm.ModuleRef) -> Tuple[llvm.ModuleRef, int, int]:
    text, count, blocks, skipped = merge_text(str(mod))
    if skipped:
        print("merge pass skipped:")
        for item in skipped:
            print(f"  {item}")
    out = llvm.parse_assembly(text)
    out.verify()
    return out, count, blocks
