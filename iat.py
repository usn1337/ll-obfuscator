import re
from typing import Dict, List, Optional, Tuple

import llvmlite.binding as llvm


DEFAULT_SEED = 0xC0FFEE
FUNC_TOKEN_RE = re.compile(r'@(?:"(?:\\.|[^"\\])*"|[-A-Za-z$._0-9]+)')
DEFINE_RE = re.compile(r'^define\b')
DECLARE_RE = re.compile(r'^declare\b')
LABEL_RE = re.compile(r'^(?P<indent>\s*)(?P<label>"(?:\\.|[^"])*"|[-A-Za-z$._0-9]+)\s*:')
ALLOCA_DEF_RE = re.compile(r'^\s*%[-A-Za-z$._0-9]+\s*=\s*alloca\b')
LOCAL_TOKEN_RE = re.compile(r'%[-A-Za-z$._0-9]+')
MAIN_NAMES = ("main", "wmain", "WinMain", "wWinMain")

IMPORT_TABLE: Dict[str, Tuple[str, str]] = {
    "terminate": ("ucrtbase.dll", "terminate"),
    "?_Throw_Cpp_error@std@@YAXH@Z": ("msvcp140.dll", "?_Throw_Cpp_error@std@@YAXH@Z"),
    "_Thrd_id": ("msvcp140.dll", "_Thrd_id"),
    "_Thrd_join": ("msvcp140.dll", "_Thrd_join"),
    "_Cnd_do_broadcast_at_thread_exit": ("msvcp140.dll", "_Cnd_do_broadcast_at_thread_exit"),
    "__acrt_iob_func": ("ucrtbase.dll", "__acrt_iob_func"),
    "__stdio_common_vfprintf": ("ucrtbase.dll", "__stdio_common_vfprintf"),
    "_beginthreadex": ("ucrtbase.dll", "_beginthreadex"),
    "??2@YAPEAX_K@Z": ("msvcrt.dll", "??2@YAPEAX_K@Z"),
    "??3@YAXPEAX_K@Z": ("msvcrt.dll", "??3@YAXPEAX@Z"),
}


class IatError(Exception):
    pass


def unquote_ll_name(token: str) -> str:
    if not token.startswith("@"):
        raise IatError(f"not a global name: {token}")
    body = token[1:]
    if len(body) >= 2 and body[0] == '"' and body[-1] == '"':
        inner = body[1:-1]
        out: List[str] = []
        i = 0
        while i < len(inner):
            ch = inner[i]
            if ch != "\\":
                out.append(ch)
                i += 1
                continue
            if i + 1 >= len(inner):
                raise IatError(f"bad escape in identifier: {token}")
            if i + 2 < len(inner) and all(c in "0123456789abcdefABCDEF" for c in inner[i + 1:i + 3]):
                out.append(chr(int(inner[i + 1:i + 3], 16)))
                i += 3
            else:
                nxt = inner[i + 1]
                out.append({"\\": "\\", '"': '"'}.get(nxt, nxt))
                i += 2
        return "".join(out)
    return body


def escape_c_string(text: str) -> str:
    raw = text.encode("ascii") + b"\x00"
    out: List[str] = []
    for b in raw:
        if 32 <= b < 127 and b not in (34, 92):
            out.append(chr(b))
        else:
            out.append(f"\\{b:02X}")
    return "".join(out)


def fresh_prefix(ir: str) -> str:
    base = "__iat_"
    if base not in ir:
        return base
    idx = 1
    while True:
        cand = f"__iat{idx}_"
        if cand not in ir:
            return cand
        idx += 1


def find_func_name(line: str) -> Optional[str]:
    m = FUNC_TOKEN_RE.search(line)
    if not m:
        return None
    return unquote_ll_name(m.group(0))


def collect_imports(lines: List[str]) -> Tuple[List[str], List[str]]:
    imports: List[str] = []
    keep: List[str] = []
    for line in lines:
        if DECLARE_RE.match(line):
            token_match = FUNC_TOKEN_RE.search(line)
            if token_match:
                name = unquote_ll_name(token_match.group(0))
                if not name.startswith("llvm."):
                    if name not in IMPORT_TABLE:
                        raise IatError(f"unmapped import declaration: @{name}")
                    imports.append(name)
                    continue
        keep.append(line)
    return imports, keep


HELPER_SOURCE = r'''
define internal ptr @__IAT_get_peb() noinline {
entry:
  %peb_i = call i64 asm sideeffect "movq %gs:0x60, $0", "=r"()
  %peb = inttoptr i64 %peb_i to ptr
  ret ptr %peb
}

define internal i1 @__IAT_streq(ptr %a, ptr %b) noinline {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %cont ]
  %pa = getelementptr inbounds i8, ptr %a, i64 %i
  %ca = load i8, ptr %pa, align 1
  %pb = getelementptr inbounds i8, ptr %b, i64 %i
  %cb = load i8, ptr %pb, align 1
  %diff = icmp ne i8 %ca, %cb
  br i1 %diff, label %false, label %same
same:
  %is_end = icmp eq i8 %ca, 0
  br i1 %is_end, label %true, label %cont
cont:
  %next = add nuw i64 %i, 1
  br label %loop
true:
  ret i1 true
false:
  ret i1 false
}

define internal i1 @__IAT_wide_eq(ptr %wide, ptr %ascii) noinline {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %cont ]
  %ap = getelementptr inbounds i8, ptr %ascii, i64 %i
  %ac = load i8, ptr %ap, align 1
  %woff = shl nuw i64 %i, 1
  %wp = getelementptr inbounds i8, ptr %wide, i64 %woff
  %wc = load i16, ptr %wp, align 2
  %ge_a = icmp uge i16 %wc, 65
  %le_z = icmp ule i16 %wc, 90
  %is_upper = and i1 %ge_a, %le_z
  %wc_add = add i16 %wc, 32
  %wc_low = select i1 %is_upper, i16 %wc_add, i16 %wc
  %a_end = icmp eq i8 %ac, 0
  br i1 %a_end, label %finish, label %check
finish:
  %is_zero = icmp eq i16 %wc_low, 0
  ret i1 %is_zero
check:
  %ac16 = zext i8 %ac to i16
  %mismatch = icmp ne i16 %wc_low, %ac16
  br i1 %mismatch, label %false, label %cont
cont:
  %next = add nuw i64 %i, 1
  br label %loop
false:
  ret i1 false
}

define internal ptr @__IAT_find_module(ptr %peb, ptr %name) noinline {
entry:
  %ldr_p = getelementptr inbounds i8, ptr %peb, i64 24
  %ldr = load ptr, ptr %ldr_p, align 8
  %head = getelementptr inbounds i8, ptr %ldr, i64 32
  %first = load ptr, ptr %head, align 8
  br label %loop
loop:
  %link = phi ptr [ %first, %entry ], [ %next_link, %cont ]
  %link_i = ptrtoint ptr %link to i64
  %entry_i = sub i64 %link_i, 16
  %entry_p = inttoptr i64 %entry_i to ptr
  %base_p = getelementptr inbounds i8, ptr %entry_p, i64 48
  %base = load ptr, ptr %base_p, align 8
  %wname_p = getelementptr inbounds i8, ptr %entry_p, i64 96
  %wname = load ptr, ptr %wname_p, align 8
  %eq = call i1 @__IAT_wide_eq(ptr %wname, ptr %name)
  br i1 %eq, label %found, label %cont
cont:
  %next_link = load ptr, ptr %link, align 8
  %at_head = icmp eq ptr %next_link, %head
  br i1 %at_head, label %notfound, label %loop
found:
  ret ptr %base
notfound:
  ret ptr null
}

define internal ptr @__IAT_find_export(ptr %base, ptr %name) noinline {
entry:
  %e_lfanew_p = getelementptr inbounds i8, ptr %base, i64 60
  %e_lfanew = load i32, ptr %e_lfanew_p, align 4
  %e_lfanew64 = zext i32 %e_lfanew to i64
  %pe = getelementptr inbounds i8, ptr %base, i64 %e_lfanew64
  %exp_rva_p = getelementptr inbounds i8, ptr %pe, i64 136
  %exp_rva = load i32, ptr %exp_rva_p, align 4
  %exp_rva64 = zext i32 %exp_rva to i64
  %exp_dir = getelementptr inbounds i8, ptr %base, i64 %exp_rva64
  %exp_size_p = getelementptr inbounds i8, ptr %exp_dir, i64 16
  %exp_size = load i32, ptr %exp_size_p, align 4
  %exp_end_i = add i32 %exp_rva, %exp_size
  %num_names_p = getelementptr inbounds i8, ptr %exp_dir, i64 24
  %num_names = load i32, ptr %num_names_p, align 4
  %num_names64 = zext i32 %num_names to i64
  %funcs_rva_p = getelementptr inbounds i8, ptr %exp_dir, i64 28
  %funcs_rva = load i32, ptr %funcs_rva_p, align 4
  %funcs_rva64 = zext i32 %funcs_rva to i64
  %funcs = getelementptr inbounds i8, ptr %base, i64 %funcs_rva64
  %names_rva_p = getelementptr inbounds i8, ptr %exp_dir, i64 32
  %names_rva = load i32, ptr %names_rva_p, align 4
  %names_rva64 = zext i32 %names_rva to i64
  %names = getelementptr inbounds i8, ptr %base, i64 %names_rva64
  %ords_rva_p = getelementptr inbounds i8, ptr %exp_dir, i64 36
  %ords_rva = load i32, ptr %ords_rva_p, align 4
  %ords_rva64 = zext i32 %ords_rva to i64
  %ords = getelementptr inbounds i8, ptr %base, i64 %ords_rva64
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %cont ]
  %more = icmp ult i64 %i, %num_names64
  br i1 %more, label %body, label %fail
body:
  %off = mul nuw i64 %i, 4
  %name_rva_p = getelementptr inbounds i8, ptr %names, i64 %off
  %name_rva = load i32, ptr %name_rva_p, align 4
  %name_rva64 = zext i32 %name_rva to i64
  %ename = getelementptr inbounds i8, ptr %base, i64 %name_rva64
  %eq = call i1 @__IAT_streq(ptr %ename, ptr %name)
  br i1 %eq, label %found, label %cont
cont:
  %next = add nuw i64 %i, 1
  br label %loop
found:
  %ooff = mul nuw i64 %i, 2
  %ord_p = getelementptr inbounds i8, ptr %ords, i64 %ooff
  %ord = load i16, ptr %ord_p, align 2
  %ord64 = zext i16 %ord to i64
  %foff = mul nuw i64 %ord64, 4
  %func_rva_p = getelementptr inbounds i8, ptr %funcs, i64 %foff
  %func_rva = load i32, ptr %func_rva_p, align 4
  %is_fwd_lo = icmp uge i32 %func_rva, %exp_rva
  %is_fwd_hi = icmp ult i32 %func_rva, %exp_end_i
  %is_fwd = and i1 %is_fwd_lo, %is_fwd_hi
  br i1 %is_fwd, label %fail, label %retfn
retfn:
  %func_rva64 = zext i32 %func_rva to i64
  %func = getelementptr inbounds i8, ptr %base, i64 %func_rva64
  ret ptr %func
fail:
  ret ptr null
}

define internal ptr @__IAT_nonnull(ptr %p) noinline {
entry:
  %is_null = icmp eq ptr %p, null
  br i1 %is_null, label %fail, label %ok
ok:
  ret ptr %p
fail:
  call void @llvm.trap()
  unreachable
}
'''


def rewrite_calls(lines: List[str], import_names: List[str], slot_ids: Dict[str, int],
                  prefix: str) -> Tuple[List[str], int]:
    import_set = set(import_names)
    existing_locals = {m.group(0)[1:] for m in LOCAL_TOKEN_RE.finditer("\n".join(lines))}
    fresh_counter = 0
    total = 0
    out: List[str] = []

    def fresh_local() -> str:
        nonlocal fresh_counter
        while True:
            fresh_counter += 1
            cand = f"{prefix}ld_{fresh_counter}"
            if cand not in existing_locals:
                existing_locals.add(cand)
                return "%" + cand

    for line in lines:
        matches = list(FUNC_TOKEN_RE.finditer(line))
        if not matches:
            out.append(line)
            continue
        relevant = []
        for m in matches:
            name = unquote_ll_name(m.group(0))
            if name in import_set:
                relevant.append((m, name))
        if not relevant:
            out.append(line)
            continue

        indent_match = re.match(r"^\s*", line)
        indent = indent_match.group(0) if indent_match else "  "
        if not indent:
            indent = "  "
        new_lines: List[str] = []
        pieces: List[str] = []
        pos = 0
        for m, name in relevant:
            after = line[m.end():]
            ws = re.match(r"^\s*", after).group(0)
            rest = after[len(ws):]
            before = line[:m.start()]
            is_call = bool(re.search(r'\bcall\b|\binvoke\b', before))
            is_callee = rest.startswith("(")
            if not (is_call and is_callee):
                raise IatError(f"unsupported non-call reference to import @{name}: {line.strip()}")
            tmp = fresh_local()
            slot = slot_ids[name]
            new_lines.append(f"{indent}{tmp} = load ptr, ptr @{prefix}slot_{slot}, align 8")
            pieces.append(line[pos:m.start()])
            pieces.append(tmp)
            pos = m.end()
            total += 1
        pieces.append(line[pos:])
        new_lines.append("".join(pieces))
        out.extend(new_lines)
    return out, total


def insert_init_call(lines: List[str], init_name: str) -> List[str]:
    out = list(lines)
    i = 0
    n = len(out)
    while i < n:
        line = out[i]
        if DEFINE_RE.match(line):
            name = find_func_name(line)
            if name in MAIN_NAMES:
                j = i + 1
                if j < n and LABEL_RE.match(out[j]):
                    j += 1
                while j < n and ALLOCA_DEF_RE.match(out[j]):
                    j += 1
                out.insert(j, f"  call void @{init_name}()")
                return out
        i += 1
    raise IatError("entrypoint function (main) not found")


def build_generated_block(prefix: str, import_names: List[str], emit_trap_decl: bool) -> List[str]:
    out: List[str] = []
    if emit_trap_decl:
        out.append("declare void @llvm.trap()")

    slot_ids = {name: idx for idx, name in enumerate(import_names)}
    groups: Dict[str, List[str]] = {}
    order: List[str] = []
    for name in import_names:
        dll, _ = IMPORT_TABLE[name]
        if dll not in groups:
            groups[dll] = []
            order.append(dll)
        groups[dll].append(name)

    strings: List[str] = ["kernel32.dll", "LoadLibraryA", "GetProcAddress"]
    for dll in order:
        strings.append(dll)
        for name in groups[dll]:
            strings.append(IMPORT_TABLE[name][1])
    for idx, text in enumerate(strings):
        out.append(
            f"@{prefix}str_{idx} = private unnamed_addr constant [{len(text) + 1} x i8] c\"{escape_c_string(text)}\""
        )
    out.append("")
    helper = HELPER_SOURCE.replace("__IAT_", prefix)
    out.append(helper.strip())
    out.append("")

    init_lines: List[str] = [f"define internal void @{prefix}init() noinline {{", "entry:"]
    str_index = 0

    def next_str() -> str:
        nonlocal str_index
        idx = str_index
        str_index += 1
        return f"@{prefix}str_{idx}"

    init_lines.append(f"  %peb = call ptr @{prefix}get_peb()")
    init_lines.append(f"  %k32 = call ptr @{prefix}find_module(ptr %peb, ptr {next_str()})")
    init_lines.append(f"  %k32_ok = call ptr @{prefix}nonnull(ptr %k32)")
    init_lines.append(f"  %ll = call ptr @{prefix}find_export(ptr %k32_ok, ptr {next_str()})")
    init_lines.append(f"  %ll_ok = call ptr @{prefix}nonnull(ptr %ll)")
    init_lines.append(f"  %gpa = call ptr @{prefix}find_export(ptr %k32_ok, ptr {next_str()})")
    init_lines.append(f"  %gpa_ok = call ptr @{prefix}nonnull(ptr %gpa)")

    for gidx, dll in enumerate(order):
        init_lines.append(f"  %h{gidx} = call ptr %ll_ok(ptr {next_str()})")
        init_lines.append(f"  %h{gidx}_ok = call ptr @{prefix}nonnull(ptr %h{gidx})")
        for name in groups[dll]:
            slot = slot_ids[name]
            init_lines.append(f"  %f{slot} = call ptr %gpa_ok(ptr %h{gidx}_ok, ptr {next_str()})")
            init_lines.append(f"  %f{slot}_ok = call ptr @{prefix}nonnull(ptr %f{slot})")
            init_lines.append(f"  store ptr %f{slot}_ok, ptr @{prefix}slot_{slot}, align 8")
    init_lines.append("  ret void")
    init_lines.append("}")
    out.extend(init_lines)
    return out


def iat_text(ir: str, seed: int = DEFAULT_SEED) -> Tuple[str, Dict[str, int]]:
    lines = ir.splitlines()
    import_names, kept = collect_imports(lines)
    stats = {
        "imports": len(import_names),
        "calls": 0,
        "dlls": len({IMPORT_TABLE[name][0] for name in import_names}),
        "slots": len(import_names),
    }
    if not import_names:
        return ir, stats

    prefix = fresh_prefix(ir)
    if len(set(import_names)) != len(import_names):
        raise IatError("duplicate import declaration")
    slot_ids = {name: idx for idx, name in enumerate(import_names)}

    rewritten, call_count = rewrite_calls(kept, import_names, slot_ids, prefix)
    stats["calls"] = call_count

    init_name = f"{prefix}init"
    rewritten = insert_init_call(rewritten, init_name)

    generated = build_generated_block(prefix, import_names, "@llvm.trap" not in ir)

    slot_globals = [
        f"@{prefix}slot_{idx} = internal global ptr null, align 8"
        for idx in range(len(import_names))
    ]

    insertion = []
    insertion.extend(slot_globals)
    insertion.append("")
    insertion.extend(generated)
    insertion.append("")

    out: List[str] = []
    inserted = False
    for line in rewritten:
        if not inserted and DEFINE_RE.match(line):
            out.extend(insertion)
            inserted = True
        out.append(line)
    if not inserted:
        out.extend(insertion)
    return "\n".join(out) + ("\n" if ir.endswith("\n") else ""), stats


def run_iat_pass(mod: llvm.ModuleRef, seed: int = DEFAULT_SEED) -> Tuple[llvm.ModuleRef, Dict[str, int]]:
    text, stats = iat_text(str(mod), seed=seed)
    out = llvm.parse_assembly(text)
    out.verify()
    return out, stats
