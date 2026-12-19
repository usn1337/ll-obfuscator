import argparse
import os
import re
import sys
from typing import List, Optional

import llvmlite
import llvmlite.binding as llvm

import iat
import mba
import merge
import stacklayout
import subst
import vectorize


def init_llvm() -> None:
    llvm.initialize_native_target()
    llvm.initialize_native_asmprinter()
    llvm.initialize_native_asmparser()


def load_module(path: str) -> llvm.ModuleRef:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    text = re.sub(r"\s+dead_on_return\(\d+\)", "", text)
    mod = llvm.parse_assembly(text)
    mod.verify()
    return mod


def run_llvmlite_preprocess(mod: llvm.ModuleRef) -> llvm.ModuleRef:
    init_llvm()
    tm = llvm.Target.from_default_triple().create_target_machine()
    pto = llvm.create_pipeline_tuning_options()
    pb = llvm.PassBuilder(tm, pto)
    npm = llvm.create_new_module_pass_manager()
    npm.add_register_to_memory_pass()
    npm.add_lower_switch_pass()
    npm.add_verifier()
    npm.run(mod, pb)
    mod.verify()
    return mod


def dump_stage(output_path: Optional[str], stage: str, mod: llvm.ModuleRef) -> None:
    if not output_path:
        return
    root, ext = os.path.splitext(output_path)
    debug_path = f"{root}_{stage}{ext or '.ll'}"
    with open(debug_path, "w", encoding="utf-8") as f:
        f.write(str(mod))
    print(f"debug: wrote {debug_path}")


def summary(mod: llvm.ModuleRef, vrewritten: int = 0, mrewritten: int = 0) -> str:
    lines: List[str] = []
    lines.append(f"llvmlite {llvmlite.__version__} (LLVM {'.'.join(map(str, llvm.llvm_version_info))})")
    lines.append(f"source_file = {mod.source_file}")
    lines.append(f"target triple = {mod.triple}")
    lines.append(f"target datalayout = {mod.data_layout}")
    if vrewritten:
        lines.append(f"vectorize pass: {vrewritten} scalar operations")
    if mrewritten:
        lines.append(f"mba pass: {mrewritten} operations")
    globals_list = list(mod.global_variables)
    lines.append(f"globals ({len(globals_list)}):")
    for g in globals_list:
        lines.append(f"  @{g.name}: {g.global_value_type}")
    lines.append(f"functions ({len(list(mod.functions))}):")
    for f in mod.functions:
        blocks = list(f.blocks)
        insts = sum(len(list(b.instructions)) for b in blocks)
        if f.is_declaration:
            lines.append(f"  declare @{f.name}")
        else:
            lines.append(f"  define @{f.name} -> {len(blocks)} blocks, {insts} instructions")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="LLVM IR obfuscator using llvmlite")
    ap.add_argument("file", help="input .ll file")
    ap.add_argument("-o", "--output", help="output .ll file")
    ap.add_argument("--iat", action="store_true", help="resolve imports dynamically in the entrypoint (first pass)")
    ap.add_argument("--merge", action="store_true", help="run the function-to-state-machine merge pass")
    ap.add_argument("--mba", action="store_true", help="run vectorize pass then MBA pass")
    ap.add_argument("--mba-rounds", type=int, default=2, help="MBA expansion depth (default: 2)")
    ap.add_argument("--mba-seed", type=int, default=mba.DEFAULT_SEED, help="MBA randomization seed")
    ap.add_argument("--vectorize", action="store_true", help="run only the scalar-to-vector pass")
    ap.add_argument("--subst", action="store_true", help="run algebraic substitution pass (before MBA)")
    ap.add_argument("--stacklayout", action="store_true", help="run stack layout randomization and canaries pass (last)")
    ap.add_argument("--stacklayout-all", action="store_true", help="apply stacklayout to all eligible functions")
    ap.add_argument("--preprocess", action="store_true", help="run reg2mem,lower-switch via llvmlite before passes")
    ap.add_argument("--verify", action="store_true", help="verify input/output IR with llvmlite")
    ap.add_argument("--summary", action="store_true", help="print module summary")
    args = ap.parse_args(argv)

    init_llvm()
    mod = load_module(args.file)
    if args.verify:
        print(f"OK: {args.file} verified by llvmlite/LLVM")
    if args.preprocess:
        mod = run_llvmlite_preprocess(mod)
        if args.verify:
            print("OK: preprocess reg2mem,lower-switch verified")
        dump_stage(args.output, "preprocess", mod)
    merged = 0
    merged_blocks = 0
    iat_stats = None
    vrewritten = 0
    srewritten = 0
    mrewritten = 0
    stack_stats = None
    if args.iat:
        mod, iat_stats = iat.run_iat_pass(mod, seed=args.mba_seed)
        if args.verify:
            print(
                f"OK: iat pass resolved {iat_stats['imports']} imports "
                f"({iat_stats['calls']} calls, {iat_stats['dlls']} dlls) in entrypoint; output verified"
            )
        dump_stage(args.output, "iat", mod)
    if args.merge:
        mod, merged, merged_blocks = merge.run_merge_pass(mod)
        if args.verify:
            print(f"OK: merge pass merged {merged} functions into {merged_blocks} states; output verified")
        dump_stage(args.output, "merge", mod)
    if args.vectorize or args.mba:
        mod, vrewritten = vectorize.run_vectorize_pass(mod)
        if args.verify:
            print(f"OK: vectorize pass converted {vrewritten} scalar operations; output verified")
        dump_stage(args.output, "vectorize", mod)
    if args.subst:
        mod, srewritten = subst.run_subst_pass(mod, seed=args.mba_seed)
        if args.verify:
            print(f"OK: subst pass rewrote {srewritten} operations; output verified")
        dump_stage(args.output, "subst", mod)
    if args.mba:
        mod, mrewritten = mba.run_mba_pass(mod, rounds=max(1, args.mba_rounds), seed=args.mba_seed)
        if args.verify:
            print(f"OK: mba pass (rounds={args.mba_rounds}) rewrote {mrewritten} operations; output verified")
        dump_stage(args.output, "mba", mod)
    if args.stacklayout:
        mod, stack_stats = stacklayout.run_stacklayout_pass(
            mod, seed=args.mba_seed, include_all=args.stacklayout_all
        )
        if args.verify:
            print(
                f"OK: stacklayout pass functions={stack_stats['functions']} "
                f"padding={stack_stats['padding']} canaries={stack_stats['canaries']}; output verified"
            )
        dump_stage(args.output, "stacklayout", mod)

    out_text = str(mod)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(out_text)
        info = []
        if iat_stats:
            info.append(f"iat {iat_stats['imports']} imports/{iat_stats['calls']} calls")
        if merged:
            info.append(f"merge {merged} functions/{merged_blocks} states")
        if vrewritten:
            info.append(f"vectorize {vrewritten}")
        if srewritten:
            info.append(f"subst {srewritten}")
        if mrewritten:
            info.append(f"mba {mrewritten}")
        if stack_stats:
            info.append(f"stacklayout {stack_stats['canaries']} canaries")
        suffix = f" ({', '.join(info)})" if info else ""
        print(f"wrote {args.output}{suffix}")
        if args.summary:
            print(summary(mod, vrewritten, mrewritten))
        return 0
    if args.mba or args.vectorize or args.subst or args.stacklayout or args.iat:
        sys.stdout.write(out_text)
        return 0
    if args.merge:
        sys.stdout.write(out_text)
        return 0
    if args.summary or not args.verify:
        print(summary(mod, vrewritten, mrewritten))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
