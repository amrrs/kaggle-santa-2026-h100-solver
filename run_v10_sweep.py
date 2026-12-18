#!/usr/bin/env python3
"""GOLD-V10 Production Sweep Runner: Proven Clean 36M-S2 + Top-Cloud N4 Curriculum + Periodic Kaggle Checkpoints."""
import csv, glob, json, os, shutil, subprocess, sys, time
from pathlib import Path

def verify_prog(start, targets, lim, regs, prog):
    mem = [None] * regs
    for i, v in enumerate(start):
        if i >= regs: return False, "start > regs"
        mem[i] = v
    seen = set(start)
    for step, ins in enumerate(prog):
        if len(ins) != 4: return False, f"bad ins len at {step}"
        op, a, b, dst = ins
        if not (0 <= a < regs and 0 <= b < regs and 0 <= dst < regs):
            return False, f"reg out of range at {step}"
        va, vb = mem[a], mem[b]
        if va is None or vb is None: return False, f"uninit reg at {step}"
        if op == "+": res = va + vb
        elif op == "-":
            if va <= vb: return False, f"non-pos sub at {step}"
            res = va - vb
        elif op == "*": res = va * vb
        elif op == "/":
            if vb == 0 or va % vb != 0: return False, f"bad div at {step}"
            res = va // vb
        else: return False, f"bad op {op}"
        if not (1 <= res <= lim): return False, f"val out of range at {step}"
        mem[dst] = res
        seen.add(res)
    missing = [t for t in targets if t not in seen]
    if missing: return False, f"missing {len(missing)} targets"
    return True, "OK"

def extract_inc_vals(start, regs, prog):
    mem = [None] * regs
    for i, v in enumerate(start): mem[i] = v
    seen = set(start)
    vals = []
    for op, a, b, dst in prog:
        va, vb = mem[a], mem[b]
        res = va + vb if op == "+" else (va - vb if op == "-" else (va * vb if op == "*" else va // vb))
        mem[dst] = res
        if res not in seen:
            seen.add(res)
            vals.append(res)
    return vals

def load_puzzles(csv_path):
    out = {}
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            out[row["id"]] = (
                json.loads(row["starting_values"]),
                json.loads(row["targets"]),
                int(row["value_limit"]),
                int(row["registers"]),
            )
    return out

def checkpoint_upload(out_dir, tag):
    kbin = shutil.which("kaggle") or "/usr/local/bin/kaggle"
    r = subprocess.run([kbin, "datasets", "version", "-p", str(out_dir), "-m", tag, "--dir-mode", "zip"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        r2 = subprocess.run([kbin, "datasets", "create", "-p", str(out_dir), "--dir-mode", "zip"],
                            capture_output=True, text=True)
        print(f"  [CKPT create rc={r2.returncode}] {r2.stdout.strip()[:120]} {r2.stderr.strip()[:120]}", flush=True)
    else:
        print(f"  [CKPT uploaded: {tag}]", flush=True)

def main():
    csv_path = sys.argv[1]
    pids_file = Path(sys.argv[2])
    chunk_tag = sys.argv[3]
    thr = int(sys.argv[4])
    out_dir = Path(sys.argv[5])
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch = Path("/tmp/v10_sweep_scratch")
    scratch.mkdir(parents=True, exist_ok=True)

    work = Path("/opt/gold_v10_sweep")
    puzzles = load_puzzles(csv_path)
    inc_data = json.loads((work / "incumbents_102.json").read_text())
    pids = [p.strip() for p in pids_file.read_text().splitlines() if p.strip()]

    print(f"=== [1/3] Compiling clean GOLD-V10 H100 CUDA engine + pack48_gold ({chunk_tag}: {len(pids)} puzzles) ===", flush=True)
    t_c0 = time.time()
    r1 = subprocess.run(
        ["nvcc", "-O3", "-std=c++17", "-arch=native", "-Xcompiler", "-pthread",
         str(work / "gold_bilevel_h100.cu"), "-o", str(work / "gold_bilevel_h100")],
        capture_output=True, text=True
    )
    if r1.returncode != 0:
        print("NVCC FAILED:\n" + r1.stdout + "\n" + r1.stderr, flush=True)
        sys.exit(1)
    r2 = subprocess.run(
        ["g++", "-O3", "-std=c++17", "-pthread",
         str(work / "pack48_gold.cpp"), "-o", str(work / "pack48_gold")],
        capture_output=True, text=True
    )
    if r2.returncode != 0:
        print("G++ pack48 FAILED:\n" + r2.stdout + "\n" + r2.stderr, flush=True)
        sys.exit(1)
    print(f"Compiled cleanly in {time.time() - t_c0:.1f}s!", flush=True)

    summary_fn = out_dir / f"{chunk_tag}_summary.json"
    results = []
    wins = {}
    tot_delta = 0
    t_all0 = time.time()

    for idx, pid in enumerate(pids, 1):
        st, tg, lim, regs = puzzles[pid]
        maxb = max(t.bit_length() for t in tg)
        inc = inc_data[pid]
        inc_len = len(inc)
        inc_vals = extract_inc_vals(st, regs, inc)
        ok_inc, msg_inc = verify_prog(st, tg, lim, regs, inc)
        assert ok_inc, f"incumbent {pid} failed verify: {msg_inc}"

        # Adaptive budget: 50-bit (s1=130s, s2=190s) vs 40-bit (s1=80s, s2=110s)
        s1 = 130 if maxb >= 45 else 80
        s2 = 190 if maxb >= 45 else 110
        pack_sec = 15 if maxb >= 45 else 10

        pdir = scratch / pid
        if pdir.exists(): shutil.rmtree(pdir)
        pdir.mkdir(parents=True, exist_ok=True)
        seed_fn = pdir / f"{pid}_seed.txt"
        seed_fn.write_text(" ".join(str(v) for v in inc_vals) + "\n")
        prefix = str(pdir / f"v10_{pid}")

        print(f"\n[{idx}/{len(pids)} | tot={tot_delta:+d} | {time.time()-t_all0:.0f}s] === {pid} inc={inc_len} maxB={maxb} (s1={s1}s s2={s2}s) ===", flush=True)
        t0 = time.time()
        cmd = [
            str(work / "gold_bilevel_h100"),
            "--csv", csv_path,
            "--pid", pid,
            "--prefix", prefix,
            "--topcloud-curr",
            "--beam", "12",
            "--init-seeds", str(seed_fn),
            "--stage1-sec", str(s1),
            "--stage2-sec", str(s2),
            "--threads", str(thr),
            "--relax-r", "56",
            "--target-len", str(inc_len),
        ]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        best_soft = inc_len
        s1_best = 9999
        for line in p.stdout:
            if any(k in line for k in ("Stage 1 CURRICULUM DONE", "GOLD BILEVEL H100 DONE", "Wave 3 DONE", "[CURR k=3", "[CURR k=28", "[TOPCLOUD]")):
                print("  " + line, end="", flush=True)
            if "Stage 1 CURRICULUM DONE" in line and "best=" in line:
                try: s1_best = int(line.split("best=")[1].split()[0])
                except Exception: pass
            if "meltedSoft=" in line:
                try: best_soft = min(best_soft, int(line.split("meltedSoft=")[1].split()[0]))
                except Exception: pass
        rc = p.wait()

        best_48_len = inc_len
        best_48_prog = None
        found_fn = Path(prefix + "_found.txt")
        if found_fn.exists():
            for line in found_fn.read_text().splitlines():
                parts = line.strip().split(" ", 2)
                if len(parts) < 3: continue
                prog = json.loads(parts[2])
                ok, _ = verify_prog(st, tg, lim, regs, prog)
                if ok and len(prog) < best_48_len:
                    best_48_len = len(prog)
                    best_48_prog = prog

        # Run FIXED pack48_gold on top 6 unique < best_48_len unpacked DAGs
        cands = []
        seen_keys = set()
        for ufn in sorted(glob.glob(prefix + "*_unpacked.txt")):
            lines = Path(ufn).read_text().splitlines()
            i = 0
            while i < len(lines):
                if lines[i].startswith("BEGIN "):
                    hdr = lines[i].split()
                    j = i + 1
                    while j < len(lines) and lines[j].strip() != "END": j += 1
                    if len(hdr) >= 6 and j < len(lines):
                        n_inp = int(hdr[5])
                        ov48 = int(hdr[6]) if len(hdr) >= 7 else 999999
                        if n_inp < best_48_len:
                            body = lines[i + 1:j]
                            vkey = tuple(sorted(int(b.split()[0]) for b in body[2:] if b.strip()))
                            if vkey not in seen_keys:
                                seen_keys.add(vkey)
                                clean_hdr = f"{hdr[1]} {hdr[2]} {hdr[3]} {hdr[4]} {hdr[5]}"
                                cands.append((n_inp, ov48, clean_hdr + "\n" + "\n".join(body) + "\n"))
                    i = j + 1
                else:
                    i += 1
        cands.sort(key=lambda x: (x[0], x[1]))
        for ci, (n_inp, ov48, payload) in enumerate(cands[:6]):
            if n_inp >= best_48_len: break
            pr = subprocess.run(
                [str(work / "pack48_gold"), str(pack_sec), str(thr), str(6208 + ci * 17), str(best_48_len - 1), "48", "4"],
                input=payload, capture_output=True, text=True
            )
            out_s = pr.stdout.strip()
            if out_s and out_s != "null" and out_s.startswith("["):
                prog = json.loads(out_s)
                ok, _ = verify_prog(st, tg, lim, regs, prog)
                if ok and len(prog) < best_48_len:
                    best_48_len = len(prog)
                    best_48_prog = prog

        # Clean up puzzle scratch immediately
        shutil.rmtree(pdir, ignore_errors=True)

        dt = time.time() - t0
        delta = best_48_len - inc_len
        tot_delta += delta
        if best_48_prog is not None:
            wins[pid] = {"inc": inc_len, "new": best_48_len, "delta": delta}
            (out_dir / f"win_{pid}_{best_48_len}.json").write_text(json.dumps(best_48_prog, separators=(",", ":")))
            print(f"  >>> [VERIFIED WIN!] {pid} ({maxb}b): {inc_len} -> {best_48_len} ({delta:+d}) | cum={tot_delta:+d} ({len(wins)}/{idx}) in {dt:.1f}s", flush=True)
        else:
            print(f"  --- [no win] {pid} ({maxb}b): inc={inc_len} s1={s1_best} soft={best_soft} cands={len(cands)} | cum={tot_delta:+d} ({len(wins)}/{idx}) in {dt:.1f}s", flush=True)

        results.append({
            "pid": pid, "maxb": maxb, "inc": inc_len, "s1_best": s1_best,
            "best_soft": best_soft, "best_48": best_48_len, "delta_48": delta,
            "n_cands": len(cands), "sec": round(dt, 1), "rc": rc
        })
        summary_fn.write_text(json.dumps({
            "chunk": chunk_tag, "done": idx, "total": len(pids),
            "tot_delta": tot_delta, "n_wins": len(wins),
            "wins": wins, "results": results
        }, indent=2))

        # Periodic 3-second Kaggle checkpoint every 5 puzzles!
        if idx % 5 == 0 or idx == len(pids):
            checkpoint_upload(out_dir, f"{chunk_tag} {idx}/{len(pids)} wins={len(wins)} delta={tot_delta:+d}")

    print(f"\n================ GOLD-V10 SWEEP {chunk_tag} DONE: {tot_delta:+d} ops across {len(wins)}/{len(pids)} puzzles! ================", flush=True)

if __name__ == "__main__":
    main()
