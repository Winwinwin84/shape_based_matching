"""One-command OCR/OCV release gate matrix.

Runs every committed OCR/OCV gate against a built shm.dll and PASS/FAILs each
against the shipped operating point. Exit code 0 = all gates green. Every
Python harness also writes its per-run raw JSON (reviewer rule: no reported
number without raw evidence).

    python run_gates.py <shm.dll> <ocr_pkg_dir> [--margin-pkg DIR]
                        [--eval-dir DIR] [--ocr-root DIR] [--skip-nearmiss]

Operating point (real_results.md): OCV CONFUSABLE(0x2) + pass 0.72 + reject
0.60. Thresholds below are the documented baselines - re-baseline ONLY with a
written rationale in real_results.md, same discipline as the suite CER gate.
"""
import argparse
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEPS = [r"D:\OpenCode\deps\opencv\build\x64\vc16\bin", r"D:\OpenCode\deps\onnxruntime\lib"]
PY = sys.executable

# name -> (regex over combined stdout+stderr, expected human label)
GATES = []


def run(cmd, env):
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env, cwd=HERE)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dll")
    ap.add_argument("pkg")
    ap.add_argument("--margin-pkg", default=None,
                    help="package with rec_verify_margin set; adds the margin near-miss gate")
    ap.add_argument("--eval-dir", default=r"C:\Users\Winston\AppData\Local\Temp\opencode\b1data\eval_b3")
    ap.add_argument("--ocr-root", default=r"D:\OpenCode\Projects\BitmapAI\Image\OCR")
    ap.add_argument("--skip-nearmiss", action="store_true")
    a = ap.parse_args()

    dll = os.path.abspath(a.dll)
    exedir = os.path.dirname(dll)
    env = dict(os.environ)
    env["PATH"] = ";".join([exedir] + DEPS + [env.get("PATH", "")])
    env["PYTHONIOENCODING"] = "utf-8"

    results = []

    def gate(name, cmd, pattern, want):
        rc, out = run(cmd, env)
        m = re.search(pattern, out)
        ok = m is not None and m.group(0) == want
        results.append((name, ok, m.group(0) if m else out.strip().splitlines()[-1:] or f"rc={rc}"))

    ocr_test = os.path.join(exedir, "shm_ocr_test.exe")
    gate("pattern 15/15", [ocr_test, "--pattern"],
         r"pattern tests: \d+ passed, \d+ failed", "pattern tests: 15 passed, 0 failed")
    gate("ocr suite 47/47", [ocr_test, a.pkg, a.eval_dir],
         r"\d+/\d+ checks passed", "47/47 checks passed")
    gate("real OCR 5/14/18", [PY, os.path.join(HERE, "real_eval.py"), "ocr", dll, a.pkg, a.ocr_root],
         r"imgs exact=\d+ concat=\d+ contains=\d+", "imgs exact=5 concat=14 contains=18")
    gate("OCV 67/83 + 20/33", [PY, os.path.join(HERE, "ocv_real_eval.py"), dll, a.pkg, "0x2", "0.72", "0.6"],
         r"correct-verdict lines=\d+/\d+  images all-PASS=\d+/\d+",
         "correct-verdict lines=67/83  images all-PASS=20/33")
    gate("cross-neg 0/247", [PY, os.path.join(HERE, "ocv_real_neg.py"), dll, a.pkg, "0x2", "0.72", "0.6"],
         r"false-PASS \d+/\d+", "false-PASS 0/247")
    if not a.skip_nearmiss:
        gate("near-miss legacy 663", [PY, os.path.join(HERE, "ocv_nearmiss.py"), dll, a.pkg, "0x2", "0.72", "0.6"],
             r"false-PASS \d+/\d+", "false-PASS 663/6889")
    if a.margin_pkg:
        gate("margin recall 56/83", [PY, os.path.join(HERE, "ocv_real_eval.py"), dll,
                                     a.margin_pkg, "0x2", "0.72", "0.6"],
             r"correct-verdict lines=\d+/\d+  images all-PASS=\d+/\d+",
             "correct-verdict lines=56/83  images all-PASS=15/33")
        if not a.skip_nearmiss:
            gate("near-miss margin 74", [PY, os.path.join(HERE, "ocv_nearmiss.py"), dll,
                                         a.margin_pkg, "0x2", "0.72", "0.6"],
                 r"false-PASS \d+/\d+", "false-PASS 74/6889")

    w = max(len(n) for n, _, _ in results)
    fails = 0
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name:<{w}}  {detail}")
        fails += not ok
    print(f"\n{len(results) - fails}/{len(results)} gates green")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
