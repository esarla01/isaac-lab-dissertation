"""Harness: CLI column names and auto out-name (imports REAL cli_names).

Checks against ycb/cli_names.py as shipped:
  1. Canonical mappings: b1->rule, b2->opt, vlm1->(vlm, A), vlm2->(vlm, V).
  2. Legacy aliases: oracle->b1, opt->b2.
  3. Bare "vlm" and unknown names raise ValueError with guidance.
  4. unique_out_name: <alloc>_<YYYYMMDD>_<HHMMSS> from an injected clock,
     prefixes the allocator, and counter-suffixes on collision with an
     existing .json OR .mp4.
Run: python3 h_cli_names.py
"""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "fourarm", "ycb"))

import cli_names as cn   # REAL module

fails = []


def check(label, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + label + (": " + detail if detail else ""))
    if not ok:
        fails.append(label)


# 1 + 2: mappings and aliases
cases = {
    "b1":     ("b1", "rule", None),
    "b2":     ("b2", "opt", None),
    "vlm1":   ("vlm1", "vlm", "A"),
    "vlm2":   ("vlm2", "vlm", "V"),
    "oracle": ("b1", "rule", None),
    "opt":    ("b2", "opt", None),
}
for name, want in cases.items():
    got = cn.normalize_allocator(name)
    check(f"normalize {name!r}", got == want, f"{got}")

check("CLI_CHOICES covers canonical + aliases",
      set(cn.CLI_CHOICES) == {"random", "b1", "b2", "vlm1", "vlm2",
                              "oracle", "opt"},
      str(cn.CLI_CHOICES))
check("random column normalizes to the random kind",
      cn.normalize_allocator("random") == ("random", "random", None),
      str(cn.normalize_allocator("random")))

# 3: rejections
for bad in ("vlm", "b3", "hungarian", ""):
    try:
        cn.normalize_allocator(bad)
        check(f"{bad!r} rejected", False, "no exception")
    except ValueError as e:
        detail_ok = (bad != "vlm") or ("vlm1" in str(e) and "vlm2" in str(e))
        check(f"{bad!r} rejected", detail_ok, str(e)[:60])

# 4: auto naming with a fixed clock and collisions
fixed = time.struct_time((2026, 7, 25, 15, 30, 12, 5, 206, 1))
with tempfile.TemporaryDirectory() as d:
    n1 = cn.unique_out_name("vlm2", out_dir=d, clock=lambda: fixed)
    check("stem format <alloc>_<date>_<time>",
          n1 == "vlm2_20260725_153012", n1)
    open(os.path.join(d, n1 + ".json"), "w").close()
    n2 = cn.unique_out_name("vlm2", out_dir=d, clock=lambda: fixed)
    check("collision with .json gets _2", n2 == "vlm2_20260725_153012_2", n2)
    open(os.path.join(d, n2 + ".mp4"), "w").close()
    n3 = cn.unique_out_name("vlm2", out_dir=d, clock=lambda: fixed)
    check("collision with .mp4 also advances",
          n3 == "vlm2_20260725_153012_3", n3)
    nb = cn.unique_out_name("b1", out_dir=d, clock=lambda: fixed)
    check("different allocator, no collision",
          nb == "b1_20260725_153012", nb)
    check("stem starts with the allocator name",
          all(x.split("_")[0] in ("vlm2", "b1")
              for x in (n1, n2, n3, nb)))

print()
print("RESULT:", "ALL PASS" if not fails else f"{len(fails)} FAILURES: {fails}")
sys.exit(1 if fails else 0)
