"""Find which line in transformers.modeling_utils causes the crash."""
import sys, torch, pathlib, transformers

p = pathlib.Path(transformers.__file__).parent / 'modeling_utils.py'
lines = open(p).readlines()

# Print top-level executable code (not imports, not comments, not class/def)
print("Top-level statements in modeling_utils.py (after imports):")
for i, l in enumerate(lines[0:300], 1):
    stripped = l.strip()
    if (stripped
            and not stripped.startswith('#')
            and not stripped.startswith('import ')
            and not stripped.startswith('from ')
            and not stripped.startswith('"""')
            and not stripped.startswith("'''")
            and not l.startswith(' ')   # only module-level (no indent)
            and not l.startswith('\t')
    ):
        print(f"  {i:4d}: {l.rstrip()[:100]}", flush=True)
