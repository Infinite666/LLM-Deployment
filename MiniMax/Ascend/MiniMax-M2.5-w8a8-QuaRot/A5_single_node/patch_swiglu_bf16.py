"""Optional backport for the vLLM-Ascend 0.30.0 Triton SwiGLU kernel."""

import argparse
import importlib.util
from pathlib import Path
from shutil import copymode
from tempfile import NamedTemporaryFile


OLD = b"        out = x1 * tl.sigmoid(x1) * x2"
NEW = b"        out = x1 * tl.sigmoid(x1.to(tl.float32)) * x2"


def replace_kernel(path, data):
    compile(data, str(path), "exec")
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    temp = Path(tmp.name)
    try:
        copymode(path, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__ + " Default: check only.")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--apply", action="store_true", help="Back up and patch the installed kernel.")
    actions.add_argument("--restore", action="store_true", help="Restore the unchanged patched file from backup.")
    args = parser.parse_args()

    spec = importlib.util.find_spec("vllm_ascend")
    if not spec or not spec.origin:
        parser.error("Run with the Python interpreter used by vLLM in the A5 container.")
    path = (Path(spec.origin).parent / "ops/triton/activation/swiglu_quant.py").resolve()
    print(path)
    backup = path.with_suffix(".py.pre-bf16-fix")
    source = path.read_bytes()
    if args.restore:
        if not backup.is_file():
            parser.error("No backup found.")
        original = backup.read_bytes()
        if original.count(OLD) != 1 or source != original.replace(OLD, NEW):
            parser.error("Current file does not match the patched backup. Refusing to overwrite.")
        replace_kernel(path, original)
        print("Restored original kernel.")
        return

    if NEW in source and OLD not in source:
        print("FP32 sigmoid cast already present. No changes.")
        return
    if b"def _swiglu_quant_kernel(" not in source or source.splitlines().count(OLD) != 1 or source.count(OLD) != 1:
        parser.error("Unexpected kernel source. No changes.")
    if not args.apply:
        print("Found the unpatched sigmoid expression. Check the traceback before using --apply.")
        return
    if backup.exists():
        if backup.read_bytes() != source:
            parser.error("An unrelated backup already exists. No changes.")
    else:
        with backup.open("xb") as f:
            f.write(source)
    replace_kernel(path, source.replace(OLD, NEW))
    print(f"Patched sigmoid. Backup: {backup}")


if __name__ == "__main__":
    main()
