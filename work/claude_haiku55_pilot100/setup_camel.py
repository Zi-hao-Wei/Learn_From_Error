"""Install pinned dependencies inside this package and apply a portability patch."""
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
target = root / "camel_deps"
subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(target),
                "-r", str(root / "requirements-lock.txt")], check=True)
path = target / "camel" / "toolkits" / "earth_science_toolkit.py"
original = "TEMP_DIR = Path('/tmp/earth_science')"
replacement = "TEMP_DIR = Path(os.environ.get('CAMEL_EARTH_TEMP_DIR', '/tmp/earth_science'))"
source = path.read_text(encoding="utf-8")
if original in source:
    path.write_text(source.replace(original, replacement, 1), encoding="utf-8")
elif replacement not in source:
    raise RuntimeError("Unexpected CAMEL source: review the temporary-directory patch manually.")
print("Installed pinned CAMEL and configured the one-line Windows temp-path patch.")
