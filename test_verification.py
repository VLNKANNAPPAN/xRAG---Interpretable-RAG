"""Compatibility entry point. Tests use isolated stores, never reset a running workspace."""
import subprocess
import sys
if __name__ == "__main__":
    raise SystemExit(subprocess.call([sys.executable,"-m","pytest","-q","tests"]))
