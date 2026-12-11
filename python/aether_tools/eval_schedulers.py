import json
import pathlib
import subprocess
import sys


def main() -> int:
    root = pathlib.Path(__file__).resolve().parents[2]
    cli = root / "build" / "Release" / "aether-cli.exe"
    if not cli.exists():
        cli = root / "build" / "aether-cli"
    proc = subprocess.run([str(cli), "eval-schedulers", "--json"], check=True, capture_output=True, text=True)
    data = json.loads(proc.stdout)
    print(json.dumps(data, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
