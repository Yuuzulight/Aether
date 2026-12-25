"""Stage a prebuilt CLI and a sorted sha256sum-compatible manifest."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile


def package(binary, output, root=Path(__file__).resolve().parents[1]):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    name = "bin/aether-cli" + (".exe" if binary.suffix.lower() == ".exe" else "")
    files = {n: root / n for n in ("LICENSE", "NOTICE", "README.md", "THIRD_PARTY_NOTICES.md")}
    files[name] = binary
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "release"
        (stage / "bin").mkdir(parents=True)
        lines = []
        for relative, source in sorted(files.items()):
            target = stage / relative
            shutil.copy(source, target)
            digest = hashlib.sha256()
            with target.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            lines.append(f"{digest.hexdigest()}  {relative}\n")
        (stage / "SHA256SUMS.txt").write_bytes("".join(lines).encode("ascii"))
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        package(args.binary, args.output)
    except OSError as error:
        parser.error(str(error))
