"""Pack a built program with its guide and the licences of what is linked into it.

    python tools/package.py target/release linux-x86_64 dist

The program is tried on the test page first: a build that cannot cut is not packed.
"""

import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from collections.abc import Iterator
from pathlib import Path

CRATE = Path(__file__).resolve().parents[1]
ROOT = CRATE.parent
LICENCE_NAMES = ("licen", "copying", "copyright", "notice", "unlicense")
CODE = (".rs", ".rtf", ".h", ".c")

# Linked in from a download of the `ort-sys` crate, which does not carry the licence.
ONNX_RUNTIME = """MIT License

Copyright (c) Microsoft Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

# The texts in `licences/` belong to these versions. With another version, renew them.
TEXTS_FOR = {"ort-sys": "2.0.0-rc.15", "mupdf-sys": "0.8.0"}

JPEG = "This software is based in part on the work of the Independent JPEG Group."

MICROSOFT = """The msvcp140 and vcruntime140 files are passed on under the terms for Visual Studio's
redistributable code: https://learn.microsoft.com/visualstudio/releases/2022/redistribution
"""

# Parts of MuPDF's third-party folder that are not built into the program.
UNUSED = {"curl", "freeglut", "leptonica", "plugins", "tesseract", "utils", "zint", "zxing-cpp"}


def pdf_of(jpeg: bytes, width: int, height: int) -> bytes:
    """A PDF of one page that shows the picture."""
    drawn = b"q %d 0 0 %d 0 0 cm /P Do Q" % (width, height)
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 %d %d]/Resources<</XObject<</P 4 0 R>>>>/Contents 5 0 R>>"
        % (width, height),
        b"<</Type/XObject/Subtype/Image/Width %d/Height %d/ColorSpace/DeviceRGB/BitsPerComponent 8"
        b"/Filter/DCTDecode/Length %d>>stream\n%s\nendstream" % (width, height, len(jpeg), jpeg),
        b"<</Length %d>>stream\n%s\nendstream" % (len(drawn), drawn),
    ]
    text, starts = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        starts.append(len(text))
        text += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    table = len(text)
    rows = b"".join(b"%010d 00000 n \n" % start for start in starts)
    size = len(objects) + 1
    text += b"xref\n0 %d\n0000000000 65535 f \n%s" % (size, rows)
    return text + b"trailer\n<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n" % (size, table)


def try_out(program: Path) -> None:
    """Cut the test page, and the same page in a PDF. Line boxes need no models."""
    page = CRATE / "tests/golden/page.jpg"
    lines = json.loads((CRATE / "tests/golden/given.json").read_text(encoding="utf-8"))["lines"]
    expected = json.loads((CRATE / "tests/golden/expected.json").read_text(encoding="utf-8"))["typeset"]
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)
        (out / "page.pdf").write_bytes(pdf_of(page.read_bytes(), 760, 980))
        for source in (page, out / "page.pdf"):
            rows = [{"source": source.name, "page": 1, "vertical": True, **line} for line in lines]
            boxes = out / "lines.jsonl"
            boxes.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            crops = out / source.suffix[1:]
            options = ["--mode", "typeset", "--lines", boxes, "--dpi", "72", "--out", crops]
            subprocess.run([program, "cut", source, *options], check=True)
            count = len(list(crops.rglob("*.png")))
            if count != len(expected):
                sys.exit(f"the program cut {count} characters from {source.name}, not {len(expected)}")


def crates(target: str) -> Iterator[dict]:
    """The packages linked into the program: build tools and tests are left out."""
    listed = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--locked", "--filter-platform", target],
        cwd=CRATE, check=True, capture_output=True,
    )
    data = json.loads(listed.stdout)
    packages = {package["id"]: package for package in data["packages"]}
    needs = {
        node["id"]: [
            need["pkg"] for need in node["deps"] if any(kind["kind"] is None for kind in need["dep_kinds"])
        ]
        for node in data["resolve"]["nodes"]
    }
    root = data["resolve"]["root"]
    seen, waiting = {root}, [root]
    while waiting:
        for need in needs[waiting.pop()]:
            if need not in seen:
                seen.add(need)
                waiting.append(need)
    yield from sorted((packages[one] for one in seen - {root}), key=lambda package: package["name"])


def licence_files(folder: Path) -> Iterator[Path]:
    """The licence files of a package and of the C libraries it carries."""
    for path, folders, names in os.walk(folder):
        folders[:] = sorted(name for name in folders if name not in {"src", "tests", "examples"} | UNUSED)
        for name in sorted(names):
            if name.lower().startswith(LICENCE_NAMES) and not name.lower().endswith(CODE):
                yield Path(path) / name


def licences(target: str) -> str:
    parts = [JPEG, f"ONNX Runtime\n\n{ONNX_RUNTIME}"]
    if "windows" in target:
        parts.append(f"Microsoft libraries beside the program\n\n{MICROSOFT}")
    for file in sorted((CRATE / "licences").iterdir()):
        parts.append(f"{file.name}\n\n{file.read_text(encoding='utf-8', errors='replace').strip()}")
    for package in crates(target):
        if TEXTS_FOR.get(package["name"], package["version"]) != package["version"]:
            sys.exit(f"{package['name']} is now {package['version']}: renew licences/, then TEXTS_FOR")
        folder = Path(package["manifest_path"]).parent
        parts.append(f"{package['name']} {package['version']}: {package['license'] or 'see below'}\n"
                     f"{package['repository'] or ''}")
        for file in licence_files(folder):
            text = file.read_text(encoding="utf-8", errors="replace").strip()
            parts.append(f"{package['name']}/{file.relative_to(folder).as_posix()}\n\n{text}")
    return f"\n\n{'=' * 80}\n\n".join(parts) + "\n"


def windows_libraries() -> Iterator[Path]:
    """Microsoft's C++ runtime from Visual Studio, which a computer may lack. DirectML, which the program also
    loads, comes with Windows: Microsoft's terms for the copy cargo fetches do not go with the AGPL."""
    vswhere = Path(os.environ["PROGRAMFILES(X86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    found = subprocess.run(
        [vswhere, "-latest", "-products", "*", "-property", "installationPath"],
        check=True, capture_output=True, text=True,
    )
    runtimes = sorted(Path(found.stdout.strip()).glob("VC/Redist/MSVC/*/x64/Microsoft.VC*.CRT"))
    if not runtimes:
        sys.exit("Visual Studio has no C++ runtime to pass on")
    for name in ("msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
        yield runtimes[-1] / name


def agpl() -> bytes:
    """The licence of the program as a whole, which MuPDF sets."""
    folder = next(Path(one["manifest_path"]).parent for one in crates(host()) if one["name"] == "mupdf-sys")
    return (folder / "mupdf/COPYING").read_bytes()


def host() -> str:
    shown = subprocess.run(["rustc", "-vV"], check=True, capture_output=True, text=True).stdout
    return next(line.removeprefix("host: ") for line in shown.splitlines() if line.startswith("host: "))


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("built", type=Path, help="the folder of the built program")
    parser.add_argument("platform", help="the last part of the file name, such as linux-x86_64")
    parser.add_argument("out", type=Path, help="the folder to put the archive in")
    args = parser.parse_args()

    windows = os.name == "nt"
    program = (args.built / ("glyph-cutter.exe" if windows else "glyph-cutter")).resolve()
    version = subprocess.run([program, "version"], check=True, capture_output=True, text=True).stdout.strip()
    try_out(program)

    name = f"glyph-cutter-{version}-{args.platform}"
    files = {
        program.name: program.read_bytes(),
        "README.md": (ROOT / "docs/programs.md").read_bytes(),
        "LICENSE.txt": agpl(),
        "LICENSE-glyph-cutter.txt": (ROOT / "LICENSE").read_bytes(),
        "THIRD-PARTY-LICENSES.txt": licences(host()).encode(),
    }
    if windows:
        files |= {library.name: library.read_bytes() for library in windows_libraries()}
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        for file, content in files.items():
            (Path(folder) / file).write_bytes(content)
        (Path(folder) / program.name).chmod(0o755)
        if windows:
            archive = args.out / f"{name}.zip"
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as packed:
                for file in files:
                    packed.write(Path(folder) / file, f"{name}/{file}")
        else:
            archive = args.out / f"{name}.tar.gz"
            with tarfile.open(archive, "w:gz") as packed:
                for file in files:
                    packed.add(Path(folder) / file, f"{name}/{file}")
    print(archive)


if __name__ == "__main__":
    main()
