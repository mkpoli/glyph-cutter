# Programs to download

`glyph-cutter` as one program. It needs no Python, and nothing else has to be installed.

| Computer | File on the [releases page](https://github.com/mkpoli/glyph-cutter/releases) |
| --- | --- |
| Windows 11, 64-bit | `glyph-cutter-…-windows-x86_64.zip` |
| macOS, Apple silicon | `glyph-cutter-…-macos-arm64.tar.gz` |
| Linux, x86-64, glibc 2.38 or later (Ubuntu 24.04, Debian 13) | `glyph-cutter-…-linux-x86_64.tar.gz` |

For another system, such as a Mac with an Intel processor, use the [Python package](https://github.com/mkpoli/glyph-cutter#install).

## Cut a book

1. Unpack the file, and put your scan, a PDF or a folder of page images, in the unpacked folder. On
   Windows, leave the `.dll` files beside the program.
2. Open a terminal in that folder. On Windows, right-click in the folder and choose *Open in Terminal*.
3. Download the models. This is needed once and takes about 200 MB.
4. Cut the first pages, and look at the result in the folder `crops`.

Windows:

```powershell
.\glyph-cutter.exe cut --help
.\glyph-cutter.exe fetch
.\glyph-cutter.exe cut book.pdf --pages 1-3 --out crops
```

macOS and Linux:

```sh
./glyph-cutter cut --help
./glyph-cutter fetch
./glyph-cutter cut book.pdf --pages 1-3 --out crops
```

The first command lists the options. Without `--pages`, the program cuts the whole book.
The [main README](https://github.com/mkpoli/glyph-cutter#readme) explains the options and output files.

## If the system stops the program

The programs are not signed, so Windows and macOS warn about them the first time.

- **Windows:** choose *More info*, then *Run anyway*.
- **macOS:** run `xattr -d com.apple.quarantine glyph-cutter` in the unpacked folder.

## Check the download

`SHA256SUMS` on the releases page lists the checksum of each file. Compare it with
the one these commands show in the folder you downloaded to:

```sh
sha256sum glyph-cutter-*.tar.gz                                # Linux
shasum -a 256 glyph-cutter-*.tar.gz                            # macOS
```

```powershell
Get-FileHash glyph-cutter-*.zip                                # Windows
```

## Licences

The programs read PDFs with MuPDF, which is AGPL-3.0, so each program as a whole is under the AGPL-3.0
(`LICENSE.txt`). The code of glyph-cutter itself is MIT (`LICENSE-glyph-cutter.txt`), and
`THIRD-PARTY-LICENSES.txt` holds the licences of the libraries.

The source is this repository at the version's tag, together with the libraries at the versions in
`rust/Cargo.lock`. Cargo fetches them from crates.io; MuPDF's own source is inside the crate
[`mupdf-sys`](https://crates.io/crates/mupdf-sys). The `ort-sys` crate downloads the native
[ONNX Runtime 1.31.0](https://github.com/microsoft/onnxruntime/tree/v1.31.0) library separately.
