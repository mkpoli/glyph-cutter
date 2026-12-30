"""Release archive checks without a Rust toolchain or a Visual Studio installation."""

from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def pack(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from rust.tools import package

    monkeypatch.setattr(package, "crates", lambda target: ())
    return package


def test_native_texts_are_complete_and_platform_specific(pack):
    linux = pack.licences("x86_64-unknown-linux-gnu")
    windows = pack.licences("x86_64-pc-windows-msvc")
    for name in (
        "onnxruntime-1.31.0-ThirdPartyNotices.txt",
        "freetype-2.13.3-FTL.txt",
        "freetype-2.13.3-GPLv2.txt",
    ):
        text = (pack.CRATE / "licences" / name).read_text(encoding="utf-8").strip()
        assert text in linux and text in windows
    terms = (pack.CRATE / "licences/msvc-2015-2022-runtime.txt").read_text(encoding="utf-8").strip()
    assert "Cpp_2015-2022_ENU.1033" in terms
    assert terms in windows and terms not in linux


def test_missing_runtime_notices_stop_packaging(pack, monkeypatch, tmp_path):
    monkeypatch.setattr(pack, "CRATE", tmp_path)
    with pytest.raises(FileNotFoundError, match="ThirdPartyNotices"):
        pack.licences("aarch64-apple-darwin")


def test_runtime_matches_the_bundled_terms(pack, monkeypatch, tmp_path):
    monkeypatch.setenv("PROGRAMFILES(X86)", str(tmp_path))
    monkeypatch.setattr(pack.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=str(tmp_path)))
    redist = tmp_path / "VC/Redist/MSVC"

    def install(version, names):
        crt = redist / version / "x64/Microsoft.VC143.CRT"
        crt.mkdir(parents=True)
        for name in names:
            (crt / name).touch()

    install("14.50.1", pack.MSVC_DLLS)
    install("14.44.11", pack.MSVC_DLLS[:-1])
    with pytest.raises(SystemExit, match="14.44"):
        list(pack.windows_libraries())
    install("14.44.9", pack.MSVC_DLLS)
    install("14.44.10", pack.MSVC_DLLS)
    assert list(pack.windows_libraries()) == [
        redist / "14.44.10/x64/Microsoft.VC143.CRT" / name
        for name in ("msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll")
    ]
