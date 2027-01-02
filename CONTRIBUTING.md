# Contributing

One change per pull request. Run the unit tests and the linter before opening it:

```sh
uv sync --extra cpu --group dev
uv run pytest
uv run ruff check
```

[`rust/`](rust/README.md) is a port of `src/glyph_cutter` that is held to the same output. A change to what
the Python package cuts or writes needs the same change there: record the new results, then make the port
match them.

```sh
uv run python rust/tools/golden.py
cd rust && cargo fmt && cargo clippy --all-targets && cargo test
```

The models are not in the repository. A change that needs a page to test with should name the
source and its licence in the pull request, and not commit the page.

## Releasing the programs

Set the same version in `pyproject.toml` and `rust/Cargo.toml`, merge, and push the tag `v` plus that version.
[`programs.yml`](.github/workflows/programs.yml) builds the three programs, tries each on the test page, and
leaves a draft release with their checksums. Read it, then publish it by hand. Tags of model releases, such as
`v0.2.0-couvreur`, build nothing. `python rust/tools/package.py rust/target/release linux-x86_64 dist` does
the packing of one platform locally.
