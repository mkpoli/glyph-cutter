# glyph-cutter for a browser

The page cutter as WebAssembly. The page decodes the picture and runs the two models, for example with ONNX Runtime
Web; this code finds the layout, prepares what the models read and decides the boxes, with the code of the command line.

```sh
rustup target add wasm32-unknown-unknown
# The file names its sources in its error messages; this keeps your home folder out of them.
export RUSTFLAGS="--remap-path-prefix=$HOME=/build"
wasm-pack build --release --target web --out-name glyph_cutter   # writes pkg/
```

```js
import init, { Page } from './pkg/glyph_cutter.js'
await init()
const page = new Page(width, height, rgba)            // a canvas's pixels
page.areas()                                          // text areas, without a model
const cut = JSON.parse(await page.cut(detect, classify, frame, 3429, 128, true))
// cut.boxes: [{ box: [x, y, w, h], probability, kind, zone, original, corners }]
const { box: [x, y, w, h], original, corners } = cut.boxes[0]
const crop = page.crop(x, y, w, h, 0.08, 384, page.paper(),
  original && Int32Array.from(original), corners && Int32Array.from(corners))
page.free()
```

`detect(input, count)` and `classify(input, count)` run `detector.onnx` on `[count, 3, 1024, 1024]` and
`classifier.onnx` on `[count, 3, 128, 128]`, and promise a list of `{ name, dims, data }`. `frame` is the text of
`frame.json`.

On isolated columns, pass `corners` to fill the neighbouring stroke with paper where two characters interlock.
For a trimmed box, `original` holds the input rectangle. Pass it to `page.crop` to retain one pixel of faint stroke edges inside that rectangle and fill the remaining padding with paper. A box with corner masks carries its original rectangle even when the bounds match. Other unchanged boxes have `original: null`.

The code is under the MIT licence. The model weights are CC BY-SA 4.0: a page that uses them names them.
