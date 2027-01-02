// Dictionary pages whose headwords alone are boxed get boxes for the small type between them:
//   node gloss.mjs runtime.wasm base.net heads.jsonl out.jsonl
// `base.net` must come from a training without these books' held-out relatives (README.md).
import { readFileSync, writeFileSync } from 'node:fs'
import { charactersIn, openNet } from './find.mjs'

const [runtime, weights, heads, out] = process.argv.slice(2), file = readFileSync(weights)
const run = await openNet(readFileSync(runtime), file.buffer.slice(file.byteOffset, file.byteOffset + file.length))
const covered = (b, h) => Math.max(0, Math.min(b[0] + b[2], h[0] + h[2]) - Math.max(b[0], h[0])) * Math.max(0, Math.min(b[1] + b[3], h[1] + h[3]) - Math.max(b[1], h[1])) / (b[2] * b[3])
const rows = readFileSync(heads, 'utf8').trim().split('\n').map(line => JSON.parse(line)).map(page => {
  const found = charactersIn(run, new Uint8Array(readFileSync(page.gray)), page.w, page.h).map(box => box.slice(0, 4))
  return { ...page, boxes: [...found.filter(box => !page.heads.some(head => covered(box, head) > .4)), ...page.heads] }
})
writeFileSync(out, rows.map(row => JSON.stringify(row)).join('\n') + '\n')
console.log(rows.length, 'pages')
