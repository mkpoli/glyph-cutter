// Finds the characters of a grey page with the small network. Glyph Atlas carries these functions in `/cutter`.
/** A box is kept from this probability on, and of two that share this much of their area the surer one. */
const LEAST = .35, SAME = .35
/** The long side of the first look. A second follows where characters came out under `LOW` or over `HIGH` pixels. */
const LONG = 1024, AIM = 32, LOW = 24, HIGH = 52, MOST = 1792

const logit = p => Math.log(p / (1 - p))

/** Reads the weights into the runtime's memory and gives what runs the network on one grey picture. */
export async function openNet(runtime, file) {
  const { instance } = await WebAssembly.instantiate(runtime, {}), m = instance.exports
  const bytes = new Uint8Array(file), size = new DataView(bytes.buffer, bytes.byteOffset).getUint32(0, true)
  const { steps, out } = JSON.parse(new TextDecoder().decode(bytes.subarray(4, 4 + size)))
  let at = 4 + size
  for (const s of steps) {
    if (s.op !== 'conv') continue
    const n = (s.each ? 1 : s.i) * s.k * s.k
    const scale = new Float32Array(bytes.slice(at, at += s.o * 4).buffer), bias = bytes.slice(at, at += s.o * 4)
    const q = new Int8Array(bytes.slice(at, at += n * s.o).buffer); at += -at & 3
    s.w = m.room(n * s.o * 4); s.b = m.room(s.o * 4)
    const w = new Float32Array(m.memory.buffer, s.w, n * s.o)
    for (let o = 0; o < s.o; o++) for (let k = 0; k < n; k++) w[o * n + k] = q[o * n + k] * scale[o]
    new Uint8Array(m.memory.buffer, s.b, s.o * 4).set(bias)
  }
  // All planes of a run lie in one stretch of memory, which only grows for a page larger than any before.
  let area = 0, held = 0
  return function run(x, w, h) {
    // The network halves a picture five times and adds the halves back, so both sides are multiples of 32.
    if (w % 32 || h % 32 || w > MOST || h > MOST || x.length !== w * h) throw new RangeError(`a picture of ${w} by ${h}`)
    const { planes, bytes: needed } = layout(steps, w, h)
    if (needed > held) {
      if (held) m.leave(area, held)
      // Nothing is held until there is room, also where asking for it fails.
      held = 0; area = m.room(needed); held = needed
    }
    new Float32Array(m.memory.buffer, area + planes[0].at, w * h).set(x)
    for (const s of steps) {
      const a = planes[s.x], r = planes[s.y], from = area + a.at, to = area + r.at
      if (s.op === 'sum') m.sum(from, to, a.c * a.w * a.h)
      else if (s.op !== 'conv') m.double(from, to, r.c, r.w, r.h)
      else if (s.k === 1) m.point(from, to, s.w, s.b, s.i, s.o, r.w * r.h, s.relu)
      else m.conv(from, to, s.w, s.b, s.i, s.o, a.w, a.h, s.k, s.s, s.each, s.relu)
    }
    const r = planes[out]
    return { data: new Float32Array(m.memory.buffer, area + r.at, r.c * r.w * r.h).slice(), w: r.w, h: r.h }
  }
}

/** Where each plane of a run lies, `{ at, c, w, h }`, and the bytes they need together. A plane no longer read gives its place to later ones. */
export function layout(steps, w, h) {
  const planes = [], used = []
  let bytes = 0
  const place = (id, c, w, h) => {
    const size = Math.ceil(c * w * h / 4) * 16
    let at = 0, i = 0
    for (; i < used.length && used[i].at - at < size; i++) at = used[i].at + used[i].size
    used.splice(i, 0, { id, at, size }); planes[id] = { at, c, w, h }; bytes = Math.max(bytes, at + size)
  }
  place(0, 1, w, h)
  for (const s of steps) {
    const a = planes[s.x]
    if (s.op === 'conv') place(s.y, s.o, Math.ceil(a.w / s.s), Math.ceil(a.h / s.s))
    for (const id of s.free) used.splice(used.findIndex(p => p.id === id), 1)
  }
  return { planes, bytes }
}

/**
 * The picture at `scale`, each pixel the mean of what it covers, its sides filled up to a multiple of 32 with
 * the grey of the paper.
 */
function resized(grey, w, h, scale) {
  const a = Math.round(w * scale), b = Math.round(h * scale), W = Math.ceil(a / 32) * 32, H = Math.ceil(b / 32) * 32
  const out = new Float32Array(W * H), row = new Float32Array(w), fx = w / a, fy = h / b
  let paper = 0, n = 0
  for (let i = 0; i < grey.length; i += 997) { paper += grey[i]; n++ }
  out.fill(paper / n / 255 * 4 - 2)
  for (let y = 0; y < b; y++) {
    if (fy > 1) {
      const top = y * fy, end = Math.min(h, top + fy)
      row.fill(0)
      for (let v = Math.floor(top); v < end; v++) {
        const part = Math.min(v + 1, end) - Math.max(v, top)
        for (let x = 0; x < w; x++) row[x] += grey[v * w + x] * part
      }
      for (let x = 0; x < w; x++) row[x] /= end - top
    } else {
      const from = Math.max(0, Math.min(h - 1, (y + .5) * fy - .5)), v = Math.floor(from), part = from - v, next = Math.min(h - 1, v + 1)
      for (let x = 0; x < w; x++) row[x] = grey[v * w + x] * (1 - part) + grey[next * w + x] * part
    }
    for (let x = 0; x < a; x++) {
      let value = 0
      if (fx > 1) {
        const left = x * fx, end = Math.min(w, left + fx)
        for (let v = Math.floor(left); v < end; v++) value += row[v] * (Math.min(v + 1, end) - Math.max(v, left))
        value /= end - left
      } else {
        const from = Math.max(0, Math.min(w - 1, (x + .5) * fx - .5)), v = Math.floor(from)
        value = row[v] * (1 - from + v) + row[Math.min(w - 1, v + 1)] * (from - v)
      }
      out[y * W + x] = value / 255 * 4 - 2
    }
  }
  return { x: out, W, H, kx: 1 / fx, ky: 1 / fy, a, b }
}

const shared = (p, q) => {
  const w = Math.min(p[0] + p[2], q[0] + q[2]) - Math.max(p[0], q[0]), h = Math.min(p[1] + p[3], q[1] + q[3]) - Math.max(p[1], q[1])
  return w > 0 && h > 0 ? w * h / (p[2] * p[3] + q[2] * q[3] - w * h) : 0
}

/** The peaks of the first plane, which tells where characters stand; the other four give each its box. */
function peaks({ data, w, h }, { kx, ky, a, b }) {
  const n = w * h, least = logit(LEAST), all = []
  const highest = (x, y, v) => {
    for (let q = Math.max(0, y - 1); q <= Math.min(h - 1, y + 1); q++) for (let p = Math.max(0, x - 1); p <= Math.min(w - 1, x + 1); p++) if (data[q * w + p] > v) return false
    return true
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x, v = data[i]
    if (v < least || !highest(x, y, v)) continue
    const width = Math.exp(data[n + i]) * 4, height = Math.exp(data[2 * n + i]) * 4, cx = (x + data[3 * n + i]) * 4, cy = (y + data[4 * n + i]) * 4
    const left = Math.max(0, cx - width / 2), top = Math.max(0, cy - height / 2), right = Math.min(a, cx + width / 2), bottom = Math.min(b, cy + height / 2)
    if (right - left > 2 && bottom - top > 2) all.push([left / kx, top / ky, (right - left) / kx, (bottom - top) / ky, v])
  }
  all.sort((p, q) => q[4] - p[4])
  const kept = []
  for (const p of all) if (!kept.some(q => shared(p, q) > SAME)) kept.push(p)
  return kept
}

const middle = values => values.sort((a, b) => a - b)[values.length >> 1]

/** The characters of a grey page as `[x, y, w, h, probability]`, the surest first. */
export function charactersIn(run, grey, w, h) {
  const look = scale => { const p = resized(grey, w, h, scale); return peaks(run(p.x, p.W, p.H), p) }
  const long = Math.max(w, h), scale = LONG / long
  let found = look(scale)
  if (found.length > 4) {
    const side = middle(found.map(b => Math.sqrt(b[2] * b[3]))) * scale
    const better = Math.min(MOST / long, scale * AIM / side)
    if ((side < LOW || side > HIGH) && Math.abs(better / scale - 1) > .12) found = look(better)
  }
  return found.map(([x, y, width, height, v]) => [x, y, width, height, 1 / (1 + Math.exp(-v))])
}
