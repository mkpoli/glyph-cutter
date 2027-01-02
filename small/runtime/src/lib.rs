//! Runs a small convolutional network: plain, depthwise and 1x1 convolutions, sums, and doubling. Channels lie one
//! after another, each a whole plane. Weights come as one signed byte each with a scale for each output channel.
use core::arch::wasm32::*;
#[cfg(target_feature = "relaxed-simd")]
#[inline(always)]
fn fma(a: v128, b: v128, c: v128) -> v128 {
    f32x4_relaxed_madd(a, b, c)
}
#[cfg(not(target_feature = "relaxed-simd"))]
#[inline(always)]
fn fma(a: v128, b: v128, c: v128) -> v128 {
    f32x4_add(f32x4_mul(a, b), c)
}

/// Memory for weights and planes, on a 16-byte boundary.
#[unsafe(no_mangle)]
pub extern "C" fn room(bytes: usize) -> *mut u8 {
    let mut v = Vec::<u128>::with_capacity(bytes.div_ceil(16));
    let p = v.as_mut_ptr();
    core::mem::forget(v);
    p as *mut u8
}

/// Gives back what `room` gave for the same number of bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn leave(p: *mut u8, bytes: usize) {
    unsafe {
        drop(Vec::<u128>::from_raw_parts(
            p as *mut u128,
            0,
            bytes.div_ceil(16),
        ))
    }
}

#[inline(always)]
unsafe fn act(v: v128, relu: bool) -> v128 {
    if relu {
        f32x4_pmax(v, f32x4_splat(0.0))
    } else {
        v
    }
}

/// 1x1: `o` planes from `i` planes of `n` values; `wt` is o*i, `b` o. Eight values of four planes at a time.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn point(
    x: *const f32,
    y: *mut f32,
    wt: *const f32,
    b: *const f32,
    i: usize,
    o: usize,
    n: usize,
    relu: bool,
) {
    unsafe {
        // Blocks of the plane small enough that all inputs of a block stay in the near cache.
        let block = 256.min(n);
        let mut at = 0;
        while at < n {
            let end = (at + block).min(n);
            let mut c = 0;
            while c < o {
                let k = (o - c).min(4);
                let mut p = at;
                if k == 4 {
                    while p + 8 <= end {
                        let mut a = [[f32x4_splat(0.0); 2]; 4];
                        for q in 0..4 {
                            a[q] = [f32x4_splat(*b.add(c + q)); 2];
                        }
                        let [mut a0, mut a1, mut a2, mut a3] = a;
                        for j in 0..i {
                            let s = x.add(j * n + p);
                            let u = v128_load(s as *const v128);
                            let v = v128_load(s.add(4) as *const v128);
                            let w = f32x4_splat(*wt.add(c * i + j));
                            a0[0] = fma(u, w, a0[0]);
                            a0[1] = fma(v, w, a0[1]);
                            let w = f32x4_splat(*wt.add((c + 1) * i + j));
                            a1[0] = fma(u, w, a1[0]);
                            a1[1] = fma(v, w, a1[1]);
                            let w = f32x4_splat(*wt.add((c + 2) * i + j));
                            a2[0] = fma(u, w, a2[0]);
                            a2[1] = fma(v, w, a2[1]);
                            let w = f32x4_splat(*wt.add((c + 3) * i + j));
                            a3[0] = fma(u, w, a3[0]);
                            a3[1] = fma(v, w, a3[1]);
                        }
                        for (q, a) in [a0, a1, a2, a3].iter().enumerate() {
                            let t = y.add((c + q) * n + p);
                            v128_store(t as *mut v128, act(a[0], relu));
                            v128_store(t.add(4) as *mut v128, act(a[1], relu));
                        }
                        p += 8;
                    }
                }
                for q in c..c + k {
                    for p in p..end {
                        let mut s = *b.add(q);
                        for j in 0..i {
                            s += *x.add(j * n + p) * *wt.add(q * i + j);
                        }
                        *y.add(q * n + p) = if relu { s.max(0.0) } else { s };
                    }
                }
                c += k;
            }
            at = end;
        }
    }
}

/// Plain (`each` false) or depthwise (`each` true) convolution with a square kernel, zeros outside the picture.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn conv(
    x: *const f32,
    y: *mut f32,
    wt: *const f32,
    b: *const f32,
    i: usize,
    o: usize,
    w: usize,
    h: usize,
    k: usize,
    step: usize,
    each: bool,
    relu: bool,
) {
    unsafe {
        let (ow, oh, r) = (w.div_ceil(step), h.div_ceil(step), k / 2);
        let pw = w + 2 * r + 8;
        let mut rows = vec![0f32; pw * k];
        let fan = if each { 1 } else { i };
        for c in 0..o {
            let out = y.add(c * ow * oh);
            for p in 0..ow * oh {
                *out.add(p) = *b.add(c);
            }
            for f in 0..fan {
                let src = x.add(if each { c } else { f } * w * h);
                let ker = wt.add((c * fan + f) * k * k);
                // A ring of padded rows.
                let fill = |rows: &mut [f32], y: isize| {
                    let slot = y.rem_euclid(k as isize) as usize * pw;
                    rows[slot..slot + pw].fill(0.0);
                    if y >= 0 && (y as usize) < h {
                        core::ptr::copy_nonoverlapping(
                            src.add(y as usize * w),
                            rows.as_mut_ptr().add(slot + r),
                            w,
                        );
                    }
                };
                let mut next = -(r as isize);
                for oy in 0..oh {
                    let cy = (oy * step) as isize;
                    while next <= cy + r as isize {
                        fill(&mut rows, next);
                        next += 1;
                    }
                    let line = out.add(oy * ow);
                    for ky in 0..k {
                        let row = rows.as_ptr().add(
                            (cy - r as isize + ky as isize).rem_euclid(k as isize) as usize * pw,
                        );
                        let kr = ker.add(ky * k);
                        let mut ox = 0;
                        if step == 1 {
                            while ox + 4 <= ow {
                                let mut s = v128_load(line.add(ox) as *const v128);
                                for kx in 0..k {
                                    s = fma(
                                        v128_load(row.add(ox + kx) as *const v128),
                                        f32x4_splat(*kr.add(kx)),
                                        s,
                                    );
                                }
                                v128_store(line.add(ox) as *mut v128, s);
                                ox += 4;
                            }
                        } else if step == 2 {
                            while ox + 4 <= ow && ox * 2 + k + 8 <= pw {
                                let mut s = v128_load(line.add(ox) as *const v128);
                                for kx in 0..k {
                                    let q = row.add(ox * 2 + kx);
                                    let u = v128_load(q as *const v128);
                                    let v = v128_load(q.add(4) as *const v128);
                                    s = fma(
                                        i32x4_shuffle::<0, 2, 4, 6>(u, v),
                                        f32x4_splat(*kr.add(kx)),
                                        s,
                                    );
                                }
                                v128_store(line.add(ox) as *mut v128, s);
                                ox += 4;
                            }
                        }
                        while ox < ow {
                            let mut s = *line.add(ox);
                            for kx in 0..k {
                                s += *row.add(ox * step + kx) * *kr.add(kx);
                            }
                            *line.add(ox) = s;
                            ox += 1;
                        }
                    }
                }
            }
            if relu {
                for p in 0..ow * oh {
                    let v = out.add(p);
                    *v = (*v).max(0.0);
                }
            }
        }
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sum(x: *const f32, y: *mut f32, n: usize) {
    unsafe {
        for p in 0..n {
            *y.add(p) += *x.add(p);
        }
    }
}
/// Adds `x`, each value twice across and twice down, to `y` of `w` by `h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn double(x: *const f32, y: *mut f32, c: usize, w: usize, h: usize) {
    unsafe {
        let (a, b) = (w / 2, h / 2);
        for c in 0..c {
            for r in 0..h {
                let s = x.add(c * a * b + r / 2 * a);
                let t = y.add(c * w * h + r * w);
                for p in 0..w {
                    *t.add(p) += *s.add(p / 2);
                }
            }
        }
    }
}
