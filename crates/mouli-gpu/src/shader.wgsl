// One workgroup computes one (row, input vector): 64 threads share the row's blocks and
// add up their partial sums in shared memory. Weights stay packed; every format is read
// byte by byte from an array of 32-bit words.

struct Params {
    rows: u32,
    cols: u32,
    t: u32,
    row_bytes: u32,
}

@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

// A workgroup of 256 threads answers ROWS rows: 64 threads for each, so there are a quarter as many
// workgroups to start and the cost of adding up is shared.
const ROWS: u32 = 4u;
var<workgroup> partial: array<f32, 256>;

fn xv(i: u32) -> f32 {
    return x4[i >> 2u][i & 3u];
}

// Four bytes starting at byte `off`, which need not be a multiple of four.
fn u32_at(off: u32) -> u32 {
    let sh = (off & 3u) * 8u;
    let lo = w[off >> 2u];
    if (sh == 0u) {
        return lo;
    }
    return (lo >> sh) | (w[(off >> 2u) + 1u] << (32u - sh));
}

fn byte_at(off: u32) -> u32 {
    return (w[off >> 2u] >> ((off & 3u) * 8u)) & 255u;
}

fn signed_byte_at(off: u32) -> i32 {
    let b = i32(byte_at(off));
    return select(b, b - 256, b >= 128);
}

fn half_at(off: u32) -> f32 {
    let v = unpack2x16float(w[off >> 2u]);
    return select(v.x, v.y, (off & 2u) != 0u);
}

// Q4_K: scale and minimum of 32-value run j (the 12 packed bytes start at `s`).
fn scale_of(s: u32, j: u32) -> u32 {
    if (j < 4u) {
        return byte_at(s + j) & 63u;
    }
    return (byte_at(s + j + 4u) & 15u) | ((byte_at(s + j - 4u) >> 6u) << 4u);
}

fn min_of(s: u32, j: u32) -> u32 {
    if (j < 4u) {
        return byte_at(s + j + 4u) & 63u;
    }
    return (byte_at(s + j + 4u) >> 4u) | ((byte_at(s + j) >> 6u) << 4u);
}

// Q4_K scales and minimums of the two 32-value runs (2g and 2g+1) of a block, from the three
// words that hold its 12 packed bytes: (sc0, mn0, sc1, mn1). Bytes 0-3 hold the low six bits of
// the first four scales, 4-7 of the first four minimums, 8-11 the low and high nibbles of the
// last four, whose top two bits sit in the top of bytes 0-7.
fn scales2(s0: u32, s1: u32, s2: u32, g: u32) -> vec4<f32> {
    if (g < 2u) {
        let a = g * 16u;
        return vec4<f32>(
            f32((s0 >> a) & 63u), f32((s1 >> a) & 63u),
            f32((s0 >> (a + 8u)) & 63u), f32((s1 >> (a + 8u)) & 63u));
    }
    let k = (g - 2u) * 16u;
    let c0 = (s2 >> k) & 255u;
    let c1 = (s2 >> (k + 8u)) & 255u;
    return vec4<f32>(
        f32((c0 & 15u) | (((s0 >> (k + 6u)) & 3u) << 4u)),
        f32((c0 >> 4u) | (((s1 >> (k + 6u)) & 3u) << 4u)),
        f32((c1 & 15u) | (((s0 >> (k + 14u)) & 3u) << 4u)),
        f32((c1 >> 4u) | (((s1 >> (k + 14u)) & 3u) << 4u)));
}

fn reduce(lane: u32, mine: f32) -> f32 {
    partial[lane] = mine;
    workgroupBarrier();
    let l = lane & 63u;
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (l < s) {
            partial[lane] = partial[lane] + partial[lane + s];
        }
        workgroupBarrier();
    }
    return partial[lane - l];
}

fn row_of(wid: vec3<u32>, lane: u32) -> u32 {
    return (wid.x + wid.z * 65535u) * ROWS + (lane >> 6u);
}

var<workgroup> partial4: array<vec4<f32>, 64>;

// Adds up four sums at once across the 64 threads (one per row of the group of four).
fn reduce4(lane: u32, mine: vec4<f32>) -> vec4<f32> {
    partial4[lane] = mine;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (lane < s) {
            partial4[lane] = partial4[lane] + partial4[lane + s];
        }
        workgroupBarrier();
    }
    return partial4[0];
}

fn store4(first: u32, tok: u32, v: vec4<f32>) {
    for (var r = 0u; r < ROWS; r = r + 1u) {
        if (first + r < p.rows) {
            out[tok * p.rows + first + r] = v[r];
        }
    }
}

fn first_row(wid: vec3<u32>) -> u32 {
    return (wid.x + wid.z * 65535u) * ROWS;
}

fn nib_lo(q: u32) -> vec4<f32> {
    return vec4<f32>(f32(q & 15u), f32((q >> 8u) & 15u), f32((q >> 16u) & 15u), f32((q >> 24u) & 15u));
}

fn nib_hi(q: u32) -> vec4<f32> {
    return vec4<f32>(f32((q >> 4u) & 15u), f32((q >> 12u) & 15u), f32((q >> 20u) & 15u), f32((q >> 28u) & 15u));
}

// Four 6-bit values: the low four bits of each byte of `wl` and the low two bits of each of `wh`.
fn six(wl: u32, wh: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(i32((wl & 15u) | ((wh & 3u) << 4u)) - 32),
        f32(i32(((wl >> 8u) & 15u) | (((wh >> 8u) & 3u) << 4u)) - 32),
        f32(i32(((wl >> 16u) & 15u) | (((wh >> 16u) & 3u) << 4u)) - 32),
        f32(i32(((wl >> 24u) & 15u) | (((wh >> 24u) & 3u) << 4u)) - 32));
}

// A workgroup of 64 threads answers four rows. A thread takes one slice of a block (16 low and 16
// high nibbles of one 64-value group) and reads that slice of the input once for all four rows.
@compute @workgroup_size(64)
fn q4_k(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let first = first_row(wid);
    let tok = wid.y;
    let nb = p.cols / 256u;
    var acc = vec4<f32>(0.0);
    for (var u = lane; u < nb * 8u; u = u + 64u) {
        let b = u / 8u;
        let r = u % 8u;
        let g = r / 2u;
        let half = r % 2u;
        let xb = (tok * p.cols + b * 256u + g * 64u + half * 16u) >> 2u;
        let xl0 = x4[xb];
        let xl1 = x4[xb + 1u];
        let xl2 = x4[xb + 2u];
        let xl3 = x4[xb + 3u];
        let xh0 = x4[xb + 8u];
        let xh1 = x4[xb + 9u];
        let xh2 = x4[xb + 10u];
        let xh3 = x4[xb + 11u];
        let ones = vec4<f32>(1.0);
        let sxl = dot(xl0 + xl1 + xl2 + xl3, ones);
        let sxh = dot(xh0 + xh1 + xh2 + xh3, ones);
        for (var rr = 0u; rr < ROWS; rr = rr + 1u) {
            let row = first + rr;
            if (row >= p.rows) {
                break;
            }
            let base = row * p.row_bytes + b * 144u;
            let d = half_at(base);
            let dmin = half_at(base + 2u);
            let sw = (base + 4u) >> 2u;
            let sm = scales2(w[sw], w[sw + 1u], w[sw + 2u], g);
            let sc0 = sm.x;
            let mn0 = sm.y;
            let sc1 = sm.z;
            let mn1 = sm.w;
            let qs = (base + 16u + g * 32u + half * 16u) >> 2u;
            let q0 = w[qs];
            let q1 = w[qs + 1u];
            let q2 = w[qs + 2u];
            let q3 = w[qs + 3u];
            let sq0 = dot(nib_lo(q0), xl0) + dot(nib_lo(q1), xl1) + dot(nib_lo(q2), xl2) + dot(nib_lo(q3), xl3);
            let sq1 = dot(nib_hi(q0), xh0) + dot(nib_hi(q1), xh1) + dot(nib_hi(q2), xh2) + dot(nib_hi(q3), xh3);
            acc[rr] = acc[rr] + d * (sc0 * sq0 + sc1 * sq1) - dmin * (mn0 * sxl + mn1 * sxh);
        }
    }
    let total = reduce4(lane, acc);
    if (lane == 0u) {
        store4(first, tok, total);
    }
}

// Same layout for Q6_K: a thread takes 16 values of one block and reads their input once for the
// four rows.
@compute @workgroup_size(64)
fn q6_k(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let first = first_row(wid);
    let tok = wid.y;
    let nb = p.cols / 256u;
    var acc = vec4<f32>(0.0);
    for (var u = lane; u < nb * 16u; u = u + 64u) {
        let b = u / 16u;
        let g = u % 16u;
        let hf = g / 8u;
        let gg = g % 8u;
        let k = gg / 2u;
        let part = (gg % 2u) * 16u;
        let qh_shift = 2u * k;
        let ql_shift = 4u * (k >> 1u);
        let xb = (tok * p.cols + b * 256u + hf * 128u + 32u * k + part) >> 2u;
        let x0 = x4[xb];
        let x1 = x4[xb + 1u];
        let x2 = x4[xb + 2u];
        let x3 = x4[xb + 3u];
        for (var rr = 0u; rr < ROWS; rr = rr + 1u) {
            let row = first + rr;
            if (row >= p.rows) {
                break;
            }
            let base = row * p.row_bytes + b * 210u;
            let d = half_at(base + 208u);
            let sc = f32(signed_byte_at(base + 192u + g));
            let ql_at = base + hf * 64u + (k & 1u) * 32u + part;
            let qh_at = base + 128u + hf * 32u + part;
            let s = dot(six(u32_at(ql_at) >> ql_shift, u32_at(qh_at) >> qh_shift), x0)
                + dot(six(u32_at(ql_at + 4u) >> ql_shift, u32_at(qh_at + 4u) >> qh_shift), x1)
                + dot(six(u32_at(ql_at + 8u) >> ql_shift, u32_at(qh_at + 8u) >> qh_shift), x2)
                + dot(six(u32_at(ql_at + 12u) >> ql_shift, u32_at(qh_at + 12u) >> qh_shift), x3);
            acc[rr] = acc[rr] + d * sc * s;
        }
    }
    let total = reduce4(lane, acc);
    if (lane == 0u) {
        store4(first, tok, total);
    }
}

@compute @workgroup_size(256)
fn q8_0(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = row_of(wid, lane);
    let l = lane & 63u;
    let tok = wid.y;
    let nb = p.cols / 32u;
    var acc = 0.0;
    if (row < p.rows) {
        for (var b = l; b < nb; b = b + 64u) {
            let base = row * p.row_bytes + b * 34u;
            let d = half_at(base);
            let xb = tok * p.cols + b * 32u;
            var s = 0.0;
            for (var l = 0u; l < 32u; l = l + 1u) {
                s = s + f32(signed_byte_at(base + 2u + l)) * xv(xb + l);
            }
            acc = acc + d * s;
        }
    }
    let total = reduce(lane, acc);
    if (l == 0u && row < p.rows) {
        out[tok * p.rows + row] = total;
    }
}

// Prompt batches: a matrix times many vectors (p.t tokens). A workgroup computes a tile of
// GR rows x GT tokens: each step it unpacks GK columns of its rows into workgroup memory as floats,
// copies the same columns of its tokens next to them, and each of its 256 threads adds up 2 rows x
// 8 tokens from there. A weight is unpacked once per GT tokens, and an input value is read from
// memory once per GR rows instead of once per row. The tiles are stored column by column, so a
// thread reads its two rows as one vec2 and its tokens as two vec4. They take exactly the 16 KB
// every device offers.
const GR: u32 = 64u;
const GT: u32 = 64u;
const GK: u32 = 32u;
var<workgroup> wt: array<array<vec2<f32>, 32>, 32>;
var<workgroup> xt: array<array<vec4<f32>, 16>, 32>;

// Value `k` of row `row` of a Q4_K matrix, for 8 consecutive values starting at `k` (one 32-value
// run, so one scale and minimum).
fn q4_k_eight(row: u32, k: u32, out: ptr<function, array<f32, 8>>) {
    let b = k / 256u;
    let base = row * p.row_bytes + b * 144u;
    let j = (k % 256u) / 32u;
    let d = half_at(base) * f32(scale_of(base + 4u, j));
    let m = half_at(base + 2u) * f32(min_of(base + 4u, j));
    let at = base + 16u + (j / 2u) * 32u + (k % 32u);
    let sh = (j % 2u) * 4u;
    let w0 = u32_at(at);
    let w1 = u32_at(at + 4u);
    for (var i = 0u; i < 4u; i = i + 1u) {
        (*out)[i] = d * f32((w0 >> (8u * i + sh)) & 15u) - m;
        (*out)[i + 4u] = d * f32((w1 >> (8u * i + sh)) & 15u) - m;
    }
}

// The same for Q6_K (8 values starting at `k` share one 16-value scale).
fn q6_k_eight(row: u32, k: u32, out: ptr<function, array<f32, 8>>) {
    let b = k / 256u;
    let base = row * p.row_bytes + b * 210u;
    let i0 = k % 256u;
    let hf = i0 / 128u;
    let r = i0 % 128u;
    let q = r / 32u;
    let l = r % 32u;
    let d = half_at(base + 208u) * f32(signed_byte_at(base + 192u + hf * 8u + l / 16u + 2u * q));
    let ql_at = base + hf * 64u + l + (q & 1u) * 32u;
    let qh_at = base + 128u + hf * 32u + l;
    let ql_sh = (q >> 1u) * 4u;
    let qh_sh = 2u * q;
    let l0 = u32_at(ql_at);
    let l1 = u32_at(ql_at + 4u);
    let h0 = u32_at(qh_at);
    let h1 = u32_at(qh_at + 4u);
    for (var i = 0u; i < 4u; i = i + 1u) {
        let a = ((l0 >> (8u * i + ql_sh)) & 15u) | (((h0 >> (8u * i + qh_sh)) & 3u) << 4u);
        let c = ((l1 >> (8u * i + ql_sh)) & 15u) | (((h1 >> (8u * i + qh_sh)) & 3u) << 4u);
        (*out)[i] = d * f32(i32(a) - 32);
        (*out)[i + 4u] = d * f32(i32(c) - 32);
    }
}

fn tiled(wid: vec3<u32>, lane: u32, six_bit: bool) {
    let first = (wid.x + wid.z * 65535u) * GR;
    let t0 = wid.y * GT;
    // This thread's block of the answer: rows 2*tr, 2*tr+1 and tokens 8*tt .. 8*tt+7.
    let tr = lane % 32u;
    let tt = lane / 32u;
    var acc: array<vec4<f32>, 4>;
    // What it unpacks: 8 values of one row, and 8 values of one token.
    let wr = lane / 4u;
    let wc = (lane % 4u) * 8u;
    let xr = lane / 4u;
    let xc = (lane % 4u) * 8u;
    for (var k0 = 0u; k0 < p.cols; k0 = k0 + GK) {
        var v: array<f32, 8>;
        if (first + wr < p.rows) {
            if (six_bit) {
                q6_k_eight(first + wr, k0 + wc, &v);
            } else {
                q4_k_eight(first + wr, k0 + wc, &v);
            }
        }
        for (var i = 0u; i < 8u; i = i + 1u) {
            wt[wc + i][wr / 2u][wr % 2u] = v[i];
        }
        var xa = vec4<f32>(0.0);
        var xb = vec4<f32>(0.0);
        if (t0 + xr < p.t) {
            let at = ((t0 + xr) * p.cols + k0 + xc) >> 2u;
            xa = x4[at];
            xb = x4[at + 1u];
        }
        for (var i = 0u; i < 4u; i = i + 1u) {
            xt[xc + i][xr / 4u][xr % 4u] = xa[i];
            xt[xc + 4u + i][xr / 4u][xr % 4u] = xb[i];
        }
        workgroupBarrier();
        for (var kk = 0u; kk < GK; kk = kk + 1u) {
            let a = wt[kk][tr];
            let b0 = xt[kk][2u * tt];
            let b1 = xt[kk][2u * tt + 1u];
            acc[0] = acc[0] + a.x * b0;
            acc[1] = acc[1] + a.x * b1;
            acc[2] = acc[2] + a.y * b0;
            acc[3] = acc[3] + a.y * b1;
        }
        workgroupBarrier();
    }
    for (var r = 0u; r < 2u; r = r + 1u) {
        let row = first + 2u * tr + r;
        for (var j = 0u; j < 8u; j = j + 1u) {
            let tok = t0 + 8u * tt + j;
            if (row < p.rows && tok < p.t) {
                out[tok * p.rows + row] = acc[2u * r + j / 4u][j % 4u];
            }
        }
    }
}

@compute @workgroup_size(256)
fn q4_k_b(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    tiled(wid, lane, false);
}

@compute @workgroup_size(256)
fn q6_k_b(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    tiled(wid, lane, true);
}
