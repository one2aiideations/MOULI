// Matrix products that read the input as 8-bit blocks (see quant.wgsl) and add up four packed bytes
// at a time with the integer dot product. Weights stay packed as in shader.wgsl.

struct Params {
    rows: u32,
    cols: u32,
    t: u32,
    row_bytes: u32,
}

@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> xq: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

const ROWS: u32 = 4u;
const LOW: u32 = 0x0F0F0F0Fu;
var<workgroup> partial: array<f32, 256>;
var<workgroup> partial4: array<vec4<f32>, 64>;

fn xf(i: u32) -> f32 {
    return bitcast<f32>(xq[i]);
}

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

fn store4(first: u32, v: vec4<f32>) {
    for (var r = 0u; r < ROWS; r = r + 1u) {
        if (first + r < p.rows) {
            out[first + r] = v[r];
        }
    }
}

fn first_row(wid: vec3<u32>) -> u32 {
    return (wid.x + wid.z * 65535u) * ROWS;
}

// Four unsigned 6-bit values per word, as signed bytes (value - 32).
fn six_bytes(wl: u32, wh: u32) -> u32 {
    let v = (wl & LOW) | ((wh & 0x03030303u) << 4u);
    let t = v ^ 0x20202020u;
    return t | (((t >> 5u) & 0x01010101u) * 0xC0u);
}

@compute @workgroup_size(64)
fn q4_k(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let first = first_row(wid);
    let nb = p.cols / 256u;
    var acc = vec4<f32>(0.0);
    for (var u = lane; u < nb * 8u; u = u + 64u) {
        let b = u / 8u;
        let r = u % 8u;
        let g = r / 2u;
        let half = r % 2u;
        let xl = (b * 8u + 2u * g) * 12u;
        let xh = xl + 12u;
        let dxl = xf(xl + 8u);
        let dxh = xf(xh + 8u);
        let sxl = xf(xl + 9u + half);
        let sxh = xf(xh + 9u + half);
        let a0 = xq[xl + half * 4u];
        let a1 = xq[xl + half * 4u + 1u];
        let a2 = xq[xl + half * 4u + 2u];
        let a3 = xq[xl + half * 4u + 3u];
        let c0 = xq[xh + half * 4u];
        let c1 = xq[xh + half * 4u + 1u];
        let c2 = xq[xh + half * 4u + 2u];
        let c3 = xq[xh + half * 4u + 3u];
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
            let il = dot4I8Packed(q0 & LOW, a0) + dot4I8Packed(q1 & LOW, a1)
                + dot4I8Packed(q2 & LOW, a2) + dot4I8Packed(q3 & LOW, a3);
            let ih = dot4I8Packed((q0 >> 4u) & LOW, c0) + dot4I8Packed((q1 >> 4u) & LOW, c1)
                + dot4I8Packed((q2 >> 4u) & LOW, c2) + dot4I8Packed((q3 >> 4u) & LOW, c3);
            acc[rr] = acc[rr] + d * (sc0 * dxl * f32(il) + sc1 * dxh * f32(ih)) - dmin * (mn0 * sxl + mn1 * sxh);
        }
    }
    let total = reduce4(lane, acc);
    if (lane == 0u) {
        store4(first, total);
    }
}

@compute @workgroup_size(64)
fn q6_k(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let first = first_row(wid);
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
        let xb = (b * 8u + hf * 4u + k) * 12u;
        let dx = xf(xb + 8u);
        let w0 = (part >> 2u);
        let a0 = xq[xb + w0];
        let a1 = xq[xb + w0 + 1u];
        let a2 = xq[xb + w0 + 2u];
        let a3 = xq[xb + w0 + 3u];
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
            let s = dot4I8Packed(six_bytes(u32_at(ql_at) >> ql_shift, u32_at(qh_at) >> qh_shift), a0)
                + dot4I8Packed(six_bytes(u32_at(ql_at + 4u) >> ql_shift, u32_at(qh_at + 4u) >> qh_shift), a1)
                + dot4I8Packed(six_bytes(u32_at(ql_at + 8u) >> ql_shift, u32_at(qh_at + 8u) >> qh_shift), a2)
                + dot4I8Packed(six_bytes(u32_at(ql_at + 12u) >> ql_shift, u32_at(qh_at + 12u) >> qh_shift), a3);
            acc[rr] = acc[rr] + d * sc * dx * f32(s);
        }
    }
    let total = reduce4(lane, acc);
    if (lane == 0u) {
        store4(first, total);
    }
}

@compute @workgroup_size(256)
fn q8_0(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = (wid.x + wid.z * 65535u) * ROWS + (lane >> 6u);
    let l = lane & 63u;
    let nb = p.cols / 32u;
    var acc = 0.0;
    if (row < p.rows) {
        for (var b = l; b < nb; b = b + 64u) {
            let base = row * p.row_bytes + b * 34u;
            let d = half_at(base);
            let xb = b * 12u;
            var s = 0;
            for (var i = 0u; i < 8u; i = i + 1u) {
                s = s + dot4I8Packed(u32_at(base + 2u + i * 4u), xq[xb + i]);
            }
            acc = acc + d * xf(xb + 8u) * f32(s);
        }
    }
    partial[lane] = acc;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (l < s) {
            partial[lane] = partial[lane] + partial[lane + s];
        }
        workgroupBarrier();
    }
    if (l == 0u && row < p.rows) {
        out[row] = partial[lane];
    }
}
