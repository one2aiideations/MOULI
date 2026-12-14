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
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> partial: array<f32, 64>;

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

fn reduce(lane: u32, mine: f32) -> f32 {
    partial[lane] = mine;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (lane < s) {
            partial[lane] = partial[lane] + partial[lane + s];
        }
        workgroupBarrier();
    }
    return partial[0];
}

fn row_of(wid: vec3<u32>) -> u32 {
    return wid.x + wid.z * 65535u;
}

@compute @workgroup_size(64)
fn q4_k(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = row_of(wid);
    let tok = wid.y;
    let nb = p.cols / 256u;
    var acc = 0.0;
    if (row < p.rows) {
        for (var u = lane; u < nb * 8u; u = u + 64u) {
            let b = u / 8u;
            let j = u % 8u;
            let base = row * p.row_bytes + b * 144u;
            let d = half_at(base);
            let dmin = half_at(base + 2u);
            let sc = f32(scale_of(base + 4u, j));
            let mn = f32(min_of(base + 4u, j));
            let qs = base + 16u + (j / 2u) * 32u;
            let hi = (j & 1u) == 1u;
            let xb = tok * p.cols + b * 256u + j * 32u;
            var sq = 0.0;
            var sx = 0.0;
            for (var l = 0u; l < 32u; l = l + 1u) {
                let q = byte_at(qs + l);
                let nib = select(q & 15u, q >> 4u, hi);
                let xv = x[xb + l];
                sq = sq + f32(nib) * xv;
                sx = sx + xv;
            }
            acc = acc + d * sc * sq - dmin * mn * sx;
        }
    }
    let total = reduce(lane, acc);
    if (lane == 0u && row < p.rows) {
        out[tok * p.rows + row] = total;
    }
}

@compute @workgroup_size(64)
fn q6_k(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = row_of(wid);
    let tok = wid.y;
    let nb = p.cols / 256u;
    var acc = 0.0;
    if (row < p.rows) {
        for (var u = lane; u < nb * 16u; u = u + 64u) {
            let b = u / 16u;
            let g = u % 16u;
            let base = row * p.row_bytes + b * 210u;
            let d = half_at(base + 208u);
            let sc = f32(signed_byte_at(base + 192u + g));
            let hf = g / 8u;
            let gg = g % 8u;
            let k = gg / 2u;
            let part = (gg % 2u) * 16u;
            let qh_shift = 2u * k;
            let ql_shift = 4u * (k >> 1u);
            let ql_at = base + hf * 64u + (k & 1u) * 32u + part;
            let qh_at = base + 128u + hf * 32u + part;
            let xb = tok * p.cols + b * 256u + hf * 128u + 32u * k + part;
            var s = 0.0;
            for (var l = 0u; l < 16u; l = l + 1u) {
                let lo = (byte_at(ql_at + l) >> ql_shift) & 15u;
                let hi = (byte_at(qh_at + l) >> qh_shift) & 3u;
                s = s + f32(i32(lo | (hi << 4u)) - 32) * x[xb + l];
            }
            acc = acc + d * sc * s;
        }
    }
    let total = reduce(lane, acc);
    if (lane == 0u && row < p.rows) {
        out[tok * p.rows + row] = total;
    }
}

@compute @workgroup_size(64)
fn q8_0(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = row_of(wid);
    let tok = wid.y;
    let nb = p.cols / 32u;
    var acc = 0.0;
    if (row < p.rows) {
        for (var b = lane; b < nb; b = b + 64u) {
            let base = row * p.row_bytes + b * 34u;
            let d = half_at(base);
            let xb = tok * p.cols + b * 32u;
            var s = 0.0;
            for (var l = 0u; l < 32u; l = l + 1u) {
                s = s + f32(signed_byte_at(base + 2u + l)) * x[xb + l];
            }
            acc = acc + d * s;
        }
    }
    let total = reduce(lane, acc);
    if (lane == 0u && row < p.rows) {
        out[tok * p.rows + row] = total;
    }
}
