// Turns the input vector into 8-bit blocks for the integer kernels. One thread makes one block of
// 32 values: eight words of packed signed bytes, then the block's step (f32 bits), then the plain
// sums of its first and last 16 values (f32 bits), then a spare word, 12 words in all.

struct Params {
    rows: u32,
    cols: u32,
    t: u32,
    row_bytes: u32,
}

@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> xq: array<u32>;
@group(0) @binding(3) var<uniform> p: Params;

fn pack4(q: vec4<f32>) -> u32 {
    let i = vec4<i32>(clamp(round(q), vec4<f32>(-127.0), vec4<f32>(127.0)));
    return (u32(i.x) & 255u) | ((u32(i.y) & 255u) << 8u) | ((u32(i.z) & 255u) << 16u) | ((u32(i.w) & 255u) << 24u);
}

@compute @workgroup_size(32)
fn quant_x(@builtin(global_invocation_id) g: vec3<u32>) {
    let blk = g.x;
    if (blk >= p.cols / 32u) {
        return;
    }
    let src = blk * 8u;
    var amax = 0.0;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let a = abs(x4[src + i]);
        amax = max(amax, max(max(a.x, a.y), max(a.z, a.w)));
    }
    let d = amax / 127.0;
    var inv = 0.0;
    if (amax > 0.0) {
        inv = 127.0 / amax;
    }
    var s_lo = 0.0;
    var s_hi = 0.0;
    let dst = blk * 12u;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let v = x4[src + i];
        xq[dst + i] = pack4(v * inv);
        let s = v.x + v.y + v.z + v.w;
        if (i < 4u) {
            s_lo = s_lo + s;
        } else {
            s_hi = s_hi + s;
        }
    }
    xq[dst + 8u] = bitcast<u32>(d);
    xq[dst + 9u] = bitcast<u32>(s_lo);
    xq[dst + 10u] = bitcast<u32>(s_hi);
    xq[dst + 11u] = 0u;
}
