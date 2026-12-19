// Everything a decoder layer does between the weight-matrix products, so a whole token can be
// computed on the device in one submission. Each entry point uses the same seven bindings (the
// ones it does not need are bound to unused buffers); `p` says what to do and `ctl[0]` is the
// position of the token being processed.
//
// The same steps also run on a batch of consecutive prompt tokens at once (see `advance_many`):
// the second dispatch dimension is then the token's row in the batch, its position is
// `ctl[0] + row`, and each buffer holds one row per token. With one row they are the plain steps.
//
// Keys and values are kept as pairs of binary16 in 32-bit words, laid out
// [kv_head][position][head_dim / 2], one buffer per layer for keys and one for values.

struct P {
    n: u32,
    a: u32,
    b: u32,
    c: u32,
    f0: f32,
    f1: f32,
    f2: f32,
    f3: f32,
}

@group(0) @binding(0) var<storage, read_write> o: array<f32>;
@group(0) @binding(1) var<storage, read_write> i1: array<f32>;
@group(0) @binding(2) var<storage, read_write> i2: array<f32>;
@group(0) @binding(3) var<storage, read_write> kc: array<u32>;
@group(0) @binding(4) var<storage, read_write> vc: array<u32>;
@group(0) @binding(5) var<uniform> p: P;
@group(0) @binding(6) var<storage, read> ctl: array<u32>;

var<workgroup> red: array<f32, 256>;

fn reduce_sum(lane: u32, v: f32) -> f32 {
    red[lane] = v;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lane < s) {
            red[lane] = red[lane] + red[lane + s];
        }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

fn reduce_max(lane: u32, v: f32) -> f32 {
    red[lane] = v;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lane < s) {
            red[lane] = max(red[lane], red[lane + s]);
        }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

// o = i1 * inv_rms(i1) * i2 over p.n values; p.f0 is epsilon. One workgroup per row.
@compute @workgroup_size(256)
fn rmsnorm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let base = wid.y * p.n;
    var ss = 0.0;
    for (var i = lane; i < p.n; i = i + 256u) {
        ss = ss + i1[base + i] * i1[base + i];
    }
    let total = reduce_sum(lane, ss);
    let inv = 1.0 / sqrt(total / f32(p.n) + p.f0);
    for (var i = lane; i < p.n; i = i + 256u) {
        o[base + i] = i1[base + i] * inv * i2[i];
    }
}

// o += i1 over p.n values.
@compute @workgroup_size(64)
fn add_vec(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x < p.n) {
        o[g.x] = o[g.x] + i1[g.x];
    }
}

// o += i1 repeated every p.a values (a bias added to each row), over p.n values.
@compute @workgroup_size(64)
fn add_rows(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x < p.n) {
        o[g.x] = o[g.x] + i1[g.x % p.a];
    }
}

// o = silu(i1) * i2 over p.n values.
@compute @workgroup_size(64)
fn swiglu(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x < p.n) {
        let x = i1[g.x];
        o[g.x] = x / (1.0 + exp(-x)) * i2[g.x];
    }
}

// Normalise each of p.n heads of width p.a in place, with the shared weight i2; p.f0 is epsilon.
// One workgroup per head.
@compute @workgroup_size(256)
fn head_norm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let base = wid.x * p.a;
    var ss = 0.0;
    for (var d = lane; d < p.a; d = d + 256u) {
        ss = ss + o[base + d] * o[base + d];
    }
    let total = reduce_sum(lane, ss);
    let inv = 1.0 / sqrt(total / f32(p.a) + p.f0);
    for (var d = lane; d < p.a; d = d + 256u) {
        o[base + d] = o[base + d] * inv * i2[d];
    }
}

// Rotate p.n heads of width p.a in place: p.b dimensions rotate, in pairs (adjacent when p.c is
// 0, split halves when 1). i1 holds the cosine and sine of each pair for this position.
@compute @workgroup_size(64)
fn rope(@builtin(global_invocation_id) g: vec3<u32>) {
    let half_rot = p.b / 2u;
    if (g.x >= p.n * half_rot) {
        return;
    }
    let h = g.x / half_rot;
    let i = g.x % half_rot;
    let c = i1[g.y * p.b + 2u * i];
    let s = i1[g.y * p.b + 2u * i + 1u];
    let base = (g.y * p.n + h) * p.a;
    var ia = base + 2u * i;
    var ib = base + 2u * i + 1u;
    if (p.c == 1u) {
        ia = base + i;
        ib = base + i + half_rot;
    }
    let x0 = o[ia];
    let x1 = o[ib];
    o[ia] = x0 * c - x1 * s;
    o[ib] = x0 * s + x1 * c;
}

fn clamp_half(v: f32) -> f32 {
    return clamp(v, -65504.0, 65504.0);
}

// Store this token's keys (i1) and values (i2) for p.n kv heads of width p.a, at the position in
// ctl[0], into caches that hold p.b positions per head.
@compute @workgroup_size(64)
fn kv_store(@builtin(global_invocation_id) g: vec3<u32>) {
    let half_hd = p.a / 2u;
    if (g.x >= p.n * half_hd) {
        return;
    }
    let h = g.x / half_hd;
    let j = g.x % half_hd;
    let src = (g.y * p.n + h) * p.a + 2u * j;
    let dst = (h * p.b + ctl[0] + g.y) * half_hd + j;
    kc[dst] = pack2x16float(vec2<f32>(clamp_half(i1[src]), clamp_half(i1[src + 1u])));
    vc[dst] = pack2x16float(vec2<f32>(clamp_half(i2[src]), clamp_half(i2[src + 1u])));
}

// Attention for one query head per workgroup (and one row per second dimension: a row sees the
// positions up to its own). Queries i1 (p.a per head); scores go to i2 (p.b per head, which is the
// context size); the answer goes to o. p.c query heads share a kv
// head; p.f0 scales the scores.
@compute @workgroup_size(256)
fn attention(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let h = wid.x;
    let hd = p.a;
    let half_hd = hd / 2u;
    let kvh = h / p.c;
    let len = ctl[0] + wid.y + 1u;
    let row_head = wid.y * nwg.x + h;
    let qb = row_head * hd;
    let sb = row_head * p.b;
    let cache = kvh * p.b * half_hd;

    var m = -3.0e38;
    for (var t = lane; t < len; t = t + 256u) {
        var s = 0.0;
        let kb = cache + t * half_hd;
        for (var j = 0u; j < half_hd; j = j + 1u) {
            let kv = unpack2x16float(kc[kb + j]);
            s = s + i1[qb + 2u * j] * kv.x + i1[qb + 2u * j + 1u] * kv.y;
        }
        s = s * p.f0;
        i2[sb + t] = s;
        m = max(m, s);
    }
    let mx = reduce_max(lane, m);

    var sum = 0.0;
    for (var t = lane; t < len; t = t + 256u) {
        let e = exp(i2[sb + t] - mx);
        i2[sb + t] = e;
        sum = sum + e;
    }
    let total = reduce_sum(lane, sum);
    storageBarrier();
    workgroupBarrier();

    let inv = 1.0 / total;
    for (var d = lane; d < hd; d = d + 256u) {
        var acc = 0.0;
        let odd = (d & 1u) == 1u;
        for (var t = 0u; t < len; t = t + 1u) {
            let v2 = unpack2x16float(vc[cache + t * half_hd + (d >> 1u)]);
            acc = acc + i2[sb + t] * select(v2.x, v2.y, odd);
        }
        o[qb + d] = acc * inv;
    }
}
