// Reads a big buffer once, as every thread adds up a strided share, so the time is the time to
// read it. The sums are written out only so the reads cannot be skipped.
@group(0) @binding(0) var<storage, read> data: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> sums: array<u32>;

@compute @workgroup_size(64)
fn read_all(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
    let total = n.x * 64u;
    let len = arrayLength(&data);
    var acc = vec4<u32>(0u);
    for (var i = g.x; i < len; i = i + total) {
        acc = acc + data[i];
    }
    sums[g.x] = acc.x + acc.y + acc.z + acc.w;
}
