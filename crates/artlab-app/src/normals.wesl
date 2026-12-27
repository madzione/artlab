// The viewer's Normals look (docs/studio-ui.md): the shading normal as a colour, normal map included. An extension of
// StandardMaterial, so the original's textures (and its normal map) stay bound.
import bevy_pbr::render::{
    forward_io::{VertexOutput, FragmentOutput},
    pbr_fragment::pbr_input_from_standard_material,
};

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    let pbr_input = pbr_input_from_standard_material(in, is_front);
    var out: FragmentOutput;
    out.color = vec4<f32>(normalize(pbr_input.N) * 0.5 + vec3<f32>(0.5), 1.0);
    return out;
}
