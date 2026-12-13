// Translucent cut-plane quad, normal arrow, and outline gizmo shader.

struct CameraUniform {
    view_projection: mat4x4<f32>,
    eye: vec4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

struct GizmoVertex {
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct GizmoOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_gizmo(input: GizmoVertex) -> GizmoOutput {
    var out: GizmoOutput;
    out.clip_position = camera.view_projection * vec4<f32>(input.position, 1.0);
    out.color = input.color;
    return out;
}

@fragment
fn fs_gizmo(input: GizmoOutput) -> @location(0) vec4<f32> {
    return input.color;
}
