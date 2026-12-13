// Solid studio-lit bone fragment shader and baseline wireframe overlay shader.

struct CameraUniform {
    view_projection: mat4x4<f32>,
    eye: vec4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
};

struct ObjectUniform {
    model: mat4x4<f32>,
    normal_matrix: mat4x4<f32>,
    color_alpha: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

@group(1) @binding(0)
var<uniform> object: ObjectUniform;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
};

fn safe_normalize(value: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let sq = dot(value, value);
    let valid = sq > 1.0e-12 && sq < 1.0e20;
    let safe_sq = select(1.0, sq, valid);
    return select(fallback, value * inverseSqrt(safe_sq), valid);
}

@vertex
fn vs_mesh(input: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let world = object.model * vec4<f32>(input.position, 1.0);
    out.world_position = world.xyz;
    out.world_normal = (object.normal_matrix * vec4<f32>(input.normal, 0.0)).xyz;
    out.clip_position = camera.view_projection * world;
    return out;
}

@fragment
fn fs_solid(input: VertexOutput) -> @location(0) vec4<f32> {
    // Orthographic view direction from fragment toward the eye plane
    let view = safe_normalize(camera.eye.xyz - input.world_position, vec3<f32>(0.0, 0.0, 1.0));
    var geom_normal = safe_normalize(
        cross(dpdx(input.world_position), dpdy(input.world_position)),
        view,
    );
    if dot(geom_normal, view) < 0.0 {
        geom_normal = -geom_normal;
    }
    var normal = safe_normalize(input.world_normal, geom_normal);
    if dot(normal, geom_normal) < 0.0 {
        normal = -normal;
    }

    let right = camera.camera_right.xyz;
    let up = camera.camera_up.xyz;
    let key_light = safe_normalize(view * 0.78 - right * 0.38 + up * 0.50, view);
    let fill_light = safe_normalize(view * 0.50 + right * 0.60 - up * 0.15, view);

    let key = clamp((dot(normal, key_light) + 0.25) / 1.25, 0.0, 1.0);
    let fill = clamp((dot(normal, fill_light) + 0.50) / 1.50, 0.0, 1.0);
    let hemi = mix(0.28, 0.40, clamp(dot(normal, up) * 0.5 + 0.5, 0.0, 1.0));
    let diffuse = hemi + key * 0.54 + fill * 0.14;

    let half_vec = safe_normalize(key_light + view, normal);
    let spec = pow(clamp(dot(normal, half_vec), 0.0, 1.0), 28.0) * 0.16;

    let base = object.color_alpha.rgb;
    let color = min(base * diffuse + vec3<f32>(spec), vec3<f32>(1.0));
    return vec4<f32>(color, object.color_alpha.a);
}

@fragment
fn fs_wire(_input: VertexOutput) -> @location(0) vec4<f32> {
    return object.color_alpha;
}
