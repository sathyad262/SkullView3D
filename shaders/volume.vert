#version 330 core

out vec2 vUV;

void main() {
    // Procedural fullscreen triangle covering [-1, 1] NDC with zero VBO overhead.
    const vec2 pos[3] = vec2[3](
        vec2(-1.0, -1.0),
        vec2( 3.0, -1.0),
        vec2(-1.0,  3.0)
    );
    gl_Position = vec4(pos[gl_VertexID], 0.0, 1.0);
    vUV = 0.5 * pos[gl_VertexID] + 0.5;
}
