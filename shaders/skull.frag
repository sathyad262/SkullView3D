#version 330 core

in vec3 vWorldPos;
in vec3 vNormal;
in float vAO;

uniform vec3 uCameraPos;
uniform vec3 uBoneColor;
uniform float uLightIntensity;
uniform float uRoughness;
uniform float uAoStrength;
uniform float uAlpha;
uniform int uWireframeTint;

out vec4 FragColor;

const float PI = 3.14159265359;

float distributionGGX(vec3 N, vec3 H, float rough) {
    float a = rough * rough;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float denom = (NdotH * NdotH) * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-5);
}

float geometrySchlickGGX(float NdotV, float rough) {
    float r = rough + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
}

float geometrySmith(vec3 N, vec3 V, vec3 L, float rough) {
    return geometrySchlickGGX(max(dot(N, V), 0.0), rough) *
           geometrySchlickGGX(max(dot(N, L), 0.0), rough);
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 evalPBRLight(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo, float rough, vec3 F0) {
    vec3 H = normalize(V + L);
    float NdotL = max(dot(N, L), 0.0);
    // Subtle wrap diffuse simulates organic bone translucency & soft studio shadows.
    float wrapDiff = max((dot(N, L) + 0.18) / 1.18, 0.0);
    float NDF = distributionGGX(N, H, rough);
    float G = geometrySmith(N, V, L, rough);
    vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);

    vec3 spec = (NDF * G * F) / max(4.0 * max(dot(N, V), 0.0) * NdotL, 0.001);
    vec3 kD = (vec3(1.0) - F);
    return (kD * albedo / PI) * radiance * wrapDiff + spec * radiance * NdotL;
}

vec3 acesToneMap(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    if (uWireframeTint != 0) {
        FragColor = vec4(0.18, 0.78, 0.88, 1.0);
        return;
    }

    vec3 N = normalize(vNormal);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(uCameraPos - vWorldPos);

    float rough = clamp(uRoughness, 0.20, 0.95);
    float rawAo = clamp(vAO, 0.18, 1.0);
    float ao = mix(1.0, pow(rawAo, 1.45), clamp(uAoStrength, 0.0, 1.0));

    // Realistic ivory cortical bone albedo: slightly warmer/deeper inside occluded sockets & crevices.
    vec3 creviceTint = uBoneColor * vec3(0.66, 0.58, 0.48);
    vec3 albedo = mix(creviceTint, uBoneColor, ao);
    vec3 F0 = vec3(0.042); // Dielectric specular reflectance of dry cortical bone

    // Clinical 3-point softbox lighting rig (key, cool fill, soft back-rim).
    vec3 keyDir  = normalize(vec3( 0.58,  0.72,  0.82));
    vec3 fillDir = normalize(vec3(-0.78,  0.22,  0.55));
    vec3 rimDir  = normalize(vec3( 0.08,  0.50, -0.88));

    vec3 Lo = vec3(0.0);
    Lo += evalPBRLight(N, V, keyDir,  vec3(1.82, 1.74, 1.60) * uLightIntensity, albedo, rough, F0);
    Lo += evalPBRLight(N, V, fillDir, vec3(0.55, 0.68, 0.86) * uLightIntensity, albedo, rough, F0);
    Lo += evalPBRLight(N, V, rimDir,  vec3(0.48, 0.58, 0.70) * uLightIntensity, albedo, rough, F0);

    // Soft shadow & hemisphere studio ambient modulated by volumetric AO.
    float hemi = 0.5 * N.y + 0.5;
    vec3 envAmbient = mix(vec3(0.08, 0.09, 0.12), vec3(0.22, 0.20, 0.18), hemi);
    vec3 color = envAmbient * albedo * ao + Lo * mix(0.35, 1.0, ao);

    float outAlpha = uAlpha;
    if (uAlpha < 0.99) {
        float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.2);
        color = mix(color, vec3(0.45, 0.88, 0.96), fresnel * 0.32);
        outAlpha = clamp(uAlpha * (0.42 + 0.88 * fresnel), 0.08, 0.95);
    }

    color = acesToneMap(color);
    color = pow(color, vec3(1.0 / 2.2));
    FragColor = vec4(color, outAlpha);
}
