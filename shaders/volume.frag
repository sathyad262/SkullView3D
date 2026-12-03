#version 330 core

in vec2 vUV;

uniform sampler3D uVolumeTex;
uniform sampler1D uTransferTex;
uniform mat3 uInvRot;
uniform vec3 uCamOrigin;
uniform vec3 uBoxHalf;
uniform vec3 uBgColor;
uniform float uAspect;
uniform float uTanHalfFov;
uniform float uStepSize;
uniform float uOpacityScale;
uniform int uUseMip;
uniform int uEnableShading;

out vec4 FragColor;

vec2 intersectBox(vec3 ro, vec3 rd, vec3 bMin, vec3 bMax) {
    vec3 invD = 1.0 / rd;
    vec3 t0 = (bMin - ro) * invD;
    vec3 t1 = (bMax - ro) * invD;
    vec3 tsmall = min(t0, t1);
    vec3 tbig = max(t0, t1);
    float tNear = max(max(tsmall.x, tsmall.y), tsmall.z);
    float tFar = min(min(tbig.x, tbig.y), tbig.z);
    return vec2(tNear, tFar);
}

void main() {
    vec2 ndc = vUV * 2.0 - 1.0;
    vec3 rayView = normalize(vec3(ndc.x * uAspect * uTanHalfFov, ndc.y * uTanHalfFov, -1.0));
    vec3 ro = uInvRot * uCamOrigin;
    vec3 rd = normalize(uInvRot * rayView);

    vec2 hit = intersectBox(ro, rd, -uBoxHalf, uBoxHalf);
    if (hit.x > hit.y || hit.y < 0.0) {
        FragColor = vec4(uBgColor, 1.0);
        return;
    }

    float tStart = max(hit.x, 0.0);
    float tEnd = hit.y;
    float stepLen = clamp(uStepSize, 0.0025, 0.03);
    vec3 invBoxSize = 1.0 / max(2.0 * uBoxHalf, vec3(1e-4));

    if (uUseMip != 0) {
        float maxVal = 0.0;
        for (float t = tStart; t < tEnd; t += stepLen) {
            vec3 p = ro + rd * t;
            vec3 uvw = (p + uBoxHalf) * invBoxSize;
            uvw.y = 1.0 - uvw.y;
            float d = texture(uVolumeTex, uvw).r;
            maxVal = max(maxVal, d);
        }
        vec4 tf = texture(uTransferTex, maxVal);
        vec3 col = mix(uBgColor, tf.rgb, clamp(maxVal * uOpacityScale, 0.0, 1.0));
        FragColor = vec4(col, 1.0);
        return;
    }

    vec4 accum = vec4(0.0);
    vec3 lightDir = normalize(uInvRot * normalize(vec3(0.6, 0.75, 0.85)));
    float gradEps = 0.012;

    for (float t = tStart; t < tEnd; t += stepLen) {
        vec3 p = ro + rd * t;
        vec3 uvw = (p + uBoxHalf) * invBoxSize;
        uvw.y = 1.0 - uvw.y;

        float density = texture(uVolumeTex, uvw).r;
        vec4 tf = texture(uTransferTex, density);
        float alpha = 1.0 - pow(max(1.0 - clamp(tf.a * uOpacityScale, 0.0, 0.999), 0.001), stepLen / 0.008);

        if (alpha > 0.002) {
            vec3 shaded = tf.rgb;
            if (uEnableShading != 0) {
                vec3 g;
                g.x = texture(uVolumeTex, uvw + vec3(gradEps, 0.0, 0.0)).r -
                      texture(uVolumeTex, uvw - vec3(gradEps, 0.0, 0.0)).r;
                g.y = texture(uVolumeTex, uvw + vec3(0.0, gradEps, 0.0)).r -
                      texture(uVolumeTex, uvw - vec3(0.0, gradEps, 0.0)).r;
                g.z = texture(uVolumeTex, uvw + vec3(0.0, 0.0, gradEps)).r -
                      texture(uVolumeTex, uvw - vec3(0.0, 0.0, gradEps)).r;
                float gLen = length(g);
                if (gLen > 0.015) {
                    vec3 N = g / gLen;
                    float diff = abs(dot(N, lightDir));
                    vec3 H = normalize(lightDir - rd);
                    float spec = pow(abs(dot(N, H)), 24.0) * 0.25;
                    shaded = tf.rgb * (0.28 + 0.85 * diff) + vec3(spec);
                }
            }
            accum.rgb += (1.0 - accum.a) * shaded * alpha;
            accum.a += (1.0 - accum.a) * alpha;
            if (accum.a > 0.97) break;
        }
    }

    vec3 finalColor = accum.rgb + (1.0 - accum.a) * uBgColor;
    FragColor = vec4(clamp(finalColor, 0.0, 1.0), 1.0);
}
