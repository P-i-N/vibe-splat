#version 460
// Expands each visible splat (in back-to-front order) into a tight oriented
// screen-space quad aligned with the 2D conic's eigenvectors and bounded by
// both its 1/255 opacity contour and its 3-sigma radius.
#extension GL_GOOGLE_include_directive : require
#include "splat_types.glsl"

layout(std430, binding = 0) readonly buffer Splats { Splat2D splats[]; };
layout(std430, binding = 1) readonly buffer Order { uint order[]; };

layout(push_constant) uniform Push {
  vec2 viewport;
  float pointRadius; // Above 0 in point mode, where every quad has this radius
} pc;

layout(location = 0) out vec2 outOffset; // pixel offset from the splat centre
layout(location = 1) flat out vec4 outConicOpacity;
layout(location = 2) flat out vec4 outColorRadius;

void main() {
  const Splat2D s = splats[order[gl_InstanceIndex]];
  const vec2 conicAB = unpackHalf2x16(s.conicAB), conicCOpacity = unpackHalf2x16(s.conicCOpacity);
  const vec3 conic = vec3(conicAB, conicCOpacity.x);
  const float opacity = conicCOpacity.y;

  // Triangle strip corners: (-1,-1), (1,-1), (-1,1), (1,1).
  const vec2 corner = vec2(float(gl_VertexIndex & 1) * 2.0 - 1.0, float(gl_VertexIndex >> 1) * 2.0 - 1.0);

  float radius;
  vec2 offset;
  if (pc.pointRadius > 0.0) {
    radius = pc.pointRadius;
    offset = corner * radius;
  } else {
    // Eigenvalues of the conic directly, avoiding det = qx*qz - qy^2 underflow
    // when half-float conic entries are small on wide splats.
    const float mid = 0.5 * (conic.x + conic.z);
    const float halfDiff = 0.5 * (conic.x - conic.z);
    const float disc = sqrt(halfDiff * halfDiff + conic.y * conic.y);
    const float muMin = max(mid - disc, 1e-12);
    const float muMax = max(mid + disc, 1e-12);
    const float lambdaMax = 1.0 / muMin;
    const float lambdaMin = 1.0 / muMax;
    const float midCov = 0.5 * (lambdaMax + lambdaMin);
    const float discCov = 0.5 * (lambdaMax - lambdaMin);
    radius = ceil(3.0 * sqrt(midCov + sqrt(max(0.1, discCov * discCov))));

    const float reach = max(2.0 * log(max(255.0 * opacity, 1.0)), 0.0);
    const float r1 = min(sqrt(reach * lambdaMax) + 0.5, 1.41421356 * radius);
    const float r2 = min(sqrt(reach * lambdaMin) + 0.5, radius);
    vec2 axis1 = vec2(1.0, 0.0);
    if (disc > 1e-12) {
      axis1 = normalize(halfDiff >= 0.0 ? vec2(-conic.y, halfDiff + disc) : vec2(disc - halfDiff, -conic.y));
    }
    const vec2 axis2 = vec2(-axis1.y, axis1.x);
    offset = axis1 * (corner.x * r1) + axis2 * (corner.y * r2);
  }

  const vec2 pixel = vec2(s.center[0], s.center[1]) + offset;
  gl_Position = vec4(pixel / pc.viewport * 2.0 - 1.0, 0.0, 1.0);
  outOffset = offset;
  outConicOpacity = vec4(conic, opacity);
  outColorRadius = vec4(unpack_color(s.color), radius);
}
