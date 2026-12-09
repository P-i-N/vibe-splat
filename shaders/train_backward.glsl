// Backward pass, step 1: for each tile, back to front from where the forward
// pass stopped, adds up what each splat contributes to dL. At a pixel,
//   C = F + T (alpha c + (1 - alpha) B)
// where B is the composite behind this splat and T the transmittance in front
// of it, which gives
//   dC/dalpha = T (c - B)    dC/dc = T alpha
// B is rebuilt as we go. T comes from the log-transmittances, so it needs no
// division by (1 - alpha), which would amplify rounding errors at every layer.
//
// One workgroup per tile and one thread per pixel, as in the forward pass.
// Each splat's sums over the tile's pixels are reduced within each subgroup,
// and one lane per subgroup adds them to the splat's totals.
//
// Each splat collects RAW_PER_SPLAT values, indexed as in train_gradient.comp:
//   0: dL/dopacity, 1-2: dL/dcentre, 3-5: dL/dcov (xx, xy, yy), 6-8: dL/dcolour
//   9: T alpha, its weight in the pixel, over 3 pixels of the image like the
//      derivatives, which keeps all of them within the range of the fixed point
//   10-11: |dL/dcentre| per pixel. Pixels pulling a splat opposite ways cancel
//      in 1-2 and not here, which is what AbsGS splits on
//   12: pixels marked as high error in the adjoint's alpha, over 3 pixels of the image
//   13: the edge-aware score: the target's edge weight times the blending weight, likewise
#include "train_types.glsl"

layout(local_size_x = 16, local_size_y = 16) in; // TILE_SIZE

layout(std430, binding = 0) readonly buffer Splats { TrainSplat splats[]; };
layout(std430, binding = 1) readonly buffer EntryValues { uint entryValues[]; };
layout(std430, binding = 2) readonly buffer Ranges { uvec2 ranges[]; };
layout(std430, binding = 3) readonly buffer Image { vec4 image[]; };
layout(std430, binding = 4) readonly buffer Adjoint { vec4 adjoint[]; };
layout(std430, binding = 5) readonly buffer Stops { uint stops[]; };

layout(push_constant) uniform Push {
  uint width;
  uint height;
  uint gridW;
  uint tileCount;
  vec4 background;
  uint flags; // bit 0: scoring (g[12..13]), bit 1: statistics (g[9..11])
} pc;

shared TrainSplat batch[TILE_BATCH];
shared uint batchIndex[TILE_BATCH];
shared uint tileStop; // The lowest stop of the tile's pixels

// Sums the values over the subgroup and adds them to the splat's totals.
// A butterfly over the lanes that halves the number of values per lane at
// each step (padded to 16), so that it costs 16 shuffles for 32 lanes rather
// than the 65 of separate reductions. At the end lane l holds the total of
// value bitreverse(l), and one lane adds each total that is not zero. Every
// lane of the subgroup must take part.
void reduce_and_add(uint base, float g[RAW_PER_SPLAT], uint limit) {
  float v[16] = float[16](g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8], g[9], g[10], g[11], g[12], g[13], 0.0, 0.0);
  const uint lane = gl_SubgroupInvocationID;
  // Lanes with the bit clear keep the lower half of the list and receive the
  // partner's lower half; the others keep and receive the upper half.
#define HALVE(offset, count)                                                             {                                                                                        const bool upper = (lane & (offset)) != 0u;                                            for (uint i = 0u; i < (count) / 2u; ++i) {                                               const float send = upper ? v[i] : v[i + (count) / 2u];                                 const float keep = upper ? v[i + (count) / 2u] : v[i];                                 v[i] = keep + subgroupShuffleXor(send, (offset));                                    }                                                                                    }
  HALVE(1u, 16u)
  if (gl_SubgroupSize >= 4u) HALVE(2u, 8u)
  if (gl_SubgroupSize >= 8u) HALVE(4u, 4u)
  if (gl_SubgroupSize >= 16u) HALVE(8u, 2u)
#undef HALVE
  if (gl_SubgroupSize >= 32u) v[0] += subgroupShuffleXor(v[0], 16u);
  if (gl_SubgroupSize >= 64u) v[0] += subgroupShuffleXor(v[0], 32u);
  if (gl_SubgroupSize >= 128u) v[0] += subgroupShuffleXor(v[0], 64u);

  if (gl_SubgroupSize >= 16u) {
    if (lane < 16u) {
      const uint idx = bitfieldReverse(lane) >> 28u;
      if (idx < limit && v[0] != 0.0) {
        add_gradient(base + idx, v[0]);
      }
    }
  } else {
    const uint steps = uint(findMSB(int(gl_SubgroupSize)));
    const uint perLane = 16u >> steps;
    const uint first = (bitfieldReverse(lane) >> (32u - steps)) << (4u - steps);
    for (uint i = 0u; i < perLane; ++i) {
      if (first + i < limit && v[i] != 0.0) {
        add_gradient(base + first + i, v[i]);
      }
    }
  }
}

void main() {
  const uint tile = gl_WorkGroupID.x;
  const uint tx = tile % pc.gridW, ty = tile / pc.gridW;
  const uvec4 tilePixels = uvec4(tx * TILE_SIZE, ty * TILE_SIZE, min(tx * TILE_SIZE + TILE_SIZE, pc.width),
                                 min(ty * TILE_SIZE + TILE_SIZE, pc.height));
  const uint quad = gl_LocalInvocationIndex >> 6u;
  const uint inQuad = gl_LocalInvocationIndex & 63u;
  const uint sub = inQuad >> 4u;
  const uint inSub = inQuad & 15u;
  const uint lx = (quad & 1u) * 8u + (sub & 1u) * 4u + (inSub & 3u);
  const uint ly = (quad >> 1u) * 8u + (sub >> 1u) * 4u + (inSub >> 2u);
  const uint x = tilePixels.x + lx, y = tilePixels.y + ly;
  const vec2 pixel = vec2(float(x) + 0.5, float(y) + 0.5);
  const bool inside = x < pc.width && y < pc.height;
  const uint at = inside ? y * pc.width + x : 0u;
  const float logTotal = inside ? image[at].a : 0.0;
  const vec3 A = inside ? adjoint[at].rgb : vec3(0.0);
  const bool scoring = (pc.flags & 1u) != 0u;
  const bool collectStats = (pc.flags & 2u) != 0u;
  const uint gradLimit = scoring ? RAW_PER_SPLAT : (collectStats ? 12u : 9u);
  const float marked = (scoring && inside) ? adjoint[at].a : 0.0;
  const float edgeWeight = (scoring && inside) ? edge[at] : 0.0;
  const float perPixel = 1.0 / (3.0 * float(pc.width) * float(pc.height));
  const uvec2 range = ranges[tile];
  const uint stop = inside ? stops[at] : range.y;
  const bool laneActive = inside && (stop < range.y);
  const vec2 sgMin = subgroupMin(laneActive ? pixel : vec2(1e30));
  const vec2 sgMax = subgroupMax(laneActive ? pixel : vec2(-1e30));
  const uint sgStop = subgroupMin(inside ? stop : range.y);
  if (gl_LocalInvocationIndex == 0u) {
    tileStop = range.y;
  }
  barrier();
  atomicMin(tileStop, stop);
  barrier();

  // The composite behind the current splat, and the transmittance in front of it.
  vec3 B = pc.background.rgb;
  float T = inside ? exp(logTotal) : 0.0;

  for (uint start = tileStop; start < range.y; start += TILE_BATCH) {
    const uint count = min(TILE_BATCH, range.y - start);
    barrier();
    if (gl_LocalInvocationIndex < count) {
      const uint index = entryValues[start + gl_LocalInvocationIndex];
      batchIndex[gl_LocalInvocationIndex] = index;
      batch[gl_LocalInvocationIndex] = splats[index];
    }
    barrier();
    if (start + count <= sgStop) {
      continue;
    }
    for (uint base = 0u; base < count; base += 32u) {
      const uint chunk = min(32u, count - base);
      if (start + base + chunk <= sgStop) {
        continue;
      }
      uint myBits = 0u;
      for (uint m = gl_SubgroupInvocationID; m < chunk; m += gl_SubgroupSize) {
        if (start + base + m >= sgStop) {
          const vec2 c = batch[base + m].center;
          const vec2 e = batch[base + m].extent;
          if (sgMin.x - c.x <= e.x && c.x - sgMax.x <= e.x && sgMin.y - c.y <= e.y && c.y - sgMax.y <= e.y) {
            myBits |= (1u << m);
          }
        }
      }
      uint activeMask = subgroupOr(myBits);
      while (activeMask != 0u) {
        const int bit = findLSB(activeMask);
        activeMask &= activeMask - 1u;
        const uint k = base + uint(bit);
        const TrainSplat s = batch[k];
        float g[RAW_PER_SPLAT] = float[RAW_PER_SPLAT](0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        bool any = false;
        vec2 d;
        float expPower, alpha;
        if (start + k >= stop && inside && splat_at_pixel_exp(s, pixel, d, expPower, alpha)) {
          const vec3 q = s.conicOpacity.xyz;
          T /= (1.0 - alpha);

          const vec3 dColour = T * alpha * A;
          g[6] = dColour.r;
          g[7] = dColour.g;
          g[8] = dColour.b;
          if (collectStats) {
            g[9] = T * alpha * perPixel;
          }
          if (scoring) {
            g[12] = marked * perPixel;
            g[13] = edgeWeight * T * alpha * perPixel;
          }

          // At the 0.99 clamp, alpha no longer depends on the parameters.
          if (s.conicOpacity.w * expPower < 0.99) {
            const float dAlpha = T * dot(A, s.colorRadius.rgb - B);
            g[0] = dAlpha * expPower;
            const float dPower = dAlpha * alpha;
            const vec2 v = vec2(q.x * d.x + q.y * d.y, q.y * d.x + q.z * d.y);
            g[1] = dPower * v.x;
            g[2] = dPower * v.y;
            if (collectStats) {
              g[10] = abs(g[1]);
              g[11] = abs(g[2]);
            }
            g[3] = dPower * 0.5 * v.x * v.x;
            g[4] = dPower * 0.5 * v.x * v.y;
            g[5] = dPower * 0.5 * v.y * v.y;
          }
          any = true;

          B = mix(B, s.colorRadius.rgb, alpha);
        }
        // Uniform within the subgroup, as the reduction must be.
        if (subgroupAny(any)) {
          reduce_and_add(batchIndex[k] * RAW_PER_SPLAT, g, gradLimit);
        }
      }
    }
  }
}
