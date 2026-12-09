#include "train/dense_points.hpp"

#include "core/parallel.hpp"

#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <random>

namespace splat {

namespace {

constexpr int kMaxSide = 512;       // Matching works on images of about this size
constexpr int kGrid = 3;            // A pixel in every this many, each way
constexpr int kPatch = 3;           // Half the size of the patches
constexpr float kMinContrast = 8.f; // Standard deviation of a patch, out of 255
constexpr float kMinCorrelation = 0.9f;
constexpr float kMinThirdView = 0.8f;
constexpr float kMinLead = 0.03f;   // How far above the runner-up elsewhere on the line
constexpr int kMaxSteps = 384;
constexpr float kBaseline = 0.15f; // Neighbours as far from the camera as this share of the depth: nearer is imprecise, farther looks different
constexpr std::size_t kNeighbours = 2;
constexpr std::size_t kMaxReferences = 180; // As EDGS

struct Gray {
  int width = 0, height = 0;
  std::vector<float> pixels;

  float at(int x, int y) const { return pixels[static_cast<std::size_t>(y) * width + x]; }
  float sample(float x, float y) const {
    const int x0 = static_cast<int>(std::floor(x)), y0 = static_cast<int>(std::floor(y));
    const float u = x - static_cast<float>(x0), v = y - static_cast<float>(y0);
    return (at(x0, y0) * (1.f - u) + at(x0 + 1, y0) * u) * (1.f - v) + (at(x0, y0 + 1) * (1.f - u) + at(x0 + 1, y0 + 1) * u) * v;
  }
  bool holds(float x, float y) const {
    return x >= static_cast<float>(kPatch) && y >= static_cast<float>(kPatch) && x < static_cast<float>(width - kPatch - 1) && y < static_cast<float>(height - kPatch - 1);
  }
};

struct Prepared {
  Camera camera; // For the small image
  Gray gray;
  glm::vec3 forward{};
};

Prepared prepare_view(const DensePointsView &view) {
  const int factor = std::max(1, (std::max(view.camera.width, view.camera.height) + kMaxSide - 1) / kMaxSide);
  Prepared out;
  out.camera = view.camera;
  out.gray.width = view.camera.width / factor;
  out.gray.height = view.camera.height / factor;
  out.camera.width = out.gray.width;
  out.camera.height = out.gray.height;
  const float scale = 1.f / static_cast<float>(factor);
  out.camera.fx *= scale;
  out.camera.fy *= scale;
  out.camera.cx *= scale;
  out.camera.cy *= scale;
  out.gray.pixels.resize(static_cast<std::size_t>(out.gray.width) * out.gray.height);
  for (int y = 0; y < out.gray.height; ++y) {
    for (int x = 0; x < out.gray.width; ++x) {
      float sum = 0.f;
      for (int v = 0; v < factor; ++v) {
        for (int u = 0; u < factor; ++u) {
          const std::uint8_t *p = view.rgba.data() + (static_cast<std::size_t>(y * factor + v) * view.camera.width + static_cast<std::size_t>(x * factor + u)) * 4;
          sum += 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
        }
      }
      out.gray.pixels[static_cast<std::size_t>(y) * out.gray.width + x] = sum / static_cast<float>(factor * factor);
    }
  }
  const glm::mat3 R(view.camera.view);
  out.forward = glm::transpose(R) * glm::vec3(0.f, 0.f, 1.f);
  return out;
}

using Patch = std::array<float, (2 * kPatch + 1) * (2 * kPatch + 1)>;

// Zero mean and unit length, or nothing if there is too little contrast to tell.
std::optional<Patch> normalised(Patch patch) {
  float mean = 0.f;
  for (const float v : patch) mean += v;
  mean /= static_cast<float>(patch.size());
  float length = 0.f;
  for (float &v : patch) {
    v -= mean;
    length += v * v;
  }
  if (length < kMinContrast * kMinContrast * static_cast<float>(patch.size())) return std::nullopt;
  length = std::sqrt(length);
  for (float &v : patch) v /= length;
  return patch;
}

Patch patch_at_int(const Gray &gray, int x, int y) {
  Patch out;
  std::size_t k = 0;
  for (int v = -kPatch; v <= kPatch; ++v) {
    const float *row = gray.pixels.data() + static_cast<std::size_t>(y + v) * gray.width + (x - kPatch);
    for (int u = 0; u < 2 * kPatch + 1; ++u) out[k++] = row[u];
  }
  return out;
}

// Bilinearly samples a 7x7 patch at (x, y) inside `gray` (caller guarantees
// `gray.holds(x, y)` so x >= kPatch > 0 and y >= kPatch > 0) and returns its
// zero-mean normalised correlation with unit-norm zero-mean `wanted`, or -1 if
// the patch lacks contrast.
float correlate_at(const Gray &gray, float x, float y, const Patch &wanted) {
  const int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
  const float u = x - static_cast<float>(x0), v = y - static_cast<float>(y0);
  const float w00 = (1.f - u) * (1.f - v), w10 = u * (1.f - v), w01 = (1.f - u) * v, w11 = u * v;
  Patch f;
  float sum = 0.f;
  std::size_t k = 0;
  for (int dy = -kPatch; dy <= kPatch; ++dy) {
    const float *row0 = gray.pixels.data() + static_cast<std::size_t>(y0 + dy) * gray.width + (x0 - kPatch);
    const float *row1 = row0 + gray.width;
    for (int dx = 0; dx < 2 * kPatch + 1; ++dx, ++k) {
      const float val = row0[dx] * w00 + row0[dx + 1] * w10 + row1[dx] * w01 + row1[dx + 1] * w11;
      f[k] = val;
      sum += val;
    }
  }
  const float mean = sum * (1.f / static_cast<float>(f.size()));
  float lengthSq = 0.f, dot = 0.f;
  for (std::size_t i = 0; i < f.size(); ++i) {
    const float d = f[i] - mean;
    lengthSq += d * d;
    dot += wanted[i] * d;
  }
  if (lengthSq < kMinContrast * kMinContrast * static_cast<float>(f.size())) return -1.f;
  if (dot <= 0.f) return 0.f;
  return dot / std::sqrt(lengthSq);
}

std::array<float, 3> sample_rgb(const DensePointsView &view, float px, float py) {
  const float cx = std::clamp(px, 0.f, static_cast<float>(view.camera.width - 1));
  const float cy = std::clamp(py, 0.f, static_cast<float>(view.camera.height - 1));
  const int x0 = std::min(static_cast<int>(cx), view.camera.width - 1);
  const int y0 = std::min(static_cast<int>(cy), view.camera.height - 1);
  const int x1 = std::min(x0 + 1, view.camera.width - 1);
  const int y1 = std::min(y0 + 1, view.camera.height - 1);
  const float fx = cx - static_cast<float>(x0), fy = cy - static_cast<float>(y0);
  const float w00 = (1.f - fx) * (1.f - fy), w10 = fx * (1.f - fy), w01 = (1.f - fx) * fy, w11 = fx * fy;
  const std::uint8_t *p00 = view.rgba.data() + (static_cast<std::size_t>(y0) * view.camera.width + x0) * 4;
  const std::uint8_t *p10 = view.rgba.data() + (static_cast<std::size_t>(y0) * view.camera.width + x1) * 4;
  const std::uint8_t *p01 = view.rgba.data() + (static_cast<std::size_t>(y1) * view.camera.width + x0) * 4;
  const std::uint8_t *p11 = view.rgba.data() + (static_cast<std::size_t>(y1) * view.camera.width + x1) * 4;
  return {p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11,
          p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11,
          p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11};
}

glm::vec2 project(const Camera &camera, const glm::vec3 &world, float &depth) {
  const glm::vec3 t = glm::vec3(camera.view * glm::vec4(world, 1.f));
  depth = t.z;
  return {camera.fx * t.x / t.z + camera.cx, camera.fy * t.y / t.z + camera.cy};
}

} // namespace

std::vector<ColmapPoint> dense_points(std::span<const DensePointsView> views, std::span<const ColmapPoint> sparse, std::size_t maxPoints) {
  if (views.size() < 3 || maxPoints == 0) return {};
  std::vector<Prepared> prepared(views.size());
  parallel_for(views.size(), 0, [&](std::size_t i) { prepared[i] = prepare_view(views[i]); });

  const std::size_t step = std::max<std::size_t>(views.size() / kMaxReferences, 1);
  std::vector<std::size_t> evenly;
  for (std::size_t i = 0; i < views.size(); i += step) evenly.push_back(i);
  // Spread out from the start, so that stopping early still covers the scene:
  // the order of the bit-reversed positions.
  std::size_t bits = 0;
  while ((std::size_t{1} << bits) < evenly.size()) ++bits;
  std::vector<std::size_t> references;
  for (std::size_t k = 0; k < (std::size_t{1} << bits); ++k) {
    std::size_t reversed = 0;
    for (std::size_t b = 0; b < bits; ++b) reversed |= ((k >> b) & 1) << (bits - 1 - b);
    if (reversed < evenly.size()) references.push_back(evenly[reversed]);
  }

  std::vector<std::vector<ColmapPoint>> perReference(references.size());
  const auto match = [&](std::size_t r) {
    std::vector<ColmapPoint> &local = perReference[r];
    const std::size_t index = references[r];
    const Prepared &reference = prepared[index];
    // The depths worth searching: where the sparse points lie from here.
    std::vector<float> depths;
    for (const ColmapPoint &p : sparse) {
      float depth = 0.f;
      const glm::vec2 at = project(reference.camera, glm::vec3(p.position), depth);
      if (depth > 0.f && at.x >= 0.f && at.y >= 0.f && at.x < static_cast<float>(reference.gray.width) && at.y < static_cast<float>(reference.gray.height)) depths.push_back(depth);
    }
    if (depths.size() < 10) return;
    std::sort(depths.begin(), depths.end());
    const float inverseFar = 1.f / (depths[depths.size() * 98 / 100] * 1.2f), inverseNear = 1.f / (depths[depths.size() * 2 / 100] * 0.8f);

    // Cameras looking the same way, with a good baseline to triangulate on.
    const float wantedBaseline = kBaseline * depths[depths.size() / 2];
    std::vector<std::pair<float, std::size_t>> nearby;
    for (std::size_t j = 0; j < prepared.size(); ++j) {
      if (j == index || glm::dot(prepared[j].forward, reference.forward) < 0.7f) continue;
      const float distance = glm::length(prepared[j].camera.position - reference.camera.position);
      if (distance > 0.f) nearby.emplace_back(std::abs(distance - wantedBaseline), j);
    }
    if (nearby.size() < kNeighbours) return;
    std::partial_sort(nearby.begin(), nearby.begin() + kNeighbours, nearby.end());

    const std::size_t firstIdx = nearby[0].second, secondIdx = nearby[1].second;
    const Gray &first = prepared[firstIdx].gray, &second = prepared[secondIdx].gray;
    const Camera &firstCamera = prepared[firstIdx].camera, &secondCamera = prepared[secondIdx].camera;
    const glm::mat3 toWorld = glm::transpose(glm::mat3(reference.camera.view));
    const glm::mat3 firstR(firstCamera.view);
    const glm::vec3 firstP0 = glm::vec3(firstCamera.view * glm::vec4(reference.camera.position, 1.f));
    for (int y = kPatch; y < reference.gray.height - kPatch - 1; y += kGrid) {
      for (int x = kPatch; x < reference.gray.width - kPatch - 1; x += kGrid) {
        const auto wanted = normalised(patch_at_int(reference.gray, x, y));
        if (!wanted) continue;
        const glm::vec3 ray = toWorld * glm::vec3((static_cast<float>(x) + 0.5f - reference.camera.cx) / reference.camera.fx,
                                                  (static_cast<float>(y) + 0.5f - reference.camera.cy) / reference.camera.fy, 1.f);
        const auto world_at = [&](float inverseDepth) { return reference.camera.position + ray / inverseDepth; };
        const glm::vec3 firstDir = firstR * ray;

        // About half a pixel per step along the line in the neighbour.
        float depthNear = 0.f, depthFar = 0.f;
        const glm::vec2 a = project(firstCamera, world_at(inverseNear), depthNear), b = project(firstCamera, world_at(inverseFar), depthFar);
        if (depthNear <= 0.f || depthFar <= 0.f) continue;
        const int steps = std::clamp(static_cast<int>(2.f * glm::length(a - b)), 2, kMaxSteps);
        const float invSteps = 1.f / static_cast<float>(steps);
        std::array<float, kMaxSteps + 1> scores;
        scores.fill(-1.f);
        int best = -1;
        const auto score = [&](int s) {
          const float inverseDepth = inverseFar + (inverseNear - inverseFar) * static_cast<float>(s) * invSteps;
          const glm::vec3 h = firstP0 * inverseDepth + firstDir;
          if (h.z <= 0.f) return;
          const float invZ = 1.f / h.z;
          const float px = firstCamera.fx * h.x * invZ + firstCamera.cx - 0.5f;
          const float py = firstCamera.fy * h.y * invZ + firstCamera.cy - 0.5f;
          if (!first.holds(px, py)) return;
          const float c = correlate_at(first, px, py, *wanted);
          if (c < 0.f) return;
          scores[static_cast<std::size_t>(s)] = c;
          if (best < 0 || c > scores[static_cast<std::size_t>(best)]) best = s;
        };
        // A whole pixel at a time, then the half pixels either side of the
        // best: half the patches, and the best's neighbours are always known.
        for (int s = 0; s <= steps; s += 2) score(s);
        if (best < 0) continue;
        const int coarse = best;
        if (coarse > 0) score(coarse - 1);
        if (coarse < steps) score(coarse + 1);
        if (scores[static_cast<std::size_t>(best)] < kMinCorrelation) continue;
        bool unique = true;
        for (int s = 0; s <= steps && unique; ++s) {
          if (std::abs(s - best) > 4 && scores[static_cast<std::size_t>(s)] > scores[static_cast<std::size_t>(best)] - kMinLead) unique = false;
        }
        if (!unique) continue;

        // Between the steps: the top of the parabola through the best and its neighbours.
        float refined = static_cast<float>(best);
        if (best > 0 && best < steps) {
          const float below = scores[static_cast<std::size_t>(best - 1)], top = scores[static_cast<std::size_t>(best)], above = scores[static_cast<std::size_t>(best + 1)];
          const float curve = below - 2.f * top + above;
          if (below > -1.f && above > -1.f && curve < 0.f) refined += std::clamp(0.5f * (below - above) / curve, -0.5f, 0.5f);
        }
        const glm::vec3 world = world_at(inverseFar + (inverseNear - inverseFar) * refined * invSteps);
        float depth = 0.f;
        const glm::vec2 third = project(secondCamera, world, depth);
        if (depth <= 0.f || !second.holds(third.x - 0.5f, third.y - 0.5f)) continue;
        if (correlate_at(second, third.x - 0.5f, third.y - 0.5f, *wanted) < kMinThirdView) continue;

        const DensePointsView &refView = views[index];
        const float refX = (static_cast<float>(x) + 0.5f) * static_cast<float>(refView.camera.width) / static_cast<float>(reference.gray.width) - 0.5f;
        const float refY = (static_cast<float>(y) + 0.5f) * static_cast<float>(refView.camera.height) / static_cast<float>(reference.gray.height) - 0.5f;
        float d1 = 0.f, d2 = 0.f;
        const glm::vec2 p1 = project(views[firstIdx].camera, world, d1);
        const glm::vec2 p2 = project(views[secondIdx].camera, world, d2);
        const auto c0 = sample_rgb(refView, refX, refY);
        const auto c1 = sample_rgb(views[firstIdx], p1.x - 0.5f, p1.y - 0.5f);
        const auto c2 = sample_rgb(views[secondIdx], p2.x - 0.5f, p2.y - 0.5f);
        ColmapPoint point{};
        point.position = glm::dvec3(world);
        for (std::size_t ch = 0; ch < 3; ++ch) {
          const float med = std::max(std::min(c0[ch], c1[ch]), std::min(std::max(c0[ch], c1[ch]), c2[ch]));
          point.color[ch] = static_cast<std::uint8_t>(std::clamp(std::lround(med), 0l, 255l));
        }
        local.push_back(point);
      }
    }
  };

  // A round of references at a time, until there are twice the points wanted
  // to choose from: matching every reference costs seconds that a small
  // starting set doesn't need.
  const std::size_t round = thread_count(0);
  std::vector<ColmapPoint> points;
  for (std::size_t first = 0; first < references.size() && points.size() < 2 * maxPoints; first += round) {
    const std::size_t count = std::min(round, references.size() - first);
    parallel_for(count, 0, [&](std::size_t r) { match(first + r); });
    for (std::size_t r = first; r < first + count; ++r) points.insert(points.end(), perReference[r].begin(), perReference[r].end());
  }

  if (points.size() > maxPoints) {
    std::mt19937 rng(1);
    std::shuffle(points.begin(), points.end(), rng);
    points.resize(maxPoints);
  }
  return points;
}

} // namespace splat
