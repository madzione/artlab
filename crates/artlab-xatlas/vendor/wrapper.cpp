// Minimal C ABI over xatlas for artlab. One mesh in, one atlas out.
#include "xatlas.h"
#include <cstdint>
#include <cstring>

extern "C" {

struct ArtlabXatlasOptions {
    uint32_t resolution;   // atlas size in texels (0 = estimate)
    uint32_t padding;      // texels between charts
    float max_cost;        // chart growth cost limit (xatlas default 2.0; higher = fewer, bigger charts)
    uint32_t max_iterations;
    float normal_deviation_weight;
    float straightness_weight;
    uint32_t brute_force;  // slower, tighter packing
};

struct ArtlabXatlasResult {
    void *atlas;           // opaque xatlas::Atlas*
    uint32_t vertex_count;
    uint32_t index_count;
    uint32_t chart_count;
    uint32_t width;
    uint32_t height;
    float utilization;
    int32_t error;         // xatlas::AddMeshError, 0 = success
    uint32_t packs;        // packing passes (more than 1 when the first atlas came out larger than `resolution`)
    uint32_t first_width;  // the first pass's atlas size (what xatlas made on its own)
    uint32_t first_height;
};

ArtlabXatlasResult artlab_xatlas_unwrap(const float *positions, uint32_t vertex_count, const uint32_t *indices,
                                        uint32_t index_count, const uint8_t *face_sizes, uint32_t face_count,
                                        const uint32_t *face_groups, ArtlabXatlasOptions opts) {
    ArtlabXatlasResult r;
    std::memset(&r, 0, sizeof(r));
    if (!positions || vertex_count == 0 || !indices || index_count == 0 || face_count == 0) {
        r.error = -2;
        return r;
    }
    xatlas::Atlas *atlas = nullptr;
    try {
        atlas = xatlas::Create();
        if (!atlas) {
            r.error = -1;
            return r;
        }
        xatlas::MeshDecl decl;
        decl.vertexPositionData = positions;
        decl.vertexPositionStride = sizeof(float) * 3;
        decl.vertexCount = vertex_count;
        decl.indexData = indices;
        decl.indexCount = index_count;
        decl.indexFormat = xatlas::IndexFormat::UInt32;
        decl.faceVertexCount = face_sizes;
        decl.faceCount = face_count;
        // Optional group id per face (xatlas' material): charts never cross groups, and groups are charted in parallel.
        decl.faceMaterialData = face_groups;
        xatlas::AddMeshError err = xatlas::AddMesh(atlas, decl, 1);
        if (err != xatlas::AddMeshError::Success) {
            xatlas::Destroy(atlas);
            r.error = (int32_t)err;
            return r;
        }
        xatlas::ChartOptions co;
        co.maxCost = opts.max_cost;
        co.maxIterations = opts.max_iterations;
        co.normalDeviationWeight = opts.normal_deviation_weight;
        co.straightnessWeight = opts.straightness_weight;
        co.fixWinding = true;
        xatlas::PackOptions po;
        po.resolution = opts.resolution;
        po.padding = opts.padding;
        po.bilinear = true;
        po.bruteForce = opts.brute_force != 0;
        xatlas::ComputeCharts(atlas, co);
        xatlas::PackCharts(atlas, po);
        r.packs = 1;
        r.first_width = atlas->width;
        r.first_height = atlas->height;
        // With only a resolution, xatlas estimates texels-per-unit from the surface area and ignores the padding, and the
        // atlas grows past `resolution` when it doesn't fit (one page, any size). With tens of thousands of small charts
        // (a refined 1 M-face mesh) the padding dominates: 2048 asked, 5502 made, and the caller's 0..1 UVs then shrink
        // every chart 2.7x (docs/model-and-refine.md#unwrapping-large-meshes). Re-pack the same charts at a smaller scale until the atlas fits. Resolution 0
        // with a fixed texels-per-unit keeps one page that grows as needed, so nothing spills onto a second page.
        // Every chart takes at least one texel plus its padding, so many charts with a wide padding can't fit at any
        // scale: stop once a pass no longer shrinks the atlas (the caller sees width/height above the resolution).
        if (opts.resolution > 0) {
            uint32_t last = 0xffffffffu;
            for (int pass = 0; pass < 12; pass++) {
                const uint32_t big = atlas->width > atlas->height ? atlas->width : atlas->height;
                if (big <= opts.resolution || atlas->texelsPerUnit <= 0.0f || big >= last) break;
                last = big;
                // the padding doesn't scale with the charts, so aim a little lower each time
                const float shrink = (float)opts.resolution / (float)big * (pass < 2 ? 0.99f : 0.95f);
                xatlas::PackOptions again = po;
                again.resolution = 0;
                again.texelsPerUnit = atlas->texelsPerUnit * shrink;
                xatlas::PackCharts(atlas, again);
                r.packs++;
            }
        }
        if (atlas->meshCount == 0 || !atlas->meshes) {
            xatlas::Destroy(atlas);
            r.error = -3;
            return r;
        }
        r.atlas = atlas;
        r.vertex_count = atlas->meshes[0].vertexCount;
        r.index_count = atlas->meshes[0].indexCount;
        r.chart_count = atlas->chartCount;
        r.width = atlas->width;
        r.height = atlas->height;
        r.utilization = (atlas->atlasCount > 0 && atlas->utilization) ? atlas->utilization[0] : 0.0f;
        return r;
    } catch (...) {
        if (atlas) xatlas::Destroy(atlas);
        std::memset(&r, 0, sizeof(r));
        r.error = -1;
        return r;
    }
}

// Copy the output: xref (input vertex per output vertex), uv (normalised 0..1), indices (triangles).
void artlab_xatlas_read(void *atlas_ptr, uint32_t *xref, float *uv, uint32_t *indices) {
    if (!atlas_ptr) return;
    try {
        xatlas::Atlas *atlas = (xatlas::Atlas *)atlas_ptr;
        if (atlas->meshCount == 0 || !atlas->meshes) return;
        const xatlas::Mesh &m = atlas->meshes[0];
        const float w = (float)(atlas->width ? atlas->width : 1), h = (float)(atlas->height ? atlas->height : 1);
        if (m.vertexCount > 0 && m.vertexArray && xref && uv) {
            for (uint32_t i = 0; i < m.vertexCount; i++) {
                xref[i] = m.vertexArray[i].xref;
                uv[2 * i] = m.vertexArray[i].uv[0] / w;
                uv[2 * i + 1] = m.vertexArray[i].uv[1] / h;
            }
        }
        if (m.indexCount > 0 && m.indexArray && indices) {
            std::memcpy(indices, m.indexArray, sizeof(uint32_t) * m.indexCount);
        }
    } catch (...) {
    }
}

void artlab_xatlas_free(void *atlas_ptr) {
    if (atlas_ptr) xatlas::Destroy((xatlas::Atlas *)atlas_ptr);
}
}
