# Game-ready models

A Pixal3D or VecShape model has hundreds of thousands of triangles without any order, one big set of UV islands and no size. The Game-ready step makes a
light model from it: a new mesh at a budget, UVs, a normal map that brings the fine relief back, a height in metres, a pivot on the floor, and levels of
detail for props (`run <asset> game-ready [--triangles N] [--height M]`).

## Three meshers

| Choice | Engine | Use it for |
|---|---|---|
| **Quads** (default) | [AutoRemesher](https://github.com/huxingyi/autoremesher) (MIT) | characters that bend, anything edited by hand later |
| **Triangles** | [LATO.2](https://github.com/LoHhhha/LATO.2) (MIT), a generative mesh model | an artist-like triangle layout on props; up to about 13,000 triangles |
| **Quick finish** | pixal3d.cpp's QEM decimation | a smaller file fast, without retopology, normal map or LODs. Needs an unchanged Pixal3D model |

## The chain

```
full model → closed-up copy (voxel remesh) → mesher → clean-up → UVs (xatlas) → tangents (MikkTSpace)
           → bake colour, normals, metal/roughness from the full model → Pixel Match → height, pivot → LODs, GLB, OBJ
```

Everything except the mesher is Rust (`artlab_geo::gameready` and `artlab-xatlas`).

- **Closed-up copy.** Both meshers fail on a model made of many pieces or with inner walls. A distance field with a flood fill from outside gives them one
  outer surface.
- **Clean-up** drops stray faces and debris, fills holes and moves the new vertices onto the full model.
- **Baking** shoots rays inwards from slightly outside the surface. Taking the nearest surface instead picked up inner walls, which smeared faces.
- **Pixel Match** paints the picture's own pixels where the picture sees the model ([images-for-3d.md](images-for-3d.md#pixel-match)). The normal map
  fades out there, so faces don't look carved.
- **Seams.** Padding grows with the texture, and a gutter pixel only copies from its own island, so no line shows once a texture is filtered.

### Presets

| | Budgets (triangles) | Height | Levels of detail |
|---|---|---|---|
| **Prop** | 2k, 5k, **10k**, 20k | 1.0 m | LOD0 to LOD2, each baked from the full model |
| **Character** | 10k, **20k**, 30k | 1.8 m | none |

Textures are 512 to 4096 pixels (default 2048), halved per LOD. AutoRemesher only roughly hits a count, so artlab asks again when the result is more than
20 % off, and starts the next LOD from what it learned.

### Files

`<name>.glb` (LOD0), `<name>-lod1.glb`, `<name>-lod2.glb`, `<name>-quads.obj` with real quads (or `-triangles.obj`), the loose textures and `report.json`.
Colour is JPEG, the normal map PNG, metal/roughness JPEG at up to 1024.

### Measured

| | Chest, prop, 10k | Knight, character, 20k budget |
|---|---|---|
| LOD0 | 8,956 triangles, 97 % quads | 18,510 triangles, 94 % quads |
| LOD1, LOD2 | 5,196 and 2,392 triangles | – |
| Time | 11 s for all three | 9 s |

## Triangles with LATO.2

LATO.2 places vertices on a coarse voxel scaffold and then predicts which of them are connected. artlab's port, `lato2-cli`
(`crates/artlab-engines/engines/lato2`), runs all of it on Vulkan.

- **It has a ceiling of its own.** Asked for 10,000 vertices, ten different models came out between 6,100 and 8,800, so about 13,000 triangles. Game-ready shows
  the reachable number per model: an estimate at first, the measured one after a run.
- **Time** depends on the model's bulk, not on the budget: one minute for a sign, six for a bowl. AutoRemesher takes seconds.
- **Repair.** Faces are found as triangles in a graph of edges, so they come unordered and with cracks. artlab winds them alike and closes holes with the
  smallest possible patch. On ten models no open edge was left.
- **Under a rig** the knight bent cleanly at shoulder and knee.

One detail for anyone porting the model: its checkpoints were trained through a quirk in spconv, whose 1 × 1 convolutions read their weights without
transposing. Without that, twice too many vertices appear.

Weights: 4.8 GB (LATO.2, MIT; DINOv2-L with registers, Apache-2.0), converted to 2.8 GB.

## Alternatives evaluated

| Alternative | Result |
|---|---|
| **QuadriFlow** | in Blender it refuses these meshes; its own program needs watertight input, ran out of memory without it, and left more stray edges |
| **Blender's voxel remesh and decimation** | works, but gives triangles without flow and would make Blender a requirement |
| **AutoRemesher with adaptive density** | fewer quads on flat parts, but thin arms and spikes on characters. artlab uses even density |
| **LATO.2 against AutoRemesher** (knight, 14k triangles) | slower (84 s against 14 s), more UV islands (634 against 358), more texels the bake can't place (5.5 % against 1.0 %). It stays a choice |
| **[CuMesh](https://github.com/visualbruno/CuMesh)** | a CUDA extension for Python. Its useful part, the QEM simplifier, is already in pixal3d.cpp with a Vulkan path |
| **[Mesh Quad Reconstruct](https://github.com/Mstafa-awad/ComfyUI-Mesh-Quad-Reconstruct)** | despite its name a dense voxel remesh with hundreds of thousands of triangles, not a low-poly result |
| **QEM decimation inside the full chain** | would hit any budget exactly and in seconds, without edge flow. Not built |
| **UVgami, OptCuts, PartUV for the UVs** | their engines need builds of their own and gave no reason to leave xatlas |

## Known limits

- Small things such as a nose tip, fingers or a lock get few quads. The normal map and Pixel Match bring them back as paint.
- Thin cloth can come out lumpy.
- LOD0 has 100 to 160 UV islands. Fewer would stretch the texture more.
- On a sheet, all props share one height setting, for the tallest.
