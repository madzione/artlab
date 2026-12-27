# Watertight clean-up

Pixal3D's raw decode is not a clean surface: it has cracks, loose sheets and inner walls. By default artlab closes it into one watertight surface with
`wtivo-cli` before it is simplified and painted. It takes 10 to 32 seconds, and because simplifying a clean mesh is two to three times quicker, the whole step
is faster with it than without.

VecShape models don't need it; their meshes are closed by construction. *Model › Advanced › Clean-up* or `--cleanup watertight|pixal3d` picks the
other way. Without `wtivo-cli`, Pixal3D's own clean-up runs.

## How it works

`wtivo-cli` is artlab's Linux and Vulkan port of [WTiVo](https://github.com/Mstafa-awad/WTiVo-WatertightVoxel), which joins two published methods:
CelloCut's graph cut ([arXiv 2605.17853](https://arxiv.org/abs/2605.17853)) and FaithC's contouring ([arXiv 2511.04029](https://arxiv.org/abs/2511.04029)).

1. A distance field around the raw surface (OpenVDB), at the model's own grid.
2. Up to 4 million points on that field, denser at creases.
3. A tetrahedral mesh of the points (CGAL).
4. **A minimum cut** decides which tetrahedra are inside: the smallest closed surface that contains the raw one. Gaps close where a lid is
   cheaper than following the walls behind it.
5. The cut surface becomes a signed field again and is contoured with sharp edges kept. Every edge then has exactly two faces.
6. pixal3d.cpp simplifies and paints this mesh as before. The paint comes from the voxels, not from the old mesh, so nothing is lost.

The cut runs on the GPU in a Vulkan shader (1–5 s). A CPU solver (35–187 s) is the fallback, and `--solver check` runs both: on 13.5 million tetrahedra
not one label differed.

**How much is closed** is one number, `--lambda-fill`, 20 in artlab. At 10 the pocket between an arm and a cape was sealed with a flat sheet; at 50 the
inside of the model stopped being sealed.

## Measured

| Model | Grid | Bad edges in the finished model: Pixal3D → watertight | Clean-up and finish: Pixal3D → watertight |
|---|---|---|---|
| Creature | 1536 | 79 → 17 | 191 → 109 s |
| Prop sheet | 1536 | 6,055 → 46 | 193 → 97 s |
| Ramen bowl | 1024 | 2,126 → 5 | 178 → 97 s |
| Knight | 1024 | 7,136 → 32 | not measured → 43 s |

The bad edges that remain come from the simplification afterwards. The surface lies 0.9 voxels outside the raw one; Pixal3D's own clean-up moves it by
a voxel, and does so twice. In a blind comparison of 11 models the watertight one was as good or better on 10.

## The program

`wtivo-cli --in raw.bin --post model.post.bin --out closed.bin [--points 4000000] [--lambda-fill 20] [--solver auto|vulkan|cpu|check]`.
It also measures: `--measure A --against B --res N` prints distances in voxels. The sources are in `crates/artlab-engines/engines/wtivo`; the
raw decode comes from a small patch to pixal3d.cpp (`pixal3d-raw-dump.patch`).

**Licence:** GPL-3.0-or-later as a whole, because of CGAL's triangulation; WTiVo's sources and artlab's port are Apache-2.0. It is a separate
program, and the meshes it makes carry no duties.

Differences from WTiVo: the model is scaled evenly instead of per axis, and the cut's capacities grow with the grid, so that small faces don't round to
zero.

## Alternatives evaluated

| Alternative | Result |
|---|---|
| **Pixal3D's own clean-up** | fills small holes and remeshes a shell around the surface, twice. Rounder edges, inner walls, thousands of bad edges. Still a choice, and better on thin hair |
| **WTiVo as published** | Windows, NVIDIA and Python only |
| **CelloCut, FaithC on their own** | Python and CUDA; FaithC alone doesn't close anything |
| **geogram instead of CGAL** | would avoid the GPL; not needed for a separate program |
| **A graph cut in artlab's own voxel remesh** | a new method to write and prove, for something that exists |

## Known limits

- **Strands thinner than a voxel**, such as separate hair or tinsel, tear or keep bad edges. Pixal3D's clean-up thickens them into ribbons.
- On smooth walls the decoder's faint terraces stay visible, because nothing smooths them.
- The raw decode isn't kept, so the clean-up can't be redone without building again.
- *Hero face* and *Skins* use Pixal3D's clean-up.
