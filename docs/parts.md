# Parts of a model: what was evaluated

artlab has no tool that works on a part of a model, such as rebuilding only a hand. This page records what was looked at for it, because two known
weaknesses would profit: *Hero face* leaves a visible seam ([props-and-painting.md](props-and-painting.md#hero-face)), and small parts get few voxels in a
full-body build. **Nothing on this page is built or included.** The projects were read, not run.

## Why joining separate builds isn't enough

A head built from its own crop has its own surface at the neck, its own lighting in the paint and its own material values. Placing it better doesn't change
that. What would close the gap is a generator that sees the existing model at the border while it makes the new part.

## Rebuilding a region inside the model

| Project | What it does | State |
|---|---|---|
| **[NOFACE3D](https://arxiv.org/abs/2610.13050)** | cuts out a box, enlarges it to the generator's full grid and regenerates it with TRELLIS.2, held to the old surface near the border | no code, but the paper gives the method in four equations, without training. The best fit for artlab |
| **[PLSR](https://arxiv.org/abs/2609.06436)** | raises a whole TRELLIS.2 object to a 2560 grid in overlapping windows | needs trained adapters that aren't released |
| **[VoxHammer](https://github.com/Nelipot-Lee/VoxHammer)** | local editing without training | TRELLIS v1, at least 40 GB of GPU memory |
| **[EditFlow3D](https://arxiv.org/abs/2608.03179)** | editing with a mask | no code |

pixal3d.cpp already runs TRELLIS.2's flows and decoders. NOFACE3D's method would need its two encoders ported (709 MB each, MIT), a voxeliser for the cut-out
piece, and a small change to the sampler.

## Finding the parts

| Project | What it does | Licence | Verdict |
|---|---|---|---|
| **[SAM 2.1](https://github.com/PABannier/sam3.cpp)** in GGML | masks on rendered views, lifted onto the triangles; click or automatic | MIT, weights Apache-2.0 | the best start: small, clear licence, works on any mesh. Needs a Vulkan patch and an own lifting step |
| **[SAMesh](https://github.com/gtangg12/samesh)** | that lifting step | none stated | only the published algorithm could be used |
| **[PartField](https://github.com/nv-tlabs/PartField)** | features on the surface, clustered to any number of parts | NVIDIA License: files for non-commercial research and education only | better scores; a port would fall under the same terms |
| **[PartSAM](https://github.com/czvvd/PartSAM)** | click a point in 3D, get the part | MIT code on PartField's files | same terms as PartField |
| **[SAMPart3D](https://github.com/Pointcept/SAMPart3D)** | trains a network per object | MIT | too slow |
| **[PartLLM](https://github.com/czvvd/PartLLM)** | parts by name | Apache-2.0 code; weights without a stated licence, 9.8 GB | large |

## Making a model from parts

| Project | What it does | Verdict |
|---|---|---|
| **[HoloPart](https://github.com/VAST-AI-Research/HoloPart)** | completes the hidden sides of a segmented part | MIT, 3.8 GB; shape only |
| **[PartCrafter](https://github.com/wgsxm/PartCrafter)** | one picture to 1–16 parts | MIT, 4.0 GB; shape only |
| **[OmniPart](https://github.com/HKU-MMLab/OmniPart)** | textured parts from masks | includes PartField's checkpoint |
| **[FullPart](https://github.com/hkdsc/fullpart)** | each part in a grid of its own | code incomplete |
| **[StdGEN](https://github.com/hyz317/StdGEN)** | anime characters as body, clothes and hair | 22 GB, CUDA; a coarse head |
| **[Hunyuan3D-Part](https://github.com/Tencent-Hunyuan/Hunyuan3D-Part)** | segments and generates parts | its licence doesn't apply in the EU, the UK and South Korea |
| **[PartPacker](https://github.com/NVlabs/PartPacker)** | parts packed into two volumes | non-commercial |
| **[Assembler](https://github.com/assembler3d/assembler3d)**, **[CRAG](https://ai4ce.github.io/CRAG/)** | place finished parts | rigid objects only; placing isn't the problem |

None of these gives a part more detail than the whole model gets, which is what a small face or hand needs.
