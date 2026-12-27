# Prop sheets, fixing, skins and faces

Four tools that work on models: a sheet of props split into separate models, *Fix a spot*, *Skins* and *Hero face*. How a whole model is painted
is in [textures.md](textures.md).

## Prop sheets

One picture with a grid of separate props becomes one 3D model, which is then split into props with their own game-ready files
(`create --want props "medieval tavern props: a barrel, a crate, …"`). Pixal3D builds sheets, at *High* detail by default because all props share one grid.

**The split** (`artlab_geo::sheet`) is plain geometry and takes a second or two:

1. Weld the mesh and find its loose parts.
2. Regroup: parts whose boxes touch in the front view belong together, such as a lid and its chest. Crumbs under 1 % of the faces join the prop they
   overlap most.
3. Sort in reading order, top row first.
4. Stand each prop up: a sheet is drawn from slightly above, so its props lean back by 15–37°. The tilt with the tightest bounding box undoes it.
5. Turn box-like props to face the front, when that shrinks their footprint by more than 10 %. Turns near 45° are ties: the card flags them and has
   **Turn 90°**.

**Names** come from the description when it lists as many props as were found, else `prop_01` and so on. They follow the list's order, and the picture
model sometimes swaps two props, so *Rename* is on the card.

**Game-ready** runs once per prop, with one scale for the whole sheet: the tallest prop gets the height you set. Nine props with three LODs each took two
minutes. After a turn or a rename only what changed is made again.

## Fix a spot

Models sometimes have pockets, such as a pupil or a hole under a brow. Mark the spot on the model, choose what to do, look at *Before / After*, and
*Keep* makes a new Model version (`artlab fix <asset> spots.json [--keep]`).

| Mode | Does |
|---|---|
| **Fill hole** | cuts out the surface inside the ring, with loose bits in it, and closes it with an even patch that continues the surface around it |
| **Smooth** | moves the surface towards a smooth one, fully at the centre and not at the ring |
| **Repaint** | paints the area again from the picture |

Filled and smoothed spots are repainted from the picture as well. Each spot matches the picture's colours to the model's paint in a band around the
ring; without that, a repaint showed as a pale disc. Filled patches get a place of their own in the texture.

It works on the full model, not on the game-ready one: all LODs, the quad file, props and the rig are then built from the fixed shape, and the
picture's cameras fit without conversion. A preview takes about a second.

## Skins

A skin is new paint on the same mesh, so the rig and the moves made for a model fit every skin
(`artlab skin <asset> "make the armour gold"`). It needs a game-ready model built by **Pixal3D**.

1. The picture model redraws the model's own front picture with your change. You approve it or draw again.
2. Pixal3D paints the saved shape from that picture. It skips the shape stages (27 s instead of 63 s) and gives byte for byte the same mesh. This is a
   patch of artlab's (`pixal3d-shape-reuse.patch`); every Pixal3D build saves its shape for it.
3. The paint is baked onto the existing LODs, with Pixel Match from the new picture.

Each skin has its own files, and `variants.glb` holds the original and all skins as `KHR_materials_variants`, also for the rig and its moves.

Back and sides are painted from the redrawn front alone. Prop sheets, models with a fixed spot or a hero face, and VecShape models can't have skins.

## Hero face

A face that is a few dozen pixels of a full-body picture comes out soft in a Pixal3D build. *Hero face* builds the head again on its own and puts it on
the body (`run <asset> model --hero`):

1. find the neck, the narrowest slice between head and shoulders;
2. crop the head from the picture and enlarge it four times with Real-ESRGAN;
3. build the head with Pixal3D at 1024;
4. fit it onto the old head (position, turn and scale by closest points), paint what the picture didn't show in the old head's colours, and stitch the
   necks together.

It takes about 13 minutes, nearly all of it for building the head.

**Its limits are visible:** a colour step where the necks meet, blue-grey patches under the hair, and glossy hair. A build with VecShape and
Direct3D-V3, or *Refine detail*, usually gives a better face. Rebuilding a region inside the model would avoid the seam; that is described in
[parts.md](parts.md), not built.

## Alternatives evaluated

| Alternative | Result |
|---|---|
| **One Pixal3D run per prop** | more detail per prop, but nine times the time and no common scale |
| **VecShape for sheets** | makes one subject; the props merged into one scene |
| **Fixing the game-ready model** | needs the same fix on every LOD and leaves the quad file wrong |
| **Skins from new pictures of all sides** | redrawing four views that agree with each other is unreliable ([four-views.md](four-views.md)) |

## Known limits

- Fix a spot cuts only the surface it was set on. Another one that passes through the ring, such as an eyeball behind a lid, stays and can show.
- A spot on the border of two colours gets their mix.
- On a small prop, LOD0 can end up with fewer triangles than LOD1.
- Heights can't be set per prop.
- The neck finder finds no neck under a hood or long hair.
