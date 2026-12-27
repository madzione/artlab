# Rig and moves

A character gets a skeleton and skin weights, then moves that play in the studio and export as one animated GLB with one glTF animation per move
(`run <asset> rig animate --moves walk,run`).

| Part | Engine |
|---|---|
| Skeleton and weights | [skin-tokens.cpp](https://github.com/localai-org/skin-tokens.cpp) (Apache-2.0) with the SkinTokens weights (MIT, 1.25 GB) |
| 31 preset moves | clips that come with artlab |
| New moves from a sentence, for humans | NVIDIA Kimodo in [kimodo.cpp](https://github.com/localai-org/kimodo.cpp) (Apache-2.0) |
| New moves for any body | [UniMate](https://github.com/Friedrich-M/UniMate) in `unimate-cli`, artlab's port |

## The rig

skin-tokens.cpp fits a skeleton to the mesh and learns the weights; 20 seconds for a game-ready character. It returns no UVs or textures, so
artlab puts the bones and weights onto the textured model itself (`artlab_geo::rig`).

- **Source:** the game-ready model (default) or the full model (`--from model`). The full one takes about 50 seconds and gives a heavy file, for renders and
  previews.
- **Weight clean-up:** a weight is dropped when its bone is more than four bones away from the nearest one and not close by. "Close" is 15 % of the
  skeleton's size: at 5 %, weights at the waist were lost to an arm hanging beside it.
- **Bone names** are Unity's humanoid names (Hips, Spine, LeftUpperArm …), which Godot nearly shares. They are found from the shape of the tree, not from
  bone numbers.
- **Out of date:** a rig remembers the model it was made from. When that changes, the card says so and offers to make the rig and its moves again.

*Bones* in the top bar draws the skeleton over the model.

## Playing human moves

The clips are recorded on Kimodo's human skeleton, which stands in a T-pose. `artlab_geo::retarget` puts them onto a character that stands in an A-pose:

1. match the bones by the shape of the tree;
2. turn each limb's rest direction onto the T-pose's;
3. copy the world rotations, and scale the hips' travel by hip height;
4. keep arms out of the body (`artlab_geo::clearance`): the arm swings out until forearm and hand are clear of capsules around the torso and head;
5. keep the soles on the floor;
6. for walks and runs, remove the travel and cut the best loop, with a blended seam.

skin-tokens.cpp has a retargeter of its own. It copies rotations relative to the T-pose, so an A-pose character folds its arms in front of the chest.

## New moves from a sentence

*New move from a sentence…* on the Moves card, or `new-move "a person does a cartwheel" [--seconds 4]`. Own moves are kept in the Library and play on every
fitting character. A sentence that reads like a cycle (walk, run, swim) loops in place; anything else plays once and travels. `--cycle` and `--once` decide
it by hand.

| | Kimodo (default) | UniMate |
|---|---|---|
| Bodies | human | any skeleton of 5 to 71 joints: four legs, birds, fish, snakes, humans |
| Sentence | "a person …" | "An object …", short, only the motion |
| Length | 2–5 s | 2–6 s, longer than 2 s by chaining |
| Time | 6–10 s | 7 s for 2 s, 14 s for 4 s |
| Weights | 9.3 GB | 2.2 GB |
| Licence of the weights | NVIDIA Open Model License; Llama 3 Community License for the text encoder | CC BY-NC 4.0 on the model files; the moves are yours |

### Which one for humans

In a blind comparison of 12 sentences on two characters, Kimodo was preferred in 12 of 24 pairs, UniMate in 8, and 4 were equal. UniMate won on walking, running
and kicking; it often adds a move nobody asked for. Its feet slide three to seven times faster while on the ground, and its joints jitter
three to four times more.

## Any shape

`rig --any-shape` rigs a body without human parts, and UniMate moves it. UniMate needs to know what each joint is, so artlab labels them
(`artlab_geo::unimate`):

- **Body type:** Auto, Four legs, Bird, Fish or Snake, guessed from the asset's description and changeable (`--body`). It matters: a fish whose fins
  were labelled as legs stood still, and swam once they were fins.
- **Joint labels** can be edited one by one, in the studio or with `labels <asset> bone_5=Tail`. The row under the pointer lights up its joint.
- **Strength** (`--strength`, 1–10, default 3): 6 helps when a move comes out static.

An own UniMate move is stored as its sentence and made for each skeleton the first time it plays there; after that it comes from a cache. The preset moves are
human and don't play on other bodies.

Moves longer than two seconds are chained: the next clip starts with the last ten frames of the one before. A small smoothing at the seams, an addition to
upstream, takes out the jumps this left on later clips.

### The engine

`unimate-cli` (`crates/artlab-engines/engines/unimate`) is written in C++ on GGML. The parts around it, such as the tokenizer, joint labels, skeleton maths and
decoding, are Rust. The skeleton maths was checked number by number against upstream's three example animals. ggml-vulkan multiplies f32 matrices in
f16 where the card can, with errors near 1 %, so this engine turns that off.

## Alternatives evaluated

| Alternative | Result |
|---|---|
| **skin-tokens.cpp's own retargeting** | wrong arms on A-pose characters, see above |
| **UniMate instead of Kimodo for humans** | rated equal or better on 6 of 12 sentences, with more sliding and jitter |
| **One model for both** | UniMate's Mixamo checkpoint knows only one human skeleton |
| **Labels from a language model**, as upstream | needs a network service; the rules plus the body type work offline |
| **Roblox export** | built once and removed again, because nobody needed it |

## Known limits

- Feet can slide a little: there is no foot locking.
- UniMate's fish mostly travel; their bodies hardly bend. That is the model.
- Rare skeletons can come out static or jittery.
- The speed of a preset move can't be changed in the studio.
- Only two human characters were measured closely.
