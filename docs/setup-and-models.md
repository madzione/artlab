# Setup and model sets

The gear opens Setup, a window with a list of pages. Changes are saved at once, with Undo in the header.

| Page | Has |
|---|---|
| **Overview** | what each studio still needs, running downloads, disk use |
| **3D** | every 3D model by step, with its download |
| **Image, Video, Music, Prompt helper** | the model's sets, files, recipes and extras |
| **Helper instructions** | your own instructions for the prompt helper ([prompt-helper.md](prompt-helper.md#your-own-instructions)) |
| **Engines** | the programs that come with artlab and their versions; paths to programs of your own |
| **Folders** | Library, Models, My models |
| **Hidden assets** | the password ([hidden-assets.md](hidden-assets.md)) |
| **Defaults** | engines, sizes and the theme |
| **Licences** | the credits and each model's licence |

Engines come with artlab. **Models are never downloaded without a click**, and Setup shows the source, size and licence before it. Every download is pinned to a
revision and checked by SHA-256 (`crates/artlab-engines/src/catalog.rs`). On the command line: `artlab status`, `artlab install <id>`.

## Model sets

Qwen-Image 2.1, MiniMax H3, ACE Music and the prompt helper can have several **sets**: a finetune beside the original, another text encoder, a faster
transformer.

- A model has **roles**, the files one run needs, for example the diffusion model, VAE and text encoder. In a set each role is *artlab's download*, *Automatic*
  (found in your model folders; Qwen-Image 2.1 and ACE Music), or a file you choose. A role left out is taken from **Default**.
- **Default** is artlab's download. A finetune of your own goes into a set of its own.
- Settings from before Qwen-Image 2.1 and ACE Music were downloads keep the files they found: these become the sets *My Qwen-Image files* and *My ACE Music file*, in use.
- A set has its own **recipe**: for image, video and music models, Standard and Fast steps, guidance, shift, sampler, sigmas, and what Fast is (a turbo file, a LoRA, or built in); for the prompt helper, **Thinking** (Off / On), **Effort**, **Thinking budget**, and **Context**.
- The **chip** at the top of each tool panel switches the set for the whole studio. `--set NAME` does it for one command.
- Each version records its set, and *New version* uses it again.

`artlab sets` lists them; `sets new`, `file`, `recipe`, `use`, `rename` and `delete` change them.

A file in the wrong place is caught where that is possible: the architecture in a GGUF's header, and names of other model families. The size isn't checked.

FLUX.2 klein has no sets, but each of its files can be replaced. The other 3D models take artlab's files only.

## My models

Folders with model files of your own, such as those of ComfyUI. *Automatic* looks there first, then in the Models folder, up to six levels deep:

1. by name, newer and larger versions first (Qwen-Image 2.1 before 1);
2. then by the order of the folders, then nearest the top.

Hidden folders, those starting with "lora" and artlab's own downloads are passed over. To pin another file, choose it in the set.

## Disk use

The Overview measures what lies on the disk: artlab's downloads, your own model files, and what was made in each studio. Hidden assets count only while they are
shown.

## Alternatives evaluated

| Alternative | Result |
|---|---|
| **One long list with a Save button** | the first version; 39 cards and 15 text fields in one scroll |
| **A folder per model** | asked for the same folder several times; one list is scanned instead |
| **Overrides instead of sets** | replaced a model everywhere until cleared, and couldn't carry other steps |
| **Sets for every 3D model** | nobody publishes variants that artlab's engines could read |
