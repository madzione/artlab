//! What artlab can install, pinned: exact release archives, source commits and weight files with
//! their SHA-256 and size. A fresh install gets exactly what was tested in the spike
//! (docs/engines-and-packaging.md), never "whatever upstream pushed last".
//!
//! Nothing here downloads anything. `install` does, and only after the person said yes.

use std::path::{Path, PathBuf};

use artlab_core::Settings;
use artlab_core::model_sets::DEFAULT as DEFAULT_SET;
use artlab_core::settings::{AllSets, FastWay, ModelSet, Recipe, Role, SetModel, Source};

#[derive(Debug, Clone, Copy)]
pub struct WeightFile {
    /// Path inside the set's folder.
    pub name: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub size: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct WeightSet {
    pub id: &'static str,
    pub label: &'static str,
    /// Folder under `models_dir`.
    pub dir: &'static str,
    pub licence: &'static str,
    pub files: &'static [WeightFile],
    /// Not needed for the basic route (Setup doesn't open for it, and "all ready" ignores it).
    pub optional: bool,
}

impl WeightSet {
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }
    pub fn path(&self, models_dir: &Path) -> PathBuf {
        models_dir.join(self.dir)
    }
    pub fn file(&self, models_dir: &Path, name: &str) -> PathBuf {
        self.path(models_dir).join(name)
    }
    /// Files that are absent or the wrong size (a cheap check; hashes are verified at download). Downloads already
    /// converted ([`WeightSet::converted`]) don't count: artlab runs the converted files.
    pub fn missing(&self, models_dir: &Path) -> Vec<&'static str> {
        let converted = self.converted(models_dir);
        self.files
            .iter()
            .filter(|f| !converted.iter().any(|c| c == f.name))
            .filter(|f| std::fs::metadata(self.file(models_dir, f.name)).map(|m| m.len() != f.size).unwrap_or(true))
            .map(|f| f.name)
            .collect()
    }
    /// Downloads that only feed a conversion whose output is already there. Only the conversion reads them, so they
    /// may be deleted to free space; [`WeightSet::missing`] and the install leave them out. (Direct3D-V3 deletes its
    /// own after converting: [`crate::d3v3::to_download`].)
    pub fn converted(&self, models_dir: &Path) -> Vec<String> {
        if self.id == HI3D.id {
            crate::hi3d::converted_sources(models_dir)
        } else if self.id == LATO2.id {
            crate::lato2::converted_sources(models_dir)
        } else if self.id == UNIMATE.id || self.id == UNIMATE_MIXAMO.id {
            crate::unimate::converted_sources(models_dir, self)
        } else if self.id == ULTRATEX.id {
            crate::ultratex::converted_sources(models_dir)
        } else if self.id == VECSHAPE.id {
            crate::d3v3::vecshape_converted(models_dir)
        } else {
            vec![]
        }
    }
}

const HF: &str = "https://huggingface.co";

pub const FLUX2_KLEIN: WeightSet = WeightSet {
    id: "flux2-klein",
    label: "FLUX.2 [klein] 4B (pictures)",
    dir: "flux2-klein",
    licence: "Apache-2.0. The pictures you make are yours, commercial use included.",
    optional: false,
    files: &[
        WeightFile {
            name: "flux-2-klein-4b-Q8_0.gguf",
            url: concat!(
                "https://huggingface.co",
                "/leejet/FLUX.2-klein-4B-GGUF/resolve/3b1f5a9dc3abb32238b053aeb3d823c30afdacbd/flux-2-klein-4b-Q8_0.gguf"
            ),
            sha256: "0bba6951258ec8f92d51114a8fa13e66828297bfff58a738f52729b3ef66fa28",
            size: 4_300_629_440,
        },
        WeightFile {
            name: "Qwen3-4B-Q8_0.gguf",
            url: concat!(
                "https://huggingface.co",
                "/unsloth/Qwen3-4B-GGUF/resolve/22c9fc8a8c7700b76a1789366280a6a5a1ad1120/Qwen3-4B-Q8_0.gguf"
            ),
            sha256: "eed555233267a33c7e8ee31682762cc7751b3f6d224039086e0e846f05fffa5d",
            size: 4_280_405_792,
        },
        WeightFile {
            name: "flux2-vae.safetensors",
            url: concat!(
                "https://huggingface.co",
                "/Comfy-Org/Flux-2-Klein-4B/resolve/533c4cbc3d3b89af1743d9466c434e89810391c0/split_files/vae/flux2-vae.safetensors"
            ),
            sha256: "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3",
            size: 336_211_292,
        },
    ],
};

macro_rules! p3d {
    ($name:literal, $sha:literal, $size:literal) => {
        WeightFile {
            name: $name,
            url: concat!("https://huggingface.co/raven38/pixal3d-sv-q8_0-v1/resolve/46d399ac986f45a0d7f5b1ca5058614d8729a131/", $name),
            sha256: $sha,
            size: $size,
        }
    };
}

pub const PIXAL3D_SV: WeightSet = WeightSet {
    id: "pixal3d-sv",
    label: "Pixal3D single view (3D models)",
    dir: "pixal3d-sv",
    licence: "MIT (Pixal3D flows). DINOv3 License for the image encoder: commercial use allowed; \
              bans military, nuclear, espionage, weapons and illegal uses.",
    optional: false,
    files: &[
        p3d!("dinov3.gguf", "0dd4ffd4b46a248f5b7d49c35275d68461fbf73f57ddb4c1fa8afb4f7bb45a0d", 323_657_920),
        p3d!("pixal3d_naf.gguf", "c4f6cd80e94c8d120360ba50a3633322e6ecce0163966e3b7650b24f99c18569", 1_334_656),
        p3d!("pixal3d_ss_flow_sv.gguf", "75eeb538c5485e02f091d1fc8a55c8132035076a4e01b7e9607883deff3852c4", 1_426_559_744),
        p3d!("pixal3d_shape_flow_512_sv.gguf", "13f5df430ca49e6011827a3eeb208f047bdbad1fd4e52549809eaab63b83e19e", 1_476_761_760),
        p3d!("pixal3d_shape_flow_1024_sv.gguf", "7cb1ecb189719edbbb991d16271ad0f8ab8bf54154df7795830aadba27f0efae", 1_476_761_760),
        p3d!("pixal3d_tex_flow_1024_sv.gguf", "06ef23d3badafc6f8ffcecebbc2bd0297461852b6c125dc4448f80d78040ee17", 1_476_813_984),
        p3d!("ss_dec.gguf", "2790b5eecb261cc877d9bf175ce2bd6dd48cd65be8c042c5f5bc023dfca01cf7", 147_379_392),
        p3d!("shape_dec.gguf", "0de7c7a675022dd8696d526a9279e5a50b2a35c8a79452f434a72dc53d40f169", 881_361_568),
        p3d!("tex_dec.gguf", "88b4fced46455e02f316664d5c43584a311921dd9a1cdc1b7b7d981cca9214d4", 881_344_576),
    ],
};

macro_rules! p3d_mv {
    ($name:literal, $sha:literal, $size:literal) => {
        WeightFile {
            name: $name,
            url: concat!("https://huggingface.co/raven38/pixal3d-q8_0-v1/resolve/1c4f4bdddb5fef1dc5efa512d4b88e899b10bd91/", $name),
            sha256: $sha,
            size: $size,
        }
    };
}

/// Pixal3D's multi-view flows for four-view builds (docs/four-views.md). The encoder and decoders are
/// byte-identical to the single-view set's, so only the four flows are fetched, into the same folder.
pub const PIXAL3D_MV: WeightSet = WeightSet {
    id: "pixal3d-mv",
    label: "Pixal3D multi-view flows (3D models from four views)",
    dir: "pixal3d-sv",
    licence: "MIT (Pixal3D flows). Used with the DINOv3 image encoder of the single-view set (DINOv3 License).",
    optional: true,
    files: &[
        p3d_mv!("pixal3d_ss_flow_mv.gguf", "5211bb54a3f9ec77ab9451cb37031543f516bbb3cf592026210b69a2468adf4c", 1_426_559_744),
        p3d_mv!("pixal3d_shape_flow_512_mv.gguf", "79a8ff77d0da194a8d6fc348914549aa0442d07a32de7a10f065f35d50116152", 1_476_761_760),
        p3d_mv!("pixal3d_shape_flow_1024_mv.gguf", "50cd892247d73d4750b720d5612cef03cc0c02ec806b9e37d0d54d7ec579a94b", 1_476_761_760),
        p3d_mv!("pixal3d_tex_flow_1024_mv.gguf", "e14a590dc6c77211bd591582159252ec473165b9401c4813df6e4f1a6bf69456", 1_476_813_984),
    ],
};

pub const WEIGHT_SETS: [&WeightSet; 32] = [
    &FLUX2_KLEIN,
    &PIXAL3D_SV,
    &BEN3,
    &SAM3,
    &PIXAL3D_MV,
    &SKINTOKENS_F16,
    &KIMODO_SOMA,
    &REALESRGAN,
    &HI3D,
    &ULTRATEX,
    &LATO2,
    &UNIMATE,
    &UNIMATE_MIXAMO,
    &D3V3,
    &VECSHAPE,
    &QWEN_IMAGE_21,
    &QWEN_TURBO,
    &TAEQI,
    &HELPER,
    &ACE_MUSIC,
    &BS_ROFORMER_SW,
    &SOULX_SINGER_SVC,
    &QWEN3_TTS_VOICEDESIGN,
    &MUSIC_CAPTIONER,
    &MINIMAX_H3,
    &MINIMAX_H3_TURBO,
    &MINIMAX_H3_REF2V_TURBO,
    &HYPERFLOW_H3,
    &MINIMAX_H3_REF,
    &MINIMAX_H3_UPSCALER,
    &MINIMAX_H3_REGEN2K,
    &RELAYVSR,
];

macro_rules! hi3d_rev {
    () => {
        "https://huggingface.co/hi3d-official/Hi3Dv1.0/resolve/23d1bace196f618265b4b0b9c90d95fa9a9b1df5/"
    };
}
macro_rules! dinov2_rev {
    () => {
        "https://huggingface.co/facebook/dinov2-large/resolve/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c/"
    };
}
macro_rules! clip_rev {
    () => {
        "https://huggingface.co/openai/clip-vit-large-patch14/resolve/32bd64288804d66eefd0ccbe215aa642df71cc41/"
    };
}

macro_rules! pinned {
    ($base:ident, $remote:literal, $local:literal, $sha:literal, $size:expr) => {
        WeightFile { name: $local, url: concat!($base!(), $remote), sha256: $sha, size: $size }
    };
}

macro_rules! ben3_rev {
    () => {
        "https://huggingface.co/PramaLLC/BEN3/resolve/7b3e49e2b12e5ea3fc18ca52a410dc9fe3e9f538/"
    };
}

/// BEN3 (cut-outs, docs/images-for-3d.md#cut-out): the open hypothesis
/// generator (DINOv3 ViT-B/16 + DPT head). The PyTorch state dict is read by `torch_pt` (never executed) and converted
/// to `ben3.gguf` for trellis-cli's `--bg-removal ben3` on install.
pub const BEN3: WeightSet = WeightSet {
    id: "ben3",
    label: "BEN3 background remover (cut-outs)",
    dir: "ben3",
    licence: "MIT (BEN3 code and weights). Its image encoder is fine-tuned from DINOv3, so the DINOv3 License applies \
              too: commercial use allowed; bans military, nuclear, espionage, weapons and illegal uses.",
    optional: false,
    files: &[pinned!(ben3_rev, "ben3.pth", "ben3.pth", "9cdac727cb8df75158fc996af8c311b5f61590e638710b6b8af3c6eee4f90e97", 464_534_494)],
};

/// SAM 3 (Extract in the Image studio, docs/image-studio.md#extract), converted to GGML by sam3.cpp's author. The licence asks
/// for its text to go with the file.
pub const SAM3: WeightSet = WeightSet {
    id: "sam3",
    label: "SAM 3 (Extract: finds persons and things in a picture)",
    dir: "sam3",
    licence: "SAM License (Meta): free, commercial use allowed; bans military, nuclear, espionage and weapons uses. It claims \
              nothing in the pictures you take out.",
    optional: true,
    files: &[
        WeightFile {
            name: "sam3-f16.ggml",
            url: "https://huggingface.co/PABannier/sam3.cpp/resolve/a3892b63b918e872671322e116982a8910f0ffb7/sam3-f16.ggml",
            sha256: "1c8cef822a6f0f0908c8e7c51139c1061a842ebfbc88e8b0bb1d8e342ec50f8e",
            size: 1_837_873_470,
        },
        WeightFile {
            name: "LICENSE",
            url: "https://raw.githubusercontent.com/facebookresearch/sam3/a13e358df479a80938c8bfed0e0754bea8fdb277/LICENSE",
            sha256: "4dea99bfaa016e21bc860d73f344236bd1e5c4977d1a9a8fd32f822b500ae1be",
            size: 7_353,
        },
    ],
};

macro_rules! d3v3_rev {
    () => {
        "https://huggingface.co/wushuang98/Direct3D-V3-1.1/resolve/3df0baaf29128ec512e878e4d630489aec72a85d/"
    };
}

/// Direct3D-V3 1.1 (Refine detail, docs/model-and-refine.md#weights): three stages of fine geometry on a given mesh.
/// The fp32 safetensors (18.25 GB) are converted to f16 GGUF on install and then deleted; the
/// set is ready when the GGUFs are there ([`crate::d3v3::missing_gguf`]). It also needs [`DINOV3_VITH`], which Meta
/// gates: the person downloads it by hand.
pub const D3V3: WeightSet = WeightSet {
    id: "d3v3",
    label: "Direct3D-V3 1.1 (Refine detail; needs DINOv3 ViT-H+, which you download yourself)",
    dir: "d3v3",
    licence: "MIT (DreamTechAI Direct3D-V3). Its image encoder DINOv3 ViT-H+/16 is under the DINOv3 License: \
              commercial use allowed; bans military, nuclear, espionage, weapons and illegal uses.",
    optional: true,
    files: &[
        pinned!(d3v3_rev, "LICENSE", "LICENSE", "8b825e286e604a8629157e2fdf05b40c304cba6dc3b69d3f95fbf104ee4c6df1", 1_081),
        pinned!(d3v3_rev, "model_index.json", "model_index.json", "975dd6093a854b269ba3e74edb4040a864a9aceb92b94a4e8d66c3d71967bfe1", 308),
        pinned!(
            d3v3_rev,
            "shape_transformers_512/config.json",
            "shape_transformers_512/config.json",
            "9f74e2d624c1e00c5ca7f34fdc2679aaabaedf8d13a7769f9ff728d8e34f00f0",
            560
        ),
        pinned!(
            d3v3_rev,
            "shape_transformers_512/model.safetensors",
            "shape_transformers_512/model.safetensors",
            "338598e2c0ea429e708f0747c3a9f00cf7055d17384a953da9578b1d96c4c63a",
            6_083_724_604
        ),
        pinned!(
            d3v3_rev,
            "shape_transformers_1024/config.json",
            "shape_transformers_1024/config.json",
            "613d7eb22086b8e9bfbb62b514deb823c4e586595265c87d5fd498583cb05f66",
            562
        ),
        pinned!(
            d3v3_rev,
            "shape_transformers_1024/model.safetensors",
            "shape_transformers_1024/model.safetensors",
            "15914219ec0da7ec0d6bef11eeeb3a0f8159b8d61d4f8725220a7ccddeb6028f",
            6_083_724_604
        ),
        pinned!(
            d3v3_rev,
            "shape_transformers_1536/config.json",
            "shape_transformers_1536/config.json",
            "e9fe76c69086725ee84fe72ca16b09a351df48d810709ab43540dc8be32f2d80",
            562
        ),
        pinned!(
            d3v3_rev,
            "shape_transformers_1536/model.safetensors",
            "shape_transformers_1536/model.safetensors",
            "1fc5d6b326e2c92ca15289cdb06bc2f415898f1259b599624768dbb9db541744",
            6_083_724_604
        ),
    ],
};

macro_rules! vecshape_rev {
    () => {
        "https://huggingface.co/wushuang98/VecShape/resolve/91ce3b055dd3564e5db9f519e5a63195ce640050/"
    };
}

/// VecShape (the Model step's second engine, docs/model-and-refine.md#the-chain): picture → coarse mesh, which Direct3D-V3 then
/// refines ([`D3V3`]). The fp32 DiT and decoder (17.4 GB) are converted to f16 GGUF
/// on install and then deleted; DINOv2-large (Apache-2.0, the same pinned files as Hi3D's) is converted and kept, or
/// taken from Hi3D's folder when that one is converted already ([`crate::d3v3::vecshape_converted`]).
pub const VECSHAPE: WeightSet = WeightSet {
    id: "vecshape",
    label: "VecShape + DINOv2-L (the VecShape model engine)",
    dir: "vecshape",
    licence: "MIT (DreamTechAI VecShape weights; artlab's port leaves out the two FlashVDM-licensed inference files). \
              DINOv2-large: Apache-2.0.",
    optional: true,
    files: &[
        pinned!(vecshape_rev, "LICENSE", "LICENSE", "348c7bf68137381be36ac3876daf2db55a8cd51a393fef0c8e5558962481f3d2", 1_078),
        pinned!(
            vecshape_rev,
            "model_index.json",
            "model_index.json",
            "a3d71341282319ac7159f1a17f9d9c26938ddf24747ca2c0135cc9182f74eae8",
            294
        ),
        pinned!(
            vecshape_rev,
            "dit/config.json",
            "dit/config.json",
            "8438768b6fb2989292e73d51f147c9f896e890541a0b50d823839d47f51405f8",
            113
        ),
        pinned!(
            vecshape_rev,
            "dit/model.safetensors",
            "dit/model.safetensors",
            "771b2267d7612ab94a4ef5add30ba6108c649334312f2f563e5735a000bcc7f6",
            15_055_389_024
        ),
        pinned!(
            vecshape_rev,
            "vae_decoder/config.json",
            "vae_decoder/config.json",
            "34f6d1da1ae072371d4240d2b4af54cdba4b196adeb55ccd19e57c19cf8a1fd2",
            498
        ),
        pinned!(
            vecshape_rev,
            "vae_decoder/model.safetensors",
            "vae_decoder/model.safetensors",
            "4d80fd3c9aeaa65641b2de51aaea55e986a85ed584a43d9f03527cb649df17dd",
            2_380_264_316
        ),
        pinned!(
            dinov2_rev,
            "config.json",
            "dinov2-large/config.json",
            "12df51c069a2dc1305e34ba71ef58bc2407ea553b75f4722a1715c1bce3bbed0",
            549
        ),
        pinned!(
            dinov2_rev,
            "model.safetensors",
            "dinov2-large/model.safetensors",
            "399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23",
            1_217_522_888
        ),
    ],
};

/// Where the person asks Meta for DINOv3 ViT-H+/16 and downloads it.
pub const DINOV3_VITH_PAGE: &str = "https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m";

/// DINOv3 ViT-H+/16, Direct3D-V3's image encoder: gated by Meta, so artlab never downloads it (docs/model-and-refine.md#weights). The
/// person puts the two files into `d3v3/dinov3-vith16plus/`; install checks them against these hashes (revision `c807c9e`) and
/// converts them to `dinov3-vith16plus.gguf`. The safetensors stay: they are the person's own download.
pub const DINOV3_VITH: [WeightFile; 2] = [
    WeightFile {
        name: "dinov3-vith16plus/config.json",
        url: "https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m/resolve/c807c9eeea853df70aec4069e6f56b28ddc82acc/config.json",
        sha256: "35770e98e425c9383534bcbfa7f3b7a3cb1d943f6d26a37d7d19fea0735eab57",
        size: 744,
    },
    WeightFile {
        name: "dinov3-vith16plus/model.safetensors",
        url: "https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m/resolve/c807c9eeea853df70aec4069e6f56b28ddc82acc/model.safetensors",
        sha256: "3e1d4d18b9bfa9f28fad8e9de6a783f1313532d3460efa4cd0b12521d81d1a4d",
        size: 3_362_432_800,
    },
];

/// Hi3D v1.0 (mesh refinement, docs/model-and-refine.md#hi3d) and the two image encoders it is conditioned on.
/// (10.7 GB). The safetensors are converted to GGUF for the hi3d engine.
pub const HI3D: WeightSet = WeightSet {
    id: "hi3d",
    label: "Hi3D v1.0 + DINOv2-L + CLIP ViT-L/14 (Refine detail)",
    dir: "hi3d",
    licence: "Hi3D Open License Agreement 1.0 (OCEANO HK HOLDING LIMITED): commercial use allowed, outputs free of \
              duties; \"Powered by Hi3D 1.0\" in commercial products; separate licence above 200k monthly users or USD 1M \
              monthly revenue. DINOv2-large: Apache-2.0. CLIP ViT-L/14: MIT (OpenAI).",
    optional: true,
    files: &[
        pinned!(hi3d_rev, "LICENSE", "LICENSE", "e7914ddbb068110d9f9e1e1283dd4bc23ec2a5223909b7fd2a2ca9a152d853fe", 27_470),
        pinned!(hi3d_rev, "NOTICE", "NOTICE", "fb56f04476d143ed5d9f44cb90dba2a7d7c67ee387d0be138937dd2586a16912", 2_157),
        pinned!(hi3d_rev, "model_index.json", "model_index.json", "e24988612733dad44b7354fbfa0b2ef50073ba6ef8d7a677e41023dc2d651386", 224),
        pinned!(
            hi3d_rev,
            "scheduler/scheduler_config.json",
            "scheduler/scheduler_config.json",
            "40cdcdaaa6149dea32b86a5ff730e581b069ae619d7f580444ef503737fb0bf3",
            127
        ),
        pinned!(
            hi3d_rev,
            "transformer_512/config.json",
            "transformer_512/config.json",
            "809189b8183c3f44118751322f2cb6fe6fa4ca1922ea16c88cd032970d4bc937",
            1_336
        ),
        pinned!(
            hi3d_rev,
            "transformer_512/model.safetensors",
            "transformer_512/model.safetensors",
            "8ba88311dccf23463c6e10dd0d3bd5e0c5c35d1608c6f466413b6428b5ad8e56",
            3_675_679_280
        ),
        pinned!(
            hi3d_rev,
            "transformer_1024/config.json",
            "transformer_1024/config.json",
            "2f96d851844e159523cb6cf5e5b29ddbc1354e222a333232612c19e1eaf278c2",
            1_337
        ),
        pinned!(
            hi3d_rev,
            "transformer_1024/model.safetensors",
            "transformer_1024/model.safetensors",
            "a2ca5e44dde51cacecd59b42fceeb5f14e75d55e6dd047337752c4e6f281008c",
            3_675_679_280
        ),
        pinned!(hi3d_rev, "vae/config.json", "vae/config.json", "71c629eb188485786227277c7bb5b0fa0a1bfcf07a3d21316174da6b4d04f92f", 131),
        pinned!(
            hi3d_rev,
            "vae/model.safetensors",
            "vae/model.safetensors",
            "605d207c77f8db0b33c567a5861252f0090cf3c3604dfda1cfee09e8f0b53f3e",
            376_629_712
        ),
        pinned!(
            dinov2_rev,
            "config.json",
            "dinov2-large/config.json",
            "12df51c069a2dc1305e34ba71ef58bc2407ea553b75f4722a1715c1bce3bbed0",
            549
        ),
        pinned!(
            dinov2_rev,
            "model.safetensors",
            "dinov2-large/model.safetensors",
            "399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23",
            1_217_522_888
        ),
        pinned!(
            clip_rev,
            "config.json",
            "clip-vit-large-patch14/config.json",
            "8a09b467700c58138c29d53c605b34ebc69beaadd13274a8a2af8ad2c2f4032a",
            4_519
        ),
        pinned!(
            clip_rev,
            "model.safetensors",
            "clip-vit-large-patch14/model.safetensors",
            "a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb",
            1_710_540_580
        ),
    ],
};

macro_rules! ultratex_rev {
    () => {
        "https://www.modelscope.ai/models/Yibo-Zhang/UltraTex/resolve/02f9f4d33221d50519e659d5de47a6b048ad26b9/"
    };
}
macro_rules! klein9_rev {
    () => {
        "https://huggingface.co/leejet/FLUX.2-klein-base-9B-GGUF/resolve/4dde6cb0cffef6dc12adbd152d2b9ab6f01e6085/"
    };
}
macro_rules! qwen3_8b_rev {
    () => {
        "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/7c41481f57cb95916b40956ab2f0b139b296d974/"
    };
}

/// UltraTex (albedo + metallic/roughness LoRAs, foreground-aware FLUX.2 VAE decoder) on FLUX.2 klein base 9B, with
/// Qwen3-8B to encode the empty prompt once (docs/textures.md). The 9B base
/// under the FLUX Non-Commercial License, both GGUFs as Q8_0. The FLUX.2 VAE encoder comes from `flux2-klein`.
pub const ULTRATEX: WeightSet = WeightSet {
    id: "ultratex",
    label: "UltraTex + FLUX.2 [klein] base 9B + Qwen3-8B (Texture: albedo and metal/roughness)",
    dir: "ultratex",
    licence: "UltraTex LoRAs and decoder: MIT. FLUX.2 [klein] base 9B: FLUX Non-Commercial License (the model only for \
              non-commercial use; §2(d): outputs may be used for any purpose, commercial included). Qwen3-8B: Apache-2.0.",
    optional: true,
    files: &[
        pinned!(ultratex_rev, "README.md", "README.md", "e88565a0e154230f912b1d79e6a7532b65c62083b87592d6f579aa6721568748", 1_235),
        pinned!(
            ultratex_rev,
            "flux2/lora/dit_lora.safetensors",
            "flux2/lora/dit_lora.safetensors",
            "3b1915177a81bc2ab43f501355bf39113df0128e6cbc6fedf8b8621d5e06a01c",
            478_172_752
        ),
        pinned!(
            ultratex_rev,
            "flux2_mr/lora/dit_lora.safetensors",
            "flux2_mr/lora/dit_lora.safetensors",
            "13e94f5a30a789b1e3e76d8c96cbba5f52fb2f68411e56377f382e145da23fc1",
            478_172_752
        ),
        pinned!(
            ultratex_rev,
            "flux2/decoder.pt",
            "flux2/decoder.pt",
            "981dc4c52481687c6da4e6211617615a2b2bcc33456e1953ee6c5478aa00025b",
            99_261_764
        ),
        WeightFile {
            name: "flux2-klein-base-9b/LICENSE.md",
            url: "https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/resolve/8e4154e4c94c6eb08644d0761d404e1c28d325c2/LICENSE.md",
            sha256: "468d9f4332c0c895e9132c035982a40a12750092603a2e910913cb49aa887d3b",
            size: 18_158,
        },
        pinned!(
            klein9_rev,
            "flux-2-klein-base-9b-Q8_0.gguf",
            "flux-2-klein-base-9b-Q8_0.gguf",
            "f8df4fbcbbf2e38ced1f23b85c61da652d641191fa7944c3e42aa9ce1bfb3aa8",
            9_978_284_192
        ),
        pinned!(qwen3_8b_rev, "LICENSE", "qwen3-8b/LICENSE", "5de36594c10839788a8c589443a8ef9d8b8d17c65a1b5807206ae037fc36c6bd", 11_544),
        pinned!(
            qwen3_8b_rev,
            "Qwen3-8B-Q8_0.gguf",
            "Qwen3-8B-Q8_0.gguf",
            "408b955510e196121c1c375201744783b5c9a43c7956d73fc78df54c66e883d6",
            8_709_518_112
        ),
    ],
};

macro_rules! lato2_rev {
    () => {
        "https://huggingface.co/0x4c48/LATO.2/resolve/c6d7893da011f279325d81d63ac30820f6706f80/"
    };
}
macro_rules! dinov2_reg_rev {
    () => {
        "https://huggingface.co/facebook/dinov2-with-registers-large/resolve/e4c89a4e05589de9b3e188688a303d0f3c04d0f3/"
    };
}

/// LATO.2 (game-ready meshes, docs/game-ready.md#triangles-with-lato2) and DINOv2-L/14 with registers, its image encoder.
/// (4.79 GB; `vdf_encoder.pt` is training-only and left out). The PyTorch pickles are
/// read by `torch_pt` (never executed) and converted to one GGUF for the lato2 engine.
pub const LATO2: WeightSet = WeightSet {
    id: "lato2",
    label: "LATO.2 + DINOv2-L/14 with registers (Game-ready: triangle meshes)",
    dir: "lato2",
    licence: "LATO.2 code and weights: MIT. DINOv2 with registers: Apache-2.0.",
    optional: true,
    files: &[
        pinned!(lato2_rev, "README.md", "README.md", "1fdc86bb7a9594c9375831c815cb3ef2309a3f50eeb80ff97e65a2bc88ae108f", 2_993),
        pinned!(lato2_rev, "vflow.pt", "vflow.pt", "adc940082cdd771429e45a1f743e122b4476738bd0112c3eb45878867ad2ec72", 649_170_618),
        pinned!(lato2_rev, "vvae.pt", "vvae.pt", "b1192e3e6301dee5ee3dac37d411f82141ee1a8764707f0ea5b7746052342d44", 1_261_420_852),
        pinned!(
            lato2_rev,
            "offset_head.pt",
            "offset_head.pt",
            "b9ab60321ffa1026813b4cb79eba7a9d224ccd77e01e6b2c84fd29cad301c9df",
            4_229_424
        ),
        pinned!(lato2_rev, "tflow.pt", "tflow.pt", "96cf89e1aeec4576fe61a99dac2db740a9095ba178cb0678c58433e5b2f31520", 882_844_579),
        pinned!(lato2_rev, "tvae.pt", "tvae.pt", "b109bcf2bc42abea89a3563e3fefa9509f9cd523501d5c62d78108380a3db17c", 713_397_214),
        pinned!(
            lato2_rev,
            "voxel_encoder.pt",
            "voxel_encoder.pt",
            "c304e36651f2a8c63d5b30d0716a4a8ab4ef505fe39311d060e04e5ab253d4ce",
            61_373_424
        ),
        pinned!(
            dinov2_reg_rev,
            "config.json",
            "dinov2-reg-large/config.json",
            "03eee42f646659a9480f8911a81fdd81efeedd7ff39083c8e36398068daf72f5",
            1_003
        ),
        pinned!(
            dinov2_reg_rev,
            "model.safetensors",
            "dinov2-reg-large/model.safetensors",
            "edccedab2c4e164e80833096de89a32a6e8d7365870499a066a61dbc8894b42b",
            1_217_539_376
        ),
    ],
};

macro_rules! unimate_rev {
    () => {
        "https://huggingface.co/Linzhan/UniMate/resolve/174fc755ec248d0c98f27759b7a95648e7f05905/"
    };
}
macro_rules! flan_t5_rev {
    () => {
        "https://huggingface.co/google/flan-t5-base/resolve/7bcac572ce56db69c1ea7c8af255c5d7c9672fc2/"
    };
}

/// The licence text shown before a UniMate download and kept in the provenance of each move made with it. The
/// restriction is on the model files, not on the moves (the person's reading, docs/rig-and-moves.md#any-shape).
pub const UNIMATE_LICENCE: &str = "UniMate weights: CC BY-NC 4.0 (the model files: don't redistribute them or offer them \
    as a commercial service; the moves you make are yours). Upstream notes unclear provenance for some animal training \
    data (Truebones). Code: MIT. flan-t5-base text encoder: Apache-2.0.";

/// UniMate v3 (moves for any skeleton, docs/rig-and-moves.md#any-shape) and flan-t5-base, its text encoder.
/// The PyTorch checkpoint is read by `torch_pt` (never executed); its EMA weights and the T5 encoder
/// are converted to GGUF for the unimate engine on install.
pub const UNIMATE: WeightSet = WeightSet {
    id: "unimate",
    label: "UniMate v3 + flan-t5-base (new moves for any skeleton)",
    dir: "unimate",
    licence: UNIMATE_LICENCE,
    optional: true,
    files: &[
        pinned!(unimate_rev, "LICENSE", "LICENSE", "40e6800e2b27ed556a89a342e6570cce73fcfd8463aa16d45e113bc20a2e987e", 19_994),
        pinned!(unimate_rev, "README.md", "README.md", "783ef607d465a9437e772bf2af262fca9ceb40dafc0f25e39be9e12a79ef8fed", 9_002),
        pinned!(
            unimate_rev,
            "unimate_uniml3d_f60_v3/config.json",
            "unimate_uniml3d_f60_v3/config.json",
            "1ffbd379d3667de7d701ed6f3418f1c9d1a66f35d2653776255008c07c051aaa",
            3_530
        ),
        pinned!(
            unimate_rev,
            "unimate_uniml3d_f60_v3/dataset_stats.npy",
            "unimate_uniml3d_f60_v3/dataset_stats.npy",
            "0ff2b9ef3ea9a15b024ab0670e55f659478251501e5596f9011d5bca4cf67773",
            950
        ),
        pinned!(
            unimate_rev,
            "unimate_uniml3d_f60_v3/checkpoints/checkpoint_step_150000.pt",
            "unimate_uniml3d_f60_v3/checkpoints/checkpoint_step_150000.pt",
            "f991ddd87262c251f4681d18297a6163ab4f139daa28c86d5ef0a66771df7bc6",
            1_185_836_040
        ),
        pinned!(
            flan_t5_rev,
            "config.json",
            "flan-t5-base/config.json",
            "7c1853dbfa0e4aac093eb109a358b6ab25fe86b7c15185a91322f0ed26f0f940",
            1_404
        ),
        pinned!(
            flan_t5_rev,
            "model.safetensors",
            "flan-t5-base/model.safetensors",
            "1dfb70afdcedceb9f9fae2f9b68e004ad934361fb35b9b2bd50b45ea90790fc8",
            990_345_061
        ),
        pinned!(
            flan_t5_rev,
            "spiece.model",
            "flan-t5-base/spiece.model",
            "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86",
            791_656
        ),
        pinned!(
            flan_t5_rev,
            "tokenizer.json",
            "flan-t5-base/tokenizer.json",
            "fe2ebbbbde2985be723e0ce18217853e4020c5e9d35bd07be2c27ab9d3ead57a",
            2_424_064
        ),
    ],
};

/// UniMate's Mixamo-only model (22-joint humanoids), for the humanoid comparison with Kimodo (docs/rig-and-moves.md#which-one-for-humans).
/// Shares its text encoder with [`UNIMATE`].
pub const UNIMATE_MIXAMO: WeightSet = WeightSet {
    id: "unimate-mixamo",
    label: "UniMate Mixamo model (humanoids only; for comparing with Kimodo)",
    dir: "unimate",
    licence: UNIMATE_LICENCE,
    optional: true,
    files: &[
        pinned!(
            unimate_rev,
            "unimate_mixamo_f60_v2/config.json",
            "unimate_mixamo_f60_v2/config.json",
            "8cf007b37b9a841b60b1eb9adaa0ab28d52b2a17c36a58c9db9faef1ce0a7ea9",
            3_168
        ),
        pinned!(
            unimate_rev,
            "unimate_mixamo_f60_v2/dataset_stats.npy",
            "unimate_mixamo_f60_v2/dataset_stats.npy",
            "9a3d946da35da85866d828dacbccc4d587503e103882f18364547a3f3765f675",
            877
        ),
        pinned!(
            unimate_rev,
            "unimate_mixamo_f60_v2/checkpoints/checkpoint_step_120000.pt",
            "unimate_mixamo_f60_v2/checkpoints/checkpoint_step_120000.pt",
            "0b9f0708a850be4a8f160d11872e26158f576d0bb43137114c5b390fe0e620b3",
            765_031_504
        ),
    ],
};

/// Real-ESRGAN x4plus (general), run by sd-cli's upscale mode: enlarges the head crop of a Hero face
/// (docs/props-and-painting.md#hero-face).
pub const REALESRGAN: WeightSet = WeightSet {
    id: "realesrgan-x4plus",
    label: "Real-ESRGAN x4plus (upscaler for Hero face)",
    dir: "realesrgan",
    licence: "BSD-3-Clause (xinntao/Real-ESRGAN).",
    optional: true,
    files: &[WeightFile {
        name: "RealESRGAN_x4plus.pth",
        url: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        sha256: "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
        size: 67_040_989,
    }],
};

/// Kimodo SOMA-RP v1.1 (motion) and its Llama-3-derived text encoder, GGML conversions by LocalAI, for
/// new moves from a sentence (docs/rig-and-moves.md#new-moves-from-a-sentence). SOMA-RP with the
/// Q8_0 encoder.
pub const KIMODO_SOMA: WeightSet = WeightSet {
    id: "kimodo-soma-rp",
    label: "Kimodo SOMA-RP + text encoder (new moves from a sentence)",
    dir: "kimodo",
    licence: "NVIDIA Open Model License (Kimodo SOMA-RP v1.1: commercial use allowed). Text encoder: Meta Llama 3 Community \
              License (\"Built with Meta Llama 3\") and MIT (LLM2Vec adapters).",
    optional: true,
    files: &[
        WeightFile {
            name: "kimodo-soma-rp-v1.1-f32.gguf",
            url: "https://huggingface.co/LocalAI-io/Kimodo-SOMA-RP-v1.1-GGML/resolve/65f8b8ab34ee7524161cc87b20ae4cb4f5d3a12d/models/kimodo-soma-rp-v1.1-f32.gguf",
            sha256: "3bf1229f4c1eff1d28f5196a854113da2df9a11a5e21c60694630903bf948ee4",
            size: 1_133_166_784,
        },
        WeightFile {
            name: "text/Llama-3-Kimodo-Q8_0.gguf",
            url: "https://huggingface.co/LocalAI-io/Llama-3-Kimodo-GGML/resolve/f583f3ee2b093f6d9ec524463b4152622abf11a6/Llama-3-Kimodo-Q8_0.gguf",
            sha256: "b26d0e74b115b33a7f2df5aca04426548365e99217cd590986f8abc4172e4c5c",
            size: 8_142_058_752,
        },
        WeightFile {
            name: "text/tokenizer.gguf",
            url: "https://huggingface.co/LocalAI-io/Llama-3-Kimodo-GGML/resolve/f583f3ee2b093f6d9ec524463b4152622abf11a6/tokenizer.gguf",
            sha256: "81614aca62a98846c02b72cc2e5378e5bdce8b4d507b88f96eb1faa90dae607e",
            size: 7_295_054,
        },
    ],
};

/// Qwen-Image 2.1 for pictures and picture edits (docs/images-for-3d.md#the-picture-models): Comfy-Org's int8 convrot diffusion
/// model and VAE, and Qwen's own GGUFs of Qwen3-VL 8B. Fine-tunes and other files of the person's own are model sets
/// (docs/setup-and-models.md#model-sets).
pub const QWEN_IMAGE_21: WeightSet = WeightSet {
    id: "qwen-image-2.1",
    label: "Qwen-Image 2.1 + Qwen3-VL 8B (pictures, and edits: back, sides, front, brush)",
    dir: "qwen-image-2.1",
    licence: QWEN_IMAGE_21_LICENCE,
    // Without it, pictures and edits are drawn with FLUX.2 klein.
    optional: true,
    files: &[
        WeightFile {
            name: qwen_image::DIFFUSION,
            url: "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/aacf31a6d48e707f352ecba714cee0680da3479b/diffusion_models/qwen_image_2.1_int8_convrot.safetensors",
            sha256: "cb74113cb03faecd79611b01fd7fd642f0aa60d6f0b95086abee214d75eaa57d",
            size: 7_256_783_064,
        },
        WeightFile {
            name: qwen_image::VAE,
            url: "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/aacf31a6d48e707f352ecba714cee0680da3479b/vae/qwen_image_2.1_vae_bf16.safetensors",
            sha256: "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9",
            size: 675_509_688,
        },
        WeightFile {
            name: qwen_image::TEXT_ENCODER,
            url: "https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/f982a07559d4a2f6c8744d840bf6fccab30eea96/Qwen3VL-8B-Instruct-Q4_K_M.gguf",
            sha256: "67d1659bfe71b89d50b45a4ad1a9e5b997e5bb16ce5da66a6a6167abd569e9e2",
            size: 5_027_784_800,
        },
        WeightFile {
            name: qwen_image::VISION,
            url: "https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/f982a07559d4a2f6c8744d840bf6fccab30eea96/mmproj-Qwen3VL-8B-Instruct-F16.gguf",
            sha256: "ca524100ebf825c9a870db1c580d03879e0da0ab2541697e2458e64891cf9d38",
            size: 1_159_029_824,
        },
    ],
};

/// Qwen-Image 2.1 **Turbo** (8 steps, guidance 1): the Image studio's Fast (docs/image-studio.md).
/// Comfy-Org's int8 convrot file, the format of their base model.
pub const QWEN_TURBO: WeightSet = WeightSet {
    id: "qwen-image-2.1-turbo",
    label: "Qwen-Image 2.1 Turbo (Image studio: Fast, 8 steps)",
    dir: "qwen-image-2.1-turbo",
    licence: QWEN_IMAGE_21_LICENCE,
    optional: true,
    files: &[WeightFile {
        name: "qwen_image_2.1_turbo_int8_convrot.safetensors",
        url: "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/aacf31a6d48e707f352ecba714cee0680da3479b/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors",
        sha256: "8144a0182964aa8403ad6dbc011db837304167d235161b9aabaa8532e967314c",
        size: 7_256_787_829,
    }],
};

/// TAEQI2.1, the tiny autoencoder for Qwen-Image 2.1: sharp live previews (docs/image-studio.md). The final decode stays the
/// full VAE (`--taesd-preview-only`).
pub const TAEQI: WeightSet = WeightSet {
    id: "taeqi2.1",
    label: "TAEQI2.1 (Image studio: sharp live previews)",
    dir: "taeqi2.1",
    licence: "MIT (madebyollin/taeqi2_1).",
    optional: true,
    files: &[WeightFile {
        name: "taeqi2_1.safetensors",
        url: "https://huggingface.co/madebyollin/taeqi2_1/resolve/5d62f11fee0068b4df7bd699ddab685e32174010/taeqi2_1.safetensors",
        sha256: "6578b31cc5e336233a2c842eba61b56425bbcac97c7088705f7c7db93291887e",
        size: 30_591_264,
    }],
};

macro_rules! ace_music_rev {
    () => {
        "https://huggingface.co/audio-cpp/ACE-Music-V1-Flash-GGUF/resolve/64e7b49ec800af688b0c7d7670d9274eb51fd8ec/"
    };
}

/// ACE Music V1 Flash, the Music studio's model (docs/music-studio.md#the-licence-of-ace-music-v1-flash), as audio.cpp's Q8_0 package.
/// The revision goes with [`AUDIOCPP`]: later ones hold the same tensors, but a model spec with option names of later
/// audio.cpp versions.
pub const ACE_MUSIC: WeightSet = WeightSet {
    id: "ace-music-v1-flash",
    label: "ACE Music V1 Flash (Music studio; music by ACE Music, acemusic.ai)",
    dir: "ace-music-v1-flash",
    licence: "ACE Music v1 Flash Community License (the weights): commercial use allowed up to USD 500,000 yearly revenue; not to \
              imitate real singers without consent or to train other AI models. It claims no rights in the music made.",
    optional: true,
    files: &[
        pinned!(
            ace_music_rev,
            "ace-music-v1-flash-q8_0.gguf",
            "ace-music-v1-flash-q8_0.gguf",
            "ba4214d5165a7868c36971936d96da79d521d120c6bbadaa79bf7952400ea485",
            6_772_986_560
        ),
        pinned!(ace_music_rev, "LICENSE", "LICENSE", "a1a67b8bb86ac2b13a203a5029acf119c79b72f6e7c8715d848d5fe1316a4f16", 14_145),
        pinned!(ace_music_rev, "NOTICE", "NOTICE", "705f1579e9b0456149d9e16fc0659cd87ee2831b1966b1efd873e903714ae74c", 686),
    ],
};

/// BS-RoFormer-SW six-stem (Music studio: Separate, docs/music-studio.md#separate), as audio.cpp's Q8_0 GGUF package.
/// Separates audio into vocals, drums, bass, guitar, piano and other in one pass on Vulkan.
pub const BS_ROFORMER_SW: WeightSet = WeightSet {
    id: "bs-roformer-sw",
    label: "BS-RoFormer-SW six-stem (Music studio: Separate)",
    dir: "bs-roformer-sw",
    licence: "Upstream weights licence is not stated (community BS-RoFormer-SW six-stem checkpoint, GGUF by audio.cpp). \
              Check rights before commercial use; separated stems carry the source audio's rights.",
    optional: true,
    files: &[WeightFile {
        name: "bs-roformer-sw-q8_0.gguf",
        url: "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/0dc9c9307387635eb7731ae879671026c6994824/BS-RoFormer-SW-GGUF/bs-roformer-sw-q8_0.gguf",
        sha256: "eaaa4319db0d486f228beb277849055f02fac20c51338b411d9f2aca97618c1c",
        size: 188_281_088,
    }],
};

/// SoulX-Singer SVC (Music studio: Voice conversion, docs/music-studio.md#voice-conversion), as audio.cpp's Q8_0 GGUF
/// package. Self-contained: embeds Whisper-base content encoder, RMVPE pitch extractor, DiT flow model and Vocos vocoder.
pub const SOULX_SINGER_SVC: WeightSet = WeightSet {
    id: "soulx-singer-svc",
    label: "SoulX-Singer SVC (Music studio: Voice conversion)",
    dir: "soulx-singer-svc",
    licence: "Apache-2.0 (SoulX-Singer code and weights; GGUF by audio.cpp). Bundles Whisper-base (MIT) and RMVPE (MIT); \
              commercial use allowed.",
    optional: true,
    files: &[WeightFile {
        name: "soulx-singer-svc-q8_0.gguf",
        url: "https://huggingface.co/audio-cpp/SoulX-Singer-GGUF/resolve/ded36295f789661e590e4bf6ad49a25470cf830d/SoulX-Singer-SVC-GGUF/soulx-singer-svc-q8_0.gguf",
        sha256: "1ed47055d338ddaadd7951fd8e19057fb9c367725c91e21b1b3761515db39bbb",
        size: 1_593_903_776,
    }],
};

/// Qwen3-TTS 12Hz 1.7B VoiceDesign (Music studio: Voice designer, docs/music-studio.md#voice-designer), as audio.cpp's
/// Q8_0 GGUF package. Creates custom voice samples from natural-language descriptions in 10 languages.
pub const QWEN3_TTS_VOICEDESIGN: WeightSet = WeightSet {
    id: "qwen3-tts-voicedesign",
    label: "Qwen3-TTS 1.7B VoiceDesign (Music studio: Voice designer)",
    dir: "qwen3-tts-voicedesign",
    licence: "Apache-2.0 (Qwen / Alibaba Group; GGUF by audio.cpp). Commercial use allowed.",
    optional: true,
    files: &[WeightFile {
        name: "qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf",
        url: "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/0dc9c9307387635eb7731ae879671026c6994824/Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf",
        sha256: "b86e03d1d2077bbaed157ab7a7fc646c3e309e69afa52c5e1c86b622b4715057",
        size: 2_817_000_064,
    }],
};

/// What describes music (docs/prompt-helper.md#describe-a-song): the prompt helper hears speech only. Needs [`LLAMA_MUSIC`].
pub const MUSIC_CAPTIONER: WeightSet = WeightSet {
    id: "acestep-captioner",
    label: "ACE-Step Captioner (Music studio: Describe a song)",
    dir: "acestep-captioner",
    licence: "MIT (the ACE-Step team; GGUF by dernet).",
    optional: true,
    files: &[
        WeightFile {
            name: "acestep-captioner-Q4_K_M.gguf",
            url: "https://huggingface.co/dernet/acestep-captioner-GGUF/resolve/732354f20c9dd5fa1c037d0e301e8bf837c1cf8e/acestep-captioner-Q4_K_M.gguf",
            sha256: "1c6fb97c2599dc259af70bbfc89a65da24360ba55d7b982366ca32f7e2ae8786",
            size: 4_683_072_224,
        },
        WeightFile {
            name: "acestep-captioner-mmproj-Q8_0.gguf",
            url: "https://huggingface.co/dernet/acestep-captioner-GGUF/resolve/732354f20c9dd5fa1c037d0e301e8bf837c1cf8e/acestep-captioner-mmproj-Q8_0.gguf",
            sha256: "77f15ee6e123a85deb2e853ef08d791613e2350c3cd24e033e99e6bad027a8b8",
            size: 1_546_983_040,
        },
    ],
};

/// The prompt helper (docs/prompt-helper.md): Gemma 4 12B with its refusals removed (Heretic), run by llama.cpp. It writes the
/// Image studio's descriptions and edits (with Qwen's rewriter instructions, so its answers keep their JSON form),
/// describes pictures, and writes the Music studio's descriptions and lyrics.
pub const HELPER: WeightSet = WeightSet {
    id: "gemma-4-12b-heretic",
    label: "Gemma 4 12B Heretic (prompt helper: Improve wording, Describe a picture, music words and lyrics)",
    dir: "gemma-4-12b-heretic",
    licence: "Apache-2.0 (Google's Gemma 4 12B; the Heretic card tags `license: gemma`). Refusals removed by \
              igorls with Heretic. Qwen's two instruction files: Qwen Research License. The words it writes are yours.",
    optional: true,
    files: &[
        WeightFile {
            name: "gemma-4-12B-it-heretic-Q4_K_M.gguf",
            url: "https://huggingface.co/igorls/gemma-4-12B-it-heretic-GGUF/resolve/f307c17c8c1a5095bfdb6cb94f18cb6f2c9f122c/gemma-4-12B-it-heretic-Q4_K_M.gguf",
            sha256: "4fd210357e88971a5d836f07974193f56c0d79114ca08b93ea986ca2c23cab5f",
            size: 7_381_381_760,
        },
        WeightFile {
            name: "mmproj-gemma-4-12B-it-BF16.gguf",
            url: "https://huggingface.co/ggml-org/gemma-4-12B-it-GGUF/resolve/501d13dba70e3c02b1b12c78fd9e6b08ad413960/mmproj-gemma-4-12B-it-BF16.gguf",
            sha256: "b9d4500e269ea3ad8a83b1fc55f553ed8c6b9ed35309b86c2fe9c4d8b47f9440",
            size: 175_115_648,
        },
        WeightFile {
            name: "t2i/system_prompt.txt",
            url: "https://huggingface.co/Qwen/Qwen-Image-2.1-PE-T2I/resolve/f3ed7985c788ad75b3ab7223e0c4c51e2a43545b/system_prompt.txt",
            sha256: "a77c9a06c59b120741141d9514b95682bb8761d02bec49ca61def7b2b3d9fb99",
            size: 10_045,
        },
        WeightFile {
            name: "i2i/system_prompt.txt",
            url: "https://huggingface.co/Qwen/Qwen-Image-2.1-PE-I2I/resolve/72927bc08afc99b7888ceb7d7d51a12db3700bbd/system_prompt.txt",
            sha256: "e378fea686a1431581ba4c654d332ae96adad633f144ae738ec8ce9c4fd66439",
            size: 18_344,
        },
    ],
};

/// MiniMax H3's licence, shown in Setup (docs/video-studio.md#before-you-use-it-the-licence).
pub const MINIMAX_H3_LICENCE: &str = "MiniMax H3 Community License (the model, its derivatives such as the Turbo LoRA, \
    and the community latent upscaler's base): granted outside the EU, UK, US and South Korea; there, only with a \
    licence from MiniMax. Commercial use allowed (ask MiniMax above USD 20 M yearly revenue). \
    MiniMax claims no rights in the videos; label them as machine-made where you post them publicly, and don't use \
    them to train other models. The text encoder is Qwen3-VL-32B, Apache-2.0.";

macro_rules! h3_gguf {
    () => {
        "https://huggingface.co/leejet/MiniMax-H3-GGUF/resolve/eee1dd2f05b755b28bd1b785925cbfeebfcba9d9/"
    };
}
macro_rules! h3_comfy {
    () => {
        "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a/"
    };
}

/// MiniMax H3 for the Video studio (docs/video-studio.md): the pruned FL2VA transformer (text, a start and/or end
/// picture → video with stereo sound) and the 32B text encoder as leejet's GGUFs for stable-diffusion.cpp, the
/// video and sound VAEs from Comfy-Org, and MiniMax's licence text.
pub const MINIMAX_H3: WeightSet = WeightSet {
    id: "minimax-h3",
    label: "MiniMax H3 (Video studio: video with sound from words and pictures)",
    dir: "minimax-h3",
    licence: MINIMAX_H3_LICENCE,
    optional: true,
    files: &[
        pinned!(
            h3_gguf,
            "minimax_h3_fl2va_pruned-Q4_K_M.gguf",
            "minimax_h3_fl2va_pruned-Q4_K_M.gguf",
            "dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10",
            11_420_663_904
        ),
        pinned!(
            h3_gguf,
            "qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
            "qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
            "11e6efe70a57ce7f4838c47bdbd1a1c4b8ce10e2b7747f1b065990b70f4b05fc",
            18_218_065_024
        ),
        pinned!(
            h3_comfy,
            "vae/minimax_h3_video_vae_fp16.safetensors",
            "minimax_h3_video_vae_fp16.safetensors",
            "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522",
            5_207_808_496
        ),
        pinned!(
            h3_comfy,
            "vae/minimax_h3_audio_vae_fp32.safetensors",
            "minimax_h3_audio_vae_fp32.safetensors",
            "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48",
            605_254_808
        ),
        WeightFile {
            name: "LICENSE",
            url: "https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE",
            sha256: "59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44",
            size: 17_604,
        },
    ],
};

/// The Video studio's References (Ref2VA): up to 9 pictures, 3 clips and 3 sound clips steer a new video.
pub const MINIMAX_H3_REF: WeightSet = WeightSet {
    id: "minimax-h3-ref2va",
    label: "MiniMax H3 Ref2VA (Video studio: References)",
    dir: "minimax-h3",
    licence: MINIMAX_H3_LICENCE,
    optional: true,
    files: &[pinned!(
        h3_gguf,
        "minimax_h3_ref2va_pruned-Q4_K_M.gguf",
        "minimax_h3_ref2va_pruned-Q4_K_M.gguf",
        "9ca1aef9f4609a56c2c751484013e1b20fe352f892122e5ab0a428fb95a7956e",
        11_420_663_904
    )],
};

/// lightx2v's 8-step Turbo LoRA v1.2 for the FL2VA transformer (ComfyUI key names, which sd.cpp reads): the Video
/// studio's Fast until HyperFlow (docs/video-studio.md#fast-is-hyperflow-h3-flash); now Fast in Finish › Upscale by a factor, which stays
/// on full H3.
pub const MINIMAX_H3_TURBO: WeightSet = WeightSet {
    id: "minimax-h3-turbo",
    label: "MiniMax H3 Turbo LoRA (Video studio: Fast in Upscale, 8 steps)",
    dir: "minimax-h3",
    licence: MINIMAX_H3_LICENCE,
    optional: true,
    files: &[WeightFile {
        name: "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors",
        url: "https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e/minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors",
        sha256: "2d8e2235c2f24c44507ab762f7b48e6f80dcd6cca3d304b9eb80212be2d93fd2",
        size: 2_115_772_012,
    }],
};

/// The same people's Turbo LoRA made for the Ref2VA transformer: Fast in References and Edit until HyperFlow
/// (docs/video-studio.md#fast-is-hyperflow-h3-flash);
/// a set can still take it as its own Fast LoRA. The FL2VA one there draws a dot grid where an edit invents a
/// large fine texture (docs/video-studio.md#edit).
pub const MINIMAX_H3_REF2V_TURBO: WeightSet = WeightSet {
    id: "minimax-h3-ref2v-turbo",
    label: "MiniMax H3 Ref2V Turbo LoRA (Video studio: a set's own Fast in References and Edit)",
    dir: "minimax-h3",
    licence: MINIMAX_H3_LICENCE,
    optional: true,
    files: &[WeightFile {
        name: "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
        url: "https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
        sha256: "e56863a7524e0300729cbb7b64cc8b548d90698c1abbf7d83898b0122fbe1e81",
        size: 1_956_193_000,
    }],
};

macro_rules! hyperflow_rev {
    () => {
        "https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash/resolve/6834923e1a9ca4d15a2349a622b6677bea1404cb/"
    };
}

/// The Video studio's Fast (docs/video-studio.md#fast-is-hyperflow-h3-flash):
/// Video Rebirth's HyperFlow H3 Flash, a compressed few-step MiniMax H3 (blocks dropped, linears factored to low rank, two-time
/// conditioning), FL2VA and Ref2VA as GGUF Q4_K_M; sd.cpp runs them natively (#2299). 6 steps, cfg 1, its own sigmas
/// (`model_sets::HYPERFLOW_6`). LoRAs made for full H3 don't fit its factored layers; LoRAs made for HyperFlow do.
pub const HYPERFLOW_H3: WeightSet = WeightSet {
    id: "hyperflow-h3-flash",
    label: "HyperFlow H3 Flash (Video studio: Fast, 6 steps)",
    dir: "hyperflow-h3-flash",
    licence: "MiniMax H3 Community License: HyperFlow H3 Flash is a Model Derivative of MiniMax H3 by Video Rebirth \
        (see its NOTICE), under the same licence; not an official MiniMax product. Powered by MiniMax H3.",
    optional: true,
    files: &[
        pinned!(
            hyperflow_rev,
            "fl2va_gguf/minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf",
            "minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf",
            "ee251661dffdebfa4a8c2555d2967b642f0efe9f2e350830a6e5c691935e23c3",
            9_053_456_480
        ),
        pinned!(
            hyperflow_rev,
            "ref2va_gguf/minimax_h3_ref2va_hyperflow_flash_14b-Q4_K_M.gguf",
            "minimax_h3_ref2va_hyperflow_flash_14b-Q4_K_M.gguf",
            "a6b3018230cfcc35c552d7c2b2c5533fe37067f03f413ce7f9ddf7fcdea6ec2d",
            9_220_352_512
        ),
        pinned!(hyperflow_rev, "LICENSE", "LICENSE", "59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44", 17_604),
        pinned!(hyperflow_rev, "NOTICE", "NOTICE", "bdcf9c5a7197e288823154078d9e8361c957ee03cf4fc31272275c0091fd239a", 1_593),
    ],
};

/// The Video studio's Upscale: the community 3D-conv latent upscaler (1.2–2×) for a second sampling pass.
pub const MINIMAX_H3_UPSCALER: WeightSet = WeightSet {
    id: "minimax-h3-upscaler",
    label: "MiniMax H3 latent upscaler (Video studio: Upscale)",
    dir: "minimax-h3/upscalers",
    licence: "Apache-2.0 (LBH-123-AI's 3D-conv latent upscaler); it runs with MiniMax H3, under H3's licence.",
    optional: true,
    files: &[WeightFile {
        name: "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
        url: "https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/ac1ced10fad08fc720546129b2470cbc1d9979dc/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
        sha256: "4f57821f5837f32f7142b67d815606dbd7550f194e5c769f7d6c3f83b146a5e6",
        size: 690_592_992,
    }],
};

macro_rules! regen2k_rev {
    () => {
        "https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K/resolve/50c09cf1df5f9262b9279868c1c666bd5fe3476b/lora/"
    };
}

/// Open-H3-Regenerate-2K (NVIDIA's Sana team, docs/video-studio.md#redrawing-in-1080p-and-1440p): one LoRA, three merged exactly (the
/// Open-H3 refiner r384, lightx2v Turbo v1.2 4-step r128, LMS Sharp v1.0 r64), for a 3-step pass that redraws a 768p take at
/// 2560×1440 after the latent upscaler. Its own folder, so Fast never stacks the Turbo LoRA on it. FP32 as published
/// (rank 576 on 312 linears, Diffusers names); the two JSON files say how it was merged and which ranks are which.
pub const MINIMAX_H3_REGEN2K: WeightSet = WeightSet {
    id: "minimax-h3-regen2k",
    label: "Open-H3-Regenerate-2K LoRA (Video studio: Upscale to 1080p or 1440p)",
    dir: "minimax-h3/regenerate-2k",
    licence: "MiniMax H3 Community License (the refiner LoRA, merged with lightx2v Turbo and LMS Sharp under their own).",
    optional: true,
    files: &[
        pinned!(
            regen2k_rev,
            "open_h3_regenerate_2k_lora.safetensors",
            "open_h3_regenerate_2k_lora.safetensors",
            "8e36a0912ab72f7f3b00f41e3c7c97c7dfdec21e66c88ab22f08b9b0c681bb04",
            12_452_449_080
        ),
        pinned!(
            regen2k_rev,
            "lora_config.json",
            "lora_config.json",
            "8c0b54b67cfa8be88814fabdebd1ec04d7cf72239d0b7ddd9756fe62e8cbd878",
            2_107
        ),
        pinned!(
            regen2k_rev,
            "module_ranks.json",
            "module_ranks.json",
            "ba7a65602a8c566c1e2d5248cec84a0690a45efd8d3319970cb99481475ebe6f",
            39_414
        ),
    ],
};

macro_rules! relayvsr_rev {
    () => {
        "https://huggingface.co/Comfy-Org/RelayVSR/resolve/202c35eb0a5bb64b7017d5a09ea9acea87b7a081/"
    };
}

/// RelayVSR ×2 (docs/video-studio.md#quick-upscale): the Video studio's Quick upscale, one sampling step on every 15th frame and a small
/// decoder for the frames between. Needs no MiniMax H3.
pub const RELAYVSR: WeightSet = WeightSet {
    id: "relayvsr",
    label: "RelayVSR ×2 (Video studio: Quick upscale)",
    dir: "relayvsr",
    licence: "Apache-2.0 (RelayVSR; Comfy-Org's files).",
    optional: true,
    files: &[
        pinned!(
            relayvsr_rev,
            "diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors",
            "relayvsr_x2_lightx2v_int8_convrot.safetensors",
            "240e75e0c17cf2845d559b25254a230ff7458f81449d7a8c5e7e3fb8275c7b3c",
            5_163_295_248
        ),
        pinned!(
            relayvsr_rev,
            "vae/relayvsr_flash_vae_x2_fp32.safetensors",
            "relayvsr_flash_vae_x2_fp32.safetensors",
            "b5bb0339acb5b52545911ea29a51b4c5b805776a779222b5a14591571f42e21c",
            127_759_464
        ),
    ],
};

/// MiniMax H3's files by role (inside [`MINIMAX_H3`]'s folder).
pub mod h3 {
    pub const FL2VA: &str = "minimax_h3_fl2va_pruned-Q4_K_M.gguf";
    pub const REF2VA: &str = "minimax_h3_ref2va_pruned-Q4_K_M.gguf";
    pub const ENCODER: &str = "qwen3vl_32b_minimax_h3-Q4_K_M.gguf";
    pub const VAE: &str = "minimax_h3_video_vae_fp16.safetensors";
    pub const AUDIO_VAE: &str = "minimax_h3_audio_vae_fp32.safetensors";
    pub const TURBO: &str = "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors";
    /// HyperFlow H3 Flash, the Fast transformers (docs/video-studio.md#fast-is-hyperflow-h3-flash).
    pub const FLASH_FL2VA: &str = "minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf";
    pub const FLASH_REF2VA: &str = "minimax_h3_ref2va_hyperflow_flash_14b-Q4_K_M.gguf";
    /// The learned latent upscaler's folder (`--hires-upscalers-dir`) and file.
    pub const UPSCALER_DIR: &str = "upscalers";
    pub const UPSCALER: &str = "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors";
}

/// The helper's files by role.
pub mod helper {
    pub const MODEL: &str = "gemma-4-12B-it-heretic-Q4_K_M.gguf";
    pub const MMPROJ: &str = "mmproj-gemma-4-12B-it-BF16.gguf";
    pub const T2I_SYSTEM: &str = "t2i/system_prompt.txt";
    pub const I2I_SYSTEM: &str = "i2i/system_prompt.txt";
}

/// Qwen-Image 2.1's files by role (inside [`QWEN_IMAGE_21`]'s folder).
pub mod qwen_image {
    pub const DIFFUSION: &str = "qwen_image_2.1_int8_convrot.safetensors";
    pub const VAE: &str = "qwen_image_2.1_vae_bf16.safetensors";
    pub const TEXT_ENCODER: &str = "Qwen3VL-8B-Instruct-Q4_K_M.gguf";
    pub const VISION: &str = "mmproj-Qwen3VL-8B-Instruct-F16.gguf";
}

pub const QWEN_IMAGE_21_LICENCE: &str = "Qwen Research License on the weights (research and non-commercial use of the \
    model files; don't redistribute them or offer them as a service). The pictures it draws or edits are yours to use. \
    Qwen3-VL: Apache-2.0.";

/// The four files Qwen-Image 2.1 edits need, as sd.cpp takes them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QwenImageFiles {
    /// The diffusion model (`.safetensors`, e.g. int8 convrot, or `.gguf`).
    pub diffusion: PathBuf,
    pub vae: PathBuf,
    /// Qwen3-VL 8B Instruct, the text encoder (`--llm`).
    pub llm: PathBuf,
    /// Its vision projector (`--llm_vision`): needed to read the reference picture.
    pub vision: PathBuf,
}

/// A file's name in lower case without `-`, `_`, `.` and spaces, as the finders compare it.
fn plain_name(p: &Path) -> String {
    p.file_name().unwrap_or_default().to_string_lossy().to_lowercase().replace(['-', '_', '.', ' '], "")
}

/// How many folders deep [`weights_in`] looks.
const DEPTH: usize = 6;

/// The `.safetensors` and `.gguf` files in `folders` and their subfolders (docs/setup-and-models.md#my-models), each once: folder by
/// folder, those nearer the top first, then by name. LoRA folders, hidden ones and those in `skip` are passed over.
pub fn weights_in(folders: &[PathBuf], skip: &[PathBuf]) -> Vec<PathBuf> {
    let real = |p: &Path| p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
    // Every folder is read once, also when a link leads back to it or one folder is inside another.
    let mut seen: std::collections::BTreeSet<PathBuf> = skip.iter().map(|p| real(p)).collect();
    let mut out = Vec::new();
    for top in folders {
        let mut level = vec![top.clone()];
        for _ in 0..=DEPTH {
            let mut below = Vec::new();
            for dir in level {
                if !seen.insert(real(&dir)) {
                    continue;
                }
                let Ok(rd) = std::fs::read_dir(&dir) else { continue };
                let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
                entries.sort();
                for p in entries {
                    let name = p.file_name().unwrap_or_default().to_string_lossy();
                    let weights = matches!(p.extension().and_then(|e| e.to_str()), Some("safetensors" | "gguf"));
                    if p.is_dir() {
                        if !artlab_core::settings::passed_over(&name) {
                            below.push(p);
                        }
                    } else if weights && !name.starts_with('.') && p.is_file() {
                        out.push(p);
                    }
                }
            }
            level = below;
        }
    }
    out
}

/// The folder under the models folder a download is in (several share one, some in a subfolder of it).
pub(crate) fn top(set: &WeightSet) -> &'static str {
    set.dir.split('/').next().unwrap_or(set.dir)
}

impl QwenImageFiles {
    /// What each role is, for "missing" messages, in role order (diffusion, VAE, text encoder, vision projector).
    pub const WHAT: [&'static str; 4] = [
        "the diffusion model (qwen…image…2.1 .safetensors or .gguf)",
        "the VAE (qwen_image_2.1_vae….safetensors)",
        "the text encoder (Qwen3VL-8B-Instruct….gguf)",
        "the vision projector (mmproj-Qwen3VL-8B-Instruct….gguf)",
    ];

    /// Each role's file among `files` (the model folders' weights, [`weights_in`]), by name: `*mmproj*qwen3vl*`,
    /// `*qwen3vl*` (the text encoder), `*vae*qwen*` and the remaining `*qwen*image*` weights. Where a role has several
    /// candidates (the Qwen-Image 1 VAE beside the 2.1 one, a 4B Qwen3-VL beside the 8B), the one named for 2.1 / 8B
    /// wins, then the first.
    pub fn find_roles(files: &[PathBuf]) -> [Option<PathBuf>; 4] {
        let names: Vec<(String, &PathBuf)> = files.iter().map(|p| (plain_name(p), p)).collect();
        // The first candidate passing `want` with the highest rank.
        let pick = |want: &dyn Fn(&str) -> bool, rank: &dyn Fn(&str) -> bool| {
            names.iter().filter(|(n, _)| want(n)).min_by_key(|(n, _)| !rank(n)).map(|(_, p)| (*p).clone())
        };
        let is_8b = |n: &str| n.contains("8b");
        let is_21 = |n: &str| n.contains("21");
        let vision = pick(&|n| n.contains("mmproj") && n.contains("qwen3vl"), &is_8b);
        // MiniMax H3's text encoder is a Qwen3-VL too.
        let llm = pick(&|n| n.contains("qwen3vl") && !n.contains("mmproj") && !n.contains("minimax"), &is_8b);
        let vae = pick(&|n| n.contains("vae") && n.contains("qwen"), &is_21);
        let other = ["vae", "mmproj", "edit", "layered", "turbo", "lora", "controlnet"];
        let diffusion = pick(&|n| n.contains("qwenimage") && !other.iter().any(|w| n.contains(w)), &is_21);
        [diffusion, vae, llm, vision]
    }

    pub fn all(&self) -> [&Path; 4] {
        [&self.diffusion, &self.vae, &self.llm, &self.vision]
    }
}

/// How an engine is configured and compiled.
#[derive(Debug, Clone, Copy)]
pub enum BuildSystem {
    /// Out-of-tree CMake build in `src/build`. The builder adds Ninja, Release, static libraries and `GGML_NATIVE=OFF`.
    CMake { flags: &'static [&'static str], targets: &'static [&'static str] },
    /// In-tree qmake (Qt 5) + make, in `src`.
    Qmake,
    /// In-tree `./configure` + make, in `src`.
    Configure { flags: &'static [&'static str], targets: &'static [&'static str] },
    /// `go build` of these packages, without C: each gives one static program, named after its folder (the top one after
    /// `name`). Modules come at the versions and hashes of the checkout's `go.sum`.
    Go { name: &'static str, packages: &'static [&'static str], flags: &'static [&'static str] },
}

/// An engine that comes with artlab: a program built from a pinned commit by `packaging/build.sh` (docs/engines-and-packaging.md), never
/// on the user's machine. It lies in `<engines>/<dir>/`, next to the artlab binary ([`artlab_core::settings::engines_dir`]).
#[derive(Debug, Clone, Copy)]
pub struct SourceBuild {
    pub id: &'static str,
    pub label: &'static str,
    /// The version Setup and the records name: a release tag, or the short commit.
    pub version: &'static str,
    pub repo: &'static str,
    pub commit: &'static str,
    /// Folder in the engines folder. Run times are kept per folder (docs/studio-ui.md#run-times), so it changes when the engine does.
    pub dir: &'static str,
    pub system: BuildSystem,
    /// Programs, relative to the build folder; in the engine's folder they lie flat.
    pub binaries: &'static [&'static str],
    /// Libraries the program loads by itself at run time, so `ldd` doesn't name them: `<folder>/<file name prefix>`,
    /// relative to the build folder.
    pub plugins: &'static [&'static str],
    pub licence: &'static str,
    /// Fixes applied to the checkout before configuring (`crates/artlab-engines/patches/`).
    pub patches: &'static [Patch],
    /// Our own sources written into the checkout after the patches (`crates/artlab-engines/engines/`).
    pub files: &'static [SourceFile],
    /// The folder of the checkout CMake configures (`""`: its top); a project of ours on top of a library
    /// checkout (unimate on ggml) lives in a subfolder.
    pub cmake_dir: &'static str,
}

/// A file artlab adds to a checkout: `path` relative to it, `contents` embedded at compile time.
#[derive(Debug, Clone, Copy)]
pub struct SourceFile {
    pub path: &'static str,
    pub contents: &'static str,
}

/// A unified diff applied with `git apply` inside `dir` (relative to the checkout; a submodule
/// takes its own patch, since `git apply` at the top refuses paths inside a submodule).
#[derive(Debug, Clone, Copy)]
pub struct Patch {
    pub name: &'static str,
    pub dir: &'static str,
    pub diff: &'static str,
}

/// ggml's Vulkan three-pass softmax for rows over 16,384 gives garbage on RADV; models above
/// 16k high-resolution tokens came out as noise (docs/four-views.md#a-softmax-bug-on-long-inputs).
pub const PIXAL3D_SOFTMAX_PATCH: Patch = Patch {
    name: "pixal3d-ggml-vulkan-softmax.patch",
    dir: "thirdparty/ggml",
    diff: include_str!("../patches/pixal3d-ggml-vulkan-softmax.patch"),
};

/// pixal3d.cpp's single view takes only `--res 1024`, a release rule of the port (its design note
/// D10), not a model limit: it runs the same cascade as `--views`. Lifted for the 3D detail
/// setting (docs/architecture.md "3D quality setting").
pub const PIXAL3D_SV_RES_PATCH: Patch =
    Patch { name: "pixal3d-sv-res.patch", dir: ".", diff: include_str!("../patches/pixal3d-sv-res.patch") };

/// Save a model's shape (`PIXAL3D_SAVE_SHAPE`) and later repaint it from new pictures (`PIXAL3D_LOAD_SHAPE`),
/// for Skins (docs/props-and-painting.md#skins).
pub const PIXAL3D_SHAPE_PATCH: Patch =
    Patch { name: "pixal3d-shape-reuse.patch", dir: ".", diff: include_str!("../patches/pixal3d-shape-reuse.patch") };

/// Flow steps per run (`PIXAL3D_SHAPE_STEPS`, `PIXAL3D_TEXTURE_STEPS`; upstream hard-codes 12), for the Model
/// workspace's Advanced section (docs/model-and-refine.md#pixal3d).
pub const PIXAL3D_FLOW_STEPS_PATCH: Patch =
    Patch { name: "pixal3d-flow-steps.patch", dir: ".", diff: include_str!("../patches/pixal3d-flow-steps.patch") };

/// The raw decode before any clean-up (`PIXAL3D_DUMP_RAW=<file>`: i32 V, F; f32 verts; i32 faces), right after
/// `dual_grid_to_mesh`, for the watertight clean-up (docs/watertight.md#measured). Single view, four views and repaints all pass there.
pub const PIXAL3D_RAW_DUMP_PATCH: Patch =
    Patch { name: "pixal3d-raw-dump.patch", dir: ".", diff: include_str!("../patches/pixal3d-raw-dump.patch") };

impl SourceBuild {
    /// Where the program `name` lies when it comes with artlab.
    pub fn program(&self, engines_dir: &Path, name: &str) -> PathBuf {
        engines_dir.join(self.dir).join(name)
    }
}

/// BEN3 cut-outs in trellis-cli (docs/images-for-3d.md#cut-out): `--bg-removal ben3 --ben3-model FILE`. Our network is
/// `engines/ben3/` (written into the checkout as `ben3/`); the patch adds it to `trellis_core` and the hook next to
/// BiRefNet's.
pub const PIXAL3D_BEN3_PATCH: Patch = Patch { name: "pixal3d-ben3.patch", dir: ".", diff: include_str!("../patches/pixal3d-ben3.patch") };

macro_rules! ben3_files {
    ($($f:literal),*) => { &[$(SourceFile { path: concat!("ben3/", $f), contents: include_str!(concat!("../engines/ben3/", $f)) }),*] };
}

/// pixal3d.cpp at the commit the spike validated, built for Vulkan. The prebuilt v0.10.1 release
/// can't be used: it has no `post-replay`, and without flash attention (required on RADV) its
/// texture stage exceeds Vulkan's 4 GB buffer limit.
pub const PIXAL3D_VK: SourceBuild = SourceBuild {
    id: "pixal3d-vulkan",
    label: "pixal3d.cpp (Vulkan)",
    version: "d1b4926",
    repo: "https://github.com/raven38/pixal3d.cpp.git",
    commit: "d1b4926452f9e09702b891db5f05acc845e153ed",
    dir: "pixal3d-d1b4926-p6",
    system: BuildSystem::CMake { flags: &["-DGGML_VULKAN=ON"], targets: &["trellis-cli", "post-replay"] },
    binaries: &["trellis-cli", "post-replay"],
    licence: "MIT",
    plugins: &[],
    patches: &[
        PIXAL3D_SOFTMAX_PATCH,
        PIXAL3D_SV_RES_PATCH,
        PIXAL3D_SHAPE_PATCH,
        PIXAL3D_FLOW_STEPS_PATCH,
        PIXAL3D_RAW_DUMP_PATCH,
        PIXAL3D_BEN3_PATCH,
    ],
    cmake_dir: "",
    files: ben3_files!("LICENSE-BEN3", "ben3.cpp", "ben3.h"),
};

/// Hi3D (docs/model-and-refine.md#hi3d): our C++/GGML port, a subdirectory `hi3d/` of pixal3d.cpp linking its `trellis_core` (sparse conv,
/// the TRELLIS.2 DiT, model loader, FQMS). `pixal3d-hi3d.patch` adds the hook and the DiT changes Hi3D needs.
/// Bump the `-eN` in `dir` whenever a file of `engines/hi3d/` changes, so installs rebuild.
pub const HI3D_PATCH: Patch = Patch { name: "pixal3d-hi3d.patch", dir: "", diff: include_str!("../patches/pixal3d-hi3d.patch") };

macro_rules! hi3d_files {
    ($($f:literal),*) => { &[$(SourceFile { path: concat!("hi3d/", $f), contents: include_str!(concat!("../engines/hi3d/", $f)) }),*] };
}

pub const HI3D_ENGINE: SourceBuild = SourceBuild {
    id: "hi3d-engine",
    label: "hi3d.cpp (Hi3D v1.0 refine)",
    version: "d1b4926",
    repo: "https://github.com/raven38/pixal3d.cpp.git",
    commit: "d1b4926452f9e09702b891db5f05acc845e153ed",
    dir: "hi3d-d1b4926-e3",
    system: BuildSystem::CMake { flags: &["-DGGML_VULKAN=ON"], targets: &["hi3d-cli"] },
    binaries: &["hi3d-cli"],
    licence: "Apache-2.0 (artlab's port; the ported Hi3D code is under the Hi3D Open License 1.0) on pixal3d.cpp (MIT)",
    plugins: &[],
    patches: &[PIXAL3D_SOFTMAX_PATCH, HI3D_PATCH],
    cmake_dir: "",
    files: hi3d_files!(
        "LICENSE",
        "NOTICE",
        "THIRD_PARTY_LICENSES.md",
        "CMakeLists.txt",
        "flexicubes_tables.h",
        "hi3d_cli.cpp",
        "hi3d_cond.cpp",
        "hi3d_cond.h",
        "hi3d_decoder.cpp",
        "hi3d_decoder.h",
        "hi3d_flow.cpp",
        "hi3d_flow.h",
        "hi3d_mesh.cpp",
        "hi3d_mesh.h",
        "hi3d_sample.cpp",
        "hi3d_sample.h",
        "test_hi3d_bigops.cpp",
        "test_hi3d_flow.cpp"
    ),
};

/// LATO.2 (docs/game-ready.md#triangles-with-lato2): our C++/GGML port, a subdirectory `lato2/` of pixal3d.cpp linking its `trellis_core`
/// (sparse conv, the model loader), like [`HI3D_ENGINE`]. `pixal3d-lato2.patch` only adds the hook. Bump the `-eN` in `dir`
/// whenever a file of `engines/lato2/` changes, so installs rebuild.
pub const LATO2_PATCH: Patch = Patch { name: "pixal3d-lato2.patch", dir: "", diff: include_str!("../patches/pixal3d-lato2.patch") };

macro_rules! lato2_files {
    ($($f:literal),*) => { &[$(SourceFile { path: concat!("lato2/", $f), contents: include_str!(concat!("../engines/lato2/", $f)) }),*] };
}

pub const LATO2_ENGINE: SourceBuild = SourceBuild {
    id: "lato2-engine",
    label: "lato2.cpp (LATO.2 triangle meshes for Game-ready)",
    version: "d1b4926",
    repo: "https://github.com/raven38/pixal3d.cpp.git",
    commit: "d1b4926452f9e09702b891db5f05acc845e153ed",
    dir: "lato2-d1b4926-e1",
    system: BuildSystem::CMake { flags: &["-DGGML_VULKAN=ON"], targets: &["lato2-cli"] },
    binaries: &["lato2-cli"],
    licence: "Apache-2.0 (artlab's port; LATO.2 itself is MIT) on pixal3d.cpp (MIT)",
    plugins: &[],
    patches: &[PIXAL3D_SOFTMAX_PATCH, LATO2_PATCH],
    cmake_dir: "",
    files: lato2_files!(
        "LICENSE-LATO.2",
        "CMakeLists.txt",
        "lato2_cli.cpp",
        "lato2_net.cpp",
        "lato2_net.h",
        "lato2_nn.cpp",
        "lato2_nn.h",
        "test_lato2_ops.cpp"
    ),
};

/// AutoRemesher (huxingyi), the quad remesher behind Game-ready (docs/game-ready.md). This
/// commit has the headless CLI (`-i -o --target-quads --adaptivity`); Eigen and its other parts
/// are vendored in the repository. Runs without a display (`QT_QPA_PLATFORM=offscreen`).
pub const AUTOREMESHER: SourceBuild = SourceBuild {
    id: "autoremesher",
    label: "AutoRemesher (quad remesher)",
    version: "4a49f82",
    repo: "https://github.com/huxingyi/autoremesher.git",
    commit: "4a49f82f720f647691c09a7d8a16fa63be208aad",
    dir: "autoremesher-4a49f82",
    system: BuildSystem::Qmake,
    binaries: &["autoremesher"],
    licence: "MIT",
    plugins: &[],
    patches: &[],
    cmake_dir: "",
    files: &[],
};

/// skin-tokens.cpp (LocalAI), the auto-rigger for characters (docs/rig-and-moves.md). The GPU backend is a
/// library loaded at run time, so the whole project is built, not only the CLI target.
pub const SKINTOKENS: SourceBuild = SourceBuild {
    id: "skintokens",
    label: "skin-tokens.cpp (auto-rig for characters)",
    version: "43aac7b",
    repo: "https://github.com/localai-org/skin-tokens.cpp.git",
    commit: "43aac7b0fe45f5cd802365e6964c13bfc5e5fb52",
    dir: "skin-tokens-43aac7b",
    system: BuildSystem::CMake {
        // model.cpp uses std::optional without including it; only newer compilers forgive that.
        flags: &["-DSKINTOKENS_BUILD_TESTS=OFF", "-DCMAKE_CXX_FLAGS=-include optional"],
        targets: &["all"],
    },
    binaries: &["bin/skintokens-cli"],
    licence: "Apache-2.0",
    plugins: &["bin/libggml-cpu-", "bin/libggml-vulkan"],
    patches: &[],
    cmake_dir: "",
    files: &[],
};

/// kimodo.cpp: NVIDIA Kimodo (text to motion) in C++/GGML, CPU or Vulkan (docs/rig-and-moves.md#new-moves-from-a-sentence).
pub const KIMODO: SourceBuild = SourceBuild {
    id: "kimodo",
    label: "kimodo.cpp (new moves from a sentence)",
    version: "75ed52d",
    repo: "https://github.com/localai-org/kimodo.cpp.git",
    commit: "75ed52d2d3ec767a9bac79d11060b65d99f61a89",
    dir: "kimodo-75ed52d",
    system: BuildSystem::CMake { flags: &["-DKIMODO_BUILD_TESTS=OFF"], targets: &["kmd-generate"] },
    binaries: &["kmd-generate"],
    licence: "Apache-2.0",
    plugins: &[],
    patches: &[],
    cmake_dir: "",
    files: &[],
};

macro_rules! unimate_files {
    ($($f:literal),*) => { &[$(SourceFile { path: concat!("unimate/", $f), contents: include_str!(concat!("../engines/unimate/", $f)) }),*] };
}

/// unimate.cpp (docs/rig-and-moves.md#any-shape): our C++/GGML port of UniMate and flan-t5's encoder, a project of its own on ggml 0.20.2
/// (kimodo.cpp's pin, `8c63e70`): the checkout is ggml, our files go to `unimate/` and CMake configures there. It
/// shares nothing with kimodo.cpp (the person's choice, docs/rig-and-moves.md#any-shape). Bump the `-eN` in `dir` whenever a file of
/// `engines/unimate/` changes, so installs rebuild.
pub const UNIMATE_ENGINE: SourceBuild = SourceBuild {
    id: "unimate-engine",
    label: "unimate.cpp (new moves for any skeleton)",
    version: "8c63e70",
    repo: "https://github.com/ggml-org/ggml.git",
    commit: "8c63e70982c95ceb862e3a1073a2c1beef75d60a",
    dir: "unimate-8c63e70-e2",
    system: BuildSystem::CMake { flags: &["-DGGML_VULKAN=ON"], targets: &["unimate-cli", "unimate-test-ops"] },
    binaries: &["unimate-cli"],
    licence: "Apache-2.0 (artlab's port; UniMate's code is MIT) on ggml (MIT)",
    plugins: &[],
    patches: &[],
    files: unimate_files!(
        "LICENSE-UniMate",
        "CMakeLists.txt",
        "unimate_cli.cpp",
        "unimate_net.cpp",
        "unimate_net.h",
        "unimate_nn.cpp",
        "unimate_nn.h",
        "test_unimate_ops.cpp"
    ),
    cmake_dir: "unimate",
};

macro_rules! wtivo_files {
    ($($f:literal),*) => { &[$(SourceFile { path: concat!("artlab/", $f), contents: include_str!(concat!("../engines/wtivo/", $f)) }),*] };
}

/// wtivo-cli (docs/watertight.md): artlab's Linux port of WTiVo (a graph cut over Delaunay tetrahedra, then FaithC contouring),
/// the watertight clean-up after Pixal3D. The checkout is WTiVo's own repository (its LICENSE, NOTICE and LICENSES/
/// stay beside our files); our C++ goes to `artlab/` and CMake configures there, on the system's OpenVDB, CGAL and
/// oneTBB. WTiVo's CUDA max-flow is our Vulkan compute shader, with a CPU solver as the fallback. A separate program:
/// GPL-3.0-or-later as a whole, because CGAL's triangulation is. Bump the `-eN` in `dir` whenever a file of
/// `engines/wtivo/` changes, so installs rebuild.
pub const WTIVO_ENGINE: SourceBuild = SourceBuild {
    id: "wtivo-engine",
    label: "wtivo-cli (watertight clean-up after Pixal3D)",
    version: "7a0ac7c",
    repo: "https://github.com/Mstafa-awad/WTiVo-WatertightVoxel.git",
    commit: "7a0ac7cb24fd0588f2f7a78c787779d760d36f48",
    dir: "wtivo-7a0ac7c-e1",
    system: BuildSystem::CMake { flags: &[], targets: &["wtivo-cli"] },
    binaries: &["wtivo-cli"],
    licence: "GPL-3.0-or-later as a whole (CGAL's triangulation); artlab's port and WTiVo's sources Apache-2.0. \
              A separate program: the meshes it makes carry no licence duties.",
    plugins: &[],
    patches: &[],
    files: wtivo_files!(
        "CMakeLists.txt",
        "NOTICE",
        "wtivo.h",
        "wtivo_vdb.cpp",
        "wtivo_core.cpp",
        "wtivo_graph.cpp",
        "wtivo_vk.h",
        "wtivo_vk.cpp",
        "wtivo_pr.comp",
        "wtivo_cli.cpp"
    ),
    cmake_dir: "artlab",
};

/// UltraTex at 1K and 2K per view (docs/textures.md#dropping-the-background): sd.cpp drops the background tokens (only the object enters
/// the transformer, each token keeping its position). Masks come from `SD_TOKEN_MASKS`; without it the patch does nothing.
/// The rest of upstream's inference (the VAE per view, the black background) is in `ultratex.dgl`. Bump the `-tN` in `dir`
/// when a patch changes.
pub const SD_TOKEN_DROP_PATCH: Patch = Patch { name: "sd-token-drop.patch", dir: "", diff: include_str!("../patches/sd-token-drop.patch") };

/// `ref_image_pixels`, the size each reference picture goes into the VAE at (Compose and Extend, docs/image-studio.md#engine): sd.cpp had
/// it as `vae_input_max_pixels` until its 2026-12 rewrite, and now always takes the target's size.
pub const SD_REFERENCE_PIXELS_PATCH: Patch =
    Patch { name: "sd-reference-pixels.patch", dir: "", diff: include_str!("../patches/sd-reference-pixels.patch") };

/// The one stable-diffusion.cpp of artlab (docs/engines-and-packaging.md#patches-to-sdcpp): the Image studio, 3D's pictures and edits,
/// UltraTex's textures and the Video studio. master-1280 (`e368242`), the build the video spike measured
/// (docs/video-studio.md#fast-is-hyperflow-h3-flash).
pub const SD_VULKAN: SourceBuild = SourceBuild {
    id: "sd-vulkan",
    label: "stable-diffusion.cpp (pictures, textures, video)",
    version: "master-1280-e368242",
    repo: "https://github.com/leejet/stable-diffusion.cpp.git",
    commit: "e368242a89a819659e72d0f6afebc4c141cd79ba",
    dir: "sd-e368242-t3",
    system: BuildSystem::CMake { flags: &["-DSD_VULKAN=ON", "-DSD_SERVER_BUILD_FRONTEND=OFF"], targets: &["sd-cli", "sd-server"] },
    binaries: &["bin/sd-cli", "bin/sd-server"],
    plugins: &[],
    licence: "MIT",
    patches: &[SD_TOKEN_DROP_PATCH, SD_REFERENCE_PIXELS_PATCH],
    cmake_dir: "",
    files: &[],
};

/// llama.cpp 1.3.0 (`v1.3.0` / `b13865`, docs/prompt-helper.md): `llama-server` runs the prompt helper (Gemma 4 12B Heretic),
/// describes pictures and videos, and hears songs for Describe a song (docs/prompt-helper.md#describe-a-song). The patch is for
/// the last: llama.cpp's sound encoder for Qwen2.5-Omni differs from upstream's, and the ACE-Step Captioner mishears with it;
/// nothing else runs through that code. Bump the `-aN` in `dir` when the patch changes.
pub const LLAMA_QWEN2A_PATCH: Patch =
    Patch { name: "llama-qwen2a-encoder.patch", dir: "", diff: include_str!("../patches/llama-qwen2a-encoder.patch") };

pub const LLAMA_VULKAN: SourceBuild = SourceBuild {
    id: "llama-vulkan",
    label: "llama.cpp (prompt helper, Describe a song)",
    version: "1.3.0",
    repo: "https://github.com/ggml-org/llama.cpp.git",
    commit: "f1abd29bce8675f9c57a8d970e8a520b37f87b2a",
    dir: "llama-1.3.0-a1",
    system: BuildSystem::CMake {
        flags: &[
            "-DGGML_VULKAN=ON",
            "-DLLAMA_BUILD_IS_DEV=OFF",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_UI=OFF",
            "-DLLAMA_USE_PREBUILT_UI=OFF",
            "-DLLAMA_OPENSSL=OFF",
        ],
        targets: &["llama-server"],
    },
    binaries: &["bin/llama-server"],
    plugins: &[],
    licence: "MIT",
    patches: &[LLAMA_QWEN2A_PATCH],
    cmake_dir: "",
    files: &[],
};

/// audio.cpp (the Music studio, docs/music-studio.md), at the commit the person's own package had when the Music studio was last
/// used with it. `AUDIOCPP_DEPLOYMENT_BUILD` puts the model specs into the program.
pub const AUDIOCPP: SourceBuild = SourceBuild {
    id: "audiocpp",
    label: "audio.cpp (Music studio)",
    version: "3383761",
    repo: "https://github.com/0xShug0/audio.cpp.git",
    commit: "3383761b6a99419a538f7a1bca7e0ba378130288",
    dir: "audiocpp-3383761-s2",
    system: BuildSystem::CMake {
        // Only the models artlab runs, of about a hundred (one of the others doesn't compile with Debian 12's GCC).
        flags: &[
            "-DENGINE_ENABLE_VULKAN=ON",
            "-DENGINE_ENABLE_NATIVE_CPU=OFF",
            "-DAUDIOCPP_DEPLOYMENT_BUILD=ON",
            "-DAUDIOCPP_MODEL_SET=custom",
            "-DAUDIOCPP_MODELS=ace_music,bs_roformer,soulx_singer,qwen3_tts",
        ],
        targets: &["audiocpp_cli"],
    },
    binaries: &["bin/audiocpp_cli"],
    plugins: &[],
    licence: "Apache-2.0",
    patches: &[],
    cmake_dir: "",
    files: &[],
};

/// sam3.cpp (Extract, docs/image-studio.md#extract): Meta's SAM 3 in C++/GGML. The patch adds Vulkan (upstream has Metal, CUDA and
/// the CPU), splits windows with operations ggml-vulkan has, and keeps the masks' certainty; `sam3-cli` is ours. Bump the `-eN` in
/// `dir` when either changes.
pub const SAM3_VULKAN_PATCH: Patch = Patch { name: "sam3-vulkan.patch", dir: "", diff: include_str!("../patches/sam3-vulkan.patch") };

pub const SAM3_ENGINE: SourceBuild = SourceBuild {
    id: "sam3-engine",
    label: "sam3.cpp (Extract in the Image studio)",
    version: "f7ff7d0",
    repo: "https://github.com/PABannier/sam3.cpp.git",
    commit: "f7ff7d03b912ecbaec51c3c109372e2968044ae7",
    dir: "sam3-f7ff7d0-e1",
    system: BuildSystem::CMake { flags: &["-DGGML_VULKAN=ON", "-DSAM3_BUILD_EXAMPLES=OFF"], targets: &["sam3-cli"] },
    binaries: &["sam3-cli"],
    plugins: &[],
    licence: "MIT",
    patches: &[SAM3_VULKAN_PATCH],
    cmake_dir: "",
    files: &[SourceFile { path: "artlab/sam3_cli.cpp", contents: include_str!("../engines/sam3/sam3_cli.cpp") }],
};

/// FFmpeg (the Video studio, Describe a video and a song): every decoder of its own, and the four libraries artlab
/// writes with or needs to read what people bring (H.264, VP9, Opus, AV1). GPL because of x264; a separate program.
pub const FFMPEG: SourceBuild = SourceBuild {
    id: "ffmpeg",
    label: "FFmpeg (video and sound files)",
    version: "9.1",
    repo: "https://github.com/FFmpeg/FFmpeg.git",
    commit: "9d106a4c5a139fac2a62c349817017191217a9d8",
    dir: "ffmpeg-9.1",
    system: BuildSystem::Configure {
        flags: &[
            "--disable-autodetect",
            "--disable-doc",
            "--disable-debug",
            "--disable-ffplay",
            "--enable-gpl",
            "--enable-zlib",
            "--enable-libx264",
            "--enable-libvpx",
            "--enable-libopus",
            "--enable-libdav1d",
        ],
        targets: &["ffmpeg", "ffprobe"],
    },
    binaries: &["ffmpeg", "ffprobe"],
    plugins: &[],
    licence: "GPL-2.0-or-later as built (with x264). A separate program: the videos it writes carry no licence duties.",
    patches: &[],
    cmake_dir: "",
    files: &[],
};

/// gocryptfs (docs/hidden-assets.md#encryption): the encrypted folder of hidden assets. It mounts through the system's `fusermount3`. Its
/// `gocryptfs-xray` checks a password and reads the recovery key. Linux only; Windows has cppcryptfs for the same format.
pub const GOCRYPTFS: SourceBuild = SourceBuild {
    id: "gocryptfs",
    label: "gocryptfs (encrypted hidden assets)",
    version: "2.7.0",
    repo: "https://github.com/rfjakob/gocryptfs.git",
    commit: "756cd453d7afe69fd2a00a7592fd2d9869a6f756",
    dir: "gocryptfs-2.7.0",
    system: BuildSystem::Go {
        name: "gocryptfs",
        packages: &[".", "./gocryptfs-xray"],
        // Go's own AES, as fast as OpenSSL's on any CPU with AES instructions.
        flags: &["-tags", "without_openssl", "-ldflags", "-s -w -X main.GitVersion=v2.7.0"],
    },
    binaries: &["gocryptfs", "gocryptfs-xray"],
    plugins: &[],
    licence: "MIT",
    patches: &[],
    cmake_dir: "",
    files: &[],
};

/// d3v3 (docs/model-and-refine.md#vecshape--direct3d-v3): our C++/GGML ports of VecShape and Direct3D-V3, a subdirectory `d3v3/` of
/// pixal3d.cpp linking its `trellis_core` (the model loader, ggml with the softmax fix, FQMS), like [`LATO2_ENGINE`]. `pixal3d-d3v3.patch`
/// only adds the hook. Builds `d3v3-cli` (Refine detail) and `vecshape-cli` (with `d3v3-cli`, the Model step's second engine,
/// docs/model-and-refine.md#the-chain). Bump the `-eN` in `dir` whenever a file of `engines/d3v3/` changes, so installs rebuild.
pub const D3V3_PATCH: Patch = Patch { name: "pixal3d-d3v3.patch", dir: "", diff: include_str!("../patches/pixal3d-d3v3.patch") };

macro_rules! d3v3_files {
    ($($f:literal),*) => { &[$(SourceFile { path: concat!("d3v3/", $f), contents: include_str!(concat!("../engines/d3v3/", $f)) }),*] };
}

pub const D3V3_ENGINE: SourceBuild = SourceBuild {
    id: "d3v3-engine",
    label: "d3v3.cpp (Direct3D-V3 refine and VecShape)",
    version: "d1b4926",
    repo: "https://github.com/raven38/pixal3d.cpp.git",
    commit: "d1b4926452f9e09702b891db5f05acc845e153ed",
    dir: "d3v3-d1b4926-e2",
    system: BuildSystem::CMake { flags: &["-DGGML_VULKAN=ON"], targets: &["d3v3-cli", "vecshape-cli"] },
    binaries: &["d3v3-cli", "vecshape-cli"],
    licence: "Apache-2.0 (artlab's port; Direct3D-V3's and VecShape's code is MIT) on pixal3d.cpp (MIT)",
    plugins: &[],
    patches: &[PIXAL3D_SOFTMAX_PATCH, D3V3_PATCH],
    cmake_dir: "",
    files: d3v3_files!(
        "LICENSE-Direct3D-V3",
        "LICENSE-VecShape",
        "CMakeLists.txt",
        "d3v3_cli.cpp",
        "d3v3_dino.cpp",
        "d3v3_dino.h",
        "d3v3_dit.cpp",
        "d3v3_dit.h",
        "d3v3_image.cpp",
        "d3v3_image.h",
        "d3v3_mesh.cpp",
        "d3v3_mesh.h",
        "d3v3_nn.cpp",
        "d3v3_nn.h",
        "test_d3v3_mesh.cpp",
        "vecshape_cli.cpp",
        "vecshape.cpp",
        "vecshape.h"
    ),
};

/// What to do when an engine that comes with artlab isn't there.
pub const ENGINES_GONE: &str = "Install artlab again from its release archive; in a source checkout, run packaging/build.sh engines.";

/// Every engine that comes with artlab, as Setup lists them.
pub const ENGINES: [&SourceBuild; 13] = [
    &SD_VULKAN,
    &LLAMA_VULKAN,
    &PIXAL3D_VK,
    &D3V3_ENGINE,
    &HI3D_ENGINE,
    &LATO2_ENGINE,
    &AUTOREMESHER,
    &WTIVO_ENGINE,
    &SKINTOKENS,
    &KIMODO,
    &UNIMATE_ENGINE,
    &AUDIOCPP,
    &SAM3_ENGINE,
];

/// Everything `packaging/build.sh engines` builds: the engines, and FFmpeg and gocryptfs, parts of artlab that no list shows.
pub fn builds() -> impl Iterator<Item = &'static SourceBuild> {
    ENGINES.into_iter().chain([&FFMPEG, &GOCRYPTFS])
}

macro_rules! st {
    ($name:literal, $sha:literal, $size:literal) => {
        WeightFile {
            name: $name,
            url: concat!("https://huggingface.co/LocalAI-io/SkinTokens-GGUF/resolve/2c55d38ffe01871c6956103926cc4a40bd7acc8a/F16/", $name),
            sha256: $sha,
            size: $size,
        }
    };
}

/// SkinTokens F16 weights (converted from VAST-AI/SkinTokens), for rigging characters.
pub const SKINTOKENS_F16: WeightSet = WeightSet {
    id: "skintokens-f16",
    label: "SkinTokens (skeletons and skin weights for characters)",
    dir: "skintokens-f16",
    licence: "MIT (VAST-AI SkinTokens; GGUF conversion by LocalAI).",
    optional: true,
    files: &[
        st!("mesh-encoder.gguf", "532710809e3db6c54389dd6489c2aa3c768244868b9c197198d06fa664214527", 57_813_184),
        st!("skin-vae.gguf", "dcd5859ac89bae62bcfd6b7823f9d0e2393b22364bcb19f84c1109af8e07455e", 244_014_784),
        st!("tokenrig.gguf", "933529dc0e550fd499e2e1ae1c574c6d5852047c04832e7207304e184901ed82", 948_562_656),
    ],
};

/// Where every engine and weight file is, after applying the person's overrides.
#[derive(Debug, Clone)]
pub struct Resolved {
    /// Pictures and video (docs/engines-and-packaging.md#patches-to-sdcpp).
    pub sd_cli: PathBuf,
    pub trellis_cli: PathBuf,
    pub post_replay: PathBuf,
    pub autoremesher: PathBuf,
    pub skintokens: PathBuf,
    /// kimodo.cpp's `kmd-generate`.
    pub kimodo: PathBuf,
    /// hi3d.cpp's `hi3d-cli`.
    pub hi3d: PathBuf,
    /// artlab's sd-cli, for UltraTex: it has the token-dropping patch ([`SD_TOKEN_DROP_PATCH`]), an own one may not.
    pub sd_ultratex: PathBuf,
    /// lato2.cpp's `lato2-cli` (Game-ready triangle meshes, docs/game-ready.md#triangles-with-lato2).
    pub lato2: PathBuf,
    /// unimate.cpp's `unimate-cli` (docs/rig-and-moves.md#any-shape).
    pub unimate: PathBuf,
    /// artlab's WTiVo port, `wtivo-cli` (the watertight clean-up, docs/watertight.md).
    pub wtivo: PathBuf,
    /// d3v3.cpp's `d3v3-cli` (Direct3D-V3, Refine detail, docs/model-and-refine.md#vecshape--direct3d-v3).
    pub d3v3: PathBuf,
    /// d3v3.cpp's `vecshape-cli` (VecShape, the first half of the VecShape + Direct3D-V3 model engine, docs/model-and-refine.md#the-chain).
    pub vecshape: PathBuf,
    pub models_dir: PathBuf,
    /// Where model files of the person's own are looked for (docs/setup-and-models.md#my-models): "My models", then `models_dir`.
    pub model_folders: Vec<PathBuf>,
    /// `sd-server`, from the same build as `sd_cli` (the Image studio, docs/image-studio.md#engine).
    pub sd_server: PathBuf,
    /// llama.cpp's `llama-server` (the Image studio's prompt helper, docs/image-studio.md).
    pub llama_server: PathBuf,
    /// artlab's `llama-server`, for Describe a song: it has the fixed sound encoder ([`LLAMA_QWEN2A_PATCH`]).
    pub llama_music: PathBuf,
    /// audio.cpp's `audiocpp_cli` (the Music studio, docs/music-studio.md).
    pub audiocpp: PathBuf,
    /// sam3.cpp's `sam3-cli` (Extract, docs/image-studio.md#extract).
    pub sam3: PathBuf,
    /// gocryptfs's programs, for encrypted hidden assets (docs/hidden-assets.md#encryption): always artlab's.
    pub vault: artlab_core::vault::Tools,
    /// The model sets (docs/setup-and-models.md#model-sets): which file fills each role of Qwen-Image 2.1, MiniMax H3, ACE Music and the
    /// helper.
    pub sets: AllSets,
    /// Files of the person's own in place of a download's ("<id>/<name>" → path; docs/setup-and-models.md#model-sets, FLUX.2 klein).
    pub model_files: std::collections::BTreeMap<String, PathBuf>,
}

/// The prompt helper's files (docs/prompt-helper.md): Gemma 4 12B Heretic, or the Qwen3-VL 8B that describes pictures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HelperModel {
    pub model: PathBuf,
    /// The vision projector, for models that read pictures.
    pub mmproj: Option<PathBuf>,
    /// Qwen's rewriter instruction; None: artlab's own.
    pub system: Option<PathBuf>,
    /// Context window (`llama-server -c`); 0 falls back to [`crate::llama::CONTEXT`].
    pub context: u32,
}

impl Resolved {
    pub fn new(s: &Settings) -> Self {
        // The person's own program where they set one, else the one that came with artlab.
        let at = |own: &Option<PathBuf>, e: &SourceBuild, name: &str| own.clone().unwrap_or_else(|| e.program(&s.engines_dir, name));
        let o = &s.engines;
        let sd_cli = at(&o.sd_cli, &SD_VULKAN, "sd-cli");
        Self {
            // Beside an own sd-cli lies its own sd-server.
            sd_server: o.sd_server.clone().unwrap_or_else(|| sd_cli.with_file_name("sd-server")),
            sd_cli,
            // Always artlab's: both need its patches.
            sd_ultratex: SD_VULKAN.program(&s.engines_dir, "sd-cli"),
            llama_music: LLAMA_VULKAN.program(&s.engines_dir, "llama-server"),
            llama_server: at(&o.llama_server, &LLAMA_VULKAN, "llama-server"),
            trellis_cli: at(&o.trellis_cli, &PIXAL3D_VK, "trellis-cli"),
            post_replay: at(&o.post_replay, &PIXAL3D_VK, "post-replay"),
            autoremesher: at(&o.autoremesher, &AUTOREMESHER, "autoremesher"),
            skintokens: at(&o.skintokens, &SKINTOKENS, "skintokens-cli"),
            kimodo: at(&o.kimodo, &KIMODO, "kmd-generate"),
            hi3d: at(&o.hi3d, &HI3D_ENGINE, "hi3d-cli"),
            lato2: at(&o.lato2, &LATO2_ENGINE, "lato2-cli"),
            unimate: at(&o.unimate, &UNIMATE_ENGINE, "unimate-cli"),
            wtivo: at(&o.wtivo, &WTIVO_ENGINE, "wtivo-cli"),
            d3v3: at(&o.d3v3, &D3V3_ENGINE, "d3v3-cli"),
            vecshape: match (&o.vecshape, &o.d3v3) {
                (None, Some(d)) => d.with_file_name("vecshape-cli"),
                (own, _) => at(own, &D3V3_ENGINE, "vecshape-cli"),
            },
            audiocpp: at(&o.audiocpp, &AUDIOCPP, crate::audiocpp::BINARY),
            sam3: at(&o.sam3, &SAM3_ENGINE, "sam3-cli"),
            vault: artlab_core::vault::Tools {
                gocryptfs: GOCRYPTFS.program(&s.engines_dir, "gocryptfs"),
                xray: GOCRYPTFS.program(&s.engines_dir, "gocryptfs-xray"),
            },
            models_dir: s.models_dir.clone(),
            model_folders: s.model_folders.iter().chain([&s.models_dir]).cloned().collect(),
            sets: s.model_sets.clone(),
            model_files: s.model_files.clone(),
        }
    }

    /// These files with `model`'s set `name` in use (None: the studio's); a set that is gone gives Default.
    pub fn with_set(&self, model: SetModel, name: Option<&str>) -> Self {
        let mut r = self.clone();
        if let Some(n) = name {
            let sets = r.sets.get_mut(model);
            sets.in_use = if sets.get(n).is_some() { n.to_string() } else { DEFAULT_SET.into() };
        }
        r
    }

    /// The set in use for `model`.
    pub fn set(&self, model: SetModel) -> &ModelSet {
        self.sets.get(model).pick(None).0
    }

    /// The whole recipe of the set in use.
    pub fn recipe(&self, model: SetModel) -> Recipe {
        self.sets.get(model).recipe(model, self.set(model))
    }

    /// The LoRA folder of the set in use: its own, Default's, else (Qwen-Image) a `lora`, `loras` or `Lora` folder in a
    /// model folder.
    pub fn lora_dir(&self, model: SetModel) -> Option<PathBuf> {
        self.sets.get(model).lora_dir(self.set(model)).or_else(|| match model {
            SetModel::QwenImage => {
                let own = QWEN_IMAGE_21.path(&self.models_dir);
                let mut places = self.model_folders.iter().chain([&own]);
                places.find_map(|f| ["lora", "loras", "Lora"].iter().map(|n| f.join(n)).find(|d| d.is_dir()))
            }
            _ => None,
        })
    }

    /// The person's own model files: everything in the model folders but artlab's downloads.
    pub fn own_weights(&self) -> Vec<PathBuf> {
        let downloads: std::collections::BTreeSet<PathBuf> = WEIGHT_SETS.iter().map(|w| self.models_dir.join(top(w))).collect();
        weights_in(&self.model_folders, &downloads.into_iter().collect::<Vec<_>>())
    }

    /// `what` isn't in the model folders, in plain words.
    fn not_found(&self, what: &str) -> String {
        let places: Vec<String> = self.model_folders.iter().map(|p| p.display().to_string()).collect();
        format!("{what}: not in your model folders ({}; Setup › Folders)", places.join(", "))
    }

    /// artlab's download for one role (its path wherever installed, and the catalogue id that installs it).
    pub fn download_of(&self, model: SetModel, role: &str) -> Option<(PathBuf, &'static str)> {
        let (set, name) = match (model, role) {
            (SetModel::QwenImage, "diffusion") => (&QWEN_IMAGE_21, qwen_image::DIFFUSION),
            (SetModel::QwenImage, "vae") => (&QWEN_IMAGE_21, qwen_image::VAE),
            (SetModel::QwenImage, "text_encoder") => (&QWEN_IMAGE_21, qwen_image::TEXT_ENCODER),
            (SetModel::QwenImage, "vision") => (&QWEN_IMAGE_21, qwen_image::VISION),
            (SetModel::H3, "fl2va") => (&MINIMAX_H3, h3::FL2VA),
            (SetModel::H3, "ref2va") => (&MINIMAX_H3_REF, h3::REF2VA),
            (SetModel::H3, "flash_fl2va") => (&HYPERFLOW_H3, h3::FLASH_FL2VA),
            (SetModel::H3, "flash_ref2va") => (&HYPERFLOW_H3, h3::FLASH_REF2VA),
            (SetModel::H3, "encoder") => (&MINIMAX_H3, h3::ENCODER),
            (SetModel::H3, "vae") => (&MINIMAX_H3, h3::VAE),
            (SetModel::H3, "sound_vae") => (&MINIMAX_H3, h3::AUDIO_VAE),
            (SetModel::AceMusic, "model") => (&ACE_MUSIC, ACE_MUSIC.files[0].name),
            (SetModel::Helper, "model") => (&HELPER, helper::MODEL),
            (SetModel::Helper, "vision") => (&HELPER, helper::MMPROJ),
            _ => return None,
        };
        Some((set.file(&self.models_dir, name), set.id))
    }

    /// Every role's file in `set`, as Setup shows them and runs take them.
    pub fn role_files(&self, model: SetModel, set: &ModelSet) -> Vec<RoleFile> {
        let sets = self.sets.get(model);
        let looks = model.roles().iter().any(|r| sets.source(set, r.key) == Source::Folder);
        let own = if looks { self.own_weights() } else { Vec::new() };
        let found: Vec<Option<PathBuf>> = match model {
            SetModel::QwenImage => QwenImageFiles::find_roles(&own).into(),
            SetModel::AceMusic => vec![crate::audiocpp::find_model(&own)],
            _ => Vec::new(),
        };
        model
            .roles()
            .iter()
            .enumerate()
            .map(|(i, role)| {
                let source = sets.source(set, role.key);
                let path: Result<PathBuf, String> = match &source {
                    Source::File(p) => Ok(p.clone()),
                    Source::Download => match self.download_of(model, role.key) {
                        Some((p, _)) if p.is_file() => Ok(p),
                        Some((_, id)) => Err(format!("{} (install {id})", role.label.to_lowercase())),
                        None => Err(format!("{}: artlab doesn't download {}", role.label.to_lowercase(), model.label())),
                    },
                    Source::Folder => found.get(i).cloned().flatten().ok_or_else(|| match model {
                        SetModel::QwenImage => self.not_found(QwenImageFiles::WHAT[i]),
                        SetModel::AceMusic => self.not_found(&format!("ACE Music V1 Flash's GGUF ({})", crate::audiocpp::PACKAGES[0])),
                        _ => format!("{}: artlab doesn't look for {}'s files by itself", role.label.to_lowercase(), model.label()),
                    }),
                };
                let check = match &path {
                    Ok(p) => check_file(model, role.key, p),
                    Err(e) => Check::Missing(e.clone()),
                };
                RoleFile { role: *role, source, as_default: sets.as_default(set, role.key), path: path.ok(), check }
            })
            .collect()
    }

    /// The paths of the set in use, in role order, or what is missing.
    fn role_paths(&self, model: SetModel) -> Result<Vec<PathBuf>, Vec<String>> {
        let files = self.role_files(model, self.set(model));
        let missing: Vec<String> = files
            .iter()
            .filter_map(|f| match (&f.path, &f.check) {
                (Some(p), _) if p.is_file() => None,
                (Some(p), _) => Some(format!("{}: {} isn't there", f.role.label.to_lowercase(), p.display())),
                (None, c) => Some(c.text().to_string()),
            })
            .collect();
        if missing.is_empty() { Ok(files.into_iter().map(|f| f.path.unwrap_or_default()).collect()) } else { Err(missing) }
    }

    /// MiniMax H3's files for a run (the Video studio, docs/video-studio.md), from the set in use: the Ref2VA transformer for
    /// References and Edit, else FL2VA; with `fast` and the set's Fast its Turbo, HyperFlow H3 Flash's (the Fast
    /// transformer roles, docs/video-studio.md#fast-is-hyperflow-h3-flash). Errors say what is missing, in plain words.
    pub fn h3(&self, references: bool, fast: bool) -> Result<crate::video::H3Files, Vec<String>> {
        let files = self.role_files(SetModel::H3, self.set(SetModel::H3));
        let mut missing = Vec::new();
        let mut get = |key: &str| -> PathBuf {
            let f = files.iter().find(|f| f.role.key == key).expect("an H3 role");
            match &f.path {
                Some(p) if p.is_file() => p.clone(),
                Some(p) => {
                    missing.push(format!("the {}: {} isn't there", f.role.label.to_lowercase(), p.display()));
                    PathBuf::new()
                }
                None => {
                    missing.push(format!("the {}", f.check.text()));
                    PathBuf::new()
                }
            }
        };
        let flash = fast && matches!(self.recipe(SetModel::H3).fast.way, Some(FastWay::Turbo) | None);
        let transformer = get(match (references, flash) {
            (true, true) => "flash_ref2va",
            (false, true) => "flash_fl2va",
            (true, false) => "ref2va",
            (false, false) => "fl2va",
        });
        let encoder = get("encoder");
        let vae = get("vae");
        let audio_vae = get("sound_vae");
        if missing.is_empty() { Ok(crate::video::H3Files { transformer, encoder, vae, audio_vae }) } else { Err(missing) }
    }

    /// The LoRA that makes the set in use Fast, with its strength: the set's own LoRA, or none when Fast is HyperFlow
    /// (a transformer of its own, [`Self::h3`]) or built in. Err: what is missing.
    pub fn h3_fast_lora(&self) -> Result<Option<(PathBuf, f32)>, String> {
        match self.recipe(SetModel::H3).fast.way {
            Some(FastWay::Turbo) | None | Some(FastWay::BuiltIn) => Ok(None),
            Some(FastWay::Lora { file, strength }) if file.is_file() => Ok(Some((file, strength))),
            Some(FastWay::Lora { file, .. }) => {
                Err(format!("Fast in the set {} needs its LoRA {}, which isn't there.", self.set(SetModel::H3).name, file.display()))
            }
        }
    }

    /// Whether Fast in the set in use draws with HyperFlow H3 Flash (H3's Turbo), whose factored layers take LoRAs
    /// made for HyperFlow, not those for full H3.
    pub fn h3_fast_is_flash(&self) -> bool {
        matches!(self.recipe(SetModel::H3).fast.way, Some(FastWay::Turbo) | None)
    }

    /// The 8-step Turbo LoRA, when installed: Fast in Finish › Upscale by a factor, which stays on full H3 (its last
    /// 4 of 9 steps were tuned with it, docs/video-studio.md#redrawing-in-1080p-and-1440p).
    pub fn h3_turbo(&self) -> Option<PathBuf> {
        MINIMAX_H3_TURBO.missing(&self.models_dir).is_empty().then(|| MINIMAX_H3_TURBO.file(&self.models_dir, h3::TURBO))
    }

    /// The latent upscaler's folder and file (Upscale), when installed.
    pub fn h3_upscaler(&self) -> Option<(PathBuf, String)> {
        MINIMAX_H3_UPSCALER
            .missing(&self.models_dir)
            .is_empty()
            .then(|| (MINIMAX_H3_UPSCALER.path(&self.models_dir), h3::UPSCALER.to_string()))
    }

    /// Open-H3-Regenerate-2K's LoRA (Upscale to 1080p or 1440p), when installed.
    pub fn h3_regen2k(&self) -> Option<PathBuf> {
        MINIMAX_H3_REGEN2K
            .missing(&self.models_dir)
            .is_empty()
            .then(|| MINIMAX_H3_REGEN2K.file(&self.models_dir, MINIMAX_H3_REGEN2K.files[0].name))
    }

    /// RelayVSR's model and decoder (Quick upscale), when installed.
    pub fn relayvsr(&self) -> Option<(PathBuf, PathBuf)> {
        let file = |i: usize| RELAYVSR.file(&self.models_dir, RELAYVSR.files[i].name);
        RELAYVSR.missing(&self.models_dir).is_empty().then(|| (file(0), file(1)))
    }

    /// Qwen-Image 2.1's four files from the set in use, or what is missing.
    pub fn qwen_image(&self) -> Result<QwenImageFiles, Vec<String>> {
        let p = self.role_paths(SetModel::QwenImage)?;
        Ok(QwenImageFiles { diffusion: p[0].clone(), vae: p[1].clone(), llm: p[2].clone(), vision: p[3].clone() })
    }

    /// ACE Music V1 Flash's GGUF (the Music studio, docs/music-studio.md) from the set in use, or what is missing.
    pub fn ace_music(&self) -> Result<PathBuf, Vec<String>> {
        self.role_paths(SetModel::AceMusic).map(|p| p[0].clone())
    }

    /// Qwen-Image 2.1 Turbo's diffusion model: artlab's download, else a `*turbo*` Qwen-Image 2.1 file in the model
    /// folders.
    pub fn qwen_turbo(&self) -> Option<PathBuf> {
        let own = QWEN_TURBO.file(&self.models_dir, QWEN_TURBO.files[0].name);
        if QWEN_TURBO.missing(&self.models_dir).is_empty() {
            return Some(own);
        }
        find_turbo(&self.own_weights())
    }

    /// TAEQI2.1 for live previews, when installed.
    pub fn taeqi(&self) -> Option<PathBuf> {
        TAEQI.missing(&self.models_dir).is_empty().then(|| TAEQI.file(&self.models_dir, TAEQI.files[0].name))
    }

    /// The prompt helper (Gemma 4 12B Heretic, docs/prompt-helper.md), when installed, with the instruction file `instruction`
    /// (one of [`helper`]'s `*_SYSTEM` names) as its system prompt, or with artlab's own words (None).
    /// The model and its vision file come from the helper's set in use; the instruction files are artlab's download
    /// (artlab's own words when they aren't installed).
    pub fn helper(&self, instruction: Option<&str>) -> Option<HelperModel> {
        let p = self.role_paths(SetModel::Helper).ok()?;
        let context = self.recipe(SetModel::Helper).helper.context.unwrap_or(crate::llama::CONTEXT).max(2_048);
        Some(HelperModel {
            model: p[0].clone(),
            mmproj: Some(p[1].clone()),
            system: instruction.map(|n| HELPER.file(&self.models_dir, n)).filter(|p| p.is_file()),
            context,
        })
    }

    /// What describes music (docs/prompt-helper.md#describe-a-song), when installed.
    pub fn captioner(&self) -> Option<HelperModel> {
        let [model, mmproj] = MUSIC_CAPTIONER.files else { return None };
        MUSIC_CAPTIONER.missing(&self.models_dir).is_empty().then(|| HelperModel {
            model: MUSIC_CAPTIONER.file(&self.models_dir, model.name),
            mmproj: Some(MUSIC_CAPTIONER.file(&self.models_dir, mmproj.name)),
            system: None,
            context: crate::llama::CONTEXT,
        })
    }

    /// BS-RoFormer-SW six-stem (docs/music-studio.md#separate): an own override, artlab's download, or auto-discovered
    /// in the model folders.
    pub fn bs_roformer_sw(&self) -> Option<PathBuf> {
        let file = BS_ROFORMER_SW.files[0].name;
        if let Some(p) = self.model_files.get(&own_key(BS_ROFORMER_SW.id, file)).filter(|p| p.is_file()) {
            return Some(p.clone());
        }
        if BS_ROFORMER_SW.missing(&self.models_dir).is_empty() {
            return Some(BS_ROFORMER_SW.file(&self.models_dir, file));
        }
        crate::bs_roformer::find_model(&self.own_weights())
    }

    /// SoulX-Singer SVC (docs/music-studio.md#voice-conversion): an own override, artlab's download, or auto-discovered
    /// in the model folders.
    pub fn soulx_singer_svc(&self) -> Option<PathBuf> {
        let file = SOULX_SINGER_SVC.files[0].name;
        if let Some(p) = self.model_files.get(&own_key(SOULX_SINGER_SVC.id, file)).filter(|p| p.is_file()) {
            return Some(p.clone());
        }
        if SOULX_SINGER_SVC.missing(&self.models_dir).is_empty() {
            return Some(SOULX_SINGER_SVC.file(&self.models_dir, file));
        }
        crate::soulx_singer::find_model(&self.own_weights())
    }

    /// Qwen3-TTS 1.7B VoiceDesign (docs/music-studio.md#voice-designer): an own override, artlab's download, or
    /// auto-discovered in the model folders.
    pub fn qwen3_tts_voicedesign(&self) -> Option<PathBuf> {
        let file = QWEN3_TTS_VOICEDESIGN.files[0].name;
        if let Some(p) = self.model_files.get(&own_key(QWEN3_TTS_VOICEDESIGN.id, file)).filter(|p| p.is_file()) {
            return Some(p.clone());
        }
        if QWEN3_TTS_VOICEDESIGN.missing(&self.models_dir).is_empty() {
            return Some(QWEN3_TTS_VOICEDESIGN.file(&self.models_dir, file));
        }
        crate::qwen3_tts::find_voicedesign_model(&self.own_weights())
    }

    /// What describes pictures: the helper, else the Qwen3-VL 8B that is Qwen-Image's text encoder (a GGUF with
    /// its mmproj).
    pub fn describer(&self) -> Option<HelperModel> {
        if let Some(h) = self.helper(None) {
            return Some(h);
        }
        let q = self.qwen_image().ok()?;
        let gguf = |p: &Path| p.extension().is_some_and(|e| e == "gguf");
        (gguf(&q.llm) && gguf(&q.vision)).then_some(HelperModel {
            model: q.llm,
            mmproj: Some(q.vision),
            system: None,
            context: crate::llama::CONTEXT,
        })
    }
}

/// One role's file in a set (docs/setup-and-models.md): where it comes from, which file that is, and how it looks.
#[derive(Debug, Clone, PartialEq)]
pub struct RoleFile {
    pub role: Role,
    pub source: Source,
    /// The set leaves this role to Default ("As Default").
    pub as_default: bool,
    /// The file, when one is named or found (it may still be missing on disk: see `check`).
    pub path: Option<PathBuf>,
    pub check: Check,
}

/// A light look at a role's file: it exists, its kind fits, a GGUF's architecture fits the role. sd.cpp, llama.cpp
/// and audio.cpp say anything deeper at the first run.
#[derive(Debug, Clone, PartialEq)]
pub enum Check {
    /// Fits; what was seen ("GGUF · qwen3vl", "safetensors").
    Ok(String),
    /// Runs may still work, but something looks off ("Krea 2, not Qwen-Image").
    Warn(String),
    /// No file, or not one that can work here; why.
    Missing(String),
}

impl Check {
    pub fn text(&self) -> &str {
        match self {
            Self::Ok(t) | Self::Warn(t) | Self::Missing(t) => t,
        }
    }

    pub fn ok(&self) -> bool {
        !matches!(self, Self::Missing(_))
    }
}

/// Families a file name gives away, for files offered in a role of another model.
const FAMILIES: &[(&str, &str)] = &[
    ("krea", "Krea 2"),
    ("flux", "FLUX"),
    ("wan2", "Wan"),
    ("wan21", "Wan"),
    ("wan22", "Wan"),
    ("sdxl", "SDXL"),
    ("ltx", "LTX-Video"),
    ("hunyuan", "HunyuanVideo"),
    ("anima", "Anima"),
    ("zimage", "Z-Image"),
    ("chroma", "Chroma"),
    ("illustrious", "SDXL"),
    ("pony", "SDXL"),
];

/// Which GGUF architectures fit a role: Some(list) when the role's GGUFs carry one; None for sd.cpp's diffusion and
/// VAE GGUFs, which carry none (a language model's architecture there is a mistake).
fn archs_for(model: SetModel, role: &str) -> Option<&'static [&'static str]> {
    match (model, role) {
        (SetModel::QwenImage, "text_encoder") => Some(&["qwen3vl"]),
        (SetModel::QwenImage | SetModel::Helper, "vision") => Some(&["clip"]),
        (SetModel::AceMusic, _) => Some(&["audiocpp"]),
        (SetModel::H3, "encoder") => Some(&["qwen3vl", ""]),
        (SetModel::Helper, "model") => Some(&[]),
        _ => None,
    }
}

/// The light check of `path` in `model`'s `role` (docs/setup-and-models.md).
pub fn check_file(model: SetModel, role: &str, path: &Path) -> Check {
    let Ok(meta) = std::fs::metadata(path) else { return Check::Missing(format!("{} isn't there", path.display())) };
    if !meta.is_file() {
        return Check::Missing(format!("{} is a folder, not a file", path.display()));
    }
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or_default().to_lowercase();
    let gguf_only = matches!((model, role), (SetModel::AceMusic | SetModel::Helper, _) | (SetModel::QwenImage, "vision"));
    let fits = if gguf_only { ext == "gguf" } else { matches!(ext.as_str(), "gguf" | "safetensors") };
    if !fits {
        return Check::Missing(if gguf_only { "not a .gguf file".into() } else { "not a .gguf or .safetensors file".into() });
    }
    if let Some(family) = family_of(model, path) {
        return Check::Warn(format!("{family}, not {}", model.label()));
    }
    if ext != "gguf" {
        return Check::Ok("safetensors".into());
    }
    let arch = crate::gguf::architecture(path);
    let a = arch.as_deref().unwrap_or("");
    let verdict = match archs_for(model, role) {
        // Any language model, but not a vision projector or an audio model.
        Some([]) => !matches!(a, "clip" | "audiocpp" | ""),
        Some(list) => list.contains(&a),
        None => arch.is_none(),
    };
    match (verdict, &arch) {
        (true, Some(a)) => Check::Ok(format!("GGUF · {a}")),
        (true, None) => Check::Ok("GGUF".into()),
        (false, Some(a)) => Check::Warn(format!("a {a} GGUF, not {}", role_noun(model, role))),
        (false, None) => Check::Warn(format!("a GGUF without an architecture, not {}", role_noun(model, role))),
    }
}

fn role_noun(model: SetModel, role: &str) -> String {
    match (model, role) {
        (_, "vision") => "a vision projector".into(),
        (SetModel::Helper, "model") => "a language model".into(),
        (SetModel::AceMusic, _) => "an audio.cpp model".into(),
        _ => format!("a {} {}", model.label(), model.role(role).map(|r| r.label.to_lowercase()).unwrap_or_default()),
    }
}

/// The family a file's name gives away when it isn't `model`'s ("Krea 2" for `moodyKrea2Mix…`).
pub fn family_of(model: SetModel, path: &Path) -> Option<&'static str> {
    if !matches!(model, SetModel::QwenImage | SetModel::H3) {
        return None;
    }
    let n = path.file_name()?.to_string_lossy().to_lowercase().replace(['-', '_', '.', ' '], "");
    let own = match model {
        SetModel::QwenImage => n.contains("qwen"),
        _ => n.contains("h3") || n.contains("minimax"),
    };
    if own {
        return None;
    }
    FAMILIES.iter().find(|(k, _)| n.contains(k)).map(|(_, f)| *f)
}

/// Those of `files` ([`Resolved::own_weights`]) that could fill `role`, for the role's file menu: each with its size and
/// check, fitting files first, then by name.
pub fn candidates(files: Vec<PathBuf>, model: SetModel, role: &str) -> Vec<(PathBuf, u64, Check)> {
    let mut out = Vec::new();
    for p in files {
        // Apply cheap filename filter before opening and parsing GGUF headers.
        let n = p.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
        let mmproj = n.contains("mmproj");
        if (role == "vision") != mmproj {
            continue;
        }
        let check = check_file(model, role, &p);
        if let Check::Missing(_) = check {
            continue;
        }
        let size = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
        out.push((p, size, check));
    }
    out.sort_by_key(|(p, _, c)| (matches!(c, Check::Warn(_)), p.file_name().map(|n| n.to_ascii_lowercase())));
    out
}

/// A Qwen-Image 2.1 Turbo diffusion model among `files` (`*qwen*image*2.1*turbo*`, not a LoRA).
pub fn find_turbo(files: &[PathBuf]) -> Option<PathBuf> {
    let is_turbo = |p: &&PathBuf| {
        let n = plain_name(p);
        ["qwenimage", "21", "turbo"].iter().all(|w| n.contains(w)) && !n.contains("lora")
    };
    files.iter().find(is_turbo).cloned()
}

/// The `model_files` key of a download's file.
pub fn own_key(id: &str, name: &str) -> String {
    format!("{id}/{name}")
}

/// Downloads whose files can be swapped for the person's own (docs/setup-and-models.md#model-sets): the engines read these file by file.
pub const OWN_FILES_OK: &[&str] = &["flux2-klein"];

/// The models whose Default was what the model folders hold before artlab had a download for them, each with the set
/// [`keep_own_files`] makes.
pub const OWN_SETS: [(SetModel, &str); 2] = [(SetModel::QwenImage, "My Qwen-Image files"), (SetModel::AceMusic, "My ACE Music file")];

/// Settings from before artlab had a download for Qwen-Image 2.1 and ACE Music: where the files Default found could
/// run, they become a set of their own (in use if Default was), and Default is artlab's download. Sets that left a file
/// to Default keep the file they had. Once per settings file; the next save writes it.
pub fn keep_own_files(s: &mut Settings) {
    if std::mem::replace(&mut s.defaults_are_downloads, true) {
        return;
    }
    for (model, name) in OWN_SETS {
        let sets = s.model_sets.get_mut(model);
        sets.normalize();
        let mut had = sets.sets[0].files.clone();
        for role in model.roles() {
            had.entry(role.key.into()).or_insert(Source::Folder);
        }
        for set in &mut sets.sets[1..] {
            for (role, source) in &had {
                set.files.entry(role.clone()).or_insert_with(|| source.clone());
            }
        }
        let i = sets.add(name);
        sets.sets[i].files = had;
        let name = sets.sets[i].name.clone();
        let ran = Resolved::new(s).with_set(model, Some(&name)).role_paths(model).is_ok();
        let sets = s.model_sets.get_mut(model);
        if !ran {
            sets.delete(i);
            continue;
        }
        sets.sets[0].files.clear();
        if sets.in_use == DEFAULT_SET {
            sets.in_use = name;
        }
    }
}

impl Resolved {
    pub fn flux(&self, name: &str) -> PathBuf {
        self.weight_file(&FLUX2_KLEIN, name)
    }

    /// A download's file, or the person's own in its place (docs/setup-and-models.md#model-sets).
    pub fn weight_file(&self, set: &WeightSet, name: &str) -> PathBuf {
        self.model_files.get(&own_key(set.id, name)).cloned().unwrap_or_else(|| set.file(&self.models_dir, name))
    }

    pub fn pixal3d_models(&self) -> PathBuf {
        PIXAL3D_SV.path(&self.models_dir)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A program that comes with artlab.
    Engine,
    Weights,
}

/// One row on the Setup page.
#[derive(Debug, Clone)]
pub struct ComponentStatus {
    pub id: &'static str,
    pub label: &'static str,
    pub kind: Kind,
    pub ready: bool,
    /// What is missing, in plain words.
    pub missing: Vec<String>,
    pub bytes: u64,
    pub licence: &'static str,
    /// Where it comes from.
    pub route: String,
    /// Not needed for the basic route.
    pub optional: bool,
}

pub fn status(s: &Settings) -> Vec<ComponentStatus> {
    let r = Resolved::new(s);
    let mut out = Vec::new();
    for e in ENGINES {
        let programs = programs(&r, e);
        let mut missing: Vec<String> = programs.iter().filter(|p| !p.is_file()).map(|p| format!("{} not found", p.display())).collect();
        // An own program is asked whether it can do the work; artlab's is known to.
        if missing.is_empty()
            && e.id == AUDIOCPP.id
            && s.engines.audiocpp.is_some()
            && crate::audiocpp::version(&r.audiocpp).is_some_and(|(_, vulkan)| !vulkan)
        {
            missing.push("this audio.cpp build has no Vulkan backend".to_string());
        }
        let own: Vec<String> = programs.iter().filter(|p| !p.starts_with(&s.engines_dir)).map(|p| p.display().to_string()).collect();
        out.push(ComponentStatus {
            id: e.id,
            label: e.label,
            kind: Kind::Engine,
            ready: missing.is_empty(),
            missing,
            bytes: 0,
            licence: e.licence,
            route: if own.is_empty() {
                format!("comes with artlab, version {}", e.version)
            } else {
                format!("your own: {}", own.join(", "))
            },
            optional: false,
        });
    }
    for set in WEIGHT_SETS {
        // A file of the person's own in place of one of the download's counts when it is there.
        let own: Vec<&str> =
            set.files.iter().map(|f| f.name).filter(|n| s.model_files.get(&own_key(set.id, n)).is_some_and(|p| p.is_file())).collect();
        let mut missing: Vec<String> = if set.id == D3V3.id {
            crate::d3v3::missing(&s.models_dir)
        } else {
            set.missing(&s.models_dir).into_iter().map(String::from).collect()
        };
        if set.id == BEN3.id {
            missing.extend(crate::ben3::missing_gguf(&s.models_dir).into_iter().map(|n| format!("{n} (converted on install)")));
        }
        if set.id == HI3D.id {
            missing.extend(crate::hi3d::missing_gguf(&s.models_dir).into_iter().map(|n| format!("{n} (converted on install)")));
        }
        if set.id == LATO2.id {
            missing.extend(crate::lato2::missing_gguf(&s.models_dir).into_iter().map(|n| format!("{n} (converted on install)")));
        }
        if set.id == UNIMATE.id || set.id == UNIMATE_MIXAMO.id {
            missing.extend(crate::unimate::missing_gguf(&s.models_dir, set).into_iter().map(|n| format!("{n} (converted on install)")));
        }
        if set.id == ULTRATEX.id {
            missing.extend(crate::ultratex::missing_made(&s.models_dir).into_iter().map(|n| format!("{n} (made on install)")));
        }
        if set.id == VECSHAPE.id {
            missing.extend(crate::d3v3::vecshape_missing_gguf(&s.models_dir).into_iter().map(|n| format!("{n} (converted on install)")));
        }
        missing.retain(|m| !own.iter().any(|n| m.starts_with(n)));
        let mut route = format!("{}, pinned revisions -> {}", sources(set), set.path(&s.models_dir).display());
        if !own.is_empty() {
            route = format!("{route}; your own {}", own.join(", "));
        }
        // A Turbo file of the person's own in the model folders does as well as the download.
        if set.id == QWEN_TURBO.id
            && !missing.is_empty()
            && let Some(own) = find_turbo(&r.own_weights())
        {
            missing.clear();
            route = format!("your own file {}", own.display());
        }
        if set.id == BS_ROFORMER_SW.id
            && !missing.is_empty()
            && let Some(own) = crate::bs_roformer::find_model(&r.own_weights())
        {
            missing.clear();
            route = format!("your own file {}", own.display());
        }
        if set.id == SOULX_SINGER_SVC.id
            && !missing.is_empty()
            && let Some(own) = crate::soulx_singer::find_model(&r.own_weights())
        {
            missing.clear();
            route = format!("your own file {}", own.display());
        }
        if set.id == QWEN3_TTS_VOICEDESIGN.id
            && !missing.is_empty()
            && let Some(own) = crate::qwen3_tts::find_voicedesign_model(&r.own_weights())
        {
            missing.clear();
            route = format!("your own file {}", own.display());
        }
        out.push(ComponentStatus {
            id: set.id,
            label: set.label,
            kind: Kind::Weights,
            ready: missing.is_empty(),
            missing,
            bytes: set.total_bytes(),
            licence: set.licence,
            route,
            optional: set.optional,
        });
    }
    out
}

/// The programs of `e` artlab runs now.
fn programs(r: &Resolved, e: &SourceBuild) -> Vec<PathBuf> {
    let all: Vec<&PathBuf> = match e.id {
        id if id == SD_VULKAN.id => vec![&r.sd_ultratex, &r.sd_cli, &r.sd_server],
        id if id == LLAMA_VULKAN.id => vec![&r.llama_server, &r.llama_music],
        id if id == PIXAL3D_VK.id => vec![&r.trellis_cli, &r.post_replay],
        id if id == D3V3_ENGINE.id => vec![&r.d3v3, &r.vecshape],
        id if id == HI3D_ENGINE.id => vec![&r.hi3d],
        id if id == LATO2_ENGINE.id => vec![&r.lato2],
        id if id == AUTOREMESHER.id => vec![&r.autoremesher],
        id if id == WTIVO_ENGINE.id => vec![&r.wtivo],
        id if id == SKINTOKENS.id => vec![&r.skintokens],
        id if id == KIMODO.id => vec![&r.kimodo],
        id if id == UNIMATE_ENGINE.id => vec![&r.unimate],
        id if id == AUDIOCPP.id => vec![&r.audiocpp],
        id if id == SAM3_ENGINE.id => vec![&r.sam3],
        id => unreachable!("{id} is in ENGINES, but not here"),
    };
    let mut out: Vec<PathBuf> = all.into_iter().cloned().collect();
    out.sort();
    out.dedup();
    out
}

/// Where a set's files come from, for the Setup list: "Hugging Face and ModelScope".
fn sources(set: &WeightSet) -> String {
    let mut out: Vec<&str> = Vec::new();
    for f in set.files {
        let host = if f.url.starts_with("https://github.com/") {
            "GitHub releases"
        } else if f.url.contains("modelscope") {
            "ModelScope"
        } else {
            "Hugging Face"
        };
        if !out.contains(&host) {
            out.push(host);
        }
    }
    out.join(" and ")
}

/// Human size: "8.9 GB".
pub fn human_bytes(b: u64) -> String {
    let b = b as f64;
    if b >= 1e9 {
        format!("{:.1} GB", b / 1e9)
    } else if b >= 1e6 {
        format!("{:.0} MB", b / 1e6)
    } else {
        format!("{:.0} kB", b / 1e3)
    }
}

pub fn hf_base() -> &'static str {
    HF
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With every converted file in place, the originals they came from are real files of their set and no longer
    /// count as missing; the small files the engines still read (configs, tokenizer, stats) do.
    #[test]
    fn converted_originals_are_not_needed() {
        let dir = tempfile::tempdir().unwrap();
        let m = dir.path();
        let touch = |set: &WeightSet, name: &str| {
            let p = set.file(m, name);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"x").unwrap();
        };
        for n in crate::hi3d::gguf_files() {
            touch(&HI3D, n);
        }
        touch(&LATO2, crate::lato2::GGUF);
        touch(&LATO2, crate::lato2::DINO_GGUF);
        touch(&UNIMATE, &crate::unimate::V3.gguf_name());
        touch(&UNIMATE, crate::unimate::T5_GGUF);
        touch(&UNIMATE_MIXAMO, &crate::unimate::MIXAMO.gguf_name());
        touch(&ULTRATEX, crate::ultratex::VAE);
        for t in [crate::ultratex::Task::Albedo, crate::ultratex::Task::MetalRough] {
            let p = crate::ultratex::lora_path(m, t);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"x").unwrap();
        }
        for (set, count) in [(&HI3D, 5), (&LATO2, 7), (&UNIMATE, 2), (&UNIMATE_MIXAMO, 1), (&ULTRATEX, 3)] {
            let converted = set.converted(m);
            assert_eq!(converted.len(), count, "{}: {converted:?}", set.id);
            for c in &converted {
                assert!(set.files.iter().any(|f| f.name == c), "{}: {c} isn't a file of the set", set.id);
            }
            let missing = set.missing(m);
            assert!(converted.iter().all(|c| !missing.contains(&c.as_str())), "{}: {missing:?}", set.id);
        }
        assert!(UNIMATE.missing(m).contains(&"flan-t5-base/tokenizer.json"));
        assert!(UNIMATE.missing(m).contains(&"unimate_uniml3d_f60_v3/dataset_stats.npy"));
        assert!(HI3D.missing(m).contains(&"transformer_512/config.json"));
        // Without the converted files, every original is needed again.
        let empty = tempfile::tempdir().unwrap();
        assert!(HI3D.converted(empty.path()).is_empty());
        assert_eq!(HI3D.missing(empty.path()).len(), HI3D.files.len());
    }

    #[test]
    fn sizes_add_up() {
        assert_eq!(human_bytes(FLUX2_KLEIN.total_bytes()), "8.9 GB");
        // BiRefNet (883 MB) left the set when BEN3 came; BEN3 is its own set (docs/images-for-3d.md#cut-out).
        assert_eq!(human_bytes(PIXAL3D_SV.total_bytes()), "8.1 GB");
        assert_eq!(human_bytes(BEN3.total_bytes()), "465 MB");
        assert_eq!(human_bytes(PIXAL3D_MV.total_bytes()), "5.9 GB");
        assert_eq!(human_bytes(HI3D.total_bytes()), "10.7 GB");
        assert_eq!(human_bytes(ULTRATEX.total_bytes()), "19.7 GB");
        assert_eq!(human_bytes(QWEN_IMAGE_21.total_bytes()), "14.1 GB");
        assert_eq!(human_bytes(ACE_MUSIC.total_bytes()), "6.8 GB");
        assert_eq!(sources(&ULTRATEX), "ModelScope and Hugging Face");
        // The Video studio's sets (docs/video-studio.md): 49.7 GB in all.
        assert_eq!(human_bytes(MINIMAX_H3.total_bytes()), "35.5 GB");
        assert_eq!(human_bytes(MINIMAX_H3_REF.total_bytes()), "11.4 GB");
        assert_eq!(human_bytes(MINIMAX_H3_TURBO.total_bytes()), "2.1 GB");
        assert_eq!(human_bytes(MINIMAX_H3_UPSCALER.total_bytes()), "691 MB");
        assert_eq!(human_bytes(RELAYVSR.total_bytes()), "5.3 GB");
    }

    #[test]
    fn every_pin_is_complete() {
        for set in WEIGHT_SETS {
            for f in set.files {
                assert_eq!(f.sha256.len(), 64, "{}", f.name);
                // Pinned: a Hugging Face revision, a GitHub release tag, or a file of a GitHub commit.
                let commit = f.url.strip_prefix("https://raw.githubusercontent.com/").and_then(|p| p.split('/').nth(2));
                assert!(
                    (f.url.contains("/resolve/")
                        || f.url.contains("/releases/download/v")
                        || commit.is_some_and(|c| c.len() == 40 && c.bytes().all(|b| b.is_ascii_hexdigit())))
                        && f.url.ends_with(f.name.rsplit('/').next().unwrap()),
                    "{}",
                    f.name
                );
                assert!(!f.url.contains("/resolve/main/"), "{} must pin a revision", f.name);
            }
        }
    }

    #[test]
    fn empty_models_dir_is_not_ready() {
        let dir = tempfile::tempdir().unwrap();
        let s = Settings { models_dir: dir.path().into(), engines_dir: dir.path().into(), ..Settings::default() };
        let st = status(&s);
        assert!(st.iter().all(|c| !c.ready));
        assert_eq!(st.iter().find(|c| c.id == "flux2-klein").unwrap().missing.len(), 3);
        let row = |id: &str| st.iter().find(|c| c.id == id).unwrap();
        assert!(row(ACE_MUSIC.id).optional && row(QWEN_IMAGE_21.id).optional);
        // The engines are part of artlab: needed, and nothing to download.
        assert_eq!(st.iter().filter(|c| c.kind == Kind::Engine && !c.optional && c.bytes == 0).count(), ENGINES.len());
        assert!(!st.iter().any(|c| [FFMPEG.id, GOCRYPTFS.id].contains(&c.id)), "not engines: nothing to list");
    }

    #[test]
    fn engines_come_from_the_engines_folder_unless_the_person_set_their_own() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = Settings { models_dir: dir.path().into(), engines_dir: dir.path().join("engines"), ..Settings::default() };
        let row = |s: &Settings, id: &str| status(s).into_iter().find(|c| c.id == id).unwrap();
        for e in builds() {
            assert_eq!(e.commit.len(), 40, "{}", e.id);
            for b in e.binaries {
                let p = e.program(&s.engines_dir, b.rsplit('/').next().unwrap());
                std::fs::create_dir_all(p.parent().unwrap()).unwrap();
                std::fs::write(p, "").unwrap();
            }
        }
        for e in ENGINES {
            let c = row(&s, e.id);
            assert!(c.ready && c.route.contains(e.version), "{}: {:?} {}", e.id, c.missing, c.route);
        }
        // An own sd-cli brings its sd-server; UltraTex keeps artlab's, which has the patch.
        let own = dir.path().join("own");
        std::fs::create_dir_all(&own).unwrap();
        std::fs::write(own.join("sd-cli"), "").unwrap();
        s.engines.sd_cli = Some(own.join("sd-cli"));
        let r = Resolved::new(&s);
        assert_eq!(r.sd_server, own.join("sd-server"));
        assert!(r.sd_ultratex.starts_with(&s.engines_dir));
        let c = row(&s, SD_VULKAN.id);
        assert!(!c.ready && c.route.starts_with("your own"), "{} {:?}", c.route, c.missing);
    }

    /// Default takes Qwen-Image 2.1's and ACE Music's files from the model folders ("Automatic").
    fn find_own(s: &mut Settings) {
        for (m, _) in OWN_SETS {
            let files = &mut s.model_sets.get_mut(m).sets[0].files;
            files.extend(m.roles().iter().map(|r| (r.key.to_string(), Source::Folder)));
        }
    }

    #[test]
    fn qwen_image_is_a_download_and_files_of_ones_own_become_a_set() {
        let dir = tempfile::tempdir().unwrap();
        let mine = dir.path().join("mine");
        std::fs::create_dir_all(&mine).unwrap();
        let name = |p: &Path| p.file_name().unwrap().to_string_lossy().into_owned();
        // As read from settings of before the download.
        let old = || Settings {
            models_dir: dir.path().join("artlab"),
            model_folders: vec![mine.clone()],
            defaults_are_downloads: false,
            ..Settings::default()
        };
        // Nothing of one's own: Default is the download, and says what installs it.
        let mut s = old();
        keep_own_files(&mut s);
        assert!(s.defaults_are_downloads && s.model_sets == Default::default());
        let missing = Resolved::new(&s).qwen_image().unwrap_err();
        assert!(missing.len() == 4 && missing.iter().all(|m| m.contains("install qwen-image-2.1")), "{missing:?}");

        // Files that drew stay in use, as a set; a set that left files to Default keeps them too.
        for n in ["qwen-image-2.1-UC-int8_convrot.safetensors", qwen_image::VAE, qwen_image::TEXT_ENCODER, qwen_image::VISION] {
            std::fs::write(mine.join(n), b"x").unwrap();
        }
        let mut s = old();
        s.model_sets.qwen_image.add("Other steps");
        s.model_sets.qwen_image.sets[0].recipe.standard.steps = Some(33);
        keep_own_files(&mut s);
        let q = &s.model_sets.qwen_image;
        assert_eq!((q.in_use.as_str(), q.sets.len(), q.sets[0].files.len()), ("My Qwen-Image files", 3, 0));
        let r = Resolved::new(&s);
        assert_eq!(name(&r.qwen_image().unwrap().diffusion), "qwen-image-2.1-UC-int8_convrot.safetensors");
        assert_eq!(r.recipe(SetModel::QwenImage).standard.steps, Some(33));
        assert!(r.with_set(SetModel::QwenImage, Some("Other steps")).qwen_image().is_ok());
        assert!(r.with_set(SetModel::QwenImage, Some(DEFAULT_SET)).qwen_image().is_err());
        // Once.
        let before = s.clone();
        keep_own_files(&mut s);
        assert_eq!(s, before);

        // Installed, Default draws with the download, never with the person's files.
        for f in QWEN_IMAGE_21.files {
            let p = QWEN_IMAGE_21.file(&s.models_dir, f.name);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            // As big as the real one, which `missing` looks at; an empty file takes no room.
            std::fs::File::create(p).unwrap().set_len(f.size).unwrap();
        }
        let r = Resolved::new(&s);
        let d = r.with_set(SetModel::QwenImage, Some(DEFAULT_SET)).qwen_image().unwrap();
        assert!(d.all().iter().all(|p| p.starts_with(&s.models_dir)));
        assert!(r.qwen_image().unwrap().diffusion.starts_with(&mine));
        assert!(status(&s).iter().any(|c| c.id == QWEN_IMAGE_21.id && c.ready));
    }

    #[test]
    fn ace_music_is_a_download_and_a_file_of_ones_own_becomes_a_set() {
        let dir = tempfile::tempdir().unwrap();
        let (mine, artlab) = (dir.path().join("mine"), dir.path().join("artlab"));
        std::fs::create_dir_all(&mine).unwrap();
        let old = || Settings {
            models_dir: artlab.clone(),
            model_folders: vec![mine.clone()],
            defaults_are_downloads: false,
            ..Settings::default()
        };
        // None of one's own: the download.
        let mut s = old();
        keep_own_files(&mut s);
        assert_eq!(s.model_sets, Default::default());
        assert!(Resolved::new(&s).ace_music().unwrap_err()[0].contains("install ace-music-v1-flash"));
        // One found by its name stays in use; Qwen-Image, of which there is nothing here, is left as it is.
        let own = mine.join(crate::audiocpp::PACKAGES[0]);
        std::fs::write(&own, b"x").unwrap();
        let mut s = old();
        keep_own_files(&mut s);
        assert_eq!((s.model_sets.ace_music.in_use.as_str(), &s.model_sets.qwen_image), ("My ACE Music file", &Default::default()));
        assert_eq!(Resolved::new(&s).ace_music().unwrap(), own);
        // So does one that Default named, wherever it lies.
        let named = dir.path().join("elsewhere.gguf");
        std::fs::write(&named, b"x").unwrap();
        let mut s = old();
        s.model_sets.ace_music.sets[0].files.insert("model".into(), Source::File(named.clone()));
        keep_own_files(&mut s);
        assert_eq!(Resolved::new(&s).ace_music().unwrap(), named);
        assert!(s.model_sets.ace_music.sets[0].files.is_empty());
        // Installed, Default plays the download.
        assert_eq!(ACE_MUSIC.files[0].name, crate::audiocpp::PACKAGES[0], "the package the engine's port recommends");
        let p = ACE_MUSIC.file(&artlab, ACE_MUSIC.files[0].name);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, b"x").unwrap();
        assert_eq!(Resolved::new(&s).with_set(SetModel::AceMusic, Some(DEFAULT_SET)).ace_music().unwrap(), p);
    }

    #[test]
    fn finds_qwen_image_files_by_role() {
        let dir = tempfile::tempdir().unwrap();
        // The person's folder: a fine-tuned diffusion model and llama.cpp's Qwen3-VL files.
        for n in [
            "mmproj-Qwen3VL-8B-Instruct-F16.gguf",
            "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
            "qwen-image-2.1-UC-int8_convrot.safetensors",
            "qwen_image_2.1_vae_bf16.safetensors",
            "notes.txt",
        ] {
            std::fs::write(dir.path().join(n), b"x").unwrap();
        }
        let mut s = Settings { models_dir: dir.path().join("artlab"), model_folders: vec![dir.path().into()], ..Settings::default() };
        find_own(&mut s);
        let q = Resolved::new(&s).qwen_image().unwrap();
        let name = |p: &Path| p.file_name().unwrap().to_string_lossy().into_owned();
        assert_eq!(name(&q.diffusion), "qwen-image-2.1-UC-int8_convrot.safetensors");
        assert_eq!(name(&q.vae), "qwen_image_2.1_vae_bf16.safetensors");
        assert_eq!(name(&q.llm), "Qwen3VL-8B-Instruct-Q4_K_M.gguf");
        assert_eq!(name(&q.vision), "mmproj-Qwen3VL-8B-Instruct-F16.gguf");
        std::fs::remove_file(dir.path().join("mmproj-Qwen3VL-8B-Instruct-F16.gguf")).unwrap();
        let missing = Resolved::new(&s).qwen_image().unwrap_err();
        assert_eq!(missing.len(), 1);
        assert!(missing[0].contains("vision projector"), "{missing:?}");
    }

    #[test]
    fn model_folders_are_searched_with_their_subfolders() {
        let dir = tempfile::tempdir().unwrap();
        let (mine, artlab) = (dir.path().join("mine"), dir.path().join("artlab"));
        let write = |p: PathBuf| {
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, b"x").unwrap();
            p
        };
        // Deep down, as a download manager files them, and beside a LoRA and a hidden folder.
        let ace = write(mine.join("music/someone/ACE-Music-GGUF/ace-music-v1-flash-q8_0.gguf"));
        let deep = write(mine.join("a/b/c/qwen_image_2.1_bf16.safetensors"));
        let near = write(mine.join("z/qwen_image_2.1_int8.safetensors"));
        write(mine.join("Loras/qwen_image_2.1_style.safetensors"));
        write(mine.join(".cache/qwen_image_2.1_old.safetensors"));
        // artlab's downloads aren't the person's own: H3's text encoder is a Qwen3-VL, and there is no other here.
        write(MINIMAX_H3.file(&artlab, h3::ENCODER));
        let vae = write(artlab.join("own/qwen_image_2.1_vae.safetensors"));
        std::os::unix::fs::symlink(&mine, mine.join("a/round")).unwrap();
        let mut s = Settings { models_dir: artlab, model_folders: vec![mine.clone(), mine.join("a")], ..Settings::default() };
        find_own(&mut s);
        let r = Resolved::new(&s);
        assert_eq!(r.own_weights(), [near.clone(), deep, ace.clone(), vae.clone()]);
        assert_eq!(r.ace_music().unwrap(), ace);
        let q = r.role_files(SetModel::QwenImage, r.set(SetModel::QwenImage));
        assert_eq!(q.iter().map(|f| f.path.clone()).collect::<Vec<_>>(), [Some(near), Some(vae), None, None]);
        std::fs::create_dir_all(mine.join("lora")).unwrap();
        assert_eq!(r.lora_dir(SetModel::QwenImage), Some(mine.join("lora")));
    }

    #[test]
    fn finds_qwen_image_files_in_category_folders() {
        // The layout sd-server reads, with other models'
        // files beside the right ones.
        let dir = tempfile::tempdir().unwrap();
        for n in [
            "diffusion_models/moodyKrea2Mix_v3-Global-FP8.safetensors",
            "diffusion_models/qwen-image-2.1-UC-int8_convrot.safetensors",
            "vae/qwenImageVAE_BF16.safetensors",
            "vae/qwen_image_2.1_vae_bf16.safetensors",
            "text_encoders/qwen3VL4BAbliteratedComfyui_FP8.safetensors",
            "text_encoders/Qwen3VL-8B-Instruct-Q4_K_M.gguf",
            "text_encoders/mmproj-Qwen3VL-8B-Instruct-F16.gguf",
            "Anima-Base-1.0/qwen_image_vae.safetensors",
            "lora/qwen-image-2.1-style.safetensors",
        ] {
            let p = dir.path().join(n);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"x").unwrap();
        }
        let mut s = Settings { models_dir: dir.path().join("artlab"), model_folders: vec![dir.path().into()], ..Settings::default() };
        find_own(&mut s);
        let q = Resolved::new(&s).qwen_image().unwrap();
        let name = |p: &Path| p.file_name().unwrap().to_string_lossy().into_owned();
        assert_eq!(name(&q.diffusion), "qwen-image-2.1-UC-int8_convrot.safetensors");
        assert_eq!(name(&q.vae), "qwen_image_2.1_vae_bf16.safetensors");
        assert_eq!(name(&q.llm), "Qwen3VL-8B-Instruct-Q4_K_M.gguf");
        assert_eq!(name(&q.vision), "mmproj-Qwen3VL-8B-Instruct-F16.gguf");
    }

    #[test]
    fn a_file_of_ones_own_takes_a_downloads_place() {
        let dir = tempfile::tempdir().unwrap();
        let mine = dir.path().join("flux-2-klein-4b-Q4_K_M.gguf");
        std::fs::write(&mine, b"x").unwrap();
        let mut s = Settings { models_dir: dir.path().join("models"), ..Default::default() };
        let name = "flux-2-klein-4b-Q8_0.gguf";
        assert!(Resolved::new(&s).flux(name).starts_with(dir.path().join("models")));
        s.model_files.insert(own_key(FLUX2_KLEIN.id, name), mine.clone());
        assert_eq!(Resolved::new(&s).flux(name), mine);
        let row = status(&s).into_iter().find(|c| c.id == FLUX2_KLEIN.id).unwrap();
        assert!(!row.missing.iter().any(|m| m == name), "the own file counts: {:?}", row.missing);
        assert!(row.missing.iter().any(|m| m == "flux2-vae.safetensors"), "the rest is still missing");
    }

    #[test]
    fn a_set_fills_its_roles_and_leaves_the_rest_to_default() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("models");
        std::fs::create_dir_all(folder.join("diffusion_models")).unwrap();
        std::fs::create_dir_all(folder.join("text_encoders")).unwrap();
        for n in [
            "diffusion_models/qwen_image_2.1_int8_convrot.safetensors",
            "diffusion_models/moodyKrea2Mix_v3-Global-FP8.safetensors",
            "qwen_image_2.1_vae_bf16.safetensors",
            "text_encoders/Qwen3VL-8B-Instruct-Q4_K_M.gguf",
            "text_encoders/mmproj-Qwen3VL-8B-Instruct-F16.gguf",
        ] {
            std::fs::write(folder.join(n), b"x").unwrap();
        }
        let uc = dir.path().join("qwen-image-2.1-UC-int8_convrot.safetensors");
        std::fs::write(&uc, b"x").unwrap();
        let mut s = Settings { models_dir: dir.path().join("artlab"), ..Default::default() };
        s.model_folders = vec![folder];
        find_own(&mut s);
        let q = &mut s.model_sets.qwen_image;
        let i = q.add("Qwen-Image 2.1 UC");
        q.sets[i].files.insert("diffusion".into(), Source::File(uc.clone()));
        let r = Resolved::new(&s);
        let name = |p: &Path| p.file_name().unwrap().to_string_lossy().into_owned();
        assert_eq!(name(&r.qwen_image().unwrap().diffusion), "qwen_image_2.1_int8_convrot.safetensors");
        let uc_r = r.with_set(SetModel::QwenImage, Some("Qwen-Image 2.1 UC"));
        let files = uc_r.qwen_image().unwrap();
        assert_eq!((files.diffusion.clone(), name(&files.vae)), (uc.clone(), "qwen_image_2.1_vae_bf16.safetensors".into()));
        let roles = uc_r.role_files(SetModel::QwenImage, uc_r.set(SetModel::QwenImage));
        assert!(!roles[0].as_default && roles[1].as_default && roles.iter().all(|f| f.check.ok()));
        // A set that is gone: Default.
        assert_eq!(r.with_set(SetModel::QwenImage, Some("gone")).set(SetModel::QwenImage).name, "Default");
        // The file menu offers what could be a diffusion model, a file of another family last and marked.
        let c = candidates(r.own_weights(), SetModel::QwenImage, "diffusion");
        let names: Vec<_> = c.iter().map(|(p, _, _)| name(p)).collect();
        assert_eq!(names[names.len() - 1], "moodyKrea2Mix_v3-Global-FP8.safetensors");
        assert_eq!(c.last().unwrap().2, Check::Warn("Krea 2, not Qwen-Image 2.1".into()));
        assert!(names.contains(&"qwen_image_2.1_int8_convrot.safetensors".to_string()) && !names.iter().any(|n| n.contains("mmproj")));
        let v = candidates(r.own_weights(), SetModel::QwenImage, "vision");
        assert_eq!(v.len(), 1);
        // H3: artlab's downloads, missing here, say what installs them; a file of the person's own is used as is.
        let mut s2 = s.clone();
        let h = &mut s2.model_sets.h3;
        let j = h.add("Mine");
        h.sets[j].files.insert("fl2va".into(), Source::File(uc.clone()));
        h.in_use = "Mine".into();
        let missing = Resolved::new(&s2).h3(false, false).unwrap_err();
        assert!(missing.iter().all(|m| m.contains("install minimax-h3")) && missing.len() == 3, "{missing:?}");
        assert_eq!(check_file(SetModel::H3, "fl2va", &dir.path().join("nope.gguf")).ok(), false);
        assert!(matches!(check_file(SetModel::AceMusic, "model", &uc), Check::Missing(_)));
    }

    #[test]
    fn fast_draws_with_hyperflow_and_video_prefers_artlabs_sd_cpp() {
        let dir = tempfile::tempdir().unwrap();
        let s = Settings { models_dir: dir.path().join("m"), engines_dir: dir.path().join("e"), ..Settings::default() };
        for set in [&MINIMAX_H3, &MINIMAX_H3_REF, &HYPERFLOW_H3] {
            for f in set.files {
                let p = set.file(&s.models_dir, f.name);
                std::fs::create_dir_all(p.parent().unwrap()).unwrap();
                std::fs::write(p, b"x").unwrap();
            }
        }
        let r = Resolved::new(&s);
        let name = |references, fast| r.h3(references, fast).unwrap().transformer.file_name().unwrap().to_string_lossy().into_owned();
        assert_eq!(name(false, false), h3::FL2VA);
        assert_eq!(name(true, false), h3::REF2VA);
        assert_eq!(name(false, true), h3::FLASH_FL2VA);
        assert_eq!(name(true, true), h3::FLASH_REF2VA);
        assert!(r.h3_fast_is_flash() && r.h3_fast_lora() == Ok(None));
    }

    #[test]
    fn the_sets_base_recipes_are_the_engines_values() {
        let h3 = SetModel::H3.base_recipe();
        assert_eq!(h3.standard.steps, Some(crate::video::FULL_STEPS));
        // Fast: HyperFlow at 6 steps on its own schedule, which holds the shift (docs/video-studio.md#fast-is-hyperflow-h3-flash).
        assert_eq!((h3.fast.draw.steps, h3.fast.draw.shift), (Some(crate::video::FAST_STEPS), None));
        assert_eq!(h3.fast.way, Some(artlab_core::model_sets::FastWay::Turbo));
        for n in [4, 6, 8] {
            let s = artlab_core::model_sets::hyperflow_sigmas(n).unwrap();
            assert_eq!((s.len() as u32 - 1, s[0], *s.last().unwrap()), (n, 1.0, 0.0));
            assert!(s.windows(2).all(|w| w[0] > w[1]));
        }
        assert!(artlab_core::model_sets::hyperflow_sigmas(5).is_none());
        assert_eq!(SetModel::AceMusic.base_recipe().standard.steps, Some(crate::audiocpp::STEPS));
        assert_eq!(SetModel::Helper.base_recipe().helper.context, Some(crate::llama::CONTEXT));
    }
}
