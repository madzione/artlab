//! Provenance: every file a step writes gets `<file>.provenance.json` beside it, recording the
//! engine, every model file (with hash and licence), the settings and the inputs. A PNG or GLB in a
//! folder remembers nothing; this record travels with it.

use std::path::{Path, PathBuf};

use anyhow::Result;
use chrono::{DateTime, Local};
use serde::{Deserialize, Serialize};

pub const SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LicenceClass {
    /// Commercial use allowed without revenue limits.
    CommercialClear,
    /// Usable, with conditions the record lists (bans, attribution, research licence on weights).
    Conditional,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Licence {
    pub component: String,
    pub licence: String,
    pub url: String,
    pub class: LicenceClass,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

fn lic(component: &str, licence: &str, url: &str, class: LicenceClass, note: Option<&str>) -> Licence {
    Licence { component: component.into(), licence: licence.into(), url: url.into(), class, note: note.map(Into::into) }
}

/// The reviewed licence of every component artlab can run.
pub fn licence_of(component: &str) -> Option<Licence> {
    use LicenceClass::*;
    Some(match component {
        "flux2-klein-4b" => lic(
            "FLUX.2 [klein] 4B + Qwen3-4B text encoder + FLUX.2 VAE",
            "Apache-2.0",
            "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B",
            CommercialClear,
            Some("The pictures you make are yours, commercial use included."),
        ),
        "qwen-image-2.1" => lic(
            "Qwen-Image 2.1 (pictures and edits) + Qwen3-VL 8B Instruct text encoder (Apache-2.0) + Qwen-Image 2.1 VAE",
            "Qwen Research License (the weights)",
            "https://huggingface.co/Qwen/Qwen-Image-2.1",
            CommercialClear,
            Some(
                "The non-commercial licence covers the model files: don't redistribute them or offer them as a commercial service. The pictures and edits made with them are yours to use.",
            ),
        ),
        "pixal3d-sv" => lic(
            "Pixal3D single-view flows and decoders (pixal3d.cpp GGUF)",
            "MIT",
            "https://huggingface.co/raven38/pixal3d-sv-q8_0-v1",
            CommercialClear,
            None,
        ),
        "dinov3" => lic(
            "DINOv3 ViT-L/16 image encoder (inside the Pixal3D set)",
            "DINOv3 License",
            "https://ai.meta.com/resources/models-and-libraries/dinov3-license/",
            CommercialClear,
            Some("Commercial use allowed. Bans military, nuclear, espionage, weapons and illegal uses."),
        ),
        "ben3" => lic(
            "BEN3 background remover (PramaLLC; open hypothesis generator, GGUF), image encoder fine-tuned from DINOv3 ViT-B/16",
            "MIT; DINOv3 License (encoder)",
            "https://huggingface.co/PramaLLC/BEN3",
            CommercialClear,
            Some("Commercial use allowed. Bans military, nuclear, espionage, weapons and illegal uses."),
        ),
        "sam3" => lic(
            "SAM 3 (Meta; finds and outlines things in a picture; sam3.cpp's GGML conversion)",
            "SAM License",
            "https://github.com/facebookresearch/sam3/blob/main/LICENSE",
            CommercialClear,
            Some("Commercial use allowed; bans military, nuclear, espionage and weapons uses. It claims nothing in the pictures."),
        ),
        "sam3.cpp" => lic("sam3.cpp (artlab's Vulkan build)", "MIT", "https://github.com/PABannier/sam3.cpp", CommercialClear, None),
        // Cut-outs made with the model used before BEN3 (docs/images-for-3d.md#cut-out).
        "birefnet" => lic("BiRefNet background remover (GGUF)", "MIT", "https://huggingface.co/ZhengPeng7/BiRefNet", CommercialClear, None),
        "stable-diffusion.cpp" => {
            lic("stable-diffusion.cpp", "MIT", "https://github.com/leejet/stable-diffusion.cpp", CommercialClear, None)
        }
        "pixal3d.cpp" => lic("pixal3d.cpp", "MIT", "https://github.com/raven38/pixal3d.cpp", CommercialClear, None),
        "hi3d" => lic(
            "Hi3D v1.0 refine (hi3d.cpp port; transformer_512 / transformer_1024 / vae), with DINOv2-large (Apache-2.0) and CLIP ViT-L/14 (MIT)",
            "Hi3D Open License Agreement 1.0",
            "https://huggingface.co/hi3d-official/Hi3Dv1.0",
            CommercialClear,
            Some(
                "Meshes it makes carry no duties (§9). \"Powered by Hi3D 1.0\" only for products that integrate Hi3D itself; a separate licence above 200,000 monthly users or USD 1 M monthly revenue.",
            ),
        ),
        "d3v3" => lic(
            "Direct3D-V3 1.1 refine (d3v3.cpp port; shape_transformers_512 / 1024 / 1536)",
            "MIT",
            "https://huggingface.co/wushuang98/Direct3D-V3-1.1",
            CommercialClear,
            None,
        ),
        "vecshape" => lic(
            "VecShape coarse shape (d3v3.cpp port; DiT and shape decoder), with DINOv2-large (Apache-2.0)",
            "MIT",
            "https://huggingface.co/wushuang98/VecShape",
            CommercialClear,
            None,
        ),
        "dinov3-vith16plus" => lic(
            "DINOv3 ViT-H+/16 image encoder (Direct3D-V3's)",
            "DINOv3 License",
            "https://ai.meta.com/resources/models-and-libraries/dinov3-license/",
            CommercialClear,
            Some("Commercial use allowed. Bans military, nuclear, espionage, weapons and illegal uses."),
        ),
        "ultratex" => lic(
            "UltraTex albedo and metallic/roughness LoRAs + foreground-aware FLUX.2 VAE decoder",
            "MIT",
            "https://www.modelscope.ai/models/Yibo-Zhang/UltraTex",
            CommercialClear,
            None,
        ),
        "flux2-klein-base-9b" => lic(
            "FLUX.2 [klein] base 9B (UltraTex's base model, GGUF by leejet)",
            "FLUX Non-Commercial License",
            "https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B",
            Conditional,
            Some(
                "The model itself is for non-commercial use only. Its outputs may be used for any purpose, commercial included (§2(d)), but running it for revenue-generating work counts as commercial use (§1(c)), and outputs need a review for unlawful content before they are shared (§2(e)).",
            ),
        ),
        "qwen3-8b" => lic(
            "Qwen3-8B (text encoder for FLUX.2 klein 9B; it only reads the empty prompt)",
            "Apache-2.0",
            "https://huggingface.co/Qwen/Qwen3-8B",
            CommercialClear,
            None,
        ),
        "autoremesher" => lic("AutoRemesher (quad remesher)", "MIT", "https://github.com/huxingyi/autoremesher", CommercialClear, None),
        "lato2" => lic(
            "LATO.2 v1.0+rl (triangle meshes; artlab's lato2.cpp port), with DINOv2-L/14 with registers (Apache-2.0)",
            "MIT",
            "https://huggingface.co/0x4c48/LATO.2",
            CommercialClear,
            None,
        ),
        "skin-tokens.cpp" => lic("skin-tokens.cpp", "Apache-2.0", "https://github.com/localai-org/skin-tokens.cpp", CommercialClear, None),
        "skintokens" => lic(
            "SkinTokens F16 weights (GGUF conversion of VAST-AI/SkinTokens)",
            "MIT",
            "https://huggingface.co/LocalAI-io/SkinTokens-GGUF",
            CommercialClear,
            None,
        ),
        "kimodo-clips" => lic(
            "Preset moves made with NVIDIA Kimodo",
            "NVIDIA Open Model License",
            "https://github.com/nv-tlabs/kimodo",
            CommercialClear,
            Some("NVIDIA claims no ownership of outputs; commercial use allowed."),
        ),
        "kimodo-soma-rp" => lic(
            "NVIDIA Kimodo SOMA-RP v1.1 (moves from a sentence; GGML conversion by LocalAI)",
            "NVIDIA Open Model License",
            "https://huggingface.co/LocalAI-io/Kimodo-SOMA-RP-v1.1-GGML",
            CommercialClear,
            Some("NVIDIA claims no ownership of outputs; commercial use allowed."),
        ),
        "llama-3-kimodo" => lic(
            "Kimodo's text encoder (LLM2Vec on Meta Llama 3 8B; GGML conversion by LocalAI)",
            "Meta Llama 3 Community License + MIT (LLM2Vec adapters)",
            "https://huggingface.co/LocalAI-io/Llama-3-Kimodo-GGML",
            Conditional,
            Some("Built with Meta Llama 3. It only reads the sentence; services with over 700 million monthly users need Meta's licence."),
        ),
        "kimodo.cpp" => lic("kimodo.cpp", "Apache-2.0", "https://github.com/localai-org/kimodo.cpp", CommercialClear, None),
        "unimate" => lic(
            "UniMate v3 (moves for any skeleton; artlab's unimate.cpp port of the EMA weights)",
            "CC BY-NC 4.0 (the weights)",
            "https://huggingface.co/Linzhan/UniMate",
            CommercialClear,
            Some(
                "The non-commercial licence covers the model files: don't redistribute them or offer them as a commercial service. The moves made with them are yours to use.",
            ),
        ),
        "flan-t5-base" => {
            lic("flan-t5-base text encoder (UniMate's)", "Apache-2.0", "https://huggingface.co/google/flan-t5-base", CommercialClear, None)
        }
        "unimate.cpp" => lic(
            "unimate.cpp (artlab's port of UniMate, MIT)",
            "Apache-2.0",
            "https://github.com/Friedrich-M/UniMate",
            CommercialClear,
            None,
        ),
        "real-esrgan" => {
            lic("Real-ESRGAN x4plus (upscaler)", "BSD-3-Clause", "https://github.com/xinntao/Real-ESRGAN", CommercialClear, None)
        }
        "wtivo-cli" => lic(
            "wtivo-cli (artlab's port of WTiVo: CelloCut's graph cut and FaithC's contouring; on CGAL, OpenVDB, oneTBB)",
            "GPL-3.0-or-later (the program, through CGAL's triangulation); its sources Apache-2.0",
            "https://github.com/Mstafa-awad/WTiVo-WatertightVoxel",
            CommercialClear,
            Some("A clean-up tool run as a separate program: the meshes it makes carry no licence duties."),
        ),
        "xatlas" => lic("xatlas (UV unwrapping, vendored)", "MIT", "https://github.com/jpcy/xatlas", CommercialClear, None),
        // docs/music-studio.md#the-licence-of-ace-music-v1-flash.
        "ace-music-v1-flash" => lic(
            "ACE Music v1 Flash (looped language model from Qwen3.5-2B-Base, DiT, stereo decoder; audio.cpp GGUF)",
            "ACE Music v1 Flash Community License Agreement (the weights)",
            "https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE",
            Conditional,
            Some(
                "TimeDomain claims no rights in the music you make; commercial use allowed. Not to be used to train other AI models (§5.3). Products that use the model show \"ACE Music\" linked to https://acemusic.ai (§3); above USD 500,000 yearly revenue, or for a product made mainly for generating music for others, a separate licence (§4).",
            ),
        ),
        "audio.cpp" => {
            lic("audio.cpp (audiocpp_cli, ShugoAI)", "Apache-2.0", "https://github.com/0xShug0/audio.cpp", CommercialClear, None)
        }
        // Separate in the Music studio: BS-RoFormer-SW six-stem (docs/music-studio.md#separate).
        "bs-roformer-sw" => lic(
            "BS-RoFormer-SW six-stem (vocals, drums, bass, guitar, piano, other; audio.cpp GGUF)",
            "Not stated (community checkpoint)",
            "https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/BS-RoFormer-SW-GGUF",
            Conditional,
            Some(
                "The upstream BS-RoFormer-SW checkpoint does not state a weights licence. Check rights before commercial use; separated stems also carry the rights of the source audio.",
            ),
        ),
        // Voice conversion in the Music studio: SoulX-Singer SVC (docs/music-studio.md#voice-conversion).
        "soulx-singer-svc" => lic(
            "SoulX-Singer SVC (Soul AI Lab; bundles Whisper-base MIT and RMVPE MIT; audio.cpp GGUF)",
            "Apache-2.0",
            "https://huggingface.co/Soul-AILab/SoulX-Singer",
            CommercialClear,
            Some("Commercial use allowed under Apache-2.0; do not imitate real singers without consent."),
        ),
        // Voice designer in the Music studio: Qwen3-TTS 12Hz 1.7B VoiceDesign (docs/music-studio.md#voice-designer).
        "qwen3-tts-voicedesign" => lic(
            "Qwen3-TTS 12Hz 1.7B VoiceDesign (Qwen / Alibaba Group; audio.cpp GGUF)",
            "Apache-2.0",
            "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
            CommercialClear,
            Some("Commercial use allowed under Apache-2.0."),
        ),
        // Finish in the Music studio: trim, fades, loop, loudness (docs/music-studio.md).
        "artlab-sound" => lic("artlab's own sound finishing (trim, fades, loop, loudness)", "Apache-2.0", "", CommercialClear, None),
        // docs/video-studio.md#before-you-use-it-the-licence.
        "minimax-h3" => lic(
            "MiniMax H3 (33B omni-modal DiT, pruned; Qwen3-VL-32B encoder; video and audio VAEs; leejet's GGUFs)",
            "MiniMax H3 Community License Agreement (the weights and their derivatives)",
            "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE",
            Conditional,
            Some(
                "Granted outside the EU, UK, US and South Korea; there only with MiniMax's licence. MiniMax claims no rights in the videos; commercial use allowed (ask MiniMax above USD 20 M yearly revenue; a commercial product shows \"MiniMax H3\" in its UI). Label videos as machine-made when you post them publicly; don't use them to train other AI models (§V.3).",
            ),
        ),
        "ffmpeg" => lic(
            "FFmpeg (video encoding and decoding, comes with artlab)",
            "GPL-2.0-or-later (as built, with x264)",
            "https://ffmpeg.org/legal.html",
            CommercialClear,
            Some("A separate program: the videos it writes carry no licence duties."),
        ),
        // Finish in the Video studio: trim, loop, soundtrack (docs/video-studio.md).
        "artlab-video" => lic("artlab's own video finishing (trim, loop, soundtrack)", "Apache-2.0", "", CommercialClear, None),
        // Upscale in the Video studio: the community latent upscaler for H3 (LBH-123-AI, docs/video-studio.md).
        "h3-latent-upscaler" => lic(
            "MiniMax H3 latent upscaler (3D conv, LBH-123-AI)",
            "Apache-2.0",
            "https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler",
            CommercialClear,
            None,
        ),
        // Upscale to 1080p/1440p in the Video studio (docs/video-studio.md#redrawing-in-1080p-and-1440p): one LoRA merged from the Open-H3
        // refiner, lightx2v Turbo v1.2 and LMS Sharp v1.0, a derivative of MiniMax H3.
        "open-h3-regen2k" => lic(
            "Open-H3-Regenerate-2K LoRA (NVIDIA Sana team; with lightx2v Turbo and LMS Sharp merged in)",
            "MiniMax H3 Community License",
            "https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K",
            Conditional,
            Some(
                "A derivative of MiniMax H3: the same terms as H3 (territory, the MiniMax H3 credit, no training of other models on the outputs).",
            ),
        ),
        // Quick upscale in the Video studio (docs/video-studio.md#quick-upscale).
        "relayvsr" => lic("RelayVSR ×2 (video upscaler)", "Apache-2.0", "https://github.com/kopperx/RelayVSR", CommercialClear, None),
        _ => return None,
    })
}

/// Every key [`licence_of`] knows.
const KEYS: &[&str] = &[
    "flux2-klein-4b",
    "qwen-image-2.1",
    "pixal3d-sv",
    "dinov3",
    "ben3",
    "sam3",
    "sam3.cpp",
    "birefnet",
    "stable-diffusion.cpp",
    "pixal3d.cpp",
    "hi3d",
    "d3v3",
    "vecshape",
    "dinov3-vith16plus",
    "ultratex",
    "flux2-klein-base-9b",
    "qwen3-8b",
    "autoremesher",
    "lato2",
    "skin-tokens.cpp",
    "skintokens",
    "kimodo-clips",
    "kimodo-soma-rp",
    "llama-3-kimodo",
    "kimodo.cpp",
    "unimate",
    "flan-t5-base",
    "unimate.cpp",
    "real-esrgan",
    "wtivo-cli",
    "xatlas",
    "ace-music-v1-flash",
    "audio.cpp",
    "bs-roformer-sw",
    "soulx-singer-svc",
    "qwen3-tts-voicedesign",
    "artlab-sound",
    "minimax-h3",
    "ffmpeg",
    "artlab-video",
    "h3-latent-upscaler",
    "open-h3-regen2k",
    "relayvsr",
];

/// A licence from an older record, replaced by today's reviewed one for the same component (a corrected
/// note or class must not keep travelling down the chain from files made before the correction).
fn current(l: Licence) -> Licence {
    KEYS.iter().filter_map(|k| licence_of(k)).find(|m| m.component == l.component).unwrap_or(l)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FileRef {
    pub path: PathBuf,
    pub sha256: String,
}

impl FileRef {
    pub fn of(path: &Path) -> Result<Self> {
        Ok(Self { path: path.to_path_buf(), sha256: crate::hash::sha256_file(path)? })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelFile {
    pub role: String,
    pub file: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub schema_version: u32,
    pub tool: String,
    pub created: DateTime<Local>,
    pub step: String,
    pub engine: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_version: Option<String>,
    pub output: FileRef,
    #[serde(default)]
    pub inputs: Vec<FileRef>,
    #[serde(default)]
    pub models: Vec<ModelFile>,
    pub licences: Vec<Licence>,
    /// The weakest class among `licences`.
    pub licence_class: LicenceClass,
    pub settings: serde_json::Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
}

impl Record {
    pub fn new(step: &str, engine: &str, output: FileRef, licence_keys: &[&str], settings: serde_json::Value) -> Self {
        let licences: Vec<Licence> = licence_keys.iter().filter_map(|k| licence_of(k)).collect();
        let licence_class = if licences.iter().all(|l| l.class == LicenceClass::CommercialClear) {
            LicenceClass::CommercialClear
        } else {
            LicenceClass::Conditional
        };
        Self {
            schema_version: SCHEMA_VERSION,
            tool: format!("artlab {}", env!("CARGO_PKG_VERSION")),
            created: Local::now(),
            step: step.into(),
            engine: engine.into(),
            engine_version: None,
            output,
            inputs: Vec::new(),
            models: Vec::new(),
            licences,
            licence_class,
            settings,
            seconds: None,
        }
    }

    /// Where the record for `output` lives.
    pub fn path_for(output: &Path) -> PathBuf {
        let mut s = output.as_os_str().to_owned();
        s.push(".provenance.json");
        PathBuf::from(s)
    }

    /// The record for `output`, if it has a readable one.
    pub fn read(output: &Path) -> Option<Self> {
        serde_json::from_str(&std::fs::read_to_string(Self::path_for(output)).ok()?).ok()
    }

    /// The input paths recorded for `output` (empty when it has no record).
    pub fn inputs_of(output: &Path) -> Vec<PathBuf> {
        Self::read(output).map(|r| r.inputs.into_iter().map(|i| i.path).collect()).unwrap_or_default()
    }

    /// Take over the licences recorded for `input` that this record doesn't list yet: what an input
    /// was made with travels on (pixels a research-licensed model drew stay in the textures).
    pub fn inherit_licences(&mut self, input: &Path) {
        let Some(rec) = std::fs::read_to_string(Self::path_for(input)).ok().and_then(|s| serde_json::from_str::<Record>(&s).ok()) else {
            return;
        };
        for l in rec.licences {
            self.push_licence(current(l));
        }
    }

    /// Add the licence of one more component (see [`licence_of`]).
    pub fn add_licence(&mut self, key: &str) {
        if let Some(l) = licence_of(key) {
            self.push_licence(l);
        }
    }

    fn push_licence(&mut self, l: Licence) {
        if l.class != LicenceClass::CommercialClear {
            self.licence_class = LicenceClass::Conditional;
        }
        if !self.licences.iter().any(|m| m.component == l.component) {
            self.licences.push(l);
        }
    }

    pub fn write(&self) -> Result<PathBuf> {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let path = Self::path_for(&self.output.path);
        let mut tmp = path.as_os_str().to_os_string();
        tmp.push(format!(".{}-{}.tmp", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        let tmp = PathBuf::from(tmp);
        let json = serde_json::to_string_pretty(self)?;
        let res = std::fs::write(&tmp, json).and_then(|_| std::fs::rename(&tmp, &path));
        if let Err(e) = res {
            std::fs::remove_file(&tmp).ok();
            return Err(e.into());
        }
        Ok(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_classifies_and_writes() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("x.png");
        std::fs::write(&out, b"png").unwrap();
        let r = Record::new(
            "picture",
            "sd-cli",
            FileRef::of(&out).unwrap(),
            &["flux2-klein-4b", "stable-diffusion.cpp"],
            serde_json::json!({}),
        );
        assert_eq!(r.licence_class, LicenceClass::CommercialClear);
        assert_eq!(r.licences.len(), 2);
        let p = r.write().unwrap();
        assert!(p.ends_with("x.png.provenance.json"));
        let back: Record = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
        assert_eq!(back, r);
    }

    #[test]
    fn licences_travel_from_inputs() {
        let dir = tempfile::tempdir().unwrap();
        let (edit, model) = (dir.path().join("back.png"), dir.path().join("model.glb"));
        std::fs::write(&edit, b"png").unwrap();
        std::fs::write(&model, b"glb").unwrap();
        Record::new("back", "sd-cli", FileRef::of(&edit).unwrap(), &["flux2-klein-base-9b", "stable-diffusion.cpp"], serde_json::json!({}))
            .write()
            .unwrap();
        let mut r = Record::new(
            "model",
            "trellis-cli",
            FileRef::of(&model).unwrap(),
            &["pixal3d.cpp", "stable-diffusion.cpp"],
            serde_json::json!({}),
        );
        assert_eq!(r.licence_class, LicenceClass::CommercialClear);
        r.inherit_licences(&edit);
        r.inherit_licences(&dir.path().join("no-record.png"));
        assert_eq!(r.licence_class, LicenceClass::Conditional);
        assert_eq!(r.licences.len(), 3);
    }

    #[test]
    fn older_records_get_todays_licence_text() {
        let dir = tempfile::tempdir().unwrap();
        let (pic, model) = (dir.path().join("picture.png"), dir.path().join("model.glb"));
        std::fs::write(&pic, b"png").unwrap();
        std::fs::write(&model, b"glb").unwrap();
        // An older record, from when Qwen-Image 2.1's weights licence was put on its outputs.
        let mut old = Record::new("picture", "sd-cli", FileRef::of(&pic).unwrap(), &["qwen-image-2.1"], serde_json::json!({}));
        old.licences[0].class = LicenceClass::Conditional;
        old.licences[0].note = Some("Research and non-commercial use only".into());
        old.licence_class = LicenceClass::Conditional;
        old.write().unwrap();
        let mut r = Record::new("model", "trellis-cli", FileRef::of(&model).unwrap(), &["pixal3d.cpp"], serde_json::json!({}));
        r.inherit_licences(&pic);
        assert_eq!(r.licence_class, LicenceClass::CommercialClear);
        assert_eq!(r.licences[1], licence_of("qwen-image-2.1").unwrap());
    }

    #[test]
    fn keys_match_every_licence_arm() {
        let mut seen = std::collections::HashSet::new();
        for &k in KEYS {
            assert!(seen.insert(k), "duplicate key in provenance::KEYS: {k}");
            assert!(licence_of(k).is_some(), "provenance::KEYS entry has no licence_of arm: {k}");
        }
        // Parse every `"key" => Some(Licence` match arm inside `fn licence_of` so KEYS never drifts.
        let src = include_str!("provenance.rs");
        let start = src.find("pub fn licence_of(").unwrap();
        let end = src[start..].find("const KEYS:").unwrap() + start;
        let body = &src[start..end];
        for line in body.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix('"')
                && let Some((key, after)) = rest.split_once("\" =>")
                && after.contains("Some(")
            {
                assert!(seen.contains(key), "licence_of({key:?}) is missing from provenance::KEYS");
            }
        }
    }
}
