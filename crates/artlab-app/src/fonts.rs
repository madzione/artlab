//! Fallback fonts for scripts Fira Sans lacks (docs/video-studio.md): the prompt helper, lyrics and spoken lines come in
//! any language, and a character no font has is drawn as an empty box. The system's own fonts are used, found
//! through fontconfig; nothing is bundled (a Chinese/Japanese/Korean face alone is 19 MB).

use std::path::PathBuf;
use std::process::Command;

use bevy_egui::egui;
use skrifa::MetadataProvider;

/// A script: its name, a character only its fonts have, and fontconfig's language for it (which Han forms).
const SCRIPTS: [(&str, char, &str); 7] = [
    ("Chinese, Japanese", '森', "zh-cn"),
    ("Korean", '한', "ko"),
    ("Arabic", 'ع', "ar"),
    ("Hebrew", 'א', "he"),
    ("Thai", 'ก', "th"),
    ("Devanagari", 'क', "hi"),
    ("Bengali", 'ক', "bn"),
];

/// Where a Chinese/Japanese/Korean font usually is, when fontconfig's `fc-match` isn't there to ask.
const USUAL: [&str; 4] = [
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/google-noto-sans-cjk-fonts/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
];

/// Whether face `index` of `bytes` is a font egui can read (it panics on one it can't) that draws `c`.
fn draws(bytes: &[u8], index: u32, c: char) -> bool {
    skrifa::FontRef::from_index(bytes, index).is_ok_and(|f| f.charmap().map(c).is_some() && f.outline_glyphs().format().is_some())
}

/// fontconfig's answer, `FILE|INDEX`.
fn parse(answer: &str) -> Option<(PathBuf, u32)> {
    let (file, index) = answer.trim().rsplit_once('|')?;
    // The upper half of the index names a variable font's instance.
    Some((PathBuf::from(file), index.parse::<u32>().ok()? & 0xffff))
}

fn ask(c: char, lang: &str) -> Option<(PathBuf, u32)> {
    let pattern = format!("sans:lang={lang}:charset={:x}", c as u32);
    let out = Command::new("fc-match").args(["-f", "%{file}|%{index}"]).arg(pattern).output().ok()?;
    parse(&String::from_utf8_lossy(&out.stdout))
}

/// Puts the system's fonts for [`SCRIPTS`] behind every family of `fonts`.
pub fn add_fallbacks(fonts: &mut egui::FontDefinitions) {
    let mut have: Vec<(String, std::sync::Arc<egui::FontData>)> = Vec::new();
    for (script, c, lang) in SCRIPTS {
        if have.iter().any(|(_, f)| draws(&f.font, f.index, c)) {
            continue;
        }
        let found = ask(c, lang).into_iter().chain(USUAL.iter().map(|p| (PathBuf::from(p), 0))).find_map(|(file, index)| {
            let bytes = std::fs::read(&file).ok()?;
            draws(&bytes, index, c).then(|| egui::FontData { index, ..egui::FontData::from_owned(bytes) })
        });
        match found {
            Some(f) => have.push((format!("system-{lang}"), f.into())),
            None => tracing::warn!("No font on this system draws {script} text (Noto Sans and Noto Sans CJK would)"),
        }
    }
    for (name, data) in have {
        fonts.font_data.insert(name.clone(), data);
        for keys in fonts.families.values_mut() {
            keys.push(name.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fontconfig_answers() {
        assert_eq!(parse("/usr/share/fonts/a|b.ttc|2\n"), Some((PathBuf::from("/usr/share/fonts/a|b.ttc"), 2)));
        assert_eq!(parse("/f/Var.ttf|65536"), Some((PathBuf::from("/f/Var.ttf"), 0)));
        assert_eq!(parse(""), None);
    }

    #[test]
    fn only_fonts_that_draw_the_character_count() {
        let fira = include_bytes!("../assets/fonts/FiraSans-Regular.ttf");
        assert!(draws(fira, 0, 'a'));
        assert!(!draws(fira, 0, '森'));
        assert!(!draws(b"not a font", 0, 'a'));
    }
}
