//! Words around someone's own words: what Create adds to a description, its tips and its warnings (`assets/prompt_recipes.json`),
//! and what the picture models are asked when they draw a back, a side or a straight front (docs/four-views.md).

use std::collections::BTreeMap;
use std::sync::OnceLock;

use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct Recipes {
    pub goals: BTreeMap<String, Goal>,
    warnings: Vec<Warning>,
}

#[derive(Debug, Deserialize)]
pub struct Goal {
    pub label: String,
    /// Goes behind the description.
    #[serde(default)]
    pub add: String,
    pub tips: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct Warning {
    goals: Vec<String>,
    words: Vec<String>,
    say: String,
}

/// What the picture engine is asked when it draws the back from the front. It names no parts: naming a part
/// summons it, even on subjects that have none. The outline must stay, because the build puts both pictures on one shape.
pub const BACK_PROMPT: &str = "Show the subject of the reference image from directly behind. Only the viewpoint changes: the \
camera now stands on the opposite side, at the same height and the same distance. The subject keeps its pose and proportions \
and takes up exactly the same area of the frame: its top, its bottom and both its sides lie on the same lines as in the \
reference, and its silhouette is equally wide at every height. Draw only the rear side of the parts visible in the reference, \
add none, and stop where the reference stops. Colours, materials and design match the reference. Flat even lighting, plain \
light grey background.";

/// What the picture engine is asked when it draws a straight front from a picture that may not be
/// one (docs/four-views.md): a three-quarter photo from above, a flat thing seen at an angle. FLUX.2 klein
/// thinks in the object's own front, back and sides (it drew a sandal's heel as its "back"), so
/// "its own front at eye level" gives the view the four-view rig is built around.
pub const FRONT_PROMPT: &str = "The same subject as in the reference image, seen straight from its own front at eye level: \
the camera is level with the middle of the subject and faces the subject's front squarely. Not from above, not from below, \
not from the side or at an angle. The whole subject is visible and upright. Keep the colours, materials, design and \
proportions consistent with the reference. Flat even lighting, plain light grey background.";

/// The straight front for a character (docs/four-views.md#why-a-t-pose): in a T-pose. Pixal3D's four-view build averages
/// every picture into every point; arms that hang by the body in the side views but are spread in
/// the front grew a second, horizontal pair of arms (a T-pose is what its multi-view flows expect).
/// Drawn with Qwen-Image 2.1 from an A-pose picture, this kept the face, hair and proportions.
pub const TPOSE_FRONT_PROMPT: &str = "The same character as in the reference image, now standing in a T-pose: both arms \
stretched straight out to the sides at shoulder height, horizontal, palms facing down, fingers straight; legs straight. Seen \
straight from the front at eye level, the whole body visible and nothing cropped, centred. Keep the face, hair, body \
proportions, colours, materials and design exactly as in the reference. Flat even lighting, plain light grey background.";

/// What the picture engine is asked when it draws a side from the front cut-out (docs/four-views.md). `left`
/// is the subject's own left, seen from azimuth 90: the subject faces the left edge of the picture.
/// Unlike the back, only the height is kept: asking for the same outline made FLUX.2 klein draw the
/// front again (a chest, lock and all); "strict side view, not three-quarter" stops half-turns.
pub fn side_prompt(left: bool) -> String {
    side_prompt_from(SIDE_PROMPT, left)
}

/// The side wording with `{side}` standing for "left" or "right" (Views → Side wording, docs/four-views.md#prompts-for-the-sides).
pub const SIDE_PROMPT: &str = "The same subject as in the reference image, seen from its side: the camera has moved exactly 90 \
    degrees around the subject to the subject's own {side}. A strict side view, not a three-quarter view: the subject faces the \
    {side} edge of the picture, and the side that faced the camera in the reference is not visible. The subject is as tall as in \
    the reference and at the same height in the frame; its width is now its depth seen from the side. Keep the pose, \
    proportions, colours, materials and design consistent with the reference. Flat even lighting, plain light grey background.";

/// `template` with every `{side}` replaced (a wording without it gets " Seen from the subject's own {side}." added).
pub fn side_prompt_from(template: &str, left: bool) -> String {
    let side = if left { "left" } else { "right" };
    let t = template.trim();
    if t.contains("{side}") { t.replace("{side}", side) } else { format!("{t} Seen from the subject's own {side}.") }
}

/// The seed a back is drawn with unless another is asked for.
pub const BACK_SEED: u64 = 3;

pub fn recipes() -> &'static Recipes {
    static READ: OnceLock<Recipes> = OnceLock::new();
    READ.get_or_init(|| serde_json::from_str(include_str!("../../../assets/prompt_recipes.json")).expect("prompt_recipes.json is valid"))
}

/// The words of a text on one line, with single spaces.
pub fn normalize(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// What is sent to the picture model: the description and, unless `use_recipe` is off, what its goal adds.
pub fn compose_prompt(text: &str, goal: &str, use_recipe: bool) -> String {
    let mut prompt = normalize(text);
    let add = recipes().goals.get(goal).map_or("", |g| &g.add);
    if use_recipe && !add.is_empty() {
        if !prompt.is_empty() {
            prompt += if prompt.ends_with(['.', '!', '?', ',', ';', ':']) { " " } else { ", " };
        }
        prompt += add;
    }
    prompt
}

/// The tips for a goal.
pub fn tips(goal: &str) -> Vec<String> {
    recipes().goals.get(goal).map(|g| g.tips.clone()).unwrap_or_default()
}

/// The words of `text` that make trouble for a goal, each with what to say about it. One word per warning is enough.
pub fn trouble_for(text: &str, goal: &str) -> Vec<(String, String)> {
    // Whole words only, whatever stands between them: "tail" isn't in "detailed".
    let padded = |s: &str| {
        let words: Vec<String> = s
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-')
            .filter(|w| !w.is_empty())
            .map(str::to_owned)
            .collect();
        format!(" {} ", words.join(" "))
    };
    let text = padded(text);
    let said = |w: &&String| text.contains(&padded(w));
    recipes()
        .warnings
        .iter()
        .filter(|w| w.goals.iter().any(|g| g == goal))
        .filter_map(|w| Some((w.words.iter().find(said)?.clone(), w.say.clone())))
        .collect()
}

/// A prop sheet's names, from a description that lists the props in reading order ("medieval
/// props: a wooden barrel, a crate and an iron anvil" → wooden_barrel, crate, iron_anvil). Empty
/// when it doesn't read as a list.
pub fn sheet_names(description: &str) -> Vec<String> {
    let text = description.rsplit_once(':').map(|(_, list)| list).unwrap_or(description);
    let items: Vec<String> = text
        .split([',', ';', '\n'])
        .flat_map(|part| part.split(" and "))
        .map(|item| {
            let words: Vec<&str> = item.split_whitespace().collect();
            let skip = words.iter().take_while(|w| matches!(w.to_lowercase().as_str(), "a" | "an" | "the" | "one" | "and")).count();
            crate::library::slug(&words[skip..].join(" "), 32).replace('-', "_")
        })
        .filter(|n| !n.is_empty())
        .collect();
    if items.len() < 2 { Vec::new() } else { items }
}

#[cfg(test)]
mod tests {
    #[test]
    fn side_wording_template() {
        // The same words as before the wording became a template (docs/four-views.md).
        let left = super::side_prompt(true);
        assert!(left.contains("exactly 90 degrees around the subject to the subject's own left. A strict side view"), "{left}");
        assert!(left.contains("faces the left edge of the picture"));
        assert!(!left.contains("{side}") && !left.contains("  "));
        assert!(super::side_prompt(false).contains("own right."));
        assert_eq!(super::side_prompt_from("a cat from its {side}", false), "a cat from its right");
        assert_eq!(super::side_prompt_from("a cat", true), "a cat Seen from the subject's own left.");
    }

    use super::*;

    #[test]
    fn sheet_names_from_a_list() {
        assert_eq!(sheet_names("medieval props: a wooden barrel, a crate and an iron anvil"), ["wooden_barrel", "crate", "iron_anvil"]);
        assert!(sheet_names("nine medieval props").is_empty());
    }

    #[test]
    fn every_wish_has_words_of_its_own() {
        for want in crate::plan::Want::ALL {
            assert!(!tips(want.goal()).is_empty(), "{want:?}");
        }
        assert!(compose_prompt("a knight", "character", true).contains("A-pose"));
        assert!(recipes().warnings.iter().flat_map(|w| &w.goals).all(|g| recipes().goals.contains_key(g)));
    }

    #[test]
    fn a_description_is_tidied_and_added_to() {
        let add = &recipes().goals["prop"].add;
        assert_eq!(compose_prompt(" an oak\n barrel ", "prop", true), format!("an oak barrel, {add}"));
        assert_eq!(compose_prompt("An oak barrel.", "prop", true), format!("An oak barrel. {add}"));
        assert_eq!(compose_prompt("an oak barrel", "prop", false), "an oak barrel");
        assert_eq!(compose_prompt("an oak  barrel", "picture", true), "an oak barrel");
    }

    #[test]
    fn warnings_go_by_whole_words() {
        let words = |text: &str, goal: &str| trouble_for(text, goal).into_iter().map(|t| t.0).collect::<Vec<_>>();
        assert_eq!(words("A detailed elf in a Cape, holding a lamp", "character"), ["cape", "holding"]);
        assert_eq!(words("an escape artist", "character"), Vec::<String>::new());
        assert_eq!(words("a lantern with a long\n dress", "prop"), Vec::<String>::new());
        assert_eq!(words("a pile of coins", "prop"), ["pile of"]);
    }
}
