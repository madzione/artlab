//! From what someone has to what they want: the steps Create runs (docs/architecture.md).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Have {
    Idea,
    Picture,
}

impl Have {
    pub const ALL: [Have; 2] = [Have::Idea, Have::Picture];
    pub fn label(self) -> &'static str {
        match self {
            Have::Idea => "Words",
            Have::Picture => "A picture",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Want {
    Picture,
    Prop,
    /// A prop sheet: one picture with a grid of separate props, split after the 3D model (docs/props-and-painting.md#prop-sheets).
    Props,
    Character,
    /// A piece of music from the Music studio (docs/music-studio.md): instrumental or sung, each try a version.
    Music,
    /// A video clip with sound from the Video studio (docs/video-studio.md): each try a version.
    Video,
    /// A record of the Music studio (docs/music-studio.md#records): a single, an EP or an album. Its covers are Picture versions; the songs
    /// are music assets of their own.
    Record,
    /// A film of the Video studio (docs/video-studio.md#films): a multi-shot film with shared look, pinned references,
    /// multiple video/audio tracks, and rendered cuts as Video versions.
    Film,
}

impl Want {
    /// Whether the 3D studio works with it (music, videos, records and films have studios of their own).
    pub fn in_3d(self) -> bool {
        !matches!(self, Want::Music | Want::Video | Want::Record | Want::Film)
    }

    /// Assets whose pictures the Image studio adds to: pictures of their own, and a record's covers.
    pub fn holds_pictures(self) -> bool {
        matches!(self, Want::Picture | Want::Record)
    }

    /// What Create offers (music is made in the Music studio, not in Create).
    pub const ALL: [Want; 4] = [Want::Picture, Want::Prop, Want::Props, Want::Character];

    pub fn label(self) -> &'static str {
        match self {
            Want::Picture => "Picture",
            Want::Prop => "Prop",
            Want::Props => "Prop sheet",
            Want::Character => "Character",
            Want::Music => "Music",
            Want::Video => "Video",
            Want::Record => "Record",
            Want::Film => "Film",
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            Want::Picture => "Only the picture. It can become a 3D model at any time.",
            Want::Prop => "A single thing as a 3D model with game-ready polygons.",
            Want::Props => "Nine things from one picture, each a 3D model of its own.",
            Want::Character => "A figure on two legs, with a skeleton and moves.",
            Want::Music => "A piece of music, with or without singing.",
            Want::Video => "A clip with sound.",
            Want::Record => "A single, an EP or an album with a cover.",
            Want::Film => "A multi-shot film with shared look, references, multiple tracks and rendered video.",
        }
    }

    /// Whose wording and tips in `prompt_recipes.json` it takes.
    pub fn goal(self) -> &'static str {
        match self {
            Want::Character => "character",
            Want::Prop => "prop",
            Want::Props => "set",
            Want::Picture | Want::Music | Want::Video | Want::Record | Want::Film => "picture",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum Step {
    /// Draw the picture from the description.
    Picture,
    /// Cut the subject out of its background.
    Cutout,
    /// Draw the back of the subject from the front cut-out, and cut it out (four-view builds, docs/four-views.md).
    Back,
    /// Build the 3D model (full detail).
    Model,
    /// Split a prop sheet's 3D model into its props, each stood up and turned to the front.
    Split,
    /// The old quick finish: post-replay decimation at a face count (triangles only).
    Finished,
    /// Game-ready: clean quads at a triangle budget, new UVs, baked colour/normal/metal-rough maps,
    /// real height, pivot on the floor, LODs for props.
    GameReady,
    /// A skeleton and skin weights for a character (skin-tokens.cpp).
    Rig,
    /// Preset moves played on the rig, one glTF animation each.
    Animate,
    /// A piece of music (`music-N.wav`), made by ACE Music V1 Flash or finished from another version (docs/music-studio.md).
    Music,
    /// A video clip with its sound (`video-N.mp4`), made by MiniMax H3 or finished from another version (docs/video-studio.md).
    Video,
}

impl Step {
    pub const ALL: [Step; 11] = [
        Step::Picture,
        Step::Cutout,
        Step::Back,
        Step::Model,
        Step::Split,
        Step::Finished,
        Step::GameReady,
        Step::Rig,
        Step::Animate,
        Step::Music,
        Step::Video,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Step::Picture => "Picture",
            Step::Cutout => "Cut-out",
            Step::Back => "Back and sides",
            Step::Model => "3D model",
            Step::Split => "Props",
            Step::Finished => "Quick finish",
            Step::GameReady => "Game-ready",
            Step::Rig => "Rig",
            Step::Animate => "Moves",
            Step::Music => "Music",
            Step::Video => "Video",
        }
    }

    /// Steps whose file is a 3D model, the most finished first (what the viewer shows).
    pub const MODELS: [Step; 6] = [Step::Animate, Step::Rig, Step::GameReady, Step::Finished, Step::Split, Step::Model];

    /// The step whose current file this step is built from (a prop sheet's Game-ready is built
    /// from its Split instead: see [`Step::input_for`]).
    pub fn input(self) -> Option<Step> {
        match self {
            Step::Picture | Step::Music | Step::Video => None,
            Step::Cutout => Some(Step::Picture),
            Step::Back | Step::Model => Some(Step::Cutout),
            Step::Split => Some(Step::Model),
            Step::Finished | Step::GameReady => Some(Step::Model),
            Step::Rig => Some(Step::GameReady),
            Step::Animate => Some(Step::Rig),
        }
    }

    /// The step this one is built from, for an asset made as `want`.
    pub fn input_for(self, want: Want) -> Option<Step> {
        match (self, want) {
            (Step::GameReady, Want::Props) => Some(Step::Split),
            _ => self.input(),
        }
    }

    /// Every step this one may be built from, the usual one first: a rig is made from the game-ready model or
    /// from the full 3D model as it is.
    pub fn sources_for(self, want: Want) -> Vec<Step> {
        match self {
            Step::Rig => vec![Step::GameReady, Step::Model],
            _ => self.input_for(want).into_iter().collect(),
        }
    }

    pub fn is_model(self) -> bool {
        Self::MODELS.contains(&self)
    }

    /// Whether this step needs the GPU (and so must not run beside another GPU step).
    pub fn uses_gpu(self) -> bool {
        matches!(self, Step::Picture | Step::Cutout | Step::Back | Step::Model | Step::Rig | Step::Music | Step::Video)
    }
}

/// Everything between `have` and `want`, in order.
pub fn plan_for(have: Have, want: Want) -> Vec<Step> {
    plan_with(have, want, false)
}

/// The same, with a back view (and sides) drawn for the 3D model when `four_views` is on. A prop sheet has no back of its own.
pub fn plan_with(have: Have, want: Want, four_views: bool) -> Vec<Step> {
    let wanted = |step: Step| match step {
        Step::Picture => have == Have::Idea && !matches!(want, Want::Music | Want::Video | Want::Film),
        Step::Cutout | Step::Model | Step::GameReady => matches!(want, Want::Prop | Want::Props | Want::Character),
        Step::Back => four_views && matches!(want, Want::Prop | Want::Character),
        Step::Split => want == Want::Props,
        Step::Rig | Step::Animate => want == Want::Character,
        Step::Music => want == Want::Music,
        Step::Video => matches!(want, Want::Video | Want::Film),
        // Only made when asked for by name.
        Step::Finished => false,
    };
    Step::ALL.into_iter().filter(|s| wanted(*s)).collect()
}

/// Why Create doesn't make `want` from `have`, or None when it does.
pub fn not_allowed(have: Have, want: Want) -> Option<&'static str> {
    Some(match want {
        Want::Video | Want::Film => "The Video studio makes videos and films.",
        Want::Record => "The Music studio keeps the records.",
        Want::Music if have == Have::Picture => "Music is made from words, in the Music studio.",
        Want::Picture if have == Have::Picture => "The picture is there already. Pick what to make from it.",
        _ => return None,
    })
}

/// The steps up to and including `last`; all of them when it isn't among them.
pub fn stop_after(steps: &[Step], last: Option<Step>) -> Vec<Step> {
    let end = steps.iter().position(|s| Some(*s) == last).map_or(steps.len(), |i| i + 1);
    steps[..end].to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    use Step::*;

    #[test]
    fn each_wish_has_its_steps() {
        let from_words = |want| plan_for(Have::Idea, want);
        assert_eq!(from_words(Want::Character), [Picture, Cutout, Model, GameReady, Rig, Animate]);
        assert_eq!(from_words(Want::Prop), [Picture, Cutout, Model, GameReady]);
        assert_eq!(from_words(Want::Props), [Picture, Cutout, Model, Split, GameReady]);
        assert_eq!(from_words(Want::Picture), [Picture]);
        assert_eq!((from_words(Want::Music), from_words(Want::Video)), (vec![Music], vec![Video]));
        assert_eq!(plan_for(Have::Picture, Want::Prop), [Cutout, Model, GameReady]);
        assert!(not_allowed(Have::Picture, Want::Picture).is_some() && not_allowed(Have::Idea, Want::Picture).is_none());
    }

    #[test]
    fn a_back_is_drawn_for_single_things_only() {
        let four = |want| plan_with(Have::Idea, want, true).contains(&Back);
        assert!(four(Want::Prop) && four(Want::Character) && !four(Want::Props) && !four(Want::Picture));
    }

    #[test]
    fn every_step_follows_what_it_is_built_from() {
        for want in Want::ALL {
            let plan = plan_for(Have::Idea, want);
            for (i, step) in plan.iter().enumerate().skip(1) {
                assert!(plan[..i].contains(&step.input_for(want).unwrap()), "{want:?}: {step:?}");
            }
        }
    }

    #[test]
    fn a_plan_can_end_early() {
        let all = plan_for(Have::Idea, Want::Prop);
        assert_eq!(stop_after(&all, Some(Cutout)), [Picture, Cutout]);
        assert_eq!(stop_after(&all, Some(Rig)), all);
        assert_eq!(stop_after(&all, None), all);
    }
}
