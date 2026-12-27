//! Names a game engine knows for the bones of a human rig (docs/rig-and-moves.md#the-rig): Unity's Humanoid set, which Godot's
//! profile nearly shares. The engines map a skeleton by these names; skin-tokens.cpp's are `bone_0…N`.

use crate::motion::SOMA77;
use crate::retarget::Skeleton;

/// SOMA's joint and Unity's bone, for the middle of the body.
const MIDDLE: [(&str, &str); 7] = [
    ("Hips", "Hips"),
    ("Spine1", "Spine"),
    ("Spine2", "Chest"),
    ("Chest", "UpperChest"),
    ("Neck1", "Neck"),
    ("Neck2", "Neck"),
    ("Head", "Head"),
];
/// The same for what comes in pairs, without its `Left` or `Right`. A finger's bones go by the joint each starts at.
const PAIRED: [(&str, &str); 23] = [
    ("Shoulder", "Shoulder"),
    ("Arm", "UpperArm"),
    ("ForeArm", "LowerArm"),
    ("Hand", "Hand"),
    ("Leg", "UpperLeg"),
    ("Shin", "LowerLeg"),
    ("Foot", "Foot"),
    ("ToeBase", "Toes"),
    ("HandThumb1", "ThumbProximal"),
    ("HandThumb2", "ThumbIntermediate"),
    ("HandThumb3", "ThumbDistal"),
    ("HandIndex2", "IndexProximal"),
    ("HandIndex3", "IndexIntermediate"),
    ("HandIndex4", "IndexDistal"),
    ("HandMiddle2", "MiddleProximal"),
    ("HandMiddle3", "MiddleIntermediate"),
    ("HandMiddle4", "MiddleDistal"),
    ("HandRing2", "RingProximal"),
    ("HandRing3", "RingIntermediate"),
    ("HandRing4", "RingDistal"),
    ("HandPinky2", "LittleProximal"),
    ("HandPinky3", "LittleIntermediate"),
    ("HandPinky4", "LittleDistal"),
];

/// Unity's name for a SOMA joint, if it has one.
pub fn unity_name(soma: &str) -> Option<String> {
    let find = |table: &[(&str, &'static str)], joint: &str| table.iter().find(|(s, _)| *s == joint).map(|(_, u)| *u);
    if let Some(u) = find(&MIDDLE, soma) {
        return Some(u.to_string());
    }
    ["Left", "Right"].iter().find_map(|side| Some(format!("{side}{}", find(&PAIRED, soma.strip_prefix(side)?)?)))
}

/// Whether Unity refuses an avatar without this bone. Neck, chest, shoulders, toes and fingers are optional there.
fn required(name: &str) -> bool {
    ["Hips", "Spine", "Head"].contains(&name)
        || ["UpperArm", "LowerArm", "Hand", "UpperLeg", "LowerLeg", "Foot"]
            .iter()
            .any(|part| name.strip_prefix("Left").or(name.strip_prefix("Right")) == Some(part))
}

/// A Unity name for each bone, or None where the bone keeps its own: hair and capes, which only follow their parent, and bones
/// two of which could claim the same name (guessing would swap fingers).
pub fn unity_names(sk: &Skeleton, map: &[usize]) -> Vec<Option<String>> {
    let wish: Vec<Option<String>> = (0..sk.len()).map(|b| unity_name(SOMA77[map[b]])).collect();
    // A bone that repeats its parent's part of the body is an extra, not another such part.
    let own: Vec<Option<&String>> =
        (0..sk.len()).map(|b| wish[b].as_ref().filter(|w| sk.parents[b].is_none_or(|p| wish[p].as_ref() != Some(w)))).collect();
    (0..sk.len())
        .map(|b| {
            let name = own[b]?;
            let claimed = own.iter().filter(|o| **o == Some(name)).count() > 1;
            let taken = (0..sk.len()).any(|o| own[o].is_none() && sk.names[o] == *name);
            (!claimed && !taken).then(|| name.clone())
        })
        .collect()
}

/// The bones Unity asks for that `names` lacks.
pub fn unity_missing(names: &[Option<String>]) -> Vec<String> {
    MIDDLE
        .iter()
        .map(|(_, u)| u.to_string())
        .chain(["Left", "Right"].iter().flat_map(|side| PAIRED.iter().map(move |(_, u)| format!("{side}{u}"))))
        .filter(|u| required(u) && !names.iter().flatten().any(|n| n == u))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body_map::map_to_soma;
    use crate::retarget::tests::humanoid;
    use glam::Vec3;

    #[test]
    fn joints_have_their_unity_names() {
        for (soma, unity) in [
            ("Spine2", Some("Chest")),
            ("LeftForeArm", Some("LeftLowerArm")),
            ("RightToeBase", Some("RightToes")),
            ("LeftHandThumb1", Some("LeftThumbProximal")),
            ("RightHandPinky4", Some("RightLittleDistal")),
            // The bone inside the palm and the jaw have no place in Unity's set.
            ("LeftHandIndex1", None),
            ("Jaw", None),
        ] {
            assert_eq!(unity_name(soma).as_deref(), unity, "{soma}");
        }
    }

    #[test]
    fn a_rig_gets_each_name_once_and_a_cape_none() {
        let mut sk = humanoid();
        sk.names.push("cape".into());
        sk.parents.push(Some(3));
        sk.heads.push(Vec3::new(0.0, 1.3, -0.15));
        let (map, _) = map_to_soma(&sk, Vec3::Y).unwrap();
        let names = unity_names(&sk, &map);
        assert_eq!(names.last().unwrap(), &None);
        assert_eq!(unity_missing(&names), Vec::<String>::new());
        let mut given: Vec<&String> = names.iter().flatten().collect();
        let all = given.len();
        given.sort();
        given.dedup();
        assert_eq!((given.len(), all), (22, 22));
        // Without its left foot the avatar is refused.
        let mut lame = names.clone();
        lame[16] = None;
        assert_eq!(unity_missing(&lame), ["LeftFoot"]);
    }

    #[test]
    fn a_name_two_bones_could_claim_goes_to_neither() {
        let mut sk = humanoid();
        for x in [0.55, 0.56] {
            sk.names.push("mitten".into());
            sk.parents.push(Some(9));
            sk.heads.push(Vec3::new(x, 1.05, 0.0));
        }
        let (mut map, _) = map_to_soma(&sk, Vec3::Y).unwrap();
        map[23] = map[22];
        let names = unity_names(&sk, &map);
        assert_eq!((names[22].clone(), names[23].clone()), (None, None));
    }
}
