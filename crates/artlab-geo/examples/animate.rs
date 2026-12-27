//! Retarget packed Kimodo clips onto a skin-tokens rig and write one animated GLB (docs/rig-and-moves.md):
//!   cargo run --release -p artlab-geo --example animate -- TEXTURED.glb RIGGED.glb OUT.glb CLIPS_DIR walk:loop:inplace idle:loop ...
//! Flags per move: `loop` (trim to the best cycle), `whole` (loop, keep every frame), `inplace`.

use std::path::Path;

use anyhow::{Result, ensure};
use artlab_geo::glb::Glb;
use artlab_geo::motion::Clip;
use artlab_geo::retarget::{Character, PlayOptions, play_measured};
use artlab_geo::rig::{CLOSE_SHARE, MAX_HOPS, add_animation, clean_weights, graft, read_rig};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    ensure!(args.len() >= 6, "usage: animate TEXTURED.glb RIGGED.glb OUT.glb CLIPS_DIR move[:loop][:whole][:inplace][:noclear]...");
    let textured = Glb::read(Path::new(&args[1]))?;
    let mut rig = read_rig(&Glb::read(Path::new(&args[2]))?)?;
    println!(
        "rig: {} bones, {} vertices; cleaned weights on {} vertices",
        rig.skeleton.len(),
        rig.positions.len(),
        clean_weights(&mut rig, MAX_HOPS, CLOSE_SHARE).moved
    );
    let mut out = graft(&textured, &rig)?;
    let mut character = None;
    for m in &args[5..] {
        let mut parts = m.split(':');
        let name = parts.next().unwrap();
        let flags: Vec<&str> = parts.collect();
        let clip = Clip::read_npz(&Path::new(&args[4]).join(format!("{name}.npz")))?;
        let ch: &Character = match &character {
            Some(c) => c,
            None => {
                let c = Character::new(rig.skeleton.clone(), &clip, &rig.positions, &rig.influences)?;
                let names: Vec<String> =
                    (0..c.skeleton.len()).map(|b| format!("{}→{}", c.skeleton.names[b], artlab_geo::motion::SOMA77[c.map[b]])).collect();
                println!("mapping: {}\nsole vertices: {}, floor {:.3}, height {:.3}", names.join(" "), c.soles.len(), c.floor, c.height);
                character = Some(c);
                character.as_ref().unwrap()
            }
        };
        let opts = PlayOptions {
            in_place: flags.contains(&"inplace"),
            loop_cycle: flags.contains(&"loop") || flags.contains(&"whole"),
            keep_whole: flags.contains(&"whole"),
            ground: true,
            clear_arms: !flags.contains(&"noclear"),
        };
        let (frames, swing) = play_measured(ch, &clip, opts);
        println!("{name}: {} of {} frames, arms swung out up to {swing:.0}°", frames.len(), clip.frames());
        add_animation(&mut out, &ch.skeleton, name, &frames, clip.fps, 1.0)?;
    }
    out.write(Path::new(&args[3]))?;
    Ok(())
}
