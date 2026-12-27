//! Game-ready presets: what a person picks (prop or character, triangle budget, texture size,
//! height) and how that turns into numbers for the remesher and the bake (docs/game-ready.md).

use serde::{Deserialize, Serialize};

use crate::plan::Want;

/// Prop or character. Props get LODs; characters get a uniform quad grid for deformation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Prop,
    Character,
}

impl Kind {
    pub const ALL: [Kind; 2] = [Kind::Prop, Kind::Character];

    pub fn of(want: Want) -> Kind {
        match want {
            Want::Character => Kind::Character,
            Want::Prop | Want::Props | Want::Picture | Want::Music | Want::Video | Want::Record | Want::Film => Kind::Prop,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Kind::Prop => "Prop",
            Kind::Character => "Character",
        }
    }

    /// Triangle budgets offered in the UI.
    pub fn budgets(self) -> &'static [u32] {
        match self {
            Kind::Prop => &[2_000, 5_000, 10_000, 20_000],
            Kind::Character => &[10_000, 20_000, 30_000],
        }
    }
}

/// What lays out the low-poly mesh (docs/game-ready.md#triangles-with-lato2): AutoRemesher's quads (the default) or LATO.2's artist-like
/// triangles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Remesher {
    #[default]
    AutoRemesher,
    Lato2,
}

impl Remesher {
    pub fn label(self) -> &'static str {
        match self {
            Remesher::AutoRemesher => "AutoRemesher (quads)",
            Remesher::Lato2 => "LATO.2 (triangles)",
        }
    }
}

/// LATO.2 connects at most this many vertices (T-Flow's limit), about twice as many triangles.
pub const LATO2_MAX_VERTICES: u32 = 10_000;

/// The vertices to ask LATO.2 for at a triangle budget: half as many (a closed triangle mesh has about two triangles
/// per vertex), capped at what it can connect.
pub fn lato2_vertices(triangles: u32) -> u32 {
    (triangles / 2).clamp(200, LATO2_MAX_VERTICES)
}

pub const TEXTURE_SIZES: [u32; 4] = [512, 1024, 2048, 4096];

/// Metallic-roughness maps carry little detail, so they stop at 1024.
pub const METAL_ROUGH_CAP: u32 = 1024;

/// Everything one Game-ready run needs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GameReadyOptions {
    pub kind: Kind,
    /// Triangle budget of LOD0 (the remesher aims at half as many quads).
    pub triangles: u32,
    /// Colour and normal map size in texels (square).
    pub texture: u32,
    /// Bake the normal and metallic-roughness maps. Off: colour only (phones, stylised games).
    pub surface_maps: bool,
    /// Height of the result in metres; the model is scaled to it and stands on y = 0.
    pub height_m: f32,
    /// Extra levels of detail (props): LOD1 at half and LOD2 at a quarter of the budget,
    /// each re-baked from the full-detail model.
    pub lods: bool,
    /// Paint the colour map with the source picture's own pixels where it sees the model
    /// (Pixel Match, docs/images-for-3d.md). Needs the 3D model's saved cameras; skipped without them.
    #[serde(default = "yes")]
    pub pixel_match: bool,
    /// Advanced (docs/game-ready.md#the-chain): quad density, 0 = even quads (best edge flow), 1 = denser where curved
    /// (AutoRemesher's adaptivity).
    #[serde(default)]
    pub adaptivity: f32,
    /// Advanced: voxel size of the close-up before remeshing, as a share of the model's size. Smaller keeps
    /// thinner parts and fills fewer gaps; larger closes more holes.
    #[serde(default = "voxel_default")]
    pub voxel: f32,
    /// Advanced: gutter between UV charts in texels; 0 picks it from the map size.
    #[serde(default)]
    pub uv_padding: u32,
    /// Advanced: extra remesh runs when the quad count misses the budget by more than 20 %.
    #[serde(default = "one")]
    pub retries: u32,
    /// Quads (AutoRemesher) or triangles (LATO.2).
    #[serde(default)]
    pub remesher: Remesher,
}

fn yes() -> bool {
    true
}

fn one() -> u32 {
    1
}

/// docs/game-ready.md: a 0.3 % voxel closes the engine's pinholes and keeps a sword's blade.
pub const VOXEL_DEFAULT: f32 = 0.003;

fn voxel_default() -> f32 {
    VOXEL_DEFAULT
}

impl GameReadyOptions {
    /// Quads to ask the remesher for: two triangles per quad.
    pub fn quad_target(&self) -> u32 {
        (self.triangles / 2).max(200)
    }

    /// (triangle budget, texture size) per level of detail, LOD0 first.
    pub fn levels(&self) -> Vec<(u32, u32)> {
        let mut out = vec![(self.triangles, self.texture)];
        if self.lods {
            for k in 1..=2u32 {
                let tris = self.triangles >> k;
                if tris < 500 {
                    break;
                }
                out.push((tris, (self.texture >> k).max(512)));
            }
        }
        out
    }

    /// Clamp what came from a file or the command line into what the pipeline can do.
    pub fn sane(mut self) -> Self {
        self.triangles = self.triangles.clamp(500, 200_000);
        self.texture = self.texture.clamp(256, 8192).next_power_of_two().min(8192);
        if !(self.height_m.is_finite() && self.height_m > 0.0) {
            self.height_m = 1.0;
        }
        self.height_m = self.height_m.clamp(0.01, 1000.0);
        self.adaptivity = if self.adaptivity.is_finite() { self.adaptivity.clamp(0.0, 1.0) } else { 0.0 };
        self.voxel = if self.voxel.is_finite() && self.voxel > 0.0 { self.voxel.clamp(0.001, 0.02) } else { VOXEL_DEFAULT };
        self.uv_padding = self.uv_padding.min(64);
        self.retries = self.retries.min(3);
        self
    }
}

/// Saved defaults (Settings → `game_ready`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct GameReadyDefaults {
    pub prop_triangles: u32,
    pub character_triangles: u32,
    pub texture: u32,
    pub surface_maps: bool,
    pub prop_height_m: f32,
    pub character_height_m: f32,
    pub prop_lods: bool,
    pub pixel_match: bool,
    /// AutoRemesher until LATO.2 has proven itself on characters (docs/game-ready.md#triangles-with-lato2).
    pub remesher: Remesher,
}

impl Default for GameReadyDefaults {
    fn default() -> Self {
        Self {
            prop_triangles: 10_000,
            character_triangles: 20_000,
            texture: 2048,
            surface_maps: true,
            prop_height_m: 1.0,
            character_height_m: 1.8,
            prop_lods: true,
            pixel_match: true,
            remesher: Remesher::AutoRemesher,
        }
    }
}

impl GameReadyDefaults {
    pub fn options(&self, kind: Kind) -> GameReadyOptions {
        match kind {
            Kind::Prop => GameReadyOptions {
                kind,
                triangles: self.prop_triangles,
                texture: self.texture,
                surface_maps: self.surface_maps,
                height_m: self.prop_height_m,
                lods: self.prop_lods,
                pixel_match: self.pixel_match,
                adaptivity: 0.0,
                voxel: VOXEL_DEFAULT,
                uv_padding: 0,
                retries: 1,
                remesher: self.remesher,
            },
            Kind::Character => GameReadyOptions {
                kind,
                triangles: self.character_triangles,
                texture: self.texture,
                surface_maps: self.surface_maps,
                height_m: self.character_height_m,
                lods: false,
                pixel_match: self.pixel_match,
                adaptivity: 0.0,
                voxel: VOXEL_DEFAULT,
                uv_padding: 0,
                retries: 1,
                remesher: self.remesher,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_halve_budget_and_texture() {
        let o = GameReadyDefaults::default().options(Kind::Prop);
        assert_eq!(o.levels(), vec![(10_000, 2048), (5_000, 1024), (2_500, 512)]);
        assert_eq!(o.quad_target(), 5_000);
        let c = GameReadyDefaults::default().options(Kind::Character);
        assert_eq!(c.levels(), vec![(20_000, 2048)]);
        assert_eq!(c.height_m, 1.8);
        // Small budgets stop before LODs get silly.
        let tiny = GameReadyOptions { triangles: 1_500, ..o.clone() };
        assert_eq!(tiny.levels().len(), 2);
    }

    #[test]
    fn sane_clamps() {
        let o = GameReadyOptions { triangles: 10, texture: 3000, height_m: f32::NAN, ..GameReadyDefaults::default().options(Kind::Prop) }
            .sane();
        assert_eq!((o.triangles, o.texture, o.height_m), (500, 4096, 1.0));
    }
}
