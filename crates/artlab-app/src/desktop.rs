//! Whether the desktop is dark or light (docs/studio-ui.md#look), for Setup's System theme. Linux desktops say it through the XDG
//! portal's `org.freedesktop.appearance color-scheme`; winit passes nothing on there.

use std::sync::atomic::{AtomicU8, Ordering};

const UNKNOWN: u8 = 0;
const DARK: u8 = 1;
const LIGHT: u8 = 2;
static DESKTOP: AtomicU8 = AtomicU8::new(UNKNOWN);

/// What the desktop last said; none: no portal has answered (yet).
pub fn light() -> Option<bool> {
    match DESKTOP.load(Ordering::Relaxed) {
        DARK => Some(false),
        LIGHT => Some(true),
        _ => None,
    }
}

/// Ask once and then listen, on a thread of its own.
pub fn watch() {
    #[cfg(target_os = "linux")]
    std::thread::spawn(|| {
        if let Err(e) = zbus::block_on(portal::listen()) {
            tracing::info!("the desktop's colour scheme is unknown: {e}");
        }
    });
}

#[cfg(target_os = "linux")]
mod portal {
    use std::sync::atomic::Ordering;

    use bevy::tasks::futures_lite::StreamExt;
    use zbus::OwnedVariant;

    use super::{DARK, DESKTOP, LIGHT};

    const NAMESPACE: &str = "org.freedesktop.appearance";
    const KEY: &str = "color-scheme";

    pub async fn listen() -> zbus::Result<()> {
        let bus = zbus::Connection::session().await?;
        let settings =
            zbus::Proxy::new(&bus, "org.freedesktop.portal.Desktop", "/org/freedesktop/portal/desktop", "org.freedesktop.portal.Settings")
                .await?;
        // Listening before asking, so no change falls between the two.
        let mut changes = settings.receive_signal("SettingChanged").await?;
        let now: zbus::Result<OwnedVariant> = settings.call("ReadOne", &(NAMESPACE, KEY)).await;
        let now = match now {
            Ok(v) => Ok(v),
            // Portals from before 2023 have only `Read`, whose answer is wrapped once more.
            Err(_) => settings.call("Read", &(NAMESPACE, KEY)).await,
        };
        match now {
            Ok(v) => note(&v),
            Err(e) => tracing::info!("the portal has no colour scheme: {e}"),
        }
        while let Some(m) = changes.next().await {
            let body = m.body();
            if let Ok((namespace, key, v)) = body.deserialize::<(String, String, OwnedVariant)>()
                && namespace == NAMESPACE
                && key == KEY
            {
                note(&v);
            }
        }
        Ok(())
    }

    fn note(v: &zbus::Variant) {
        if let Some(n) = number(v) {
            DESKTOP.store(scheme(n), Ordering::Relaxed);
        }
    }

    fn number(v: &zbus::Variant) -> Option<u32> {
        match v {
            zbus::Variant::U32(n) => Some(*n),
            zbus::Variant::Variant(inner) => number(inner),
            _ => None,
        }
    }

    /// 1 prefers dark, 2 light; 0, no preference, is what GNOME says when its style is light.
    pub(super) fn scheme(n: u32) -> u8 {
        if n == 1 { DARK } else { LIGHT }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn only_a_dark_desktop_is_dark() {
        assert_eq!([0, 1, 2, 7].map(portal::scheme), [LIGHT, DARK, LIGHT, LIGHT]);
    }
}
