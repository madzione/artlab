# Hidden assets

Assets can be hidden, and hidden assets can be encrypted with a password.

## Hiding

- **Hide** in a card's menu takes an asset out of the gallery, every picker and the boards.
- **The eye** beside the search shows hidden assets. While they are shown, an orange eye stays in the top bar.
- **What is made while they are shown is hidden too.**
- Hiding them again, with the eye or **Ctrl+H** anywhere, also empties all tools: words, pictures, masks, players, previews and messages.
- The studio always starts with them hidden.

Hiding works on whole assets. A new version of an ordinary asset, made while hidden ones are shown, hides that asset; a message says so. A hidden run shows in the
queue without its name. Moves made from a sentence, model sets and LoRA names are never hidden.

On the command line: `hide`, `unhide`, `list --hidden`, and `--hidden` before any command.

**Without a password the files lie open in the library folder**; hiding only keeps them out of artlab's lists.

## Encryption

*Setup › Hidden assets* sets a password. From then on hidden means encrypted. The eye asks for the password, and hiding locks again.

- Hidden assets live in an encrypted folder in the format of [gocryptfs](https://github.com/rfjakob/gocryptfs) (MIT): AES-256-GCM for contents, AES-EME for names,
  scrypt for the password.
- While shown, the folder is mounted under `/run/user`, readable by your user only. Nothing is decrypted onto the disk.
- What is created while they are shown never touches the plain library, logs and work files included.
- If a hidden run is still going, the folder locks when it is done. It also locks when artlab ends in any way.
- **The recovery key** is shown once. Without the password and the key the assets are lost.

`artlab encrypt [on | off | password | recover]`. The password is typed or read from standard input. There is no option for it, because other programs can read a
command line.

### What it doesn't protect against

- **A program of the same user while hidden assets are shown.** The engines need readable files, so everything can read them.
- **Older copies**: backups, snapshots, the trash, thumbnails. Deleted files can sometimes be recovered from a disk.
- **An old copy of `.hidden/gocryptfs.conf`** still opens with the old password.
- The number, size and dates of the encrypted files are visible.

Linux needs `fusermount3` (package `fuse3`) from the system, because it needs root's rights.

## For developers

- Lists of assets in the studio read `Studio::assets`, never `Library::list`.
- A new kind of run starts with `Shared::begin` and names the files it reads, so none is moved while it uses it.
- A shared log or work file goes through `Library::logs` or `Library::words_work`; elsewhere it would hold hidden work in plain.
- A form field with words or files belongs in `clear` in `crates/artlab-app/src/hidden.rs`.
- The code: `artlab_core::vault` (folder and passwords), `artlab-pipeline/src/vault.rs` (when it may lock), `artlab-app/src/vault.rs` (the windows).

## Alternatives evaluated

| Alternative | Result |
|---|---|
| **Decrypting into a work folder** | a crash leaves everything open, and deleted files can be read back from an SSD |
| **Encrypting inside artlab** | the engines are separate programs and couldn't read the files |
| **CryFS** | hides sizes as well, but is slower and has its own format |
| **fscrypt** | not available on btrfs |
| **LUKS or BitLocker containers** | need an administrator, or a fixed size |

The same format can be opened on Windows with [cppcryptfs](https://github.com/bailey27/cppcryptfs). artlab itself has only been run on Linux.
