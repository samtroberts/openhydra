//! The engines a checked Discover file can go to on this computer, for the dialog's "Ready to use"
//! step (contract `discover-contract.md` stage 3b): one row for each that takes the file's format and
//! is usable here. Ollama has its own step (stage 1).

use std::path::Path;

use openhydra_agent::discover::Format;
use openhydra_agent::lmstudio_import::How;
use serde::Serialize;

/// What is known of the file and this computer.
#[derive(Debug, Clone)]
pub struct Facts<'a> {
    pub repo: &'a str,
    pub format: Option<Format>,
    /// The version is one GGUF file (LM Studio takes one at a time).
    pub one_file: bool,
    /// How LM Studio would get it; `None`: LM Studio isn't here.
    pub lm_studio: Option<How>,
    pub llama_cpp: bool,
    /// The file is in LM Studio's folder already; Ollama has a model under this version's name.
    pub in_lm_studio: bool,
    pub in_ollama: bool,
    /// Linux with an NVIDIA graphics card and Docker.
    pub nvidia_docker: bool,
    /// The folder of the repository's version in the standard Hugging Face cache, when the files are
    /// there, relative to the home folder: the Docker commands and Exo's read it there.
    pub in_cache: Option<&'a str>,
    /// How Exo is started in a terminal, on a Mac with an Apple chip.
    pub exo: Option<&'a str>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Default)]
pub struct Row {
    /// The engine, by the Engines screen's id.
    pub id: &'static str,
    /// LM Studio: `link`, `hard_link` or `copy`.
    pub how: &'static str,
    /// The command to copy, for an engine the app doesn't start.
    pub command: Option<String>,
    /// It has this model already.
    pub here: bool,
}

pub fn rows(f: &Facts) -> Vec<Row> {
    let mut out = Vec::new();
    if f.in_ollama {
        // Ollama has its own step: this only says that it has the model.
        out.push(Row { id: "ollama", here: true, ..Row::default() });
    }
    match f.format {
        Some(Format::Gguf) => {
            if let Some(how) = f.lm_studio.filter(|_| f.one_file) {
                let how = match how {
                    How::Link => "link",
                    How::HardLink => "hard_link",
                    How::Copy => "copy",
                };
                out.push(Row { id: "lm-studio", how, here: f.in_lm_studio, ..Row::default() });
            }
            if f.llama_cpp {
                out.push(Row { id: "llama.cpp", ..Row::default() });
            }
        }
        Some(Format::Safetensors) if f.nvidia_docker && f.in_cache.is_some() => {
            for id in ["vllm", "sglang"] {
                out.push(Row { id, command: crate::installer::docker_serve_command(id, f.repo), ..Row::default() });
            }
        }
        Some(Format::Mlx) => {
            if let (Some(exo), Some(dir)) = (f.exo, f.in_cache) {
                out.push(Row { id: "exo", command: Some(exo_command(exo, f.repo, dir)), ..Row::default() });
            }
        }
        _ => {}
    }
    out
}

/// Start Exo with the model: it reads the folders named in `EXO_MODELS_READ_ONLY_DIRS` when it starts
/// (and never writes there), where a model is a folder `<org>--<name>` (Exo 0.3.70, Linux run 17 Dec
/// 2026). `repo` and `dir` passed the checks for a repository's name and a cache folder: no space or
/// quote is in them.
fn exo_command(exo: &str, repo: &str, dir: &str) -> String {
    format!(
        "mkdir -p ~/.openhydra/exo-models && ln -sfn ~/{dir} ~/.openhydra/exo-models/{} && EXO_MODELS_READ_ONLY_DIRS=~/.openhydra/exo-models {exo}",
        repo.replace('/', "--")
    )
}

/// The folder of `repo`'s version that holds `file`, relative to `home`, when it is in the standard
/// Hugging Face cache there (`~/.cache/huggingface/hub`).
pub fn cache_folder(home: &Path, repo: &str, file: &Path) -> Option<String> {
    let rel = Path::new(".cache/huggingface/hub").join(format!("models--{}", repo.replace('/', "--"))).join("snapshots");
    let in_snapshots = file.strip_prefix(home.join(&rel)).ok()?;
    let commit = in_snapshots.components().next()?.as_os_str().to_str().filter(|c| c.len() == 40 && c.bytes().all(|b| b.is_ascii_hexdigit()))?;
    // For a shell command: always with `/`.
    let rel = rel.components().map(|c| c.as_os_str().to_str()).collect::<Option<Vec<_>>>()?.join("/");
    Some(format!("{rel}/{commit}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIR: &str = ".cache/huggingface/hub/models--o--r/snapshots/9217f5db79a29953eb74d5343926648285ec7e67";

    /// A computer with everything, and `format`.
    fn all(format: Format) -> Facts<'static> {
        Facts { repo: "o/r", format: Some(format), one_file: true, lm_studio: Some(How::Link), llama_cpp: true, in_lm_studio: false, in_ollama: false, nvidia_docker: true, in_cache: Some(DIR), exo: Some("exo") }
    }
    fn ids(f: &Facts) -> Vec<&'static str> {
        rows(f).iter().map(|r| r.id).collect()
    }

    #[test]
    fn an_engine_is_offered_only_for_its_format_and_where_it_can_be_used() {
        let g = all(Format::Gguf);
        assert_eq!(ids(&g), ["lm-studio", "llama.cpp"]);
        assert_eq!(ids(&Facts { one_file: false, ..g.clone() }), ["llama.cpp"], "split: not in LM Studio");
        assert_eq!(ids(&Facts { lm_studio: None, ..g.clone() }), ["llama.cpp"]);
        assert_eq!(ids(&Facts { llama_cpp: false, ..g.clone() }), ["lm-studio"]);
        for (how, word) in [(How::Link, "link"), (How::HardLink, "hard_link"), (How::Copy, "copy")] {
            assert_eq!(rows(&Facts { lm_studio: Some(how), ..g.clone() })[0].how, word);
        }
        assert!(rows(&g).iter().all(|r| !r.here));
        let had = rows(&Facts { in_lm_studio: true, in_ollama: true, ..g.clone() });
        assert_eq!(had.iter().map(|r| (r.id, r.here)).collect::<Vec<_>>(), [("ollama", true), ("lm-studio", true), ("llama.cpp", false)]);
        let s = all(Format::Safetensors);
        assert_eq!(ids(&s), ["vllm", "sglang"]);
        assert!(rows(&Facts { nvidia_docker: false, ..s.clone() }).is_empty());
        assert!(rows(&Facts { in_cache: None, ..s }).is_empty(), "the command reads the files there");
        let m = all(Format::Mlx);
        assert_eq!(ids(&m), ["exo"]);
        assert!(rows(&Facts { exo: None, ..m.clone() }).is_empty());
        assert!(rows(&Facts { in_cache: None, ..m }).is_empty());
        assert!(rows(&Facts { format: None, ..all(Format::Gguf) }).is_empty());
        // Nothing here: no row at all.
        for f in [Format::Gguf, Format::Safetensors, Format::Mlx] {
            assert!(rows(&Facts { lm_studio: None, llama_cpp: false, nvidia_docker: false, exo: None, ..all(f) }).is_empty());
        }
    }

    #[test]
    fn the_commands_are_exact() {
        let s = rows(&Facts { repo: "Qwen/Qwen2.5-0.5B-Instruct", ..all(Format::Safetensors) });
        assert_eq!(s[0].command.as_deref(), Some("docker run -d --gpus all --ipc=host -e VLLM_NO_USAGE_STATS=1 -p 127.0.0.1:8000:8000 -e HF_HUB_OFFLINE=1 -v ~/.cache/huggingface:/root/.cache/huggingface:ro vllm/vllm-openai:latest Qwen/Qwen2.5-0.5B-Instruct"));
        assert_eq!(s[1].command.as_deref(), Some("docker run -d --gpus all --ipc=host --shm-size 16g -p 127.0.0.1:30000:30000 -e HF_HUB_OFFLINE=1 -v ~/.cache/huggingface:/root/.cache/huggingface:ro lmsysorg/sglang:latest sglang serve Qwen/Qwen2.5-0.5B-Instruct --host 0.0.0.0 --port 30000"));
        assert_eq!(
            rows(&all(Format::Mlx))[0].command.as_deref(),
            Some("mkdir -p ~/.openhydra/exo-models && ln -sfn ~/.cache/huggingface/hub/models--o--r/snapshots/9217f5db79a29953eb74d5343926648285ec7e67 ~/.openhydra/exo-models/o--r && EXO_MODELS_READ_ONLY_DIRS=~/.openhydra/exo-models exo")
        );
    }

    /// The Exo command, run by a shell with a stand-in for Exo: the folder it names holds the model.
    #[cfg(unix)]
    #[test]
    fn the_exo_command_gives_exo_the_model() {
        let home = tempfile::tempdir().unwrap();
        let snap = home.path().join(DIR);
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::write(snap.join("model.safetensors"), "x").unwrap();
        let exo = home.path().join("exo");
        std::fs::write(&exo, "#!/bin/sh\ncat \"$EXO_MODELS_READ_ONLY_DIRS/o--r/model.safetensors\"\n").unwrap();
        std::fs::set_permissions(&exo, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        let cmd = exo_command("~/exo", "o/r", &cache_folder(home.path(), "o/r", &snap.join("model.safetensors")).unwrap());
        for _ in 0..2 {
            let out = crate::proc::command("sh").args(["-c", &cmd]).env("HOME", home.path()).output().unwrap();
            assert_eq!(String::from_utf8_lossy(&out.stdout), "x", "{}", String::from_utf8_lossy(&out.stderr));
        }
    }

    #[test]
    fn only_the_standard_cache_counts() {
        let home = Path::new("/home/u");
        let at = |p: &str| cache_folder(home, "o/r", Path::new(p));
        assert_eq!(at(&format!("/home/u/{DIR}/model.safetensors")).as_deref(), Some(DIR));
        for other in ["/home/u/Downloads/model.safetensors", "/mnt/hub/models--o--r/snapshots/9217f5db79a29953eb74d5343926648285ec7e67/m", "/home/u/.cache/huggingface/hub/models--o--other/snapshots/9217f5db79a29953eb74d5343926648285ec7e67/m", "/home/u/.cache/huggingface/hub/models--o--r/snapshots/$(x)/m"] {
            assert_eq!(at(other), None, "{other}");
        }
    }
}
