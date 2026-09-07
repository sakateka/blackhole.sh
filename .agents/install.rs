use std::env;
use std::fs;
use std::io;
use std::path::Path;

const DESCRIPTION: &str = "Runs bounded, measurement-first performance and rendering experiments. Use for hot paths, representation changes, and the required refinement pass before merging optimization candidates.";

const INSTRUCTIONS: &str = "Before acting, read `AGENTS.md`, `.agents/performance-experimenter.md`,
`.agents/rules/architecture.md`, and
`.agents/rules/experiment-merge-gate.md` in full.

Follow the canonical performance-experimenter contract. Keep experiments
isolated, do not merge into `main`, and return measured evidence to the parent
agent.
";

fn main() -> io::Result<()> {
    match env::args().nth(1).as_deref() {
        Some("install") => install(Path::new(env!("CARGO_MANIFEST_DIR"))),
        Some("help" | "--help" | "-h") | None => {
            println!("Usage: cargo agents install");
            Ok(())
        }
        Some(command) => {
            eprintln!("unknown agents command: {command}");
            eprintln!("Usage: cargo agents install");
            std::process::exit(2);
        }
    }
}

fn install(root: &Path) -> io::Result<()> {
    let markdown_instructions = INSTRUCTIONS;
    let toml_instructions = INSTRUCTIONS.replace('`', "");
    let adapters = [
        (
            ".claude/agents/performance-experimenter.md",
            format!(
                "---\nname: performance-experimenter\ndescription: {DESCRIPTION}\ntools: Read, Grep, Glob, Bash, Edit, Write\n---\n\n{markdown_instructions}"
            ),
        ),
        (
            ".codex/agents/performance-experimenter.toml",
            format!(
                "name = \"performance-experimenter\"\ndescription = \"{DESCRIPTION}\"\nsandbox_mode = \"workspace-write\"\ndeveloper_instructions = \"\"\"\n{toml_instructions}\"\"\"\n"
            ),
        ),
        (
            ".opencode/agents/performance-experimenter.md",
            format!(
                "---\ndescription: {DESCRIPTION}\nmode: subagent\npermission:\n  edit: allow\n  bash: allow\n---\n\n{markdown_instructions}"
            ),
        ),
        (
            ".pi/agents/performance-experimenter.md",
            format!(
                "---\nname: performance-experimenter\ndescription: {DESCRIPTION}\ntools: read, grep, find, ls, bash, edit, write\n---\n\n{markdown_instructions}"
            ),
        ),
    ];

    for (relative_path, contents) in adapters {
        let path = root.join(relative_path);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&path, contents)?;
        println!("installed {relative_path}");
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn installs_every_client_adapter() {
        let root = env::temp_dir().join(format!("blackhole-agent-install-{}", std::process::id()));
        if root.exists() {
            fs::remove_dir_all(&root).unwrap();
        }

        install(&root).unwrap();

        for relative_path in [
            ".claude/agents/performance-experimenter.md",
            ".codex/agents/performance-experimenter.toml",
            ".opencode/agents/performance-experimenter.md",
            ".pi/agents/performance-experimenter.md",
        ] {
            let contents = fs::read_to_string(root.join(relative_path)).unwrap();
            assert!(contents.contains(".agents/performance-experimenter.md"));
            assert!(contents.contains("experiment-merge-gate.md"));
        }

        fs::remove_dir_all(root).unwrap();
    }
}
