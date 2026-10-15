<img width="1265" height="972" alt="image" src="https://github.com/user-attachments/assets/fa7ff4d1-875b-42d1-8fc5-4166693a9e1f" />

## Terminal graphics

Run with the Kitty graphics protocol in a compatible terminal:

```sh
cargo run --release --bin blackhole -- --mode kitty
```

Kitty mode sends full-colour RGB frames directly to the terminal, scales them
to the window, and keeps the last row for the status bar. It also supports
`--frame`, `--rays`, and the usual interactive controls. The default mode is
ASCII; `--mode braille` and `--mode sixel` are also available.

Protocol reference: [Kitty graphics protocol](https://sw.kovidgoyal.net/kitty/graphics-protocol/).

## Agent integrations

The canonical agent rules live in `.agents`. Generate local, client-specific
adapters when needed:

```sh
cargo agents install
```

The generated `.claude`, `.codex`, `.opencode`, and `.pi` directories are
ignored by Git.
