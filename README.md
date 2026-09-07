<img width="1265" height="972" alt="image" src="https://github.com/user-attachments/assets/fa7ff4d1-875b-42d1-8fc5-4166693a9e1f" />

## Agent integrations

The canonical agent rules live in `.agents`. Generate local, client-specific
adapters when needed:

```sh
cargo agents install
```

The generated `.claude`, `.codex`, `.opencode`, and `.pi` directories are
ignored by Git.
