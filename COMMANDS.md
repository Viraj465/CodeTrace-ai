# Codetrace-AI — Command Reference

## Installation

```bash
pip install codetrace-ai
```

---

## Quick Start (2 commands)

```bash
cd /path/to/your/project
codetrace init
codetrace chat
```

---

## All Commands
### `codetrace init [PATH]`

One-command setup — does everything automatically:
1. Configures your LLM provider (interactive wizard)
2. Downloads embedding models
3. Indexes your codebase
4. Registers MCP for Cursor & Claude Code

```bash
codetrace init                    # setup current directory
codetrace init /path/to/project   # setup a specific project
codetrace init --fast             # use smaller models (low RAM)
codetrace init --llm ollama       # pre-select provider
codetrace init --llm groq         # skip provider selection
codetrace init --offline          # strict air-gapped mode (requires cached models)
```

---

### `codetrace chat`

Interactive AI chat loop — ask questions about your codebase.

```bash
codetrace chat                      # new session
codetrace chat --resume abc123      # resume a past session
codetrace chat --offline            # strict air-gapped mode
```

**In-chat commands:**
- `/clear` — start a fresh session without exiting
- `exit` or `quit` — close the chat

---

### `codetrace index [PATH or URL]`

Re-index a codebase. Supports local directories and GitHub URLs.

```bash
codetrace index .                                          # re-index current dir
codetrace index /path/to/project                           # index a specific dir
codetrace index https://github.com/user/repo               # clone + index
codetrace index https://github.com/user/repo/tree/develop  # specific branch
```

---

### `codetrace config`

View or change your LLM provider configuration.

```bash
codetrace config
```

Supported providers: `groq`, `openai`, `anthropic`, `gemini`, `ollama`

---

### `codetrace history`

List all past chat sessions for the current project, or search messages.

```bash
codetrace history
codetrace history --search "auth"
```

Output:
```
╭── Chat History ──────────────────────────────────────────╮
│ ID        First Question              Messages  Last     │
│ abc123    How does auth work?         12        2h ago   │
│ def456    Trace the call graph        8         1d ago   │
╰──────────────────────────────────────────────────────────╯
```

---

### `codetrace export <SESSION_ID>`

Export a chat session as a Markdown document.

```bash
codetrace export abc123                 # print to terminal
codetrace export abc123 -o notes.md     # save to file
```

---

### `codetrace visualize`

Generate an interactive HTML graph of your code architecture.

```bash
codetrace visualize
```

Opens a browser with an interactive node graph showing functions, classes, and their relationships.

### `codetrace mcp [PATH]`

Start the Model Context Protocol (MCP) server for IDE integration (Cursor, VS Code, Claude Desktop, Windsurf, etc.).

```bash
codetrace mcp .                         # start MCP server on current directory
codetrace mcp /path/to/project          # start MCP server on a specific project
```

The server speaks MCP over **stdio** — your IDE launches it and talks over stdin/stdout, so there is no host or port. Use `codetrace register-mcp [PATH]` to (re)write the IDE config for a project.

### `codetrace eval [PATH]`

Run deterministic structural verification evals (citation precision, blast radius, abstention) against an indexed repository.

```bash
codetrace eval .
codetrace eval . --suite evals.yaml --limit 10 --output report.json
codetrace eval . --offline
```

---

### `codetrace set-ctx [TOKENS] [--backoff F]` · `set-default-ctx <TOKENS>` · `set-model-limits`

Context-window controls. `set-ctx` pins the Ollama `num_ctx` (`0` returns to GPU auto-sizing; `--backoff 0.75` shrinks more gently under memory pressure). `set-default-ctx` is the fallback window for cloud models CodeTrace doesn't recognise; `set-model-limits --context-window N --max-output-tokens M` pins both for the configured cloud model.

---

## Offline / Local LLM Setup (Air-Gapped)

For privacy-conscious environments, Codetrace can run 100% offline using **Ollama**.
Zero data leaves your machine.

**Standard Offline Setup:**
```bash
# 1. Install Ollama (https://ollama.com)
ollama pull llama3.2

# 2. Setup Codetrace with local LLM
codetrace init --llm ollama

# 3. Chat — zero data leaves your machine
codetrace chat
```

**True Air-Gapped Installation (`--offline`)**
By default, `codetrace init` requires an internet connection on its first run to download the base embedding models (`bge-small` and `e5-small`) and it sends anonymous startup pings to TryChroma.

If your machine has **zero internet access**, use `--offline` to strictly kill all telemetry and external requests.

1. On an *internet-connected* computer, run `codetrace init` to download the models.
2. Transfer the HuggingFace cache folder to your offline machine via USB:
   - Mac/Linux: `~/.cache/huggingface/hub`
   - Windows: `C:\Users\<username>\.cache\huggingface\hub`
3. Initialize and chat safely:
```bash
codetrace init --offline
codetrace chat --offline
```

---

## IDE Integration (MCP)

`codetrace init` auto-registers MCP for **Claude Code**, **Cursor** and **VS Code** (per-project `.mcp.json`, `.cursor/mcp.json`, `.vscode/mcp.json`).

After running `init`, your IDE will automatically see these tools:
- `search_codebase` — semantic code search
- `grep_codebase` — exact literal / regex search over indexed snapshots
- `get_symbol_relations` — call graph analysis
- `read_file` — read source files
- `analyze_impact` — blast radius analysis
- `verify_edit` — dry-run AST, import, constraint, and blast-radius verification
- `write_file` — write code changes with index sync & blast-radius summary
- `git_diff` — view recent changes

No manual configuration needed.

---

## File Structure

After running `codetrace init`, your project will have:

```
your-project/
├── .codetrace/            ← created by codetrace
│   ├── chroma/            ← vector embeddings (ChromaDB)
│   ├── graph_metadata.db  ← code graph (SQLite)
│   └── chat_history.db    ← chat sessions (SQLite)
├── src/
├── ...
└── your code files
```

Global config is stored at `~/.codetrace/config.json`.
