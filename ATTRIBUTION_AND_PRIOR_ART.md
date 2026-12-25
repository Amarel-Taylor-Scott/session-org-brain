# Attribution and Prior Art

`session-org-brain` is an independent MIT-licensed clean-room implementation authored in pure Python 3.10+ standard library.

## Format Compatibility and Ecosystem Credit

The read-only adapters in `src/session_org_brain/adapters.py` interoperate with local storage layouts and user-owned data export formats created by the following tools and platforms (each trademark and format belongs to its respective authors and organizations):

- OpenAI Codex CLI / App session rollouts and ChatGPT user data export (`conversations.json` mapping tree)
- Anthropic Claude Code project logs and Claude.ai user data export (`chat_messages` JSON)
- OpenCode SQLite session store (v1 and v2 tables)
- Google Antigravity CLI / IDE transcript logs, Gemini CLI chat history, and Google Takeout Gemini activity exports
- Block Goose SQLite session store
- Hermes Agent SQLite state database
- Pi Coding Agent and OpenClaw JSONL session transcripts
- Cursor IDE `state.vscdb` SQLite store
- Cline and Roo Code conversation history JSON
- Continue.dev session JSON files
- Aider Markdown chat history logs
- Model Context Protocol (MCP) JSON-RPC 2.0 specification
- GraphML XML graph interchange specification
- SQLite FTS5 and Recursive CTE graph query standards

## Conceptual Influences

- Signed feature hashing (Weinberger et al., 2009) for deterministic fixed-width vector embeddings without external runtime dependencies.
- Interlinked plain-text knowledge wikis compatible with Obsidian wikilink conventions.
- RFC 8785-inspired canonical sorted JSON hashing for deterministic SHA-256 execution receipts.
