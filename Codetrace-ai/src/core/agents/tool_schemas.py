"""OpenAI and Anthropic JSON tool schemas for CodeTrace agents."""

from __future__ import annotations


def create_tool_schemas() -> list[dict]:
    """Build OpenAI-compatible tool schemas for the chat completions API."""
    return [
        {
            "type": "function",
            "function": {
                "name": "search_codebase",
                "description": "Semantic symbol search for conceptual queries when exact names are unknown.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Natural-language concept query."}
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "inspect_index",
                "description": "List indexed files and DB coverage, optionally filtered by path or keyword.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Optional path/keyword filter."},
                        "limit": {"type": "integer", "description": "Max files (default: 50)."},
                    },
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_symbol_relations",
                "description": "Callers, dependencies, and methods of an AST symbol.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "symbol_id": {
                            "type": "string",
                            "description": "'filepath:qualified_name' (e.g. 'src/app.py:Service.run').",
                        }
                    },
                    "required": ["symbol_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read numbered lines from indexed DB snapshot.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string", "description": "File path."},
                        "start_line": {"type": "integer", "description": "1-based start line (default: 1)."},
                        "max_lines": {"type": "integer", "description": "Max lines (default: 400, max: 2000)."},
                    },
                    "required": ["file_path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "analyze_impact",
                "description": "Downstream dependents (blast radius) of a symbol.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "symbol_id": {"type": "string", "description": "'filepath:qualified_name'."}
                    },
                    "required": ["symbol_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Propose full file content for user confirmation.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string", "description": "Relative file path."},
                        "content": {"type": "string", "description": "Complete file content."},
                    },
                    "required": ["file_path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "git_diff",
                "description": "Show git diff against HEAD, --staged, HEAD~1, or a branch.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target": {
                            "type": "string",
                            "description": "'HEAD' (default), '--staged', 'HEAD~1', or branch.",
                        },
                    },
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "grep_codebase",
                "description": (
                    "Exact literal or regex search over indexed snapshots for identifiers, "
                    "constants, strings, imports, or TODOs; returns 'filepath:line: content'."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "Literal string or regex pattern."},
                        "path_filter": {"type": "string", "description": "Optional path/extension substring filter."},
                        "is_regex": {"type": "boolean", "description": "Regex mode (default: false)."},
                        "case_sensitive": {"type": "boolean", "description": "Case-sensitive (default: true)."},
                    },
                    "required": ["pattern"],
                },
            },
        },
    ]


def create_anthropic_tool_schemas() -> list[dict]:
    """Convert OpenAI tool schemas to Anthropic ``input_schema`` format."""
    return [
        {
            "name": schema["function"]["name"],
            "description": schema["function"]["description"],
            "input_schema": schema["function"]["parameters"],
        }
        for schema in create_tool_schemas()
    ]
