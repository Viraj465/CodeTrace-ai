"""Central registry of static constants for CodeTrace-ai.

Only standard-library imports are allowed here so importing constants never
triggers heavy model or database dependencies or resolves runtime paths.
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Directory & database filenames
# ---------------------------------------------------------------------------

CODETRACE_DIR_NAME = ".codetrace"
CONFIG_FILENAME = "config.json"
ENV_FILENAME = ".env"
CHROMA_SUBDIR = "chroma"
CHATS_DB_FILENAME = "chat_history.db"
SYNC_DB_FILENAME = "sync_metadata.db"
GRAPH_DB_FILENAME = "graph_metadata.db"
INDEX_MANIFEST_FILENAME = "index_manifest.json"
REPO_CACHE_SUBDIR = "repos"
CONSTRAINTS_FILENAMES: tuple[str, ...] = ("constraints.yaml", "constraints.yml")
DEFAULT_PERSIST_DIR = f"{CODETRACE_DIR_NAME}/{CHROMA_SUBDIR}"

# ---------------------------------------------------------------------------
# Indexing, snapshot & tool-budget limits
# ---------------------------------------------------------------------------

MAX_SNAPSHOT_BYTES = 1_000_000
PREFLIGHT_MAX_PATHS = 80
VECTOR_BATCH_UPSERT_SIZE = 5000
WRITE_PROTOCOL_RESERVE_TOKENS = 256
WRITE_MIN_TOKENS_PER_TOOL = 128

# ---------------------------------------------------------------------------
# Vector store, embedding & reranker defaults
# ---------------------------------------------------------------------------

DEFAULT_RETRIEVAL_ALIGN_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_QUERY_CONDITION_MODEL = "intfloat/e5-small-v2"
DEFAULT_COLLECTION_BGE = "code_bge"
DEFAULT_COLLECTION_E5 = "code_e5"
DEFAULT_RETRIEVAL_K = 25
DEFAULT_TOP_K = 8
DEFAULT_RRF_K = 60
DEFAULT_RERANKER_MODEL = "ms-marco-MiniLM-L-12-v2"
DEFAULT_RERANK_BATCH_SIZE = 8
DEFAULT_EMBED_BATCH_BY_DEVICE: dict[str, int] = {
    "cuda": 128,
    "mps": 64,
    "cpu": 32,
}

# ---------------------------------------------------------------------------
# LLM provider registry, timeouts & context defaults
# ---------------------------------------------------------------------------

PROVIDER_REGISTRY: dict[str, dict[str, str]] = {
    "anthropic": {
        "base_url": "https://api.anthropic.com",
        "default_model": "claude-sonnet-5",
        "api_style": "anthropic",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "default_model": "gemini-3.5-flash",
        "api_style": "openai",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "openai/gpt-oss-120b",
        "api_style": "openai",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini-2024-07-18",
        "api_style": "openai",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "default_model": "",
        "api_style": "openai",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "z-ai/glm-5.3-flash",
        "api_style": "openai",
    },
    "custom": {
        "base_url": "",
        "default_model": "",
        "api_style": "openai",
    },
}

PROVIDER_BASE_URLS: dict[str, str] = {
    name: spec["base_url"]
    for name, spec in PROVIDER_REGISTRY.items()
    if spec["base_url"]
}

DEFAULT_PROVIDER_MODELS: dict[str, str] = {
    name: spec["default_model"]
    for name, spec in PROVIDER_REGISTRY.items()
}

SUPPORTED_PROVIDERS: frozenset[str] = frozenset(PROVIDER_REGISTRY)
SUPPORTED_API_STYLES: tuple[str, ...] = ("openai", "anthropic")
KEYLESS_PROVIDERS: frozenset[str] = frozenset({"ollama", "custom"})
STRICT_SCHEMA_PROVIDERS: frozenset[str] = frozenset({"openai"})

PROVIDER_TEMPERATURE: dict[str, float] = {
    "gemini": 1.0,
}
DEFAULT_TEMPERATURE = 0.3

DEFAULT_CONTEXT_WINDOW = 32_768
DEFAULT_MAX_OUTPUT_TOKENS = 4_096
DEFAULT_OLLAMA_CONTEXT = 8_192
DEFAULT_OLLAMA_MIN_CTX = 2_048
DEFAULT_OLLAMA_CTX_BACKOFF = 0.5
TIER_CACHE_TTL_SECONDS = 86_400

OLLAMA_READ_TIMEOUT_SECONDS = 900.0
CLOUD_READ_TIMEOUT_SECONDS = 180.0
CONNECT_TIMEOUT_SECONDS = 15.0

OPENROUTER_REFERER = "https://github.com/Viraj465/CodeTrace-ai"
OPENROUTER_TITLE = "CodeTrace-ai"

# ---------------------------------------------------------------------------
# Diagnostics, UI labels & model filtering
# ---------------------------------------------------------------------------

EXC_HINTS: dict[str, str] = {
    "ReadTimeout": "the model took too long to send its first token",
    "ConnectTimeout": "could not reach the model endpoint in time",
    "WriteTimeout": "timed out sending the request",
    "PoolTimeout": "timed out waiting for a free connection",
    "ConnectError": "could not connect to the model endpoint",
    "ReadError": "the connection dropped while reading the response",
    "RemoteProtocolError": "the server closed the connection unexpectedly",
    "MemoryError": "ran out of system memory",
}

OOM_MARKERS: tuple[str, ...] = (
    "out of memory",
    "oom",
    "cudamalloc",
    "cuda error",
    "hipmalloc",
    "failed to allocate",
    "unable to allocate",
    "cannot allocate",
    "insufficient memory",
    "not enough memory",
    "ggml_assert",
    "vk_error_out_of_device_memory",
    "mtlbuffer",
)

TOOL_THOUGHT_TEMPLATES: dict[str, str] = {
    "search_codebase": "Searching codebase for: {query}",
    "inspect_index": "Inspecting indexed files for: {query}",
    "get_symbol_relations": "Tracing relationships of {symbol_id}",
    "read_file": "Reading {file_path}",
    "analyze_impact": "Analyzing downstream impact of {symbol_id}",
    "grep_codebase": "Grepping codebase for: {pattern}",
}

CLI_TOOL_LABELS: dict[str, str] = {
    "search_codebase": "Searching codebase",
    "inspect_index": "Inspecting index",
    "get_symbol_relations": "Tracing symbol relations",
    "read_file": "Reading file",
    "analyze_impact": "Analyzing impact",
    "write_file": "Proposing file change",
    "git_diff": "Running git diff",
    "grep_codebase": "Grepping codebase",
}

API_KEY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^sk-[A-Za-z0-9_-]{30,}$"),
    re.compile(r"^sk-ant-[A-Za-z0-9_-]{30,}$"),
    re.compile(r"^gsk_[A-Za-z0-9_-]{30,}$"),
    re.compile(r"^AIza[A-Za-z0-9_-]{30,}$"),
)

LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})

NON_CHAT_MODEL_PREFIXES: tuple[str, ...] = (
    "text-embedding",
    "embedding",
    "whisper",
    "tts",
    "dall-e",
    "davinci",
    "babbage",
    "ada",
    "curie",
    "moderation",
    "text-moderation",
    "canary",
    "text-search",
)

KNOWN_MODEL_FAMILIES: tuple[str, ...] = (
    "gpt-4o",
    "gpt-4",
    "gpt-3",
    "o1",
    "o3",
    "o4",
    "claude",
    "gemini",
    "gemma",
    "llama",
    "codellama",
    "deepseek",
    "mistral",
    "mixtral",
    "codestral",
    "pixtral",
    "qwen",
    "phi",
    "command",
    "grok",
    "nova",
    "yi",
    "jamba",
    "dbrx",
)

URL_CREDS_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)([^/@\s]+)@")

VIZ_TYPE_COLORS: dict[str, str] = {
    "function": "#22d3ee",
    "class": "#fb923c",
    "method": "#34d399",
    "module": "#a78bfa",
    "variable": "#fbbf24",
    "unknown": "#64748b",
}

# ---------------------------------------------------------------------------
# Ignore rules & write safety guards
# ---------------------------------------------------------------------------

ALWAYS_IGNORE_DIRS: set[str] = {
    ".git",
    ".hg",
    ".svn",
    ".github",
    ".vscode",
    ".codetrace",
    "node_modules",
    "bower_components",
    ".next",
    ".nuxt",
    "venv",
    ".venv",
    "env",
    ".env",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".eggs",
    "dist",
    "build",
    "out",
    "_build",
    ".expo",
    ".kotlin",
    "Pods",
    ".idea",
    ".vs",
    ".cursor",
    ".claude",
    "vendor",
    "target",
    "coverage",
    ".cache",
    ".tox",
    ".nox",
}

ALWAYS_IGNORE_DIRS_LOWER: frozenset[str] = frozenset(d.lower() for d in ALWAYS_IGNORE_DIRS)

ALWAYS_IGNORE_EXTENSIONS: set[str] = {
    ".pdf",
}

SENSITIVE_FILE_EXTENSIONS: set[str] = {
    ".pem",
    ".key",
    ".p12",
    ".pfx",
}

SENSITIVE_FILENAMES: set[str] = {
    ".env",
    "credentials.json",
    ".mcp.json",
}

ALWAYS_IGNORE_FILE_PATTERNS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa*",
    "id_ed25519*",
    "credentials.json",
    ".mcp.json",
)

BLOCKED_WRITE_DIRS: frozenset[str] = frozenset({
    ".git",
    ".codetrace",
    ".vscode",
    ".cursor",
    ".idea",
    ".claude",
})

BLOCKED_WRITE_FILENAMES: frozenset[str] = frozenset({
    ".mcp.json",
    "credentials.json",
})

BLOCKED_WRITE_EXTENSIONS: frozenset[str] = frozenset({
    ".dylib",
    ".pyd",
    ".dll",
    ".exe",
    ".so",
    ".pyc",
    ".pyo",
    ".class",
    ".o",
    ".pem",
    ".key",
    ".p12",
    ".pfx",
})

WIN32_RESERVED_NAMES: frozenset[str] = frozenset({
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})

# ---------------------------------------------------------------------------
# Parser & graph language mappings
# ---------------------------------------------------------------------------

EXTENSIONS_MAP: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".java": "java",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".c++": "cpp",
    ".c": "c",
    ".go": "go",
    ".rs": "rust",
    ".php": "php",
    ".html": "html",
    ".htm": "html",
    ".json": "json",
    ".css": "css",
    ".cs": "c_sharp",
    ".swift": "swift",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "bash",
}

LANGUAGE_MODULES: dict[str, tuple[str, str, str]] = {
    "python": ("tree_sitter_python", "tree-sitter-python", "language"),
    "javascript": ("tree_sitter_javascript", "tree-sitter-javascript", "language"),
    "typescript": ("tree_sitter_typescript", "tree-sitter-typescript", "language_typescript"),
    "tsx": ("tree_sitter_typescript", "tree-sitter-typescript", "language_tsx"),
    "java": ("tree_sitter_java", "tree-sitter-java", "language"),
    "go": ("tree_sitter_go", "tree-sitter-go", "language"),
    "c": ("tree_sitter_c", "tree-sitter-c", "language"),
    "cpp": ("tree_sitter_cpp", "tree-sitter-cpp", "language"),
    "rust": ("tree_sitter_rust", "tree-sitter-rust", "language"),
    "php": ("tree_sitter_php", "tree-sitter-php", "language"),
    "html": ("tree_sitter_html", "tree-sitter-html", "language"),
    "json": ("tree_sitter_json", "tree-sitter-json", "language"),
    "css": ("tree_sitter_css", "tree-sitter-css", "language"),
    "c_sharp": ("tree_sitter_c_sharp", "tree-sitter-c-sharp", "language"),
    "swift": ("tree_sitter_swift", "tree-sitter-swift", "language"),
    "kotlin": ("tree_sitter_kotlin", "tree-sitter-kotlin", "language"),
    "bash": ("tree_sitter_bash", "tree-sitter-bash", "language"),
}

ALT_EXTENSIONS_MAP: dict[str, str] = {
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".sql": "sql",
}

DOCKERFILE_BASENAMES: frozenset[str] = frozenset({
    "dockerfile",
    "dockerfile.dev",
    "dockerfile.prod",
    "dockerfile.test",
})

DOCKERFILE_SYMBOL_INSTRUCTIONS: frozenset[str] = frozenset({
    "FROM",
    "ARG",
    "ENV",
    "LABEL",
    "EXPOSE",
    "VOLUME",
    "ENTRYPOINT",
    "CMD",
})

DOCKERFILE_CALL_INSTRUCTIONS: frozenset[str] = frozenset({"RUN", "COPY", "ADD"})

CLASS_NODE_TYPES: set[str] = {
    "class_declaration",
    "type_declaration",
    "struct_specifier",
}

FUNCTION_NODE_TYPES: set[str] = {
    "function_declaration",
    "function_definition",
    "method_definition",
    "method_declaration",
}

FUNCTION_VALUE_TYPES: set[str] = {
    "arrow_function",
    "function_expression",
    "function",
    "generator_function",
}

IDENTIFIER_NODE_TYPES: set[str] = {
    "identifier",
    "type_identifier",
    "field_identifier",
    "property_identifier",
    "name",
}

LANGUAGE_FAMILIES: dict[str, str] = {
    "javascript": "js",
    "typescript": "js",
    "tsx": "js",
    "c": "c",
    "cpp": "c",
}

# ---------------------------------------------------------------------------
# Runtime environment & logging suppression defaults
# ---------------------------------------------------------------------------

QUIET_ENV_VARS: dict[str, str] = {
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "TRANSFORMERS_VERBOSITY": "error",
    "TOKENIZERS_PARALLELISM": "false",
    "LITELLM_MODE": "PRODUCTION",
}

QUIET_LOGGERS: tuple[tuple[str, int], ...] = (
    ("transformers", 40),           # logging.ERROR
    ("sentence_transformers", 40),  # logging.ERROR
    ("huggingface_hub", 40),        # logging.ERROR
    ("httpx", 40),                  # logging.ERROR
    ("httpcore", 40),               # logging.ERROR
    ("flashrank", 40),              # logging.ERROR
    ("src.backend.vector_store", 30),  # logging.WARNING
)

OFFLINE_ENV_VARS: dict[str, str] = {
    "ANONYMIZED_TELEMETRY": "False",
    "HF_DATASETS_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_OFFLINE": "1",
    "CODETRACE_OFFLINE": "1",
}

# ---------------------------------------------------------------------------
# Diff review studio HTML/CSS/JS constants
# ---------------------------------------------------------------------------

from .diff_review_constants import (  # noqa: E402, F401
    DIFF_REVIEW_HTML_TEMPLATE,
    DIFF_REVIEW_PLACEHOLDERS,
)
