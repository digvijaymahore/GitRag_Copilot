import os
import re
from src.parser.ast_parser import CodeASTParser

# Include markdown extensions alongside code extensions
SUPPORTED_EXTENSIONS = set(CodeASTParser.EXT_TO_LANG.keys()).union({".md", ".mdx"})

# Filename/path patterns that identify a file as a test file, across languages.
# Computed ONCE here at scan time and stored on every file_entry as "is_test" -
# every other feature (impact analysis, test-impact filtering) just reads this
# flag instead of each re-implementing its own test-detection heuristic.
_TEST_FILENAME_PATTERNS = [
    re.compile(r"^test_.*\.py$", re.IGNORECASE),        # Python: test_foo.py
    re.compile(r".*_test\.py$", re.IGNORECASE),         # Python: foo_test.py
    re.compile(r".*\.test\.(js|jsx|ts|tsx)$", re.IGNORECASE),   # JS/TS: foo.test.ts
    re.compile(r".*\.spec\.(js|jsx|ts|tsx)$", re.IGNORECASE),   # JS/TS: foo.spec.ts
    re.compile(r".*Test\.java$"),                       # Java: FooTest.java
    re.compile(r".*Tests\.java$"),                       # Java: FooTests.java
    re.compile(r"^test_.*\.rs$", re.IGNORECASE),        # Rust: test_foo.rs
    re.compile(r".*_test\.(cpp|cc|c)$", re.IGNORECASE), # C/C++: foo_test.cpp
    re.compile(r"^test_.*\.(cpp|cc|c)$", re.IGNORECASE),# C/C++: test_foo.cpp
]
_TEST_DIRECTORY_NAMES = {"test", "tests", "__tests__", "spec"}


def is_test_file(rel_path: str) -> bool:
    """Heuristically identifies whether a file is a test file, based on common
    naming/directory conventions across Python, JS/TS, Java, C/C++, and Rust."""
    normalized = rel_path.replace("\\", "/")
    filename = normalized.rsplit("/", 1)[-1]
    path_parts = normalized.split("/")[:-1]  # directories, excluding the filename itself

    if any(part.lower() in _TEST_DIRECTORY_NAMES for part in path_parts):
        return True

    return any(pattern.match(filename) for pattern in _TEST_FILENAME_PATTERNS)


def parse_markdown_file(full_path: str, rel_path: str) -> dict:
    """Parses markdown files to extract headings, content summary, and metadata."""
    try:
        with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        lines = content.splitlines()
        line_count = len(lines)

        # Extract top-level headings (# Header, ## Subheader)
        headers = [line.strip("# ").strip() for line in lines if line.startswith("#")]

        return {
            "file_path": rel_path,
            "language": "markdown",
            "functions": [],
            "classes": [],
            "imports": [],
            "line_count": line_count,
            "is_test": is_test_file(rel_path),
            "entities": [
                {
                    "name": rel_path,
                    "type": "documentation",
                    "headers": headers,
                    "summary": content[:1500]  # Store first 1500 chars for context
                }
            ],
            "chunks": [],
            "content": content
        }
    except Exception as e:
        print(f"⚠️ Error reading Markdown file {rel_path}: {e}")
        return None


def scan_repository(repo_path: str) -> dict:
    """Recursively scans a repository directory and extracts AST metadata for multi-language source files and documentation."""
    repo_data = {"files": [], "total_functions": 0, "total_classes": 0}

    if not os.path.exists(repo_path):
        raise FileNotFoundError(f"Path '{repo_path}' does not exist.")

    ast_parser = CodeASTParser()

    for root, dirs, files in os.walk(repo_path):
        # Ignore common non-source/build directories
        dirs[:] = [d for d in dirs if d not in {".git", "node_modules", "venv", "__pycache__", "dist", "build", ".github"}]

        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext in SUPPORTED_EXTENSIONS and not file.startswith("."):
                full_path = os.path.join(root, file)
                rel_path = os.path.relpath(full_path, repo_path)

                # 1. Handle Markdown Documentation Files
                if ext in {".md", ".mdx"}:
                    md_entry = parse_markdown_file(full_path, rel_path)
                    if md_entry:
                        repo_data["files"].append(md_entry)
                    continue

                # 2. Handle AST Code Files
                try:
                    parsed_ast = ast_parser.parse_file(full_path, repo_path)
                    
                    chunks = parsed_ast.get("chunks", [])
                    functions = [c["name"] for c in chunks if c.get("type") == "function"]
                    classes = [c["name"] for c in chunks if c.get("type") == "class"]

                    with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()
                        line_count = len(content.splitlines())

                    file_entry = {
                        "file_path": rel_path,
                        "language": ext.lstrip("."),
                        "functions": functions,
                        "classes": classes,
                        "imports": parsed_ast.get("imports", []),
                        "line_count": line_count,
                        "is_test": is_test_file(rel_path),
                        "entities": chunks,  # For Neo4j ingestion
                        "chunks": chunks,    # For Qdrant ingestion
                        "content": content
                    }

                    repo_data["files"].append(file_entry)
                    repo_data["total_functions"] += len(functions)
                    repo_data["total_classes"] += len(classes)

                except Exception as e:
                    print(f"⚠️ Error scanning file {rel_path}: {e}")

    return repo_data