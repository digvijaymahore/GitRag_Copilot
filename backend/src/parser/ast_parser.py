import os
from typing import Dict, List, Any
from tree_sitter import Parser
from tree_sitter_language_pack import get_language

class CodeASTParser:
    """Extracts functions, classes/structs, imports, and elements across multi-language source files using Tree-Sitter."""

    EXT_TO_LANG = {
        ".py": "python",
        ".js": "javascript",
        ".jsx": "javascript",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".java": "java",
        ".c": "c",
        ".h": "c",
        ".cpp": "cpp",
        ".hpp": "cpp",
        ".rs": "rust",
        ".html": "html",
        ".css": "css",
    }

    # AST node type targets per language
    TARGET_NODES = {
        "function": [
            "function_definition", "function_declaration", "method_definition",
            "method_declaration", "arrow_function", "function_item", "function_element"
        ],
        "class": [
            "class_definition", "class_declaration", "class_specifier", "struct_specifier",
            "struct_item", "interface_declaration", "rule_set"
        ],
        "import": [
            "import_statement", "import_from_statement", "import_declaration", 
            "preproc_include", "use_declaration"
        ],
        "call": [
            "call", "call_expression", "method_invocation"
        ]
    }

    def parse_file(self, file_path: str, repo_root: str) -> Dict[str, Any]:
        """Parses a multi-language source file into AST chunks and import relationships."""
        ext = os.path.splitext(file_path)[1].lower()
        rel_path = os.path.relpath(file_path, repo_root)
        
        lang_name = self.EXT_TO_LANG.get(ext)
        if not lang_name:
            return {"file_path": rel_path, "chunks": [], "imports": []}

        try:
            # Read as raw bytes, not a decoded str. Tree-sitter's start_byte/end_byte
            # are byte offsets into the UTF-8-encoded source. A Python str is indexed
            # by CHARACTER, not byte, so slicing a decoded str with byte offsets
            # (code[start_byte:end_byte]) silently drifts as soon as any multi-byte
            # UTF-8 character (Unicode box-drawing chars, emoji, non-English text,
            # etc.) appears earlier in the file - every extraction after that point
            # comes out garbled. Keeping the raw bytes around and slicing THOSE, then
            # decoding only the resulting slice, keeps every offset correct regardless
            # of what characters appear in the file.
            with open(file_path, "rb") as f:
                code_bytes = f.read()

            language = get_language(lang_name)
            parser = Parser(language)
            tree = parser.parse(code_bytes)
            root_node = tree.root_node

            chunks = []
            imports = []

            self._traverse_tree(root_node, code_bytes, rel_path, chunks, imports)

            # Module-level constants (e.g. `COMMENT_NOT_OWNED = template(...)`) are
            # never inside a function/class body, so _traverse_tree's recursive walk
            # never turns them into their own chunk - they were previously invisible
            # to the whole RAG pipeline (never embedded, never retrievable). This only
            # looks at direct children of the module root, never recursing into
            # function/class bodies, so local variables inside functions are never
            # mistaken for constants.
            chunks.extend(self._extract_module_level_constants(root_node, code_bytes, rel_path))

            return {
                "file_path": rel_path,
                "chunks": chunks,
                "imports": imports
            }
        except Exception as e:
            print(f"⚠️ Error parsing AST for {rel_path}: {e}")
            return {"file_path": rel_path, "chunks": [], "imports": []}

    def _extract_entity_name(self, node, code_bytes: bytes) -> str:
        """Extracts a clean identifier name from a function/class definition node.

        Most grammars expose a direct 'name' field pointing straight at an identifier
        (Python, JS/TS, Rust, Java). C/C++ nest it instead: function_definition's
        'declarator' field points to a function_declarator, whose OWN 'declarator'
        field holds the real identifier - so a naive single child_by_field_name('declarator')
        call grabs the WHOLE "name(int a, int b)" subtree as the "name" instead of just
        "name". This drills down through nested 'declarator' fields until it actually
        reaches an identifier-like leaf.
        """
        name_node = node.child_by_field_name("name") or node.child_by_field_name("declarator")
        seen_ids = set()
        while name_node is not None and name_node.type not in ("identifier", "field_identifier", "type_identifier"):
            if id(name_node) in seen_ids:
                break
            seen_ids.add(id(name_node))
            inner = name_node.child_by_field_name("declarator")
            if inner is None:
                break
            name_node = inner

        if name_node is not None:
            return code_bytes[name_node.start_byte:name_node.end_byte].decode("utf-8", errors="ignore")

        # CSS rule_set nodes have no name/declarator field at all - the selector
        # itself (e.g. ".container", "#header", ":root") is the closest equivalent
        # to a "name", but it's only exposed as a plain child node of type
        # "selectors", not a named field, so it needs its own lookup.
        if node.type == "rule_set":
            for child in node.children:
                if child.type == "selectors":
                    return code_bytes[child.start_byte:child.end_byte].decode("utf-8", errors="ignore").strip()

        return "anonymous"

    def _traverse_tree(self, node, code_bytes: bytes, rel_path: str, chunks: List[Dict], imports: List[Dict]):
        """Recursively inspects AST nodes across supported grammars."""
        
        # 1. Imports -> Neo4j Dependencies
        if node.type in self.TARGET_NODES["import"]:
            import_text = code_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="ignore").strip()
            imports.append({
                "raw_import": import_text,
                "line": node.start_point[0] + 1
            })

        # 2. Functions, Classes, Structs, Styles -> Qdrant Chunks
        elif node.type in self.TARGET_NODES["function"] or node.type in self.TARGET_NODES["class"]:
            chunk_code = code_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="ignore")

            entity_name = self._extract_entity_name(node, code_bytes)

            chunk_type = "function" if node.type in self.TARGET_NODES["function"] else "class"

            # Collect names of functions/methods called within this entity's body,
            # used to build :CALLS edges in the Neo4j graph.
            calls = self._extract_calls_in_subtree(node, code_bytes) if chunk_type == "function" else []

            chunks.append({
                "type": chunk_type,
                "name": entity_name,
                "file_path": rel_path,
                "start_line": node.start_point[0] + 1,
                "end_line": node.end_point[0] + 1,
                "code": chunk_code,
                "docstring": "",
                "calls": calls
            })

            # Recurse inside body for nested functions/methods
            for child in node.children:
                self._traverse_tree(child, code_bytes, rel_path, chunks, imports)
            return

        # Continue traversing children
        for child in node.children:
            self._traverse_tree(child, code_bytes, rel_path, chunks, imports)

    def _extract_module_level_constants(self, root_node, code_bytes: bytes, rel_path: str) -> List[Dict]:
        """Scans only the direct children of the module root for top-level constant/
        variable assignments (Python `NAME = value`, JS/TS `const NAME = value`,
        Rust `const NAME: T = value`). Deliberately does NOT recurse into function or
        class bodies - this is what keeps local variables from being misclassified
        as module-level constants.
        """
        constants = []
        for child in root_node.children:
            chunk = self._try_extract_constant(child, code_bytes, rel_path)
            if chunk:
                constants.append(chunk)
        return constants

    def _try_extract_constant(self, node, code_bytes: bytes, rel_path: str) -> Dict:
        """Returns a constant chunk if this top-level node is a recognized
        constant/variable-declaration pattern, else None."""

        # Python: `NAME = value` is an expression_statement wrapping an assignment node
        # (occasionally the assignment appears unwrapped, depending on grammar version).
        assignment_node = None
        if node.type == "expression_statement" and node.child_count > 0 and node.children[0].type == "assignment":
            assignment_node = node.children[0]
        elif node.type == "assignment":
            assignment_node = node

        if assignment_node:
            name_node = assignment_node.child_by_field_name("left")
            if name_node and name_node.type == "identifier":
                name = code_bytes[name_node.start_byte:name_node.end_byte].decode("utf-8", errors="ignore")
                return self._build_constant_chunk(name, node, code_bytes, rel_path)
            return None

        # JS/TS: `const NAME = value;` / `let NAME = value;` / `var NAME = value;`
        if node.type in ("lexical_declaration", "variable_declaration"):
            for declarator in node.children:
                if declarator.type == "variable_declarator":
                    name_node = declarator.child_by_field_name("name")
                    if name_node:
                        name = code_bytes[name_node.start_byte:name_node.end_byte].decode("utf-8", errors="ignore")
                        # Only the first declarator per statement is captured (covers the
                        # common `const X = ...;` case; `const a = 1, b = 2;` only yields `a`).
                        return self._build_constant_chunk(name, node, code_bytes, rel_path)
            return None

        # Rust: `const NAME: Type = value;` / `static NAME: Type = value;`
        if node.type in ("const_item", "static_item"):
            name_node = node.child_by_field_name("name")
            if name_node:
                name = code_bytes[name_node.start_byte:name_node.end_byte].decode("utf-8", errors="ignore")
                return self._build_constant_chunk(name, node, code_bytes, rel_path)
            return None

        return None

    def _build_constant_chunk(self, name: str, node, code_bytes: bytes, rel_path: str) -> Dict:
        return {
            "type": "constant",
            "name": name,
            "file_path": rel_path,
            "start_line": node.start_point[0] + 1,
            "end_line": node.end_point[0] + 1,
            "code": code_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="ignore"),
            "docstring": "",
            "calls": []
        }

    def _extract_calls_in_subtree(self, node, code_bytes: bytes) -> List[str]:
        """Walks a function/method body and collects the names of every call it makes."""
        calls = []
        for descendant in self._walk(node):
            if descendant.type in self.TARGET_NODES["call"]:
                name = self._get_call_name(descendant, code_bytes)
                if name:
                    calls.append(name)
        return calls

    def _walk(self, node):
        """Depth-first generator over a node and all of its descendants (self included)."""
        yield node
        for child in node.children:
            yield from self._walk(child)

    def _get_call_name(self, call_node, code_bytes: bytes) -> str:
        """Extracts the callee's short name from a call/call_expression/method_invocation node.

        Handles member/attribute/path access (e.g. `obj.method()`, `mod::func()`) by
        taking the rightmost identifier segment, since that's what Neo4j CodeEntity
        nodes are keyed on (`entity.name`).
        """
        func_field = call_node.child_by_field_name("function") or call_node.child_by_field_name("name")
        if not func_field:
            return ""

        text = code_bytes[func_field.start_byte:func_field.end_byte].decode("utf-8", errors="ignore").strip()
        for sep in ("::", "."):
            if sep in text:
                text = text.rsplit(sep, 1)[-1]

        return text.strip()