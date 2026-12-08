import os
import sys

# Ensure src/ is accessible on Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.ast_parser import CodeASTParser


def test_parser_run():
    print("\n--- Testing GitRAG-Pilot AST Parser ---")
    
    parser = CodeASTParser()
    target_file = os.path.abspath(__file__)
    repo_root = os.path.dirname(target_file)

    result = parser.parse_file(target_file, repo_root)

    print(f"✅ Successfully Parsed File: {result['file_path']}")
    print(f"📦 Extracted Chunks Count: {len(result['chunks'])}")
    print(f"🔗 Extracted Imports Count: {len(result['imports'])}")

    assert "file_path" in result
    assert isinstance(result["chunks"], list)
    print("✨ ALL CHECKS PASSED PERFECTLY!\n")


if __name__ == "__main__":
    test_parser_run()