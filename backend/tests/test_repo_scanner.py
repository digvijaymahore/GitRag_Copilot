import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.parser.repo_scanner import scan_repository


def test_scanner():
    # Scan the project's own 'src' directory
    src_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "src")
    )
    results = scan_repository(src_dir)

    print("\n--- Repository Scan Summary ---")
    print(f"Total Python Files Scanned: {len(results['files'])}")
    print(f"Total Functions Detected: {results['total_functions']}")
    print(f"Total Classes Detected: {results['total_classes']}")

    for file_info in results["files"]:
        print(
            f"  📄 {file_info['file_path']} | Classes: {file_info['classes']} | Functions: {file_info['functions']}"
        )

    assert len(results["files"]) > 0
    print("✅ Repository Scanner working successfully!")


if __name__ == "__main__":
    test_scanner()