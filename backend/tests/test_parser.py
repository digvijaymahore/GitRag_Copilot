import os
import sys

# Add project root directory to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.parser.python_parser import parse_python_code


def test_parser():
    sample_code = """
class DataProcessor:
    def __init__(self, name):
        self.name = name

    def process(self):
        print("Processing data...")

def main():
    processor = DataProcessor("Test")
    processor.process()
"""

    result = parse_python_code(sample_code)
    print("\n--- AST Parser Output ---")
    print(f"Classes Found: {result['classes']}")
    print(f"Functions Found: {result['functions']}")
    print(f"Syntax Errors Present: {result['has_errors']}")

    assert "DataProcessor" in result["classes"]
    assert "process" in result["functions"]
    assert "main" in result["functions"]
    print("✅ Tree-Sitter Parser is working as expected!")


if __name__ == "__main__":
    test_parser()