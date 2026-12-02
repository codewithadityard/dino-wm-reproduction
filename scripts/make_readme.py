"""Fill the generated block of README.md from results/ (numbers are never typed by hand). Laptop, standard library.

  python -m scripts.make_readme

A block is the text between `<!-- BEGIN name -->` and `<!-- END name -->`; everything else in README.md is prose.
"""
import re
from pathlib import Path

README = Path("README.md")
P2 = Path("results/p2_r3.md")


def section(text, title):
    """Body of the '## title' section of a markdown file (up to the next '## ' heading)."""
    m = re.search(rf"^## {re.escape(title)}\n\n(.*?)(?=\n## |\Z)", text, re.S | re.M)
    if not m:
        raise ValueError(f"section '{title}' not found")
    return m.group(1).strip()


def p2_block():
    return section(P2.read_text(), "Results")


def main():
    text = README.read_text()
    pat = re.compile(r"(<!-- BEGIN p2 -->\n).*?(<!-- END p2 -->)", re.S)
    if not pat.search(text):
        raise ValueError("block p2 missing in README.md")
    README.write_text(pat.sub(lambda m: m.group(1) + p2_block() + "\n" + m.group(2), text))
    print("README.md block filled: p2")


if __name__ == "__main__":
    main()
