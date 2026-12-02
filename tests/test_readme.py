"""README checks (laptop): the generated block matches the results file, local links resolve."""
import re
from pathlib import Path

from scripts.make_readme import README, glance, p2_block


def block(name):
    return re.search(rf"<!-- BEGIN {name} -->\n(.*?)\n<!-- END {name} -->", README.read_text(), re.S).group(1)


def test_p2_block_matches_results():
    assert block("p2") == p2_block()


def test_glance_matches_results():
    assert block("glance") == glance()


def test_local_links_resolve():
    links = re.findall(r"\]\(([^)#]+)\)", README.read_text())
    missing = [l for l in links if not l.startswith("http") and not Path(l).exists()]
    assert links and not missing, missing
