"""README checks (laptop): the generated block matches the results file, local links resolve."""
import re
from pathlib import Path

from scripts.make_readme import README, p2_block


def test_p2_block_matches_results():
    body = re.search(r"<!-- BEGIN p2 -->\n(.*?)\n<!-- END p2 -->", README.read_text(), re.S).group(1)
    assert body == p2_block()


def test_local_links_resolve():
    links = re.findall(r"\]\(([^)#]+)\)", README.read_text())
    missing = [l for l in links if not l.startswith("http") and not Path(l).exists()]
    assert links and not missing, missing
