"""Fill the generated block of README.md from results/ (numbers are never typed by hand). Laptop, standard library.

  python -m scripts.make_readme

A block is the text between `<!-- BEGIN name -->` and `<!-- END name -->`; everything else in README.md is prose.
"""
import re
from pathlib import Path

README = Path("README.md")
P2 = Path("results/p2_r3.md")
R4 = Path("results/p2_r4.md")
INVESTIGATION = Path("results/p2_cem_investigation.md")
DIAGNOSIS = Path("results/p2_cem_diagnosis.md")  # branch exp/cem-diagnosis
DIAGNOSIS_PLOT = Path("results/p2_cem_diagnosis.png")


def section(text, title):
    """Body of the '## title' section of a markdown file (up to the next '## ' heading)."""
    m = re.search(rf"^## {re.escape(title)}\n\n(.*?)(?=\n## |\Z)", text, re.S | re.M)
    if not m:
        raise ValueError(f"section '{title}' not found")
    return m.group(1).strip()


def p2_block():
    return section(P2.read_text(), "Results")


def planner_row(results, planner):
    """-> (successes, n, rate %, CI low %, CI high %, paper rate) from a row of the Results table in p2_r3.md."""
    m = re.search(rf"^\| {re.escape(planner)}[^|]*\| (\d+)/(\d+) \| ([\d.]+) \| ([\d.]+)–([\d.]+) \| ([\d.]+) \(Table",
                  results, re.M)
    k, n, rate, lo, hi, paper = m.groups()
    return int(k), int(n), float(rate), float(lo), float(hi), float(paper)


def planner_text(p):
    """-> (text, whether the paper's rate lies inside our Wilson CI)."""
    k, n, rate, lo, hi, paper = p
    return f"{k}/{n} = {rate:g}% (CI {lo:g}–{hi:g}) vs. paper {paper:g}", lo <= 100 * paper <= hi


def diagnosis_bullet():
    """Bullet + plot from results/p2_cem_diagnosis.md: steps 9 -> 30 of P (predicted), R (real), success."""
    text = DIAGNOSIS.read_text()
    verdict = re.search(r"^\*\*(SUPPORTED|NOT SUPPORTED|INCONCLUSIVE)\*\*", text, re.M).group(1)
    row = lambda name: [float(x) for x in re.search(rf"^\| {name} \| ([\d.]+) \| ([\d.]+) \|", text, re.M).groups()]
    (p9, p30), (r9, r30), (s9, s30) = row("P: predicted objective"), row("R: real embedding distance"), row("Success rate")
    pairs, n = re.search(r"(\d+) of (\d+) pairs had P fall while R rose", text).groups()
    reading = {"SUPPORTED": "Consistent with the planner exploiting world-model errors",
               "NOT SUPPORTED": "Not consistent with the planner exploiting world-model errors",
               "INCONCLUSIVE": "Neither supports nor rules out the planner exploiting world-model errors"}[verdict]
    return (f"- **Diagnosis** ([{DIAGNOSIS}]({DIAGNOSIS})): from CEM step 9 to 30, the world model's predicted "
            f"distance to goal fell ({p9:.2f} -> {p30:.2f}) while the real distance rose ({r9:.2f} -> {r30:.2f}) "
            f"and success fell ({100 * s9:.0f}% -> {100 * s30:.0f}%); {pairs}/{n} pairs show this. {reading} "
            f"(pre-registered test: {verdict}).\n\n"
            f"  ![Predicted vs. real distance to goal, state distance and success over 30 CEM steps]({DIAGNOSIS_PLOT})")


def glance():
    """Bullets for the top of the README, each number read from a results file."""
    results = section(P2.read_text(), "Results")
    mpc, mpc_in = planner_text(planner_row(results, "MPC-CEM"))
    cem, cem_in = planner_text(planner_row(results, "Plain CEM"))
    iters = re.search(r"after (\d+) MPC iterations", results).group(1)
    peak, peak_step, last, last_step = re.search(r"\(([\d.]+) at step (\d+), ([\d.]+) at step (\d+)\)", results).groups()
    rows = re.findall(r"^\| (\d+) \| (\d+) \| ([\d.]+) ± [\d.]+ \| ([\d.]+) ± [\d.]+ \|",
                      section(R4.read_text(), "Results"), re.M)
    (h1, _, m1, b1), (h9, s9, m9, b9) = rows[0], rows[-1]
    return "\n".join([
        f"- **MPC-CEM:** {mpc}: {'consistent' if mpc_in else 'not consistent'}; stopped after {iters} MPC "
        "iterations by our time limit.",
        f"- **Plain CEM:** {cem}: {'consistent' if cem_in else 'not reproduced'}; investigated in "
        f"[{INVESTIGATION}]({INVESTIGATION}).",
        f"- **CEM success vs. optimisation steps:** peaked at {peak} (step {peak_step}) and fell to {last} "
        f"(step {last_step}). Observed: more optimisation lowered real success. One possible reading: the planner "
        "exploits errors of the world model (tested in the next bullet).",
        diagnosis_bullet(),
        f"- **Prediction error** (visual-feature MSE, [{R4}]({R4})): {m1} at {h1} model step and {m9} at {h9} "
        f"({s9} simulator steps), vs. {b1} and {b9} for a \"nothing moves\" baseline (about "
        f"{float(b1) / float(m1):.0f}x lower at {h1} step and {float(b9) / float(m9):.0f}x lower at {h9} steps "
        "than the baseline).",
    ])


def main():
    text = README.read_text()
    for name, body in {"glance": glance(), "p2": p2_block()}.items():
        pat = re.compile(rf"(<!-- BEGIN {name} -->\n).*?(<!-- END {name} -->)", re.S)
        if not pat.search(text):
            raise ValueError(f"block {name} missing in README.md")
        text = pat.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)
    README.write_text(text)
    print("README.md blocks filled: glance, p2")


if __name__ == "__main__":
    main()
