"""Static checks for the manuscript, for machines without a TeX installation.

    python paper/scripts/check_latex.py

Checks, across main.tex and every \\input'ed section: balanced braces and environments, every \\ref /
\\cref target defined by a \\label, every \\cite key present in references.bib, and every \\includegraphics
and \\input file present. It does not replace a real build (the manuscript workflow runs latexmk).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
GRAPHICS = [PAPER / "../reports/figures", PAPER / "../docs/images"]


def strip_comments(tex: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", tex)


def collect(path: Path, seen: list[Path]) -> str:
    seen.append(path)
    text = strip_comments(path.read_text(encoding="utf-8"))
    for m in re.finditer(r"\\input\{([^}]+)\}", text):
        child = PAPER / (m.group(1) if m.group(1).endswith(".tex") else m.group(1) + ".tex")
        if not child.exists():
            errors.append(f"missing \\input file: {child.relative_to(PAPER)}")
        elif child.parent.name == "sections":
            text += "\n" + collect(child, seen)
        else:
            seen.append(child)
    return text


errors: list[str] = []
files: list[Path] = []
tex = collect(PAPER / "main.tex", files)

for f in files:
    body = strip_comments(f.read_text(encoding="utf-8")).replace("\\{", "").replace("\\}", "")
    if body.count("{") != body.count("}"):
        errors.append(f"{f.relative_to(PAPER)}: unbalanced braces ({body.count('{')} vs {body.count('}')})")
    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", body):
        if m.group(1) == "begin":
            stack.append(m.group(2))
        elif not stack or stack.pop() != m.group(2):
            errors.append(f"{f.relative_to(PAPER)}: \\end{{{m.group(2)}}} does not match")
    if stack:
        errors.append(f"{f.relative_to(PAPER)}: unclosed environments {stack}")

labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
for refs in re.findall(r"\\(?:ref|cref|Cref|autoref|eqref)\{([^}]+)\}", tex):
    for r in refs.split(","):
        if r.strip() not in labels:
            errors.append(f"undefined reference: {r.strip()}")

bib = (PAPER / "references.bib").read_text(encoding="utf-8")
keys = set(re.findall(r"@\w+\{([^,]+),", bib))
cited = set()
for group in re.findall(r"\\cite[tp]?\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex):
    cited.update(k.strip() for k in group.split(","))
for k in sorted(cited - keys):
    errors.append(f"citation key not in references.bib: {k}")

for g in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex):
    if not any((d / g).exists() or (d / f"{g}.pdf").exists() or (d / f"{g}.png").exists() for d in GRAPHICS):
        errors.append(f"missing figure: {g}")

print(f"checked {len(files)} files, {len(labels)} labels, {len(cited)} cited keys "
      f"({len(keys - cited)} bib entries not cited)")
if errors:
    print("\n".join("ERROR " + e for e in errors))
    sys.exit(1)
print("OK")
