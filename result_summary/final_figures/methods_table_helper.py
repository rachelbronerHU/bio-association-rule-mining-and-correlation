"""The spatial method comparison table, read from comparison/methods_table.md."""
import re
from pathlib import Path

import pandas as pd

TABLE = Path(__file__).resolve().parents[1] / "comparison" / "methods_table.md"
LEFT_OUT = ["What it adds"]
NOTE_MARKS = str.maketrans("¹²³⁴⁵⁶⁷⁸⁹", "123456789")


def _plain(text):
    """`text` without markdown bold and links."""
    return re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text).replace("**", "").strip()


def _cells(line):
    return [_plain(cell) for cell in line.strip().strip("|").split("|")]


def load(path=TABLE):
    """One row per method and question: 'method', 'question', 'yes', 'fdr' (an FDR is added) and 'note'
    (the note's number, or '')."""
    lines = [line for line in Path(path).read_text(encoding="utf-8").splitlines() if line.startswith("|")]
    header, rows = _cells(lines[0]), [_cells(line) for line in lines[2:]]
    table = pd.DataFrame(rows, columns=header).set_index("Method").drop(columns=LEFT_OUT)
    long = table.rename(columns=lambda name: name.rstrip("?")).stack().rename("answer").reset_index()
    long.columns = ["method", "question", "answer"]
    return long.assign(yes=long["answer"].str.startswith("✓"),
                       fdr=long["answer"].str.contains("FDR"),
                       note=long["answer"].str.translate(NOTE_MARKS).str.extract(r"(\d)$", expand=False).fillna(""))


def notes(path=TABLE):
    """The numbered notes under the table, as {number: text}."""
    text = Path(path).read_text(encoding="utf-8")
    return dict(re.findall(r"^(\d)\. (.+)$", text, flags=re.MULTILINE))
