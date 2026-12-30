"""The spatial method comparison table, read from comparison/methods_table.md."""
import re
from pathlib import Path

import pandas as pd

TABLE = Path(__file__).resolve().parents[1] / "comparison" / "methods_table.md"


def _plain(text):
    """`text` without markdown bold and links."""
    return re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text).replace("**", "").strip()


def _cells(line):
    return [_plain(cell) for cell in line.strip().strip("|").split("|")]


def load(path=TABLE):
    """One row per method and question, preserving section names and the printed answers."""
    lines = [line for line in Path(path).read_text(encoding="utf-8").splitlines() if line.startswith("|")]
    header, rows = _cells(lines[0]), [_cells(line) for line in lines[2:]]
    records = []
    for method, *answers in rows:
        if not any(answers):
            section = method
        else:
            records.extend((section, method, question, answer)
                           for question, answer in zip(header[1:], answers, strict=True))
    return pd.DataFrame(records, columns=["section", "method", "question", "answer"])


def notes(path=TABLE):
    """The numbered notes under the table, as {number: text}."""
    text = Path(path).read_text(encoding="utf-8")
    return dict(re.findall(r"^(\d)\. (.+)$", _plain(text), flags=re.MULTILINE))
