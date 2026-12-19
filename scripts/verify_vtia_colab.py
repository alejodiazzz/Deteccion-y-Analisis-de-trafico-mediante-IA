import json
from pathlib import Path
from zipfile import ZipFile
import csv
from scripts.scan_accident9k import OUT
from scripts.pack_accident9k import exclusions
from collections import Counter
import ast
import re


def check():
    nb = Path("notebooks/VTIA_Colab.ipynb")
    data = json.loads(nb.read_text(encoding="utf8"))
    digest = (OUT / "VTIA_Colab.sha256").read_text()
    assert len(digest) == 64
    for cell in data["cells"]:
        if cell["cell_type"] == "code":
            cell["source"] = [
                re.sub(
                    r'huella == "(HASH_AQUI|[0-9a-f]{64})"',
                    f'huella == "{digest}"',
                    line,
                )
                for line in cell["source"]
            ]
            source = "".join(cell["source"])
            if not source.startswith("%"):
                ast.parse(source)
    assert digest in json.dumps(data)
    nb.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf8")
    with ZipFile(OUT / "VTIA_Colab.zip") as z:
        names = set(z.namelist())
        images = [name for name in names if name.endswith(".jpg")]
        assert all(
            name.replace("/images/", "/labels/")[:-4] + ".txt" in names
            for name in images
        )
        assert all(
            not name.startswith("/") and ".." not in Path(name).parts for name in names
        )
        assert not (exclusions() & {Path(n).stem for n in images})
        for n in names:
            if "/labels/" in n:
                for line in z.read(n).decode("utf-8-sig").splitlines():
                    if line.strip():
                        assert len(line.split()) == 5 and float(line.split()[0]) == 0
        print(Counter(n.rsplit("/", 1)[0] for n in images))
    with (OUT / "ranking.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len({r["id"] for r in rows}) == len(rows) == 5979
    print(Counter(r["status"] for r in rows))


if __name__ == "__main__":
    check()
