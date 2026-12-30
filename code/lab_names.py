"""The names of mice and fields.

A mouse has the same number within its experiment in every figure: K10MS2[8] is mouse 8 of the K10MS2 mice. The numbers follow the
paper: the mouse shown first is mouse 1.
  K10MS2     the K10MS2 mice (Figs. 1 to 4, figs. S1 to S4)          HRAS     the control and HRas G12V mice (Fig. 3, fig. S3)
  K14MS2     the K14MS2 mice (Fig. 4, fig. S4)                       ECAD     the control, Ecad-het and Ecad-homo mice (Fig. 5, fig. S5)
  K10MNG     the K10-mNeonGreen mice (Fig. 4, fig. S4)               STAINED  the mice of the K10 and K14 stainings (Fig. 3D, fig. S3)

The lab's files have names of their own. The list that links the two (LIST in the data root LIN_DATA_ROOT) stays with the images and is not in
this repository. The scripts ask for a name in the form that a file or table uses:
  K10MS2[8].folder    the mouse's image folder        .id, .name, .key, .tag and so on    its name in tables and file names
  lab_name("field1")  a field, a visit or another name in the list
Without the list a script stops. For images of your own set LIN_LAB_NAMES=none: then a name stands for itself, "field1" for lab_name("field1").

In a shell:  python code/lab_names.py K14MS2 1 id    or    python code/lab_names.py field1"""
import functools
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

LIST = "downstream/paper_inputs/lab_names_config.json"


@functools.lru_cache(maxsize=None)
def the_list():
    """The lab's list, or None when names stand for themselves"""
    if os.environ.get("LIN_LAB_NAMES") == "none":
        return None
    file = Path(os.environ.get("LIN_DATA_ROOT") or "LIN_DATA_ROOT is not set") / LIST
    if not file.is_file():
        raise SystemExit(f"the list of the lab's names is not there: {file}. Point LIN_DATA_ROOT at the data root, or set LIN_LAB_NAMES=none "
                         "for images of your own (code/lab_names.py)")
    return json.loads(file.read_text())


def lab_name(name):
    """The lab's name of a field, a visit, a folder or a group of mice"""
    return the_list()[name] if the_list() else name


@dataclass(frozen=True)
class Mouse:
    line: str
    number: int

    def __getattr__(self, form):
        if form.startswith("_"):
            raise AttributeError(form)
        return the_list()["mice"][f"{self.line} mouse {self.number}"][form] if the_list() else f"{self.line}_mouse_{self.number}"

    def __str__(self):
        raise TypeError(f"{self.line}[{self.number}]: say which form of the name, for example .id")


@dataclass(frozen=True)
class Mice:
    line: str

    def __getitem__(self, number):
        return Mouse(self.line, number)


K10MS2, K14MS2, K10MNG, HRAS, ECAD, STAINED = (Mice(line) for line in ("K10MS2", "K14MS2", "K10MNG", "HRAS", "ECAD", "STAINED"))


def in_data_files(table):
    """A table with its mice named as the paper's data files name them. The list gives each mouse's labels in the data files (data_s_labels) and,
    once the files are renamed, its new name there (data_s_new). While that is empty, nothing changes."""
    if "Mouse" not in table.index.names or not the_list():
        return table
    new = {label: mouse["data_s_new"] for mouse in the_list()["mice"].values() if mouse["data_s_new"] for label in mouse["data_s_labels"]}
    return table.rename(index=new, level="Mouse") if new else table


if __name__ == "__main__":
    print(lab_name(sys.argv[1]) if len(sys.argv) == 2 else getattr(Mice(sys.argv[1])[int(sys.argv[2])], sys.argv[3]))
