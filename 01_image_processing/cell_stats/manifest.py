"""The manifest of a table: what it holds, how it was made, and its checksums."""
import dataclasses
import json
from dataclasses import dataclass, field

import pandas as pd

from cell_stats import schema
from cell_stats.integrity import canonical_frame_hash, label_set_hash


@dataclass
class Manifest:
    product: str
    animal: str
    roi: str
    timepoint: str
    status: str
    schema_version: str
    algorithm_version: str
    generation_fence: int
    attempt_id: str
    n_labels_full: int = 0
    labels_hash_full: str = ""
    n_labels_selected: int = 0
    labels_hash_selected: str = ""
    rows_hash: str = ""
    input_fingerprints: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), sort_keys=True, indent=2)

    @classmethod
    def from_json(cls, text: str) -> "Manifest":
        return cls(**json.loads(text))

    def validate_against_shard(self, df: pd.DataFrame):
        """(True, "ok") when the table agrees with this manifest, else (False, why)."""
        if int(self.n_labels_full) != int(df.shape[0]):
            return False, f"label count mismatch: manifest {self.n_labels_full} vs shard {df.shape[0]}"
        if self.labels_hash_full != label_set_hash(df["label"]):
            return False, "label-set hash mismatch"
        if self.rows_hash != canonical_frame_hash(df):
            return False, "rows hash mismatch (cells differ from manifest)"
        if self.product == schema.PRODUCT_MATCHED:
            sel = schema.selected_view(df)
            if int(self.n_labels_selected) != int(sel.shape[0]):
                return False, "selected label count mismatch"
            if self.labels_hash_selected != label_set_hash(sel["label"]):
                return False, "selected label-set hash mismatch"
        return True, "ok"
