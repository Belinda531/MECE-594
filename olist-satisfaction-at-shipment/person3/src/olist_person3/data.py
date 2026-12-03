from dataclasses import dataclass
import pandas as pd

CLASSES = (0,1,2)

@dataclass(frozen=True)
class Partition:
    name: str
    X: pd.DataFrame
    y: pd.Series
    audit: pd.DataFrame
    handoff_column: str = "handoff_at"
    answer_column: str = "review_answered_at"

    def subset(self, columns):
        return Partition(self.name, self.X.loc[:, columns], self.y, self.audit, self.handoff_column, self.answer_column)


def check_development_splits(training: Partition, validation: Partition):
    if training.name != "train" or validation.name != "validation":
        raise ValueError("Development requires train and validation splits")
    if not training.X.index.intersection(validation.X.index).empty:
        raise ValueError("Overlapping training and validation order IDs")
    for p in (training, validation):
        if not p.X.index.equals(p.audit.index) or not p.X.index.is_unique:
            raise ValueError("Development audit rows must align with unique order IDs")
    labels = training.audit[training.answer_column]
    checkpoints = validation.audit[validation.handoff_column]
    if labels.isna().any() or checkpoints.isna().any() or not labels.max() < checkpoints.min():
        raise ValueError("Training labels must be known before validation handoffs")
