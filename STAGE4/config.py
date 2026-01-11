from dataclasses import dataclass
from typing import Optional


@dataclass
class Stage4Config:
    nli_model_name: str = "roberta-large-mnli"
    nli_entailment_threshold: float = 0.7
    nli_contradiction_threshold: float = 0.7
    confidence_aggregation_method: str = "min"
    max_context_window: int = 3
    enable_diagnostics: bool = True
    
    def __post_init__(self):
        assert self.confidence_aggregation_method in ["min", "mean", "product"]
        assert 0.0 <= self.nli_entailment_threshold <= 1.0
        assert 0.0 <= self.nli_contradiction_threshold <= 1.0