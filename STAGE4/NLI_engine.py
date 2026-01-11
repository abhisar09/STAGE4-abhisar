import torch
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


@dataclass
class NLIResult:
    premise: str
    hypothesis: str
    entailment_score: float
    contradiction_score: float
    neutral_score: float
    predicted_label: str
    
    def __repr__(self):
        return (f"NLIResult(label={self.predicted_label}, "
                f"entail={self.entailment_score:.3f}, "
                f"contra={self.contradiction_score:.3f})")


class NLIEngine:
    def __init__(self, 
                 model_name: str = "roberta-large-mnli",
                 entailment_threshold: float = 0.7,
                 contradiction_threshold: float = 0.7,
                 device: Optional[str] = None):
        
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers library is required for NLI. Install with: pip install transformers")
        
        self.model_name = model_name
        self.entailment_threshold = entailment_threshold
        self.contradiction_threshold = contradiction_threshold
        
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        self.tokenizer = None
        self.model = None
        self._initialized = False
    
    def _initialize(self):
        if self._initialized:
            return
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        
        self._initialized = True
    
    def verify_claim_against_passage(self, claim: str, passage: str) -> NLIResult:
        self._initialize()
        
        inputs = self.tokenizer(
            passage,
            claim,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)[0]
        
        probs_cpu = probs.cpu().numpy()
        
        label_mapping = {0: "contradiction", 1: "neutral", 2: "entailment"}
        
        if self.model_name.startswith("roberta"):
            contradiction_score = float(probs_cpu[0])
            neutral_score = float(probs_cpu[1])
            entailment_score = float(probs_cpu[2])
        else:
            entailment_score = float(probs_cpu[0])
            neutral_score = float(probs_cpu[1])
            contradiction_score = float(probs_cpu[2])
        
        predicted_idx = int(torch.argmax(probs).item())
        predicted_label = label_mapping.get(predicted_idx, "neutral")
        
        return NLIResult(
            premise=passage,
            hypothesis=claim,
            entailment_score=entailment_score,
            contradiction_score=contradiction_score,
            neutral_score=neutral_score,
            predicted_label=predicted_label
        )
    
    def batch_verify(self, claim: str, passages: List[str]) -> List[NLIResult]:
        results = []
        
        for passage in passages:
            result = self.verify_claim_against_passage(claim, passage)
            results.append(result)
        
        return results
    
    def aggregate_nli_results(self, results: List[NLIResult]) -> Tuple[str, float]:
        if not results:
            return "INSUFFICIENT_EVIDENCE", 0.0
        
        entailment_count = sum(1 for r in results if r.entailment_score >= self.entailment_threshold)
        contradiction_count = sum(1 for r in results if r.contradiction_score >= self.contradiction_threshold)
        
        max_entailment = max(r.entailment_score for r in results)
        max_contradiction = max(r.contradiction_score for r in results)
        
        if contradiction_count > 0:
            return "REFUTED", max_contradiction
        
        if entailment_count > 0:
            return "SUPPORTED", max_entailment
        
        avg_entailment = sum(r.entailment_score for r in results) / len(results)
        avg_contradiction = sum(r.contradiction_score for r in results) / len(results)
        
        if avg_entailment > avg_contradiction:
            return "SUPPORTED", avg_entailment
        elif avg_contradiction > avg_entailment:
            return "REFUTED", avg_contradiction
        else:
            return "INSUFFICIENT_EVIDENCE", max(avg_entailment, avg_contradiction)
    
    def targeted_verify(self, 
                       claim_text: str, 
                       conflict_context: str, 
                       passages: List[str]) -> NLIResult:
        augmented_claim = f"{conflict_context} {claim_text}".strip()
        
        results = self.batch_verify(augmented_claim, passages)
        
        if not results:
            return NLIResult(
                premise="",
                hypothesis=claim_text,
                entailment_score=0.0,
                contradiction_score=0.0,
                neutral_score=1.0,
                predicted_label="neutral"
            )
        
        best_result = max(results, key=lambda r: max(r.entailment_score, r.contradiction_score))
        return best_result