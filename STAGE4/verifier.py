from typing import List, Dict, Optional, Any
from dataclasses import dataclass, asdict

from .config import Stage4Config
from .entity_resolver import EntityResolver
from .temporal_resolver import TemporalResolver
from .constraint_extractor import ConstraintExtractor, Polarity
from .constraint_graph import ConstraintGraph, Conflict
from .nli_engine import NLIEngine, NLIResult


@dataclass
class VerificationResult:
    verdict: str
    confidence: float
    explanation: str
    diagnostics: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ClaimVerifier:
    def __init__(self, config: Optional[Stage4Config] = None):
        self.config = config if config else Stage4Config()
        
        self.entity_resolver = EntityResolver(
            max_context_window=self.config.max_context_window
        )
        self.temporal_resolver = TemporalResolver()
        self.constraint_extractor = ConstraintExtractor()
        self.nli_engine = None
    
    def _initialize_nli(self):
        if self.nli_engine is None:
            self.nli_engine = NLIEngine(
                model_name=self.config.nli_model_name,
                entailment_threshold=self.config.nli_entailment_threshold,
                contradiction_threshold=self.config.nli_contradiction_threshold
            )
    
    def verify(self, 
               claim: str, 
               retrieved_passages: List[str],
               context_history: Optional[List[str]] = None) -> VerificationResult:
        
        if context_history is None:
            context_history = []
        
        diagnostics = {} if self.config.enable_diagnostics else None
        
        entities = self.entity_resolver.resolve(claim, context_history)
        if diagnostics is not None:
            diagnostics['entities'] = {k: {'canonical': v.canonical_name, 
                                           'aliases': list(v.aliases)} 
                                      for k, v in entities.items()}
        
        temporal_anchors = self.temporal_resolver.resolve(claim, context_history)
        if diagnostics is not None:
            diagnostics['temporal_anchors'] = [
                {'time_index': a.time_index, 
                 'relation': a.relation.value if a.relation else None,
                 'is_persistent': a.is_persistent}
                for a in temporal_anchors
            ]
        
        constraints = self.constraint_extractor.extract(claim, entities, temporal_anchors)
        if diagnostics is not None:
            diagnostics['constraints'] = [
                {'entity': c.entity,
                 'predicate': c.predicate,
                 'polarity': c.polarity.value,
                 'time_index': c.time_anchor.time_index,
                 'is_persistent': c.is_persistent}
                for c in constraints
            ]
        
        graph = ConstraintGraph()
        graph.add_constraints(constraints)
        
        conflicts = graph.detect_conflicts()
        if diagnostics is not None:
            diagnostics['conflicts'] = [
                {'type': cf.conflict_type,
                 'entity': cf.constraint1.entity,
                 'predicate1': cf.constraint1.predicate,
                 'predicate2': cf.constraint2.predicate,
                 'polarity1': cf.constraint1.polarity.value,
                 'polarity2': cf.constraint2.polarity.value,
                 'severity': cf.severity}
                for cf in conflicts
            ]
        
        if not conflicts:
            if not retrieved_passages:
                return VerificationResult(
                    verdict="INSUFFICIENT_EVIDENCE",
                    confidence=0.0,
                    explanation="No evidence passages provided and no internal conflicts detected.",
                    diagnostics=diagnostics
                )
            
            return VerificationResult(
                verdict="SUPPORTED",
                confidence=0.5,
                explanation="No logical conflicts detected in claim structure. No contradictory evidence found.",
                diagnostics=diagnostics
            )
        
        self._initialize_nli()
        
        nli_results = []
        conflict_contexts = []
        
        for conflict in conflicts:
            context = self._build_conflict_context(conflict)
            conflict_contexts.append(context)
            
            nli_result = self.nli_engine.targeted_verify(
                claim_text=claim,
                conflict_context=context,
                passages=retrieved_passages
            )
            nli_results.append(nli_result)
        
        if diagnostics is not None:
            diagnostics['nli_results'] = [
                {'premise': r.premise[:100],
                 'hypothesis': r.hypothesis[:100],
                 'entailment': r.entailment_score,
                 'contradiction': r.contradiction_score,
                 'label': r.predicted_label}
                for r in nli_results
            ]
        
        verdict, confidence = self._aggregate_results(conflicts, nli_results)
        explanation = self._build_explanation(verdict, conflicts, nli_results)
        
        return VerificationResult(
            verdict=verdict,
            confidence=confidence,
            explanation=explanation,
            diagnostics=diagnostics
        )
    
    def _build_conflict_context(self, conflict: Conflict) -> str:
        c1 = conflict.constraint1
        c2 = conflict.constraint2
        
        pol1 = "does" if c1.polarity == Polarity.POSITIVE else "does not"
        pol2 = "does" if c2.polarity == Polarity.POSITIVE else "does not"
        
        context = (f"Conflict: {c1.entity} {pol1} {c1.predicate} "
                  f"(time={c1.time_anchor.time_index}) but "
                  f"{c2.entity} {pol2} {c2.predicate} "
                  f"(time={c2.time_anchor.time_index})")
        
        return context
    
    def _aggregate_results(self, 
                          conflicts: List[Conflict], 
                          nli_results: List[NLIResult]) -> tuple[str, float]:
        
        if not conflicts or not nli_results:
            return "INSUFFICIENT_EVIDENCE", 0.0
        
        refutation_scores = []
        support_scores = []
        
        for nli_result in nli_results:
            if nli_result.predicted_label == "contradiction":
                refutation_scores.append(nli_result.contradiction_score)
            elif nli_result.predicted_label == "entailment":
                support_scores.append(nli_result.entailment_score)
        
        if refutation_scores:
            if self.config.confidence_aggregation_method == "max":
                confidence = max(refutation_scores)
            elif self.config.confidence_aggregation_method == "mean":
                confidence = sum(refutation_scores) / len(refutation_scores)
            elif self.config.confidence_aggregation_method == "min":
                confidence = min(refutation_scores)
            else:
                confidence = max(refutation_scores)
            
            return "REFUTED", confidence
        
        if support_scores:
            if self.config.confidence_aggregation_method == "max":
                confidence = max(support_scores)
            elif self.config.confidence_aggregation_method == "mean":
                confidence = sum(support_scores) / len(support_scores)
            elif self.config.confidence_aggregation_method == "min":
                confidence = min(support_scores)
            else:
                confidence = max(support_scores)
            
            return "SUPPORTED", confidence
        
        avg_entailment = sum(r.entailment_score for r in nli_results) / len(nli_results)
        avg_contradiction = sum(r.contradiction_score for r in nli_results) / len(nli_results)
        
        if avg_contradiction > self.config.nli_contradiction_threshold:
            return "REFUTED", avg_contradiction
        elif avg_entailment > self.config.nli_entailment_threshold:
            return "SUPPORTED", avg_entailment
        else:
            return "INSUFFICIENT_EVIDENCE", max(avg_entailment, avg_contradiction)
    
    def _build_explanation(self, 
                          verdict: str, 
                          conflicts: List[Conflict],
                          nli_results: List[NLIResult]) -> str:
        
        explanation_parts = []
        
        explanation_parts.append(f"Verdict: {verdict}")
        
        if conflicts:
            explanation_parts.append(f"Detected {len(conflicts)} logical conflict(s) in claim structure:")
            for i, conflict in enumerate(conflicts[:3], 1):
                explanation_parts.append(
                    f"  {i}. {conflict.conflict_type} for entity '{conflict.constraint1.entity}' "
                    f"(severity: {conflict.severity:.2f})"
                )
        
        if nli_results:
            entailment_count = sum(1 for r in nli_results 
                                  if r.entailment_score >= self.config.nli_entailment_threshold)
            contradiction_count = sum(1 for r in nli_results 
                                     if r.contradiction_score >= self.config.nli_contradiction_threshold)
            
            explanation_parts.append(
                f"NLI verification: {entailment_count} passage(s) support, "
                f"{contradiction_count} passage(s) contradict"
            )
        
        if verdict == "REFUTED":
            explanation_parts.append("Evidence contradicts the claim.")
        elif verdict == "SUPPORTED":
            explanation_parts.append("Evidence supports the claim.")
        else:
            explanation_parts.append("Insufficient evidence to verify claim.")
        
        return " ".join(explanation_parts)