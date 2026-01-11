from typing import List, Dict, Set, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict

from .constraint_extractor import Constraint, Polarity
from .temporal_resolver import TemporalAnchor


@dataclass
class Conflict:
    constraint1: Constraint
    constraint2: Constraint
    conflict_type: str
    severity: float
    
    def __repr__(self):
        return (f"Conflict(type={self.conflict_type}, "
                f"entity={self.constraint1.entity}, "
                f"predicate={self.constraint1.predicate}, "
                f"severity={self.severity:.2f})")


class ConstraintGraph:
    def __init__(self):
        self.constraints_by_entity: Dict[str, List[Constraint]] = defaultdict(list)
        self.all_constraints: List[Constraint] = []
    
    def add_constraint(self, constraint: Constraint):
        self.all_constraints.append(constraint)
        self.constraints_by_entity[constraint.entity].append(constraint)
    
    def add_constraints(self, constraints: List[Constraint]):
        for constraint in constraints:
            self.add_constraint(constraint)
    
    def detect_conflicts(self) -> List[Conflict]:
        conflicts = []
        
        for entity, entity_constraints in self.constraints_by_entity.items():
            entity_conflicts = self._detect_entity_conflicts(entity_constraints)
            conflicts.extend(entity_conflicts)
        
        return conflicts
    
    def _detect_entity_conflicts(self, constraints: List[Constraint]) -> List[Conflict]:
        conflicts = []
        
        for i in range(len(constraints)):
            for j in range(i + 1, len(constraints)):
                c1, c2 = constraints[i], constraints[j]
                
                conflict = self._check_conflict(c1, c2)
                if conflict:
                    conflicts.append(conflict)
        
        return conflicts
    
    def _check_conflict(self, c1: Constraint, c2: Constraint) -> Optional[Conflict]:
        pred1_norm = self._normalize_predicate(c1.predicate)
        pred2_norm = self._normalize_predicate(c2.predicate)
        
        predicates_similar = self._predicates_similar(pred1_norm, pred2_norm)
        
        if not predicates_similar:
            return None
        
        if c1.polarity != c2.polarity:
            temporal_overlap = self._temporal_overlap(c1.time_anchor, c2.time_anchor)
            
            if temporal_overlap:
                severity = self._compute_severity(c1, c2, temporal_overlap)
                
                return Conflict(
                    constraint1=c1,
                    constraint2=c2,
                    conflict_type="polarity_mismatch",
                    severity=severity
                )
        
        if c1.polarity == c2.polarity:
            if c1.is_persistent and c2.is_persistent:
                pred_exact = (pred1_norm == pred2_norm)
                if pred_exact and c1.time_anchor.time_index != c2.time_anchor.time_index:
                    return Conflict(
                        constraint1=c1,
                        constraint2=c2,
                        conflict_type="redundant_persistent",
                        severity=0.3
                    )
        
        return None
    
    def _normalize_predicate(self, predicate: str) -> str:
        normalized = predicate.lower().strip()
        
        replacements = {
            'does not': 'not',
            'did not': 'not',
            'is not': 'not',
            'was not': 'not',
            'are not': 'not',
            'were not': 'not',
        }
        
        for old, new in replacements.items():
            normalized = normalized.replace(old, new)
        
        import re
        normalized = re.sub(r'\s+', ' ', normalized)
        
        return normalized
    
    def _predicates_similar(self, pred1: str, pred2: str) -> bool:
        if pred1 == pred2:
            return True
        
        words1 = set(pred1.split())
        words2 = set(pred2.split())
        
        common = words1 & words2
        union = words1 | words2
        
        if len(union) == 0:
            return False
        
        jaccard = len(common) / len(union)
        return jaccard > 0.5
    
    def _temporal_overlap(self, anchor1: TemporalAnchor, anchor2: TemporalAnchor) -> float:
        if anchor1.is_persistent and anchor2.is_persistent:
            return 1.0
        
        if anchor1.is_persistent or anchor2.is_persistent:
            return 0.8
        
        if anchor1.time_index == anchor2.time_index:
            return 1.0
        
        time_distance = abs(anchor1.time_index - anchor2.time_index)
        
        if time_distance <= 1:
            return 0.5
        
        return 0.0
    
    def _compute_severity(self, c1: Constraint, c2: Constraint, temporal_overlap: float) -> float:
        base_severity = temporal_overlap
        
        if c1.is_persistent or c2.is_persistent:
            base_severity *= 1.2
        
        pred1_norm = self._normalize_predicate(c1.predicate)
        pred2_norm = self._normalize_predicate(c2.predicate)
        
        if pred1_norm == pred2_norm:
            base_severity *= 1.1
        
        return min(base_severity, 1.0)
    
    def aggregate_constraints(self) -> Dict[str, Dict[str, List[Constraint]]]:
        aggregated = defaultdict(lambda: defaultdict(list))
        
        for constraint in self.all_constraints:
            pred_norm = self._normalize_predicate(constraint.predicate)
            aggregated[constraint.entity][pred_norm].append(constraint)
        
        return dict(aggregated)
    
    def get_constraints_for_entity(self, entity: str) -> List[Constraint]:
        return self.constraints_by_entity.get(entity, [])
    
    def get_all_entities(self) -> Set[str]:
        return set(self.constraints_by_entity.keys())