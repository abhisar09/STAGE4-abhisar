import re
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from enum import Enum


class TemporalRelation(Enum):
    BEFORE = "before"
    AFTER = "after"
    DURING = "during"
    SIMULTANEOUS = "simultaneous"


@dataclass
class TemporalAnchor:
    time_index: int
    relation: TemporalRelation
    reference_index: Optional[int] = None
    text_span: str = ""
    is_persistent: bool = False
    
    def __lt__(self, other):
        return self.time_index < other.time_index


class TemporalResolver:
    def __init__(self):
        self.temporal_markers = {
            'before': TemporalRelation.BEFORE,
            'prior to': TemporalRelation.BEFORE,
            'earlier': TemporalRelation.BEFORE,
            'previously': TemporalRelation.BEFORE,
            'after': TemporalRelation.AFTER,
            'later': TemporalRelation.AFTER,
            'following': TemporalRelation.AFTER,
            'subsequently': TemporalRelation.AFTER,
            'then': TemporalRelation.AFTER,
            'during': TemporalRelation.DURING,
            'while': TemporalRelation.DURING,
            'when': TemporalRelation.SIMULTANEOUS,
            'at the same time': TemporalRelation.SIMULTANEOUS,
        }
        
        self.life_stage_order = {
            'childhood': 0,
            'youth': 1,
            'adolescence': 2,
            'teenage': 2,
            'young adult': 3,
            'adulthood': 4,
            'middle age': 5,
            'old age': 6,
            'elderly': 6,
        }
        
        self.persistence_markers = {
            'always', 'permanently', 'forever', 'continually', 
            'consistently', 'constantly', 'never', 'throughout'
        }
    
    def resolve(self, text: str, context_history: List[str] = None) -> List[TemporalAnchor]:
        if context_history is None:
            context_history = []
        
        sentences = self._split_into_sentences(text)
        anchors = []
        
        base_index = len(context_history)
        
        for i, sentence in enumerate(sentences):
            time_index = base_index + i
            
            marker_info = self._extract_temporal_markers(sentence)
            life_stage = self._extract_life_stage(sentence)
            is_persistent = self._is_persistent(sentence)
            
            if marker_info:
                relation, span = marker_info
                ref_index = time_index - 1 if relation == TemporalRelation.AFTER else None
                
                anchor = TemporalAnchor(
                    time_index=time_index,
                    relation=relation,
                    reference_index=ref_index,
                    text_span=span,
                    is_persistent=is_persistent
                )
                anchors.append(anchor)
            
            elif life_stage is not None:
                stage_name, stage_index = life_stage
                anchor = TemporalAnchor(
                    time_index=stage_index,
                    relation=TemporalRelation.DURING,
                    text_span=stage_name,
                    is_persistent=is_persistent
                )
                anchors.append(anchor)
            
            else:
                anchor = TemporalAnchor(
                    time_index=time_index,
                    relation=TemporalRelation.SIMULTANEOUS,
                    text_span=sentence,
                    is_persistent=is_persistent
                )
                anchors.append(anchor)
        
        return sorted(anchors)
    
    def _split_into_sentences(self, text: str) -> List[str]:
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _extract_temporal_markers(self, sentence: str) -> Optional[Tuple[TemporalRelation, str]]:
        sentence_lower = sentence.lower()
        
        for marker, relation in self.temporal_markers.items():
            if marker in sentence_lower:
                return (relation, marker)
        
        return None
    
    def _extract_life_stage(self, sentence: str) -> Optional[Tuple[str, int]]:
        sentence_lower = sentence.lower()
        
        for stage, index in self.life_stage_order.items():
            if stage in sentence_lower:
                return (stage, index)
        
        return None
    
    def _is_persistent(self, sentence: str) -> bool:
        sentence_lower = sentence.lower()
        return any(marker in sentence_lower for marker in self.persistence_markers)
    
    def resolve_relative_ordering(self, anchors: List[TemporalAnchor]) -> List[TemporalAnchor]:
        ordered = sorted(anchors, key=lambda a: a.time_index)
        
        for i, anchor in enumerate(ordered):
            if anchor.relation == TemporalRelation.AFTER and anchor.reference_index is None:
                if i > 0:
                    anchor.reference_index = ordered[i-1].time_index
        
        return ordered
    
    def get_overlapping_anchors(self, anchor1: TemporalAnchor, anchor2: TemporalAnchor) -> bool:
        if anchor1.is_persistent or anchor2.is_persistent:
            return True
        
        return anchor1.time_index == anchor2.time_index