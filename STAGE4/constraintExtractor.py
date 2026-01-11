import re
from typing import List, Dict, Set, Optional
from dataclasses import dataclass
from enum import Enum

from .entity_resolver import Entity
from .temporal_resolver import TemporalAnchor


class Polarity(Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"


@dataclass
class Constraint:
    entity: str
    predicate: str
    polarity: Polarity
    time_anchor: TemporalAnchor
    is_persistent: bool
    raw_text: str
    
    def __hash__(self):
        return hash((self.entity, self.predicate, self.polarity, self.time_anchor.time_index))
    
    def __eq__(self, other):
        if isinstance(other, Constraint):
            return (self.entity == other.entity and 
                    self.predicate == other.predicate and
                    self.polarity == other.polarity and
                    self.time_anchor.time_index == other.time_anchor.time_index)
        return False


class ConstraintExtractor:
    def __init__(self):
        self.negation_markers = {
            'not', 'no', 'never', "n't", 'neither', 'nor', 
            'cannot', 'won\'t', 'didn\'t', 'doesn\'t', 'don\'t',
            'hasn\'t', 'haven\'t', 'hadn\'t', 'isn\'t', 'aren\'t',
            'wasn\'t', 'weren\'t', 'without'
        }
        
        self.state_verbs = {
            'is', 'am', 'are', 'was', 'were', 'be', 'been', 'being',
            'has', 'have', 'had', 'becomes', 'became', 'remain', 'stayed'
        }
        
        self.action_verbs = {
            'works', 'worked', 'lives', 'lived', 'owns', 'owned',
            'leads', 'led', 'manages', 'managed', 'runs', 'ran',
            'creates', 'created', 'builds', 'built', 'makes', 'made',
            'does', 'did', 'goes', 'went', 'comes', 'came'
        }
    
    def extract(self, 
                text: str, 
                entities: Dict[str, Entity], 
                temporal_anchors: List[TemporalAnchor]) -> List[Constraint]:
        constraints = []
        
        sentences = self._split_sentences(text)
        
        if len(sentences) != len(temporal_anchors):
            temporal_anchors = temporal_anchors[:len(sentences)]
            while len(temporal_anchors) < len(sentences):
                temporal_anchors.append(TemporalAnchor(
                    time_index=len(temporal_anchors),
                    relation=None,
                    is_persistent=False,
                    text_span=""
                ))
        
        for sentence, anchor in zip(sentences, temporal_anchors):
            sentence_constraints = self._extract_from_sentence(
                sentence, entities, anchor
            )
            constraints.extend(sentence_constraints)
        
        return constraints
    
    def _split_sentences(self, text: str) -> List[str]:
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _extract_from_sentence(self, 
                                sentence: str, 
                                entities: Dict[str, Entity],
                                anchor: TemporalAnchor) -> List[Constraint]:
        constraints = []
        sentence_lower = sentence.lower()
        
        has_negation = self._detect_negation(sentence)
        polarity = Polarity.NEGATIVE if has_negation else Polarity.POSITIVE
        
        for entity_name, entity in entities.items():
            entity_mentioned = False
            for alias in entity.aliases:
                if alias.lower() in sentence_lower:
                    entity_mentioned = True
                    break
            
            if not entity_mentioned:
                continue
            
            predicates = self._extract_predicates(sentence)
            
            for predicate in predicates:
                constraint = Constraint(
                    entity=entity_name,
                    predicate=predicate,
                    polarity=polarity,
                    time_anchor=anchor,
                    is_persistent=anchor.is_persistent,
                    raw_text=sentence
                )
                constraints.append(constraint)
        
        return constraints
    
    def _detect_negation(self, sentence: str) -> bool:
        words = sentence.lower().split()
        
        for word in words:
            clean_word = re.sub(r'[^\w\']', '', word)
            if clean_word in self.negation_markers:
                return True
            if "n't" in word:
                return True
        
        return False
    
    def _extract_predicates(self, sentence: str) -> List[str]:
        predicates = []
        words = sentence.split()
        
        for i, word in enumerate(words):
            word_lower = word.lower()
            word_clean = re.sub(r'[^\w]', '', word_lower)
            
            if word_clean in self.state_verbs or word_clean in self.action_verbs:
                if i + 1 < len(words):
                    predicate_parts = [word_clean]
                    
                    for j in range(i + 1, min(i + 4, len(words))):
                        next_word = words[j].lower()
                        next_clean = re.sub(r'[^\w]', '', next_word)
                        
                        if next_clean in self.state_verbs or next_clean in self.action_verbs:
                            break
                        
                        predicate_parts.append(next_word)
                    
                    predicate = ' '.join(predicate_parts)
                    predicates.append(predicate)
        
        if not predicates:
            sentence_clean = re.sub(r'[^\w\s]', '', sentence.lower())
            predicates.append(sentence_clean[:50])
        
        return predicates
    
    def normalize_predicate(self, predicate: str) -> str:
        normalized = predicate.lower().strip()
        normalized = re.sub(r'\s+', ' ', normalized)
        
        for marker in self.negation_markers:
            normalized = normalized.replace(f" {marker} ", " ")
        
        return normalized