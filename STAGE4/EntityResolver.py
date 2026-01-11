import re
from typing import List, Dict, Set, Tuple
from dataclasses import dataclass


@dataclass
class Entity:
    canonical_name: str
    aliases: Set[str]
    mention_positions: List[int]
    
    def __hash__(self):
        return hash(self.canonical_name)
    
    def __eq__(self, other):
        if isinstance(other, Entity):
            return self.canonical_name == other.canonical_name
        return False


class EntityResolver:
    def __init__(self, max_context_window: int = 3):
        self.max_context_window = max_context_window
        self.pronoun_map = {
            'he', 'him', 'his', 'himself',
            'she', 'her', 'hers', 'herself',
            'they', 'them', 'their', 'theirs', 'themselves',
            'it', 'its', 'itself'
        }
    
    def resolve(self, text: str, context_sentences: List[str] = None) -> Dict[str, Entity]:
        if context_sentences is None:
            context_sentences = []
        
        sentences = self._split_sentences(text)
        all_sentences = context_sentences[-self.max_context_window:] + sentences
        
        entities = {}
        proper_nouns = self._extract_proper_nouns(text)
        
        for noun in proper_nouns:
            canonical = self._canonicalize(noun)
            if canonical not in entities:
                entities[canonical] = Entity(
                    canonical_name=canonical,
                    aliases={noun},
                    mention_positions=[]
                )
            else:
                entities[canonical].aliases.add(noun)
        
        pronouns_resolved = self._resolve_pronouns(all_sentences, entities)
        
        for pronoun, entity_name in pronouns_resolved.items():
            if entity_name in entities:
                entities[entity_name].aliases.add(pronoun)
        
        return entities
    
    def _split_sentences(self, text: str) -> List[str]:
        return re.split(r'[.!?]+', text)
    
    def _extract_proper_nouns(self, text: str) -> List[str]:
        words = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text)
        
        stop_words = {'The', 'A', 'An', 'In', 'On', 'At', 'To', 'For', 'Of', 'And', 'But', 'Or'}
        return [w for w in words if w not in stop_words]
    
    def _canonicalize(self, name: str) -> str:
        return name.strip().lower()
    
    def _resolve_pronouns(self, sentences: List[str], entities: Dict[str, Entity]) -> Dict[str, str]:
        resolved = {}
        
        entity_list = list(entities.keys())
        
        for i, sentence in enumerate(sentences):
            words = sentence.lower().split()
            
            for word in words:
                clean_word = re.sub(r'[^\w]', '', word)
                
                if clean_word in self.pronoun_map:
                    for j in range(i - 1, max(-1, i - self.max_context_window - 1), -1):
                        prev_sentence = sentences[j].lower()
                        
                        for entity_name in entity_list:
                            for alias in entities[entity_name].aliases:
                                if alias.lower() in prev_sentence:
                                    resolved[clean_word] = entity_name
                                    break
                            if clean_word in resolved:
                                break
                        if clean_word in resolved:
                            break
        
        return resolved
    
    def get_entity_mentions(self, text: str, entity: Entity) -> List[Tuple[int, int]]:
        mentions = []
        text_lower = text.lower()
        
        for alias in entity.aliases:
            alias_lower = alias.lower()
            start = 0
            while True:
                pos = text_lower.find(alias_lower, start)
                if pos == -1:
                    break
                mentions.append((pos, pos + len(alias)))
                start = pos + 1
        
        return sorted(mentions)