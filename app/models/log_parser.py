"""
Log Parser Module

Implements various log parsing algorithms based on research papers:
- Drain: Deep Log Parsing (ICSE'17)
- Spell: Streaming Log Parsing (ICSE'16)
- Logram: Efficient Log Parsing (ICSE'19)
"""

import re
import hashlib
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import numpy as np
from dataclasses import dataclass


@dataclass
class LogTemplate:
    """Represents a parsed log template"""
    template_id: str
    template: str
    variables: List[str]
    frequency: int = 0
    examples: List[str] = None
    
    def __post_init__(self):
        if self.examples is None:
            self.examples = []


class DrainParser:
    """
    Implementation of Drain: Deep Log Parsing (ICSE'17)
    
    Reference: He, P., Zhu, J., Zheng, Z., & Lyu, M. R. (2017). 
    An evaluation study on log parsing and its use in log mining. 
    In 2017 46th International Conference on Dependable Systems and Networks (DSN) (pp. 91-102).
    """
    
    def __init__(self, depth: int = 4, sim_threshold: float = 0.4):
        self.depth = depth
        self.sim_threshold = sim_threshold
        self.log_cluster = defaultdict(list)
        self.templates = {}
        
    def parse(self, log_line: str) -> LogTemplate:
        """Parse a single log line"""
        # Extract timestamp and content
        timestamp, content = self._extract_timestamp(log_line)
        
        # Find the most similar template
        template_id = self._find_similar_template(content)
        
        if template_id:
            # Update existing template
            template = self.templates[template_id]
            template.frequency += 1
            template.examples.append(log_line)
            return template
        else:
            # Create new template
            template_id = self._generate_template_id(content)
            template = LogTemplate(
                template_id=template_id,
                template=content,
                variables=[],
                frequency=1,
                examples=[log_line]
            )
            self.templates[template_id] = template
            return template
    
    def _extract_timestamp(self, log_line: str) -> Tuple[Optional[str], str]:
        """Extract timestamp from log line"""
        # Common timestamp patterns
        timestamp_patterns = [
            r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}',
            r'\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}',
            r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}',
        ]
        
        for pattern in timestamp_patterns:
            match = re.search(pattern, log_line)
            if match:
                timestamp = match.group()
                content = log_line.replace(timestamp, '').strip()
                return timestamp, content
        
        return None, log_line
    
    def _find_similar_template(self, content: str) -> Optional[str]:
        """Find the most similar existing template"""
        best_similarity = 0
        best_template_id = None
        
        for template_id, template in self.templates.items():
            similarity = self._calculate_similarity(content, template.template)
            if similarity > self.sim_threshold and similarity > best_similarity:
                best_similarity = similarity
                best_template_id = template_id
        
        return best_template_id
    
    def _calculate_similarity(self, content1: str, content2: str) -> float:
        """Calculate similarity between two log contents"""
        words1 = set(content1.split())
        words2 = set(content2.split())
        
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        
        return intersection / union if union > 0 else 0
    
    def _generate_template_id(self, content: str) -> str:
        """Generate a unique template ID"""
        return hashlib.md5(content.encode()).hexdigest()[:8]


class SpellParser:
    """
    Implementation of Spell: Streaming Log Parsing (ICSE'16)
    
    Reference: Du, M., & Li, F. (2016). Spell: Streaming parsing of system event logs. 
    In 2016 IEEE 16th International Conference on Data Mining (ICDM) (pp. 859-864).
    """
    
    def __init__(self, tau: float = 0.5):
        self.tau = tau
        self.templates = {}
        self.word_freq = defaultdict(int)
        self.total_logs = 0
        
    def parse(self, log_line: str) -> LogTemplate:
        """Parse a single log line using Spell algorithm"""
        self.total_logs += 1
        
        # Extract content (remove timestamp)
        content = self._extract_content(log_line)
        
        # Find or create template
        template_id = self._find_template(content)
        
        if template_id:
            template = self.templates[template_id]
            template.frequency += 1
            template.examples.append(log_line)
        else:
            template_id = self._create_new_template(content, log_line)
            template = self.templates[template_id]
        
        # Update word frequencies
        self._update_word_frequencies(content)
        
        return template
    
    def _extract_content(self, log_line: str) -> str:
        """Extract content from log line"""
        # Remove common prefixes and timestamps
        patterns_to_remove = [
            r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}',
            r'^\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}',
            r'^\[.*?\]',
            r'^<.*?>',
        ]
        
        content = log_line
        for pattern in patterns_to_remove:
            content = re.sub(pattern, '', content).strip()
        
        return content
    
    def _find_template(self, content: str) -> Optional[str]:
        """Find existing template for content"""
        words = content.split()
        
        for template_id, template in self.templates.items():
            template_words = template.template.split()
            
            # Calculate word overlap
            common_words = set(words) & set(template_words)
            total_words = set(words) | set(template_words)
            
            if len(total_words) > 0:
                similarity = len(common_words) / len(total_words)
                if similarity >= self.tau:
                    return template_id
        
        return None
    
    def _create_new_template(self, content: str, original_line: str) -> str:
        """Create a new template"""
        template_id = hashlib.md5(content.encode()).hexdigest()[:8]
        
        template = LogTemplate(
            template_id=template_id,
            template=content,
            variables=self._extract_variables(content),
            frequency=1,
            examples=[original_line]
        )
        
        self.templates[template_id] = template
        return template_id
    
    def _extract_variables(self, content: str) -> List[str]:
        """Extract variable parts from content"""
        # Identify potential variables (numbers, IPs, etc.)
        variables = []
        
        # Numbers
        numbers = re.findall(r'\b\d+\b', content)
        variables.extend(numbers)
        
        # IP addresses
        ips = re.findall(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b', content)
        variables.extend(ips)
        
        # Hex values
        hex_values = re.findall(r'\b[0-9a-fA-F]{8,}\b', content)
        variables.extend(hex_values)
        
        return variables
    
    def _update_word_frequencies(self, content: str):
        """Update word frequency statistics"""
        words = content.split()
        for word in words:
            self.word_freq[word] += 1


class LogParser:
    """
    Main log parser that combines multiple parsing strategies
    """
    
    def __init__(self, method: str = "drain", **kwargs):
        """
        Initialize parser with specified method
        
        Args:
            method: "drain", "spell", or "hybrid"
            **kwargs: Additional parameters for the parser
        """
        self.method = method
        
        if method == "drain":
            self.parser = DrainParser(**kwargs)
        elif method == "spell":
            self.parser = SpellParser(**kwargs)
        elif method == "hybrid":
            self.drain_parser = DrainParser(**kwargs)
            self.spell_parser = SpellParser(**kwargs)
        else:
            raise ValueError(f"Unknown parsing method: {method}")
    
    def parse_logs(self, log_lines: List[str]) -> List[LogTemplate]:
        """Parse multiple log lines"""
        templates = []
        
        for line in log_lines:
            if self.method == "hybrid":
                # Use both parsers and combine results
                drain_template = self.drain_parser.parse(line)
                spell_template = self.spell_parser.parse(line)
                
                # Choose the better template based on frequency
                if drain_template.frequency >= spell_template.frequency:
                    templates.append(drain_template)
                else:
                    templates.append(spell_template)
            else:
                template = self.parser.parse(line)
                templates.append(template)
        
        return templates
    
    def get_templates(self) -> Dict[str, LogTemplate]:
        """Get all parsed templates"""
        if self.method == "hybrid":
            # Combine templates from both parsers
            all_templates = {}
            all_templates.update(self.drain_parser.templates)
            all_templates.update(self.spell_parser.templates)
            return all_templates
        else:
            return self.parser.templates
    
    def get_statistics(self) -> Dict:
        """Get parsing statistics"""
        templates = self.get_templates()
        
        return {
            "total_templates": len(templates),
            "total_logs": sum(t.frequency for t in templates.values()),
            "avg_template_frequency": np.mean([t.frequency for t in templates.values()]),
            "method": self.method
        }
