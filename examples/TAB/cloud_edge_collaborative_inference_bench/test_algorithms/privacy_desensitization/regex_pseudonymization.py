import re
import time

class RegexPseudonymization:
    """Use regular expressions for privacy data anonymization"""

    # Patterns below encode their meaning in letter case ("AB12345" is a code,
    # "ab12345" is not; "[A-Z][a-z]+" is a capitalised name). Matching them with
    # re.IGNORECASE makes them swallow ordinary prose, so those categories are
    # matched case-sensitively and the rest stay case-insensitive.
    CASE_SENSITIVE = frozenset({"id", "name", "code"})

    def __init__(self):
        self.patterns = {
            'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            'phone': r'\b(?:\+\d{1,3}\s?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b',
            'id': r'\b(?:\d{3}-\d{2}-\d{4}|\d{10,12}|\w{2}\d{6}|[A-Z0-9]{5,10})\b',  
            'name': r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b',  
            'address': r'\b\d+\s[A-Za-z\s,]+(?:St|Ave|Rd|Blvd|Ln|Street|Avenue)\b', 
            'zipcode': r'\b\d{5}(?:-\d{4})?\b',
            'date': r'\b(?:\d{1,2}/\d{1,2}/\d{2,4}|\d{4}-\d{2}-\d{2}|[A-Z][a-z]+\s\d{1,2},\s\d{4})\b',  
            'age': r'\b\d{1,3}\s*(?:years? old|y\.o\.?|age)\b',  
            'code': r'\b[A-Z0-9\-/]{5,15}\b',  
            'quantity': r'\b\d+(?:\.\d+)?\s*(?:%|\$|€|£|kg|m|cm)\b'  
        }
    
    
    
        self.replacements = {
            'email': '[CODE]',
            'phone': '[CODE]',
            'id': '[CODE]',
            'name': '[PERSON]',
            'address': '[LOC]',
            'zipcode': '[CODE]',
            'date': '[DATETIME]',
            'age': '[DEM]',
            'code': '[CODE]',
            'quantity': '[QUANTITY]'
        }
    
    def anonymize(self, text):
       
        start_time = time.time()
        
        # Hide each hit behind a sentinel before writing the final label: a placeholder
        # like "[PERSON]" is itself a run of upper-case letters, so the `code` pattern
        # would rewrite it into "[[CODE]]" if the labels were substituted inline.
        labels = {}
        for index, (category, pattern) in enumerate(self.patterns.items()):
            flags = 0 if category in self.CASE_SENSITIVE else re.IGNORECASE
            sentinel = "\ue000%d\ue001" % index
            labels[sentinel] = self.replacements[category]
            text = re.sub(pattern, sentinel, text, flags=flags)
        for sentinel, label in labels.items():
            text = text.replace(sentinel, label)
        
        processing_time = time.time() - start_time
        return text, processing_time
    
    def get_pii_categories(self):
        
        return list(self.patterns.keys())