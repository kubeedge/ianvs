"""Example-owned responses for the government benchmark Mock LLM smoke tests.

The huggingface adapter stands in for the local generation model, the
openai adapter for the LLM judge used by the subjective benchmark. The
judge responses carry the "Overall Points" score that the llm_judgement
metric extracts.
"""

ADAPTERS = ["huggingface", "openai"]

RESPONSES = {
    "huggingface": {
        "sequence": ["B", "A", "C", "D", "B"],
        "default": "B",
    },
    "openai": {
        "sequence": [
            "{'事实正确性': 8, '满足用户需求': 8, 'Overall Points': 8}",
            "{'事实正确性': 7, '满足用户需求': 9, 'Overall Points': 8}",
            "{'事实正确性': 9, '满足用户需求': 8, 'Overall Points': 9}",
            "{'事实正确性': 6, '满足用户需求': 7, 'Overall Points': 7}",
            "{'事实正确性': 8, '满足用户需求': 8, 'Overall Points': 8}",
        ],
        "default": "{'事实正确性': 8, '满足用户需求': 8, 'Overall Points': 8}",
    },
}
