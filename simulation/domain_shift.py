import random
from dataclasses import dataclass

# Realistic domain prompts — each domain has distinct vocabulary/patterns
# so the draft model's acceptance rate visibly drops on shift, then recovers
DOMAINS = {
    "finance": [
        "What is compound interest and how does it work?",
        "Explain the difference between stocks and bonds.",
        "What is a mutual fund and why do people invest in them?",
        "How does inflation affect the purchasing power of money?",
        "What is diversification in an investment portfolio?",
        "Explain what a bull market and bear market mean.",
        "What are index funds and why are they popular?",
        "How does the Federal Reserve control interest rates?",
        "What is dollar cost averaging as an investment strategy?",
        "Explain the concept of market capitalization.",
    ],
    "coding": [
        "Write a Python function to reverse a linked list.",
        "Explain the difference between a stack and a queue.",
        "What is recursion and when should you use it?",
        "How does a hash table work internally?",
        "Explain the time complexity of binary search.",
        "What is the difference between REST and GraphQL?",
        "How does garbage collection work in Python?",
        "What is a decorator in Python and how do you use it?",
        "Explain the concept of object-oriented programming.",
        "What is the difference between concurrency and parallelism?",
    ],
    "science": [
        "Explain how photosynthesis works in plants.",
        "What is the theory of general relativity?",
        "How do vaccines train the immune system?",
        "What is CRISPR and how does gene editing work?",
        "Explain the water cycle and its stages.",
        "What causes earthquakes and how are they measured?",
        "How does the human brain process memories?",
        "What is dark matter and why is it hard to detect?",
        "Explain the difference between fusion and fission.",
        "How do black holes form and what happens at the event horizon?",
    ],
    "history": [
        "What caused the First World War?",
        "Explain the significance of the French Revolution.",
        "What was the Cold War and how did it end?",
        "Who was Mahatma Gandhi and what did he achieve?",
        "What were the causes of the Great Depression?",
        "Explain the importance of the Silk Road in ancient trade.",
        "What was the Renaissance and why was it significant?",
        "How did the Industrial Revolution change society?",
        "What were the main causes of the fall of the Roman Empire?",
        "Explain the significance of the Moon landing in 1969.",
    ],
}

DOMAIN_ORDER = ["finance", "coding", "science", "history"]


@dataclass
class DomainShiftSchedule:
    """
    Drives the simulation: returns a prompt and the current domain name
    for each request index. Switches domain every `shift_every` requests.
    """
    shift_every: int = 3000

    def get_prompt(self, request_idx: int) -> tuple[str, str]:
        """Returns (prompt_text, domain_name) for the given request index."""
        domain_idx = (request_idx // self.shift_every) % len(DOMAIN_ORDER)
        domain_name = DOMAIN_ORDER[domain_idx]
        prompt = random.choice(DOMAINS[domain_name])
        return prompt, domain_name

    def current_domain(self, request_idx: int) -> str:
        domain_idx = (request_idx // self.shift_every) % len(DOMAIN_ORDER)
        return DOMAIN_ORDER[domain_idx]
