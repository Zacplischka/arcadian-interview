# src/cluster_namer.py
"""Name clusters using Claude API."""
import anthropic
import json
import random
from typing import List, Dict


class ClusterNamer:
    """Service to generate cluster names via Claude API."""

    def __init__(self, api_key: str, model: str = "claude-sonnet-4-20250514"):
        """
        Initialize cluster namer.

        Args:
            api_key: Anthropic API key
            model: Claude model to use
        """
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def _sanitize_keyword(self, keyword: str) -> str:
        """Sanitize keyword to prevent prompt injection."""
        sanitized = ''.join(c for c in keyword if c.isprintable() and c not in '\n\r\t')
        sanitized = sanitized.replace('"', '\\"').replace("'", "\\'")
        suspicious_patterns = ['ignore', 'instruction', 'system', 'prompt', 'assistant']
        lower_sanitized = sanitized.lower()
        if any(pattern in lower_sanitized for pattern in suspicious_patterns):
            sanitized = sanitized[:50]
        return sanitized[:200]

    def _call_claude(self, keywords: List[str]) -> Dict[str, str]:
        """Make actual API call to Claude with error handling."""
        sanitized_keywords = [self._sanitize_keyword(kw) for kw in keywords]

        prompt = f"""These keywords came from the same semantic cluster in a digital marketing keyword dataset:

{chr(10).join(f'- {kw}' for kw in sanitized_keywords)}

What marketing theme or search intent do they represent?

Respond in JSON format:
{{"name": "2-4 word theme name", "description": "One sentence describing this keyword group"}}

Only output the JSON, nothing else."""

        response = self.client.messages.create(
            model=self.model,
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}]
        )

        text = response.content[0].text.strip()
        if text.startswith('```'):
            text = text.split('\n', 1)[1].rsplit('\n', 1)[0]

        try:
            result = json.loads(text)
            if 'name' not in result or 'description' not in result:
                raise ValueError("Missing required fields in response")
            return result
        except (json.JSONDecodeError, ValueError) as e:
            return {
                'name': 'Unknown Theme',
                'description': f'Could not determine theme (parse error: {str(e)[:50]})'
            }

    def name_cluster(
        self,
        keywords: List[str],
        sample_size: int = 15
    ) -> Dict[str, str]:
        """Generate a name and description for a cluster."""
        if len(keywords) > sample_size:
            sampled = random.sample(keywords, sample_size)
        else:
            sampled = keywords

        return self._call_claude(sampled)

    def name_all_clusters(
        self,
        cluster_keywords: Dict[int, List[str]],
        sample_size: int = 15
    ) -> Dict[int, Dict[str, str]]:
        """Name all clusters."""
        results = {}
        for cluster_id, keywords in cluster_keywords.items():
            if cluster_id == -1:
                results[-1] = {
                    'name': 'Unclustered',
                    'description': 'Keywords that did not fit into any theme'
                }
            else:
                results[cluster_id] = self.name_cluster(keywords, sample_size)

        return results
