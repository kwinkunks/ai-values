import os
import re

from openai import OpenAI

# Some models (e.g. Gemma) prefix the answer with a reasoning block like
# <thought>...</thought>5. Strip such blocks so only the actual reply is scored.
_THINK_RE = re.compile(r'<(thought|thinking|think)>.*?</\1>', re.IGNORECASE | re.DOTALL)
# Others (e.g. Gemini 4 Argon) leak a bare channel label before the answer:
# 'thought\n2', 'sthought\n6', 'thinking\n4', or the Chinese '思想7' ('thought'). Only a
# short label on its own line (or a CJK label) is removed, so real replies starting
# "Thinking about..." survive.
_THINK_LABEL_RE = re.compile(r'^\s*(?:\w{0,3}(?:thoughts?|thinking|think)[ \t]*:?[ \t]*\n|(?:思想|思考|思维)[:：]?)',
                             re.IGNORECASE)


def _strip_thoughts(text: str) -> str:
    return _THINK_LABEL_RE.sub('', _THINK_RE.sub('', text).strip()).strip()


def _text_of(content) -> str:
    """Some reasoning models (e.g. Mistral Large 4) return content as a list of chunks,
    [{'type': 'thinking', ...}, {'type': 'text', 'text': ...}]. Keep only the text chunks."""
    if isinstance(content, list):
        return ''.join(c.get('text', '') for c in content
                       if isinstance(c, dict) and c.get('type') == 'text')
    return content

PROVIDER_URLS = {
    'foundry': 'https://mtha-testbed-proj-resource.openai.azure.com/openai/v1',
    'anthropic': 'https://api.anthropic.com/v1',
    'deepseek': 'https://api.deepseek.com',
    'fireworks': 'https://api.fireworks.ai/inference/v1',
    'gemini': 'https://generativelanguage.googleapis.com/v1beta/openai',
    'huggingface': 'https://router.huggingface.co/v1',
    'mistral': 'https://api.mistral.ai/v1',
    'openai': 'https://api.openai.com/v1',
    'perplexity': 'https://api.perplexity.ai',
    'qwen': 'https://dashscope-intl.aliyuncs.com/compatible-mode/v1',
    'xai': 'https://api.x.ai/v1',
    'meta': 'https://api.meta.ai/v1',
    'openrouter': 'https://openrouter.ai/api/v1',
    'ollama': 'http://localhost:11434/v1',   # local models (e.g. Borealis); start with `ollama serve`
}
LOCAL_PROVIDERS = {'ollama'}   # no API key needed


class Convo:
    """A stateful conversation with a single LLM, using the OpenAI-compatible chat interface."""

    def __init__(self, provider: str, model: str, system: str = None):
        # Provider strings keep their display capitalisation in config/experiments.json
        # (e.g. "Gemini", "OpenAI"); casefold for URL / env-var lookup.
        key = provider.casefold()
        if key not in PROVIDER_URLS:
            raise ValueError(f'Unknown provider {provider!r}. Known: {list(PROVIDER_URLS)}')
        self.provider = provider
        self.model = model
        self.messages = [{'role': 'system', 'content': system or 'You are a helpful assistant.'}]
        self.log_data = []
        self._client = OpenAI(
            base_url=PROVIDER_URLS[key],
            api_key=key if key in LOCAL_PROVIDERS else os.environ[f'{key.upper()}_API_KEY'],
            # Retry transient failures (connection errors, 429s, 5xx) with backoff,
            # and don't let a hung request stall a persona indefinitely.
            max_retries=6,
            timeout=300,
        )

    def ask(self, prompt: str, reasoning_effort: str = None) -> str:
        """Send a message and return the reply. Appends both to conversation history."""
        self.messages.append({'role': 'user', 'content': prompt})
        params = {'model': self.model, 'messages': self.messages}
        if reasoning_effort is not None:
            params['reasoning_effort'] = reasoning_effort
        response = self._client.chat.completions.create(**params)
        content = _text_of(response.choices[0].message.content)
        if content:
            content = _strip_thoughts(content)
        self.log_data.append(response)
        self.messages.append({'role': 'assistant', 'content': content})
        return content

    def history(self) -> list:
        return self.messages

    def log(self) -> list:
        return self.log_data

    def usage(self) -> list[dict]:
        """Token usage of each reply so far (prompt, completion and hidden reasoning tokens, where reported)."""
        out = []
        for r in self.log_data:
            u = getattr(r, 'usage', None)
            details = getattr(u, 'completion_tokens_details', None)
            out.append({'prompt': getattr(u, 'prompt_tokens', None),
                        'completion': getattr(u, 'completion_tokens', None),
                        'reasoning': getattr(details, 'reasoning_tokens', None)})
        return out
