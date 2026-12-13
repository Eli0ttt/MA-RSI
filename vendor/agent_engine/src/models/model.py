"""OpenAI-compatible adapter for the internal gateway used by MA-RSI."""
import asyncio
from typing import Dict, List

from smolagents import ChatMessage, MessageRole
from smolagents.models import TokenUsage

from core.runtime.requests import complete


class OpenAIModel:
    """OpenAI API model compatible with smolagents framework"""

    def __init__(
        self,
        model: str,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        top_p: float = 1.0,
        **kwargs
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        # Token usage tracking (cumulative across all calls)
        self._request_count = 0
        self.last_request_error = None
        self._cumulative_input_tokens = 0
        self._cumulative_output_tokens = 0
        self._cumulative_reasoning_tokens = 0

        # Create smolagents-compatible interface
        self.smolagents_model = self._create_mock_smolagents_model()

    def _create_mock_smolagents_model(self):
        """Create a mock smolagents interface for compatibility"""
        class MockSmolagentsModel:
            def __init__(self, parent):
                self.parent = parent
                self.model_id = parent.model
                self.max_tokens = parent.max_tokens
                self.temperature = parent.temperature
                self.top_p = parent.top_p

            def generate(self, messages, **kwargs):
                # Convert smolagents messages to OpenAI format
                api_messages = []
                for msg in messages:
                    role = msg.role
                    content = msg.content

                    # Handle different content formats
                    if isinstance(content, list):
                        text = ""
                        for item in content:
                            if isinstance(item, dict) and "text" in item:
                                text += item["text"]
                            else:
                                text += str(item)
                    else:
                        text = str(content)

                    # Map role to OpenAI format
                    if 'SYSTEM' in str(role).upper():
                        api_role = "system"
                    elif 'ASSISTANT' in str(role).upper():
                        api_role = "assistant"
                    else:
                        api_role = "user"

                    api_messages.append({"role": api_role, "content": text})

                # Call OpenAI API
                from core.experience.rolling import compact_messages
                from core.runtime.settings import context_chars
                api_messages = compact_messages(api_messages,context_chars())
                response_text = self.parent._call_openai_api(api_messages)

                # Create token usage (OpenAI provides this in response)
                token_usage = TokenUsage(
                    input_tokens=getattr(self.parent, '_last_input_tokens', 0),
                    output_tokens=getattr(self.parent, '_last_output_tokens', 0)
                )

                # Return ChatMessage
                response_message = ChatMessage(
                    role=MessageRole.ASSISTANT,
                    content=response_text
                )
                response_message.token_usage = token_usage

                return response_message

            def __call__(self, messages, **kwargs):
                return self.generate(messages, **kwargs)

        return MockSmolagentsModel(self)

    def _call_openai_api(self, messages: List[Dict[str, str]]) -> str:
        """Call the OpenAI API"""
        self.last_request_error = None

        def count():
            self._request_count += 1

        try:
            response = complete(self.model,messages,role='agent',on_request=count,
                                max_tokens=self.max_tokens,temperature=self.temperature,top_p=self.top_p)
        except Exception as exc:
            self.last_request_error = exc
            raise

        usage = getattr(response,'usage',None)
        self._last_input_tokens = getattr(usage,'prompt_tokens',0) or 0
        self._last_output_tokens = getattr(usage,'completion_tokens',0) or 0
        self._cumulative_input_tokens += self._last_input_tokens
        self._cumulative_output_tokens += self._last_output_tokens
        details = getattr(usage,'completion_tokens_details',None)
        self._cumulative_reasoning_tokens += getattr(details,'reasoning_tokens',0) or 0
        return response.choices[0].message.content or ''

    async def __call__(self, prompt: str) -> str:
        """Simple call: prompt -> output"""
        messages = [{"role": "user", "content": prompt}]
        return await asyncio.to_thread(self._call_openai_api, messages)

    def get_cumulative_token_usage(self) -> Dict[str, int]:
        """Get cumulative token usage across all API calls.

        Returns:
            Dictionary with 'input_tokens', 'output_tokens', 'total_tokens', and optionally 'reasoning_tokens'
        """
        usage = {
            'requests': self._request_count,
            'input_tokens': self._cumulative_input_tokens,
            'output_tokens': self._cumulative_output_tokens,
            'total_tokens': self._cumulative_input_tokens + self._cumulative_output_tokens + self._cumulative_reasoning_tokens
        }

        if self._cumulative_reasoning_tokens > 0:
            usage['reasoning_tokens'] = self._cumulative_reasoning_tokens

        return usage

    def reset_token_usage(self):
        """Reset cumulative token counters."""
        self._request_count = 0
        self._cumulative_input_tokens = 0
        self._cumulative_output_tokens = 0
        self._cumulative_reasoning_tokens = 0

    def generate(self, messages: List[ChatMessage], **kwargs) -> ChatMessage:
        """smolagents interface: generate method"""
        return self.smolagents_model.generate(messages, **kwargs)


def get_model(model_id: str, **kwargs) -> OpenAIModel:
    return OpenAIModel(model=model_id, **kwargs)
