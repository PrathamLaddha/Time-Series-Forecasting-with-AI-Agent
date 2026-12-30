"""Picks the client for the provider in the settings.

To add a provider, write its client beside `gemini.py`, add it here, and add its name and API key to
`Settings`.
"""

from inventory_agent.config import Settings
from inventory_agent.query.clients.base import LLMClient, LLMError


class LLMClientFactory:
    @staticmethod
    def get_client(settings: Settings) -> LLMClient:
        match settings.llm_provider:
            case "gemini":
                from inventory_agent.query.clients.gemini import GeminiClient

                if settings.gemini_api_key is None:
                    raise LLMError(
                        "There is no Gemini API key yet. Run `inventory-agent setup` to add one."
                    )
                return GeminiClient(settings.gemini_api_key.get_secret_value(), settings.llm_model)
        raise LLMError(f"Unknown AI provider: {settings.llm_provider}")
