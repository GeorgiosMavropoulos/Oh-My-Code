"""This Module instanciates the reusable, provider-agnostic LLM client"""
from __future__ import annotations

import math
import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

API_KEY_ENV = "API_KEY"
LEGACY_API_KEY_ENV = "GEMINI_API_KEY"
MODEL_ENV = "MODEL"


def get_api_key() -> str | None:
    """Return the configured LLM API key, falling back to the legacy Gemini var."""
    key = (os.getenv(API_KEY_ENV) or os.getenv(LEGACY_API_KEY_ENV) or "").strip()
    return key or None


class LLMClient:
    def __init__(self,model:str,temp:float,api_key:str):

        #validate against constructor inputs
        LLMClient._validate_init_args(model,temp,api_key)

        self.model = model
        self.temp = temp
        self.api_key = api_key

        model_name, provider = self._split_provider(model)

        #instanciate the client
        try:
            self.client = init_chat_model(
                    model=model_name,
                    model_provider=provider,
                    temperature=self.temp,
                    api_key=self.api_key,
                    timeout=60,
                    max_retries=2
                )
        except ImportError as exc:
            provider_name = provider or model_name.split("-")[0].split(":")[0]
            raise ImportError(
                f"Provider integration for '{provider_name}' is not installed. "
                f"Install the matching LangChain provider package (e.g. "
                f"'pip install langchain-deepseek' for DeepSeek)."
            ) from exc
        except ValueError as exc:
            raise ValueError(f"Could not initialize model '{model}': {exc}") from exc

    @staticmethod
    def _split_provider(model:str) -> tuple[str, str | None]:
        """Split 'provider:model' into (model_name, provider).

        Bare Gemini models default to the google_genai provider because
        init_chat_model would otherwise infer google_vertexai, which needs a
        different package and credentials. Other bare models rely on
        init_chat_model's own provider inference.
        """
        model = model.strip()
        if ":" in model:
            provider, model_name = model.split(":", 1)
            return model_name.strip(), provider.strip().lower()
        if model.lower().startswith("gemini"):
            return model, "google_genai"
        return model, None

    @staticmethod
    def _validate_init_args(model:str,temp:float,api_key:str)->None:
        """
           Validate against falsed inputs for constructor

           Args:
               model:str -> LLM model in 'provider:model' form (e.g. deepseek:deepseek-chat)
               temp:float -> reasoning temperature
               api_key:str -> LLMs provider api_key

           Returns: None

           Raises:
                  TypeError:
                            Model is not a valid string (no whitespaces)
                            api_key is not string (no whitespaces)
                            temp is not a valid int/float
                  ValueError:
                            Model is None
                            temp is not a valid finite number or is bool, none
                            api_key is has not a valid value
                            model provider prefix is malformed


        """

        if not isinstance(model,str):
            raise TypeError('Model must be a valid string and not None')
        elif not model.strip() or any(ch.isspace() for ch in model.strip()):
            raise ValueError('Model cannot contain whitespaces')

        if ":" in model:
            provider, model_name = model.split(":", 1)
            if not provider.strip() or not model_name.strip():
                raise ValueError(
                    "Model must use 'provider:model' format, e.g. 'deepseek:deepseek-chat'"
                )

        if isinstance(temp, bool) or not isinstance(temp, (int, float)):
            raise TypeError('Temp must be a valid int/float and not None')
        elif not math.isfinite(temp) or temp < 0:
            raise ValueError('Temp must be a valid positive finite number')

        if not isinstance(api_key,str):
            raise TypeError('api_key must be a valid string and not None')
        elif not api_key.strip():
            raise ValueError('api_key cannot contain whitespaces')
