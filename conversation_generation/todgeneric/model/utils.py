from dataclasses import dataclass
from typing import List, Literal, Optional, Type, Union

from litellm import (
    AnthropicThinkingParam,
    ChatCompletionAudioParam,
    ChatCompletionModality,
    ChatCompletionPredictionContentParam,
)
from pydantic import BaseModel


@dataclass
class LiteLLMConfig:
    model: str = "gpt-3.5-turbo"
    # Optional OpenAI params: see https://platform.openai.com/docs/api-reference/chat/create
    functions: Optional[List] = None
    function_call: Optional[str] = None
    timeout: Optional[Union[float, int]] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    n: Optional[int] = None
    stream: Optional[bool] = None
    stream_options: Optional[dict] = None
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    modalities: Optional[List[ChatCompletionModality]] = None
    prediction: Optional[ChatCompletionPredictionContentParam] = None
    audio: Optional[ChatCompletionAudioParam] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    logit_bias: Optional[dict] = None
    user: Optional[str] = None
    # openai v1.0+ new params
    response_format: Optional[Union[dict, Type[BaseModel]]] = None
    seed: Optional[int] = None
    parallel_tool_calls: Optional[bool] = None
    logprobs: Optional[bool] = None
    top_logprobs: Optional[int] = None
    reasoning_effort: Optional[Literal["low", "medium", "high"]] = None
    # set api_base, api_version, api_key
    base_url: Optional[str] = None
    api_version: Optional[str] = None
    api_key: Optional[str] = None
    model_list: Optional[list] = None  # pass in a list of api_base,keys, etc.
    extra_headers: Optional[dict] = None
    # Optional liteLLM function params
    thinking: Optional[AnthropicThinkingParam] = None