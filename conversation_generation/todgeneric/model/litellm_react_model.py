import copy
import json
import re
import uuid
from dataclasses import asdict
from typing import List, Optional, Union

from litellm import (
    ChatCompletionMessageToolCall,
    CustomStreamWrapper,
    Message,
    ModelResponse,
    completion,
)

from ..utils import REACT_SYSTEM_PROMPT, REACT_TOOLS_PROMPT
from .litellm_model import LiteLLMModel
from .utils import LiteLLMConfig


class LiteLLMReActModel(LiteLLMModel):
    def __init__(self, config: LiteLLMConfig):
        super().__init__(config)
        self.react_format = re.compile(r"<reason>(.*)</reason><act>(.*)</act>", re.DOTALL)
        self.json_format = re.compile(r"```(json)?(.*)```", re.DOTALL)
        
    def completion(self, messages: List[Union[dict, Message]], tools: Optional[list] = None, tool_choice: Optional[str] = None) -> Union[ModelResponse, CustomStreamWrapper]:
        messages = copy.deepcopy(messages)
        processed_tools = list()
        if tool_choice and tools:
            for tool in tools:
                if "function" in tool and "name" in tool["function"] and tool["function"]["name"] == tool_choice:
                    processed_tools.append(tool)
                    break
        assert messages[0]["role"] == "system"
        messages[0]["content"] = messages[0]["content"].strip() + "\n\n" + REACT_SYSTEM_PROMPT + "\n\n" + REACT_TOOLS_PROMPT.format(tools=json.dumps(processed_tools))
        response = completion(messages=messages, **asdict(self.config))
        content = response.choices[0].message.content
        react_format_match = self.react_format.search(content)
        if react_format_match:
            thought = react_format_match.group(1)
            answer = react_format_match.group(2)
            json_format_match = self.json_format.search(answer)
            if json_format_match:
                tool_calls = json_format_match.group(2)
                try:
                    tool_calls = json.loads(tool_calls)
                except json.JSONDecodeError:
                    response.choices[0].message.content = answer
                    response.choices[0].message.reasoning_content = thought
                    return response
                tool_calls_processed = list()
                if isinstance(tool_calls, list):
                    for tool_call in tool_calls:
                        if "function" in tool_call and "name" in tool_call["function"] and "arguments" in tool_call["function"]:
                            tool_calls_processed.append(ChatCompletionMessageToolCall(id=str(uuid.uuid4()), type="function", function=tool_call["function"]))
                else:
                    if "function" in tool_call and "name" in tool_call["function"] and "arguments" in tool_call["function"]:
                        tool_calls_processed.append(ChatCompletionMessageToolCall(id=str(uuid.uuid4()), type="function", function=tool_call["function"]))
                response.choices[0].message.content = None
                response.choices[0].message.reasoning_content = thought
                response.choices[0].message.tool_calls = tool_calls_processed
                return response
            else:
                response.choices[0].message.content = answer
                response.choices[0].message.reasoning_content = thought
                return response
        else:
            answer = content
            json_format_match = self.json_format.search(answer)
            if json_format_match:
                tool_calls = json_format_match.group(2)
                try:
                    tool_calls = json.loads(tool_calls)
                except json.JSONDecodeError:
                    return response
                tool_calls_processed = list()
                for tool_call in tool_calls:
                    tool_calls_processed.append(ChatCompletionMessageToolCall(id=str(uuid.uuid4()), type="function", function=tool_call))
                response.choices[0].message.content = None
                response.choices[0].message.tool_calls = tool_calls_processed
                return response
            else:    
                return response

