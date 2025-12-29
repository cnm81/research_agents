import os
from typing import Optional, List, Dict, Any, Union
from openai import OpenAI

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed, will use os.getenv only


class LLM:
    """Simple wrapper for OpenAI Responses API with support for structured output and tools."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o"):
        """
        Initialize the LLM wrapper.
        
        Args:
            api_key: OpenAI API key. If None, uses OPENAI_API_KEY from environment or .env file.
            model: Model to use (default: gpt-4o)
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY in .env file or pass api_key parameter.")
        
        self.client = OpenAI(api_key=self.api_key)
        self.model = model
    
    def chat(
        self,
        input: Union[str, List[Dict[str, str]]],
        instructions: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        text_format: Optional[Union[Dict[str, Any], Any]] = None,
        temperature: float = 0.7,
    ) -> Dict[str, Any]:
        """
        Send a response request using the Responses API.
        
        Args:
            input: Input text string or list of message dicts with 'role' and 'content' keys
            instructions: Optional system instructions
            tools: Optional list of tool definitions for function calling
            text_format: Optional structured output format (Pydantic model or dict with JSON schema)
            temperature: Sampling temperature (default: 0.7)
        
        Returns:
            Dictionary with response data including output_text, output items, and usage stats
        """
        kwargs = {
            "model": self.model,
            "input": input,
            "temperature": temperature,
        }
        
        if instructions:
            kwargs["instructions"] = instructions
        
        if tools:
            kwargs["tools"] = tools
        
        if text_format:
            kwargs["text_format"] = text_format
        
        response = self.client.responses.create(**kwargs)
        
        # Extract output text if available
        output_text = getattr(response, "output_text", None)
        
        # Extract tool calls from output items
        tool_calls = []
        if hasattr(response, "output") and response.output:
            for item in response.output:
                if hasattr(item, "type") and item.type == "tool_call":
                    tool_calls.append(item)
        
        return {
            "output_text": output_text,
            "output": response.output if hasattr(response, "output") else None,
            "tool_calls": tool_calls if tool_calls else None,
            "id": response.id if hasattr(response, "id") else None,
            "model": response.model if hasattr(response, "model") else self.model,
        }