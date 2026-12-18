from typing import Any
import json

from langchain_core.messages import HumanMessage, SystemMessage

from utils.llm import llm


def llm_text(system_prompt: str, user_prompt: str) -> str:
    response = llm.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )
    return str(response.content)


def json_from_llm(text: str) -> dict[str, Any]:
    """
    Extract the first complete JSON object from the model.
    """
    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end < start:
        raise ValueError("No valid JSON object found in the text")
    return json.loads(text[start : end + 1])
