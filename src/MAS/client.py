from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional
import requests
import time

from dotenv import load_dotenv

from structures import AgentFunction, ModelResponse

from openai import OpenAI

load_dotenv()
openai = OpenAI(
    api_key=os.getenv("DEEPINFRA_API_KEY"),
    base_url="https://api.deepinfra.com/v1/openai",
)

EXPENSIVE_MODEL = os.getenv("EXPENSIVE_MODEL", "")
CHEAP_MODEL = os.getenv("CHEAP_MODEL", "")
TRANSLATOR_MODEL = os.getenv("TRANSLATOR_MODEL", EXPENSIVE_MODEL)
EDITOR_MODEL = os.getenv("EDITOR_MODEL", EXPENSIVE_MODEL)
LLM_EVALUATOR_MODEL = os.getenv("LLM_EVALUATOR_MODEL", EXPENSIVE_MODEL)
SINGLE_AGENT_MODEL = os.getenv("SINGLE_AGENT_MODEL", EXPENSIVE_MODEL)

PROMPTS_PATH = Path(__file__).resolve().parents[2] / "prompts"
_client = None
_request_count = 0

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "300"))
OLLAMA_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.5"))
OLLAMA_SEED = int(os.getenv("OLLAMA_SEED", "42"))

def get_client():
    global _client
    if _client is None:
        from google import genai

        _client = genai.Client()
    return _client


def require_model(model: Optional[str]) -> str:
    if not model:
        raise RuntimeError(
            "A model was not configured. Set TRANSLATOR_MODEL, "
            "EDITOR_MODEL, and CHEAP_MODEL as needed."
        )
    return model


def google_req(
    system: str,
    user: str,
    model: str,
    temperature: float = 2.0,
) -> str:
    global _request_count

    time.sleep(2)
    
    interaction = get_client().interactions.create(
        model=require_model(model),
        system_instruction=system,
        input=user,
        generation_config={"temperature": temperature},
    )
    _request_count += 1
    # print(_request_count)
    return interaction.output_text


def req(
    system: str,
    user: str,
    model: str,
    temperature: float = 1.2,
) -> str:
    if model=="gemini-3.5-flash-lite":
        return google_req(
            system=system,
            user=user,
            model=model,
            temperature=temperature,
        )
    
    global _request_count
    model = require_model(model)

    chat_completion = openai.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        temperature=temperature,
    )

    _request_count += 1
    print(_request_count)

    return chat_completion.choices[0].message.content

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "options": {
            "temperature": OLLAMA_TEMPERATURE,
            "seed": OLLAMA_SEED,
        },
        "stream": False,
    }

    http_response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=OLLAMA_TIMEOUT,
    )
    http_response.raise_for_status()

    _request_count += 1
    print(_request_count)
    
    return http_response.json()["message"]["content"]


def load_prompt(name: str) -> str:
    return (PROMPTS_PATH / name).read_text(encoding="utf-8")


def format_context(context: Dict[str, str]) -> str:
    if not context:
        return "No collaboration context is available yet."
    return "\n\n".join(
        f"[{context_id}]\n{text}"
        for context_id, text in context.items()
    )


def response(
    system: str,
    user: str,
    model: str,
    temperature: float = 2.0,
) -> ModelResponse:
    return ModelResponse(
        text=req(
            system=system,
            user=user,
            model=model,
            temperature=temperature,
        )
    )


def translate_independently(
    source: str,
    count: int = 3,
    temperature: float = 2.0,
) -> Dict[str, str]:
    """Create independent drafts; these agents are outside the graph."""
    prompt = load_prompt("translator.txt")
    return {
        f"translation_{index}": req(
            system=prompt,
            user=source,
            model=TRANSLATOR_MODEL,
            temperature=0.8,
        )
        for index in range(1, count + 1)
    }


def source_from_task(task: str) -> str:
    """Remove the common training/inference instruction prefix if present."""
    prefix, separator, source = task.partition(":")
    if separator and "translate" in prefix.lower():
        return source.strip()
    return task.strip()


def build_judge_task(source: str, translations: Dict[str, str]) -> str:
    drafts = "\n\n".join(
        f"{name.replace('_', ' ').title()}:\n{text}"
        for name, text in translations.items()
    )
    return (
        "Evaluate these independent Chinese-to-English translation drafts.\n\n"
        f"Original Chinese:\n{source}\n\n{drafts}"
    )


def make_judge_functions(
    persona: str,
    judge_id: str = "",
    temperature: float = 2.0,
) -> tuple[AgentFunction, AgentFunction, AgentFunction]:
    """Bind one distinct persona to a judge's evaluation and debate calls."""
    shared_persona_instruction = (
        "\n\nYour assigned judge persona is:\n"
        f"{persona}\n\n"
        "Apply this perspective consistently, but still assess every "
        "draft on all four metrics. The persona changes your emphasis, "
        "not the scoring rubric or your responsibility to be evidence-based."
    )
    initial_system = load_prompt("judge.txt") + shared_persona_instruction
    debate_system = load_prompt("debate.txt") + shared_persona_instruction

    def initial(task: str, context: Dict[str, str]) -> ModelResponse:
        return response(
            system=initial_system,
            user=(
                f"Judge ID: {judge_id}\n\nTask:\n{task}\n\n"
                f"{format_context(context)}"
            ),
            model=EXPENSIVE_MODEL,
            temperature=temperature,
        )

    def expensive_debate(
        task: str,
        context: Dict[str, str],
    ) -> ModelResponse:
        return response(
            system=debate_system,
            user=(
                f"Judge ID: {judge_id}\n\nTask:\n{task}\n\n"
                "Peer evaluations and debate history:\n"
                f"{format_context(context)}"
            ),
            model=EXPENSIVE_MODEL,
            temperature=temperature,
        )

    def cheap_debate(
        task: str,
        context: Dict[str, str],
    ) -> ModelResponse:
        return response(
            system=debate_system,
            user=(
                f"Judge ID: {judge_id}\n\nTask:\n{task}\n\n"
                "Peer evaluations and debate history:\n"
                f"{format_context(context)}"
            ),
            model=CHEAP_MODEL,
            temperature=temperature,
        )

    return initial, expensive_debate, cheap_debate


def run_editor(
    source: str,
    translations: Dict[str, str],
    judge_outputs: Dict[str, str],
    temperature: float = 2.0,
) -> str:
    """Synthesize outside the graph; callers use this for final quality."""
    task = build_editor_task(source, translations, judge_outputs)
    return req(
        system=load_prompt("editor.txt"),
        user=task,
        model=EDITOR_MODEL,
        temperature=temperature,
    )


def build_editor_task(
    source: str,
    translations: Dict[str, str],
    judge_outputs: Dict[str, str],
) -> str:
    drafts = "\n\n".join(
        f"{name.replace('_', ' ').title()}:\n{text}"
        for name, text in translations.items()
    )
    evaluations = "\n\n".join(
        f"{judge_id}:\n{text}"
        for judge_id, text in judge_outputs.items()
    )
    return (
        f"Original Chinese:\n{source}\n\n"
        f"Independent translations:\n{drafts}\n\n"
        f"Judge panel evaluations and debate turns, when available:\n"
        f"{evaluations}"
    )


def run_single_agent(
    source: str,
    model: Optional[str] = None,
    temperature: float = 0.0,
) -> str:
    """Translate directly from source with one model call."""
    return req(
        system=load_prompt("single_agent.txt"),
        user=source,
        model=require_model(model or SINGLE_AGENT_MODEL),
        temperature=temperature,
    )
