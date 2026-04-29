import json
import os
import re
import urllib.error
import urllib.request
import numpy as np
from scipy.special import log_softmax
import BoardSMC
import Game
import InteractiveMode
from LlamaHelper import get_model
from typing import Callable, Optional, Sequence, List, Tuple

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
OPENAI_MODEL = "gpt-5.4"
ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_MODEL = "claude-sonnet-4-6"
GOOGLE_GENERATE_CONTENT_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
GOOGLE_MODEL = "gemini-3.1-pro-preview"
GOOGLE_FLASH_MODEL = "gemini-2.5-flash"
GEMINI_REASONING_OPTIONS = {
    GOOGLE_MODEL: {
        "thinkingLevel": "low"
    },
    GOOGLE_FLASH_MODEL: {
        "thinkingBudget": 0
      },
}
GEMMA_GGUF = os.environ["GEMMA"]
LLAMA_GGUF = os.environ["LLAMA"]
DEFAULT_POLICY_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 196


# Build a autonomous prompt from the game state
def build_autonomous_prompt(
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
) -> tuple[str, str, List[str]]:
    available_ships = ", ".join(str(size) for size in remaining_boats) or "none"
    live_hits = [
        str(pos)
        for pos in tracking_board.all_positions()
        if tracking_board.get_cell(pos) == Game.CellState.HYPOTHETICAL_HIT
    ]
    misses = [
        str(pos)
        for pos in tracking_board.all_positions()
        if tracking_board.get_cell(pos) == Game.CellState.MISS
    ]
    candidates = [
        str(pos)
        for pos in tracking_board.all_positions()
        if tracking_board.get_cell(pos) == Game.CellState.UNKNOWN
    ]

    hits_text = ", ".join(live_hits) if live_hits else "none"

    system_prompt = """
    You are playing Battleship (ships are not adjacent). 
    Select a Battleship target from the provided candidates.
    All candidates provided are valid.
    """
    
    prompt = (
        f"Hits on unsunk ships: {hits_text}\n"
        f"Known misses: {misses}\n"
        f"Possible ships remaining: {available_ships}\n"
    )

    return system_prompt, prompt, candidates


# Build a prompt that allows the llm to choose between policies
def build_coordinator_prompt(
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
) -> tuple[str, str, List[str]]:
    available_ships = ", ".join(str(size) for size in remaining_boats) or "none"
    live_hits = [
        str(pos)
        for pos in tracking_board.all_positions()
        if tracking_board.get_cell(pos) == Game.CellState.HYPOTHETICAL_HIT
    ]
    misses = [
        str(pos)
        for pos in tracking_board.all_positions()
        if tracking_board.get_cell(pos) == Game.CellState.MISS
    ]
    candidates = [
        "MAP",
        "THOMPSON",
        "INFORMATION",
        "DRAW"
    ]

    hits_text = ", ".join(live_hits) if live_hits else "none"

    system_prompt = """
    You are playing Battleship (ships are not adjacent). Choose one strategy for this turn:
        - MAP: Select the cell with the highest posterior probability of containing a ship.
        - THOMPSON: Sample a full board from the posterior, then select a cell from that sample.
        - INFORMATION: Select the cell that maximizes expected information gain.
        - DRAW: Randomly select a cell, weighted by the posterior probability of a hit.
    """
    prompt = (
        f"Hits on unsunk ships: {hits_text}\n"
        f"Known misses: {misses}\n"
        f"Possible ships remaining: {available_ships}\n"
    )

    return system_prompt, prompt, candidates


# Read LLM responses and try to extract their output
def extract_coordinate_choice(response_text: str) -> Optional[str]:
    cleaned = response_text.strip().upper()
    if not cleaned:
        return None

    # For coordinator based strategies we are going to require it to exactly output this.
    if cleaned == "MAP":
        return cleaned
    elif cleaned == "THOMPSON":
        return cleaned
    elif cleaned == "INFORMATION":
        return cleaned
    elif cleaned == "DRAW":
        return cleaned

    exact_match = re.fullmatch(r"[A-Z]\d+", cleaned)
    if exact_match:
        return exact_match.group(0)

    embedded_match = re.search(r"\b([A-Z]\d+)\b", cleaned)
    if embedded_match:
        return embedded_match.group(1)

    return None

def post_json(url: str, payload: dict, headers: dict[str, str]) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"API request failed with status {exc.code}: {error_body}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"API request failed: {exc.reason}") from exc

# Prompt GPT
def request_openai_choice(system_prompt: str, prompt: str, choices: List[str], temp: float = DEFAULT_POLICY_TEMPERATURE) -> str:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    payload = {
        "model": OPENAI_MODEL,
        "instructions": system_prompt,
        "temperature": temp,
        "input": prompt,
        "max_output_tokens": DEFAULT_MAX_TOKENS,
        "store": False,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "move_choice",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": { 
                        "choice" :{
                            "type": "string",
                            "enum": choices,
                        }
                     },
                    "required": ["choice"],
                    "additionalProperties": False
                }
            }
        }
    }


    response_payload = post_json(
        OPENAI_RESPONSES_URL,
        payload,
        {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )

    try:
        choice = json.loads(response_payload.get("output")[0].get("content")[0].get("text"))["choice"]
    except Exception as e:
        print(f"Error while parsing JSON of response: {response_payload}.\nException: {e}\nDefaulting to returning response text")
        choice = response_payload.get("output")[0].get("content")[0].get("text")

    return choice

# Prompt Anthropic
def request_anthropic_choice(system_prompt: str, prompt: str, choices: List[str], temp: float = DEFAULT_POLICY_TEMPERATURE) -> str:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set.")

    payload = {
        "model": ANTHROPIC_MODEL,
        "system": system_prompt,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "temperature": temp,
        "max_tokens": DEFAULT_MAX_TOKENS,
        "thinking": {"type": "disabled"},
        "output_config": {
            "format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {
                        "choice": {
                            "type": "string",
                            "enum": choices
                        },
                    },
                    "required": ["choice"],
                    "additionalProperties": False
                }
            }
        }
    }
    response_payload = post_json(
        ANTHROPIC_MESSAGES_URL,
        payload,
        {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        },
    )

    try:
        choice = json.loads(response_payload.get("content")[0].get("text"))["choice"]
    except Exception as e:
        print(f"Error while parsing JSON of response: {response_payload}.\nException: {e}\nDefaulting to returning response text")
        choice = response_payload.get("content")[0].get("text")

    return choice


def request_google_model_choice(system_prompt: str, prompt: str, model: str, choices: List[str], temp: float = DEFAULT_POLICY_TEMPERATURE) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    payload = {
        "systemInstruction": {
            "parts": [
                {
                    "text": system_prompt
                }
            ]
        },
        "contents": [
            {
                "parts": [
                    {
                        "text": prompt,
                    }
                ]
            }
        ],
        "generationConfig": {
            "temperature": temp,
            "maxOutputTokens": DEFAULT_MAX_TOKENS,
            "response_mime_type": "application/json",
            "response_schema": {
                "type": "object",
                "properties": {
                    "choice": {
                        "type": "string",
                        "enum": choices
                    }
                },
                "required": ["choice"]
            },
            "thinking_config": GEMINI_REASONING_OPTIONS[model]
        },
    }

    response_payload = post_json(
        GOOGLE_GENERATE_CONTENT_URL.format(model=model, api_key=api_key),
        payload,
        {
            "Content-Type": "application/json",
        },
    )

    try:
        choice = json.loads(response_payload.get("candidates")[0].get("content").get("parts")[0].get("text"))["choice"]
    except Exception as e:
        print(f"Error while parsing JSON of response: {response_payload}.\nException: {e}\nDefaulting to returning response text")
        choice = response_payload.get("candidates")[0].get("content").get("parts")[0].get("text")

    return choice
    
# Prompt Gemini
def request_google_choice(system_prompt: str, prompt: str, choices: List[str]) -> str:
    return request_google_model_choice(system_prompt, prompt, GOOGLE_MODEL, choices)

# Prompt Gemini Flash
def request_google_flash_choice(system_prompt: str, prompt: str, choices: List[str]) -> str:
    return request_google_model_choice(system_prompt, prompt, GOOGLE_FLASH_MODEL, choices)

def request_llama_choice(system_prompt: str, prompt: str, choices: List[str], temp: float = DEFAULT_POLICY_TEMPERATURE) -> str:
    
    model = get_model(LLAMA_GGUF)

    completion = model.create_chat_completion(
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": prompt
            }
        ],
        response_format={
            "type": "json_object",
            "schema": {
                "type": "object",
                "properties": {"choice": {"type": "string", "enum": choices}},
                "required": ["choice"],
            },
        },
        temperature=temp,
    )

    try:
        choice = json.loads(completion["choices"][0]["message"]["content"])["choice"]
    except Exception as e:
        print(f"Error while parsing JSON of response: {completion}.\nException: {e}\nDefaulting to returning response text")
        choice = completion["choices"][0]["message"]["content"]

    return choice

def request_gemma_choice(system_prompt: str, prompt: str, choices: List[str], temp: float = DEFAULT_POLICY_TEMPERATURE) -> str:
    
    model = get_model(GEMMA_GGUF, "gemma")

    completion = model.create_chat_completion(
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": prompt
            }
        ],
        response_format={
            "type": "json_object",
            "schema": {
                "type": "object",
                "properties": {"choice": {"type": "string", "enum": choices}},
                "required": ["choice"],
            },
        },
        temperature=temp,
    )

    try:
        choice = json.loads(completion["choices"][0]["message"]["content"])["choice"]
    except Exception as e:
        print(f"Error while parsing JSON of response: {completion}.\nException: {e}\nDefaulting to returning response text")
        choice = completion["choices"][0]["message"]["content"]

    return choice

def request_llama_reasoning_choice(system_prompt: str, prompt: str, choices: List[str], temp: float = DEFAULT_POLICY_TEMPERATURE) -> str:
    
    model = get_model(LLAMA_GGUF)

    completion = model.create_chat_completion(
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": prompt
            }
        ],
        response_format={
            "type": "json_object",
            "schema": {
                "type": "object",
                "properties": {
                    "reasoning": {"type": "string"},
                    "choice": {"type": "string", "enum": choices}
                },
                "required": ["reasoning", "choice"],
            },
        },
        repeat_penalty=1.5, # Try to limit repeats in the reasoning block.
        max_tokens=512,
        temperature=temp,
    )

    try:
        choice = json.loads(completion["choices"][0]["message"]["content"])["choice"]
    except Exception as e:
        print(f"Error while parsing JSON of response: {completion}.\nException: {e}\nDefaulting to returning response text")
        choice = completion["choices"][0]["message"]["content"]

    return choice

def request_gemma_reasoning_choice(system_prompt: str, prompt: str, choices: List[str], temp: float = DEFAULT_POLICY_TEMPERATURE) -> str:
    
    model = get_model(GEMMA_GGUF, "gemma")

    completion = model.create_chat_completion(
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": prompt
            }
        ],
        response_format={
            "type": "json_object",
            "schema": {
                "type": "object",
                "properties": {
                    "reasoning": {"type": "string"},
                    "choice": {"type": "string", "enum": choices}
                },
                "required": ["reasoning", "choice"],
            },
        },
        repeat_penalty=1.5, # Try to limit repeats in the reasoning block.
        max_tokens=200,
        temperature=temp,
    )

    try:
        choice = json.loads(completion["choices"][0]["message"]["content"])["choice"]
    except Exception as e:
        print(f"Error while parsing JSON of response: {completion}.\nException: {e}\nDefaulting to returning response text")
        choice = completion["choices"][0]["message"]["content"]

    return choice

# Enumerate over all possible completions. Return the highest-probability choice, along with a re-normalized probability distribution over the provided choices.
def llama_enumerate(system_prompt: str, prompt: str, choices: List[str]) -> Tuple[str, dict[str, float]]:
    model = get_model(LLAMA_GGUF)

    # Use Llama 3 Chat template to get system and user roles in this pre-empted prompt (Source for template https://www.llama.com/docs/model-cards-and-prompt-formats/llama3_1/#json-based-tool-calling)
    prompt_str = (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n"
        f"{system_prompt}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n"
        f"{prompt}\nYou have the choices: {choices}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n"
        "{'choice': '"
    )

    prompt_tokens = model.tokenize(prompt_str.encode("utf-8"))
    model.reset()
    model.eval(prompt_tokens)

    # Save KV cache state
    state = model.save_state()

    choice_log_probs = {}

    for choice in choices: # Enumerate over the completions and store log_probs
        model.load_state(state, )  # Restore prompt state

        choice_tokens = model.tokenize(
            f"{choice}'".encode("utf-8"),
            add_bos=False,
            special=False,
        )

        log_prob = 0.0
        for token in choice_tokens:
            logits = model._scores[model.n_tokens - 1]
            log_prob += float(log_softmax(logits)[token])
            model.eval([token])

        choice_log_probs[choice] = log_prob

    max_log_prob = max(choice_log_probs.values())
    renormalized_probs = {
        choice: float(np.exp(log_prob - max_log_prob))
        for choice, log_prob in choice_log_probs.items()
    }
    normalization_constant = sum(renormalized_probs.values())
    choice_probs = {
        choice: probability / normalization_constant
        for choice, probability in renormalized_probs.items()
    }
    best_choice = max(choice_probs, key=choice_probs.get)
    return best_choice, choice_probs


def gemma_enumerate(system_prompt: str, prompt: str, choices: List[str]) -> Tuple[str, dict[str, float]]:
    model = get_model(GEMMA_GGUF, "gemma")

    # Contruct Chat using Gemma's chat template. They don't have a system role? So you just use a first user turn (https://ai.google.dev/gemma/docs/core/prompt-structure)
    prompt_str = (
        "<start_of_turn>user\n"
        f"{system_prompt}<end_of_turn>"
        "<start_of_turn>user\n"
        f"{prompt}\nYou have the choices: {choices}<end_of_turn>"
        "<start_of_turn>model\n"
        "{'choice': '"
    )

    prompt_tokens = model.tokenize(prompt_str.encode("utf-8"))
    model.reset()
    model.eval(prompt_tokens)

    # Save KV cache state
    state = model.save_state()

    choice_log_probs = {}

    for choice in choices: # Enumerate over the completions and store log_probs
        model.load_state(state)  # Restore prompt state

        choice_tokens = model.tokenize(
            f"{choice}'".encode("utf-8"),
            False,
            False,
        )

        log_prob = 0.0
        for token in choice_tokens:
            logits = model._scores[model.n_tokens - 1]
            log_prob += float(log_softmax(logits)[token])
            model.eval([token])

        choice_log_probs[choice] = log_prob

    max_log_prob = max(choice_log_probs.values())
    renormalized_probs = {
        choice: float(np.exp(log_prob - max_log_prob))
        for choice, log_prob in choice_log_probs.items()
    }
    normalization_constant = sum(renormalized_probs.values())
    choice_probs = {
        choice: probability / normalization_constant
        for choice, probability in renormalized_probs.items()
    }
    best_choice = max(choice_probs, key=choice_probs.get)
    return best_choice, choice_probs


def unwrap_policy_choice(choice: tuple[Game.Position, str] | Game.Position) -> Game.Position:
    return choice[0] if isinstance(choice, tuple) else choice

# Choose candidate from the autonomous strategy
def choose_autonomous_candidate(
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
    request_choice: Callable[[str, str, List[str]], str],
) -> Game.Position:
    system_prompt, prompt, choices = build_autonomous_prompt(tracking_board, remaining_boats)
    candidates = { # Build a dictionary for easy lookup
        str(pos): pos
        for pos in tracking_board.all_positions()
        if tracking_board.get_cell(pos) == Game.CellState.UNKNOWN
    }
    if not candidates:
        raise ValueError("No valid moves remain for the bot.")

    output_text = request_choice(system_prompt, prompt, choices)
    chosen_text = extract_coordinate_choice(output_text)
    if chosen_text is None or chosen_text not in candidates:
        raise RuntimeError(
            f"Model returned invalid target {output_text!r}; expected one of {sorted(candidates)}."
        )

    return candidates[chosen_text]

# Choose candidate from the coordinator strategy
def choose_coordinator_candidate(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
    request_choice: Callable[[str, str, List[str]], str],
    MAP: Game.Position = None,
    Thompson: Game.Position = None,
    Information: Game.Position = None,
    Draw: Game.Position = None,
) -> tuple[Game.Position, str]:
    system_prompt, prompt, choices = build_coordinator_prompt(tracking_board, remaining_boats)
    strategy_targets = {
        "MAP": MAP,
        "THOMPSON": Thompson,
        "INFORMATION": Information,
        "DRAW": Draw,
    }
    if not any(
        tracking_board.get_cell(pos) == Game.CellState.UNKNOWN
        for pos in tracking_board.all_positions()
    ):
        raise ValueError("No valid moves remain for the bot.")

    output_text = request_choice(system_prompt, prompt, choices)
    chosen_text = extract_coordinate_choice(output_text)
    if chosen_text is None or chosen_text not in strategy_targets:
        raise RuntimeError(
            f"Model returned invalid target {output_text!r}; expected one of {choices}."
        )

    if strategy_targets[chosen_text] is None: # We might have to run a policy if we aren't provided it
        if chosen_text == "MAP":
            return unwrap_policy_choice(InteractiveMode.map_policy(rng, tracking_board, remaining_boats)), "MAP"
        if chosen_text == "THOMPSON":
            return unwrap_policy_choice(InteractiveMode.thompson_policy(rng, tracking_board, remaining_boats)), "THOMPSON"
        if chosen_text == "INFORMATION":
            return unwrap_policy_choice(InteractiveMode.pure_information_gain_policy(rng, tracking_board, remaining_boats)), "INFORMATION"
        if chosen_text == "DRAW":
            return unwrap_policy_choice(InteractiveMode.posterior_draw_policy(rng, tracking_board, remaining_boats)), "DRAW"
        raise RuntimeError(
            f"Model returned invalid target {output_text!r}; expected one of {choices}."
        )

    return strategy_targets[chosen_text], chosen_text

def choose_enumerate_candidate(
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
    enumerate_fun: Callable[[str, str, List[str]], Tuple[str, dict[str, float]]],
) -> Game.Position:
    system_prompt, prompt, choices = build_autonomous_prompt(tracking_board, remaining_boats) # Just use the autonomous prompt here.
    candidates = { # Build a dictionary for easy lookup
        str(pos): pos
        for pos in tracking_board.all_positions()
        if tracking_board.get_cell(pos) == Game.CellState.UNKNOWN
    }
    if not candidates:
        raise ValueError("No valid moves remain for the bot.")

    output_text, _ = enumerate_fun(system_prompt, prompt, choices)
    chosen_text = extract_coordinate_choice(output_text)
    if chosen_text is None or chosen_text not in candidates:
        raise RuntimeError(
            f"Model returned invalid target {output_text!r}; expected one of {sorted(candidates)}."
        )

    return candidates[chosen_text]

# Attempt to choose via LLM and otherwise return a random choice.
def safely_choose_autonomous(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
    request_choice: Callable[[str, str, List[str]], str],
    provider_name: str,
) -> tuple[Game.Position, str]:
    candidates = [
        pos
        for pos in tracking_board.all_positions()
        if tracking_board.get_cell(pos) == Game.CellState.UNKNOWN
    ]
    if not candidates:
        raise ValueError("No valid moves remain for the bot.")

    try:
        return choose_autonomous_candidate(
            tracking_board,
            remaining_boats,
            request_choice,
        ), "AUTO"
    except RuntimeError as exc:
        print(f"{provider_name} selection failed; defaulting to random choice: {exc}")
        return rng.choice(candidates), "FALLBACK"

# Attempt to choose via LLM and fallback to a random valid choice if that fails
def safely_choose_coordinator(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
    request_choice: Callable[[str, str, List[str]], str],
    provider_name: str,
    MAP: Game.Position = None,
    Thompson: Game.Position = None,
    Information: Game.Position = None,
    Draw: Game.Position = None,
) -> tuple[Game.Position, str]:
    candidates = [
        pos
        for pos in tracking_board.all_positions()
        if tracking_board.get_cell(pos) == Game.CellState.UNKNOWN
    ]
    if not candidates:
        raise ValueError("No valid moves remain for the bot.")

    try:
        return choose_coordinator_candidate(
            rng,
            tracking_board,
            remaining_boats,
            request_choice,
            MAP=MAP,
            Thompson=Thompson,
            Information=Information,
            Draw=Draw,
        )
    except RuntimeError as exc:
        print(f"{provider_name} selection failed; defaulting to random choice: {exc}")
        return rng.choice(candidates), "FALLBACK"
    
def safely_choose_enumerate(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
    enumerate_fun: Callable[[str, str, List[str]], Tuple[str, dict[str, float]]],
    provider_name: str,
) -> tuple[Game.Position, str]:
    candidates = [
        pos
        for pos in tracking_board.all_positions()
        if tracking_board.get_cell(pos) == Game.CellState.UNKNOWN
    ]
    if not candidates:
        raise ValueError("No valid moves remain for the bot.")

    try:
        return choose_enumerate_candidate(
            tracking_board,
            remaining_boats,
            enumerate_fun,
        ), "ENUM"
    except RuntimeError as exc:
        print(f"{provider_name} selection failed; defaulting to random choice: {exc}")
        return rng.choice(candidates), "FALLBACK"

def chatgpt_autonomous_policy(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
) -> Game.Position:
    return safely_choose_autonomous(
        rng,
        tracking_board,
        remaining_boats,
        request_openai_choice,
        "OpenAI_autonomous",
    )

def chatgpt_coordinator_policy(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
    MAP: Game.Position = None,
    Thompson: Game.Position = None,
    Information: Game.Position = None,
    Draw: Game.Position = None,
) -> tuple[Game.Position, str]:
    return safely_choose_coordinator(
        rng,
        tracking_board,
        remaining_boats,
        request_openai_choice,
        "OpenAI_Coordinator",
        MAP=MAP,
        Thompson=Thompson,
        Information=Information,
        Draw=Draw,
    )

def anthropic_autonomous_policy(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
) -> Game.Position:
    return safely_choose_autonomous(
        rng,
        tracking_board,
        remaining_boats,
        request_anthropic_choice,
        "Anthropic_autonomous",
    )

def anthropic_coordinator_policy(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
    MAP: Game.Position = None,
    Thompson: Game.Position = None,
    Information: Game.Position = None,
    Draw: Game.Position = None,
) -> tuple[Game.Position, str]:
    return safely_choose_coordinator(
        rng,
        tracking_board,
        remaining_boats,
        request_anthropic_choice,
        "Anthropic_Coordinator",
        MAP=MAP,
        Thompson=Thompson,
        Information=Information,
        Draw=Draw,
    )

def google_autonomous_policy(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
) -> Game.Position:
    return safely_choose_autonomous(
        rng,
        tracking_board,
        remaining_boats,
        request_google_choice,
        "Google_autonomous",
    )

def google_coordinator_policy(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
    MAP: Game.Position = None,
    Thompson: Game.Position = None,
    Information: Game.Position = None,
    Draw: Game.Position = None,
) -> tuple[Game.Position, str]:
    return safely_choose_coordinator(
        rng,
        tracking_board,
        remaining_boats,
        request_google_choice,
        "Google_Coordinator",
        MAP=MAP,
        Thompson=Thompson,
        Information=Information,
        Draw=Draw,
    )

def google_flash_autonomous_policy(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
) -> Game.Position:
    return safely_choose_autonomous(
        rng,
        tracking_board,
        remaining_boats,
        request_google_flash_choice,
        "Google_Flash_autonomous",
    )

def google_flash_coordinator_policy(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
    MAP: Game.Position = None,
    Thompson: Game.Position = None,
    Information: Game.Position = None,
    Draw: Game.Position = None,
) -> tuple[Game.Position, str]:
    return safely_choose_coordinator(
        rng,
        tracking_board,
        remaining_boats,
        request_google_flash_choice,
        "Google_Flash_Coordinator",
        MAP=MAP,
        Thompson=Thompson,
        Information=Information,
        Draw=Draw,
    )

def llama_autonomous_policy(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
) -> Game.Position:
    return safely_choose_autonomous(
        rng,
        tracking_board,
        remaining_boats,
        request_llama_choice,
        "Llama_autonomous",
    )

def llama_coordinator_policy(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
    MAP: Game.Position = None,
    Thompson: Game.Position = None,
    Information: Game.Position = None,
    Draw: Game.Position = None,
) -> tuple[Game.Position, str]:
    return safely_choose_coordinator(
        rng,
        tracking_board,
        remaining_boats,
        request_llama_choice,
        "Llama_Coordinator",
        MAP=MAP,
        Thompson=Thompson,
        Information=Information,
        Draw=Draw,
    )

def gemma_autonomous_policy(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
) -> Game.Position:
    return safely_choose_autonomous(
        rng,
        tracking_board,
        remaining_boats,
        request_gemma_choice,
        "Gemma_autonomous",
    )

def gemma_coordinator_policy(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
    MAP: Game.Position = None,
    Thompson: Game.Position = None,
    Information: Game.Position = None,
    Draw: Game.Position = None,
) -> tuple[Game.Position, str]:
    return safely_choose_coordinator(
        rng,
        tracking_board,
        remaining_boats,
        request_gemma_choice,
        "Gemma_Coordinator",
        MAP=MAP,
        Thompson=Thompson,
        Information=Information,
        Draw=Draw,
    )

def llama_enumeration_policy(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
) -> Game.Position:
    return safely_choose_enumerate(
        rng,
        tracking_board,
        remaining_boats,
        llama_enumerate,
        "Llama_enumeration",
    )

def gemma_enumeration_policy(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
) -> Game.Position:
    return safely_choose_enumerate(
        rng,
        tracking_board,
        remaining_boats,
        gemma_enumerate,
        "Gemma_enumeration",
    )

def llama_reasoning_policy(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
) -> Game.Position:
    return safely_choose_autonomous(
        rng,
        tracking_board,
        remaining_boats,
        request_llama_reasoning_choice,
        "Llama_reasoning",
    )

def gemma_reasoning_policy(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
) -> Game.Position:
    return safely_choose_autonomous(
        rng,
        tracking_board,
        remaining_boats,
        request_gemma_reasoning_choice,
        "Gemma_reasoning",
    )

def render_views(
    player1_board: Game.Board,
    player1_tracking: Game.Board,
    player2_board: Game.Board,
    player2_tracking: Game.Board,
    player1_name: str,
    player2_name: str,
) -> str:
    return "\n\n".join(
        [
            f"{player1_name} View\n" + InteractiveMode.combine_boards(player1_board, player1_tracking),
            f"{player2_name} View\n" + InteractiveMode.combine_boards(player2_board, player2_tracking),
        ]
    )

def benchmark_battle(
    board_size: int = 10,
    boat_sizes: Sequence[int] = BoardSMC.STANDARD_BOATS,
    player1_policy: InteractiveMode.CoordinatePolicy = InteractiveMode.map_policy,
    player2_policy: InteractiveMode.CoordinatePolicy = InteractiveMode.map_policy,
    player1_name: str = "Player1",
    player2_name: str = "Player2",
):
    rng = np.random.default_rng()

    player1_board, player1_ships = InteractiveMode.initialize_fleet(rng, board_size, boat_sizes)
    player2_board, player2_ships = InteractiveMode.initialize_fleet(rng, board_size, boat_sizes)

    player1_tracking = Game.Board(board_size)
    player2_tracking = Game.Board(board_size)

    player1_remaining_boats = list(boat_sizes)
    player2_remaining_boats = list(boat_sizes)

    turn_number = 1

    while True:
        print(f"\nTurn {turn_number}")
        print(
            render_views(
                player1_board,
                player1_tracking,
                player2_board,
                player2_tracking,
                player1_name,
                player2_name,
            )
        )

        player1_choice = player1_policy(rng, player1_tracking, player1_remaining_boats)
        player1_target = unwrap_policy_choice(player1_choice)
        hit, sunk, sunk_ship = InteractiveMode.resolve_attack(
            player1_target, player2_board, player2_ships, tracking_board=player1_tracking
        )

        if hit:
            print(f"{player1_name} fires at {player1_target} and hits.")
            if sunk and sunk_ship is not None:
                InteractiveMode.remove_one_boat_size(player1_remaining_boats, sunk_ship.placement.size)
                print(f"{player1_name} sank one of {player2_name}'s ships of length {sunk_ship.placement.size}.")
        else:
            print(f"{player1_name} fires at {player1_target} and misses.")

        if all(ship.sunk for ship in player2_ships):
            print("\nFinal boards:")
            print(
                render_views(
                    player1_board,
                    player1_tracking,
                    player2_board,
                    player2_tracking,
                    player1_name,
                    player2_name,
                )
            )
            print(f"\n{player1_name} wins.")
            return

        player2_choice = player2_policy(rng, player2_tracking, player2_remaining_boats)
        player2_target = unwrap_policy_choice(player2_choice)
        player2_hit, player2_sunk, player2_sunk_ship = InteractiveMode.resolve_attack(
            player2_target, player1_board, player1_ships, tracking_board=player2_tracking
        )

        if player2_hit:
            print(f"{player2_name} fires at {player2_target} and hits.")
            if player2_sunk and player2_sunk_ship is not None:
                InteractiveMode.remove_one_boat_size(player2_remaining_boats, player2_sunk_ship.placement.size)
                print(f"{player2_name} sank one of {player1_name}'s ships of length {player2_sunk_ship.placement.size}.")
        else:
            print(f"{player2_name} fires at {player2_target} and misses.")

        if all(ship.sunk for ship in player1_ships):
            print("\nFinal boards:")
            print(
                render_views(
                    player1_board,
                    player1_tracking,
                    player2_board,
                    player2_tracking,
                    player1_name,
                    player2_name,
                )
            )
            print(f"\n{player2_name} wins.")
            return

        turn_number += 1

if __name__ == "__main__":
    print("Available Players:")
    print("1. MAP Bayesian")
    print("2. Thompson Sampling Bayesian")
    print("3. Information Gain Bayesian")
    print("4. Posterior Draw Bayesian")
    print("5. ChatGPT Autonomous")
    print("6. ChatGPT Coordinator")
    print("7. Claude Autonomous")
    print("8. Claude Coordinator")
    print("9. Gemini Autonomous")
    print("10. Gemini Coordinator")
    print("11. Gemini Flash Autonomous")
    print("12. Gemini Flash Coordinator")
    print("13. Llama Autonomous")
    print("14. Llama Coordinator")
    print("15. Gemma Autonomous")
    print("16. Gemma Coordinator")
    print("17. Llama Enumeration") # Enumeration takes an absurd amount of time to finish a game
    print("18. Gemma Enumeration")
    print("19. Llama Reasoning") # These reasoning modes appear to have very little effect on performance
    print("20. Gemma Reasoning")

    names = [
        "MAP",
        "Thompson",
        "Information Gain",
        "Posterior Draw",
        "ChatGPT Autonomous",
        "ChatGPT Coordinator",
        "Claude Autonomous",
        "Claude Coordinator",
        "Gemini Autonomous",
        "Gemini Coordinator",
        "Gemini Flash Autonomous",
        "Gemini Flash Coordinator",
        "Llama Autonomous",
        "Llama Coordinator",
        "Gemma Autonomous",
        "Gemma Coordinator",
        "Llama Enumeration",
        "Gemma Enumeration",
        "Llama Reasoning",
        "Gemma Reasoning",
    ]
    policies = [
        InteractiveMode.map_policy,
        InteractiveMode.thompson_policy,
        InteractiveMode.information_gain_policy,
        InteractiveMode.posterior_draw_policy,
        chatgpt_autonomous_policy,
        chatgpt_coordinator_policy,
        anthropic_autonomous_policy,
        anthropic_coordinator_policy,
        google_autonomous_policy,
        google_coordinator_policy,
        google_flash_autonomous_policy,
        google_flash_coordinator_policy,
        llama_autonomous_policy,
        llama_coordinator_policy,
        gemma_autonomous_policy,
        gemma_coordinator_policy,
        llama_enumeration_policy,
        gemma_enumeration_policy,
        llama_reasoning_policy,
        gemma_reasoning_policy,
    ]

    while True:
        player1_index = int(input("Select Player 1 (i.e., 1 for MAP Bayesian): "))
        if player1_index > 0 and player1_index <= len(policies):
            break
        else:
            print("Invalid choice!")
    
    while True:
        player2_index = int(input("Select Player 2 (i.e., 1 for MAP Bayesian): "))
        if player2_index > 0 and player2_index <= len(policies):
            if player2_index in [13, 14, 15, 16] and player1_index in [13, 14, 15, 16]:
                print("Invalid choice! We currently only support 1 local LLM player at a time.")
                continue
            break
        else:
            print("Invalid choice!")

    benchmark_battle(
        player1_policy=policies[player1_index-1], 
        player2_policy=policies[player2_index-1], 
        player1_name=names[player1_index-1], 
        player2_name=names[player2_index-1]
    )
