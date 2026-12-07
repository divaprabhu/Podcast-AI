"""LLM provider dispatch.

Routes calls to a priority-ordered chain of configured models, handles retry
and failover logic, and provides JSON-safe output parsing.
"""

import json
import logging
import time
from collections.abc import Callable
from typing import Any

from . import openrouter
from . import github
from . import ollama
from . import lm_studio
from . import ollama_cloud
from . import google

logger = logging.getLogger(__name__)


def _get_retries(config: dict[str, Any]) -> int:
    """Return the number of retries per model.

    Args:
        config: Runtime configuration dictionary.

    Returns:
        Number of retries after the first attempt (default 1).
    """
    retries = config.get("llm", {}).get("retries", 1)
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise ValueError(
            "llm.retries must be a non-negative integer. "
            f"Got: {retries!r}"
        )
    return retries


def _get_sleep(config: dict[str, Any]) -> int:
    """Return the sleep interval (in seconds) between retry attempts.

    Args:
        config: Runtime configuration dictionary.

    Returns:
        Sleep duration in seconds (default 10).
    """
    return config.get("llm", {}).get("sleep", 10)


_PROVIDERS: dict[str, Any] = {
    "openrouter": openrouter,
    "github": github,
    "ollama": ollama,
    "lm_studio": lm_studio,
    "ollama_cloud": ollama_cloud,
    "google": google,
}


def _resolve_chain(config: dict[str, Any]) -> list[tuple[str, str, Any]]:
    """Resolve the active, priority-ordered model chain from config.

    Reads ``llm.models``, skips entries whose ``priority`` is below 1, and
    validates every active entry. Lower priority numbers are tried first;
    entries with equal priority keep their order in the config list.

    Args:
        config: Runtime configuration dictionary.

    Returns:
        A list of ``(provider, model, provider_module)`` tuples.

    Raises:
        ValueError: If no models are configured, or an active entry is
            invalid.
    """
    models = config.get("llm", {}).get("models")
    if not isinstance(models, list) or not models:
        raise ValueError(
            "No LLM models configured. Set at least one entry in "
            "config under llm.models with priority >= 1."
        )

    active: list[tuple[float, int, str, str, Any]] = []
    for index, entry in enumerate(models):
        if not isinstance(entry, dict):
            raise ValueError(
                f"llm.models[{index}] must be an object. Got: {entry!r}"
            )

        priority = entry.get("priority")
        if (
            isinstance(priority, bool)
            or not isinstance(priority, (int, float))
        ):
            raise ValueError(
                f"llm.models[{index}].priority must be a number. "
                f"Got: {priority!r}"
            )

        # Priority below 1 disables an entry without removing it from config.
        if priority < 1:
            continue

        provider = (entry.get("provider") or "").strip().lower()
        model = (entry.get("model") or "").strip()
        if not provider:
            raise ValueError(
                f"llm.models[{index}] has priority {priority} but no "
                "provider configured."
            )
        if not model:
            raise ValueError(
                f"llm.models[{index}] for provider '{provider}' has no "
                "model configured."
            )

        provider_module = _PROVIDERS.get(provider)
        if not provider_module:
            raise ValueError(
                f"Unsupported LLM provider: {provider}. "
                f"Supported providers: {', '.join(sorted(_PROVIDERS))}"
            )

        active.append((priority, index, provider, model, provider_module))

    if not active:
        raise ValueError(
            "No active LLM models configured. Set llm.models[].priority "
            "to 1 or higher for at least one entry."
        )

    active.sort(key=lambda item: (item[0], item[1]))
    return [(provider, model, module) for _, _, provider, model, module in active]


def _invoke(
    config: dict[str, Any],
    provider: str,
    model: str,
    provider_module: Any,
    system_prompt: str,
    user_prompt: str,
    response_format: dict[str, Any] | None,
) -> str:
    """Perform a single provider call and log token usage.

    Args:
        config: Runtime configuration dictionary.
        provider: Provider name (for logging).
        model: Model name.
        provider_module: Imported provider module.
        system_prompt: System message content.
        user_prompt: User message content.
        response_format: Optional JSON schema or ``"json"`` string.

    Returns:
        The raw response text.
    """
    logger.info("Calling LLM Provider: %s (%s)", provider, model)
    logger.debug("System Prompt:\n%s\nUser Prompt:\n%s", system_prompt, user_prompt)

    content, usage = provider_module.call(
        config, system_prompt, user_prompt, model, response_format
    )
    logger.info(
        "LLM Response | Input tokens: %s | Output tokens: %s | Total: %s",
        usage.get("prompt_tokens", 0),
        usage.get("completion_tokens", 0),
        usage.get("total_tokens", 0),
    )
    return content


def _run_with_fallback(
    config: dict[str, Any],
    operation: Callable[[str, str, Any], Any],
) -> Any:
    """Run ``operation`` across the priority-ordered model chain.

    Each model is attempted up to ``llm.retries + 1`` times, sleeping
    ``llm.sleep`` seconds between failed attempts. When a model exhausts its
    attempts, the next priority is tried. If every model fails, the last
    error is raised.

    Args:
        config: Runtime configuration dictionary.
        operation: Callable ``(provider, model, module) -> result``.

    Returns:
        The first successful result.

    Raises:
        Exception: The last error raised after all models are exhausted.
    """
    chain = _resolve_chain(config)
    retries = _get_retries(config)
    sleep = _get_sleep(config)

    last_error: Exception | None = None
    for provider, model, provider_module in chain:
        attempts = retries + 1
        for attempt in range(1, attempts + 1):
            try:
                return operation(provider, model, provider_module)
            except Exception as e:
                last_error = e
                if attempt < attempts:
                    logger.warning(
                        "LLM call to %s (%s) failed (attempt %d/%d): %s. "
                        "Retrying in %ss...",
                        provider, model, attempt, attempts, e, sleep,
                    )
                    time.sleep(sleep)
                else:
                    logger.warning(
                        "LLM call to %s (%s) failed after %d attempt(s): %s",
                        provider, model, attempts, e,
                    )

    if last_error is None:
        raise ValueError("LLM model chain is empty; nothing to call.")
    raise last_error


def call_llm(
    config: dict[str, Any],
    system_prompt: str,
    user_prompt: str,
    response_format: dict[str, Any] | None = None,
) -> str:
    """Call the configured LLM chain with retry and failover logic.

    Models from ``llm.models`` are tried in ascending priority order. Each
    model is retried ``llm.retries`` times before falling back to the next.

    Args:
        config: Runtime configuration dictionary.
        system_prompt: System message content.
        user_prompt: User message content.
        response_format: Optional JSON schema or ``"json"`` string to
            constrain the response format.

    Returns:
        The LLM response text.

    Raises:
        ValueError: If no valid models are configured.
        Exception: The last provider error if every model fails.
    """
    return _run_with_fallback(
        config,
        lambda provider, model, module: _invoke(
            config, provider, model, module,
            system_prompt, user_prompt, response_format,
        ),
    )


def safe_json_load(text: str) -> Any:
    """Parse JSON from an LLM response, stripping markdown fences if present.

    Args:
        text: Raw LLM response that may contain JSON embedded in markdown
            code blocks.

    Returns:
        Decoded JSON data.

    Raises:
        json.JSONDecodeError: If the text cannot be parsed as JSON.
    """
    text = text.strip()
    start = text.find("```")
    if start != -1:
        end = text.find("```", start + 3)
        if end != -1:
            text = text[start:end + 3]
        else:
            text = text[start:]
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1] if "\n" in text else text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return json.loads(text.strip())


def call_llm_json(
    config: dict[str, Any],
    system_prompt: str,
    user_prompt: str,
    response_format: dict[str, Any] | None = None,
) -> Any:
    """Call the configured LLM chain and parse the response as JSON.

    Uses the same retry and failover behavior as :func:`call_llm`; JSON
    parsing happens inside each attempt, so invalid JSON consumes a retry and
    can fall through to the next priority.

    Args:
        config: Runtime configuration dictionary.
        system_prompt: System message content.
        user_prompt: User message content.
        response_format: Optional JSON schema or ``"json"`` string.

    Returns:
        Decoded JSON data.

    Raises:
        ValueError: If no valid models are configured.
        Exception: The last provider or JSON parsing error if every model
            fails.
    """
    return _run_with_fallback(
        config,
        lambda provider, model, module: safe_json_load(
            _invoke(
                config, provider, model, module,
                system_prompt, user_prompt, response_format,
            )
        ),
    )
