"""Run configuration of the agent: which model serves it and with which settings.

The official runs use the self-hosted model (``MIRA_MIMIC_PROVIDER=vllm``) behind vLLM on the IU GPU, reached through an
SSH tunnel, so no MIMIC text goes to an LLM provider. Which model: VLLM_MODEL, the served name (the Hugging Face repo
id); tools/vllm_session.sh serves one profile at a time (qwen4, medgemma2, qwen38) and tools/run_official_agents.py
takes the served name from the server and refuses a mismatch. Since 2026-12-07 the default is Qwen4-35B-A3B-FP8
(MedGemma 2 goes into the probe runs too), before it Qwen3.8-27B-FP8. The OpenAI and Gemini routes are the
development setups; they never carried an official run. Everything about the task, the time boundary
and the tools lives in status_assessment, mimic_clock and mimic_tools, not here.

Removed on 2026-12-03 with the earlier ports' leftovers: the settings for MIRA's simulated patient and the referring
physician (INTERLOCUTOR, PATIENT_ASSISTANT_*), the boundary-mode and storetime switches (the status task fixes both),
the ED-admission cohort filter and MIRA's batch settings (SAVE_DIR, EVALUATION_MODE, DRY_RUN, MAX_SAMPLES, ...).
"""

import os

from dotenv import load_dotenv

load_dotenv()


# --- provider -------------------------------------------------------------
LLM_PROVIDER: str = os.getenv("MIRA_MIMIC_PROVIDER", "openai")
GEMINI_API_KEY: str | None = os.getenv("GEMINI_API_KEY")
GEMINI_BASE_URL: str | None = os.getenv("GEMINI_BASE_URL")
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
#: A self-hosted open-weight model behind vLLM's OpenAI-compatible server, on the
#: IU GPU and reached through an SSH tunnel, so MIMIC never leaves for a provider.
VLLM_BASE_URL: str = os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")
VLLM_API_KEY: str | None = os.getenv("VLLM_API_KEY")
VLLM_MODEL: str = os.getenv("VLLM_MODEL", "Qwen/Qwen4-35B-A3B-FP8")


def make_client():
    """An OpenAI SDK client pointed at the configured provider."""
    from openai import OpenAI

    if LLM_PROVIDER == "gemini":
        if not (GEMINI_API_KEY and GEMINI_BASE_URL):
            raise RuntimeError("GEMINI_API_KEY and GEMINI_BASE_URL must be set in src/.env")
        return OpenAI(api_key=GEMINI_API_KEY, base_url=GEMINI_BASE_URL)
    if LLM_PROVIDER == "vllm":
        if not VLLM_API_KEY:
            raise RuntimeError("VLLM_API_KEY must be set to the key vllm serve was started with")
        return OpenAI(api_key=VLLM_API_KEY, base_url=VLLM_BASE_URL)
    return OpenAI()


def active_model() -> str:
    if LLM_PROVIDER == "vllm":
        return VLLM_MODEL
    return GEMINI_MODEL if LLM_PROVIDER == "gemini" else MEDICAL_ASSISTANT_MODEL


def active_reasoning_model() -> str:
    """The model for the planning step, which carries no tools and is the one call that thinks."""
    if LLM_PROVIDER == "vllm":
        return VLLM_MODEL
    return GEMINI_MODEL if LLM_PROVIDER == "gemini" else REASONING_MODEL


#: Development route (OpenAI). On the self-hosted model llm_compat sends the model card's sampling values instead
#: of this temperature.
MEDICAL_ASSISTANT_MODEL: str = "gpt-5.6-luna"
MEDICAL_ASSISTANT_TEMPERATURE: float = 0.05
REASONING_MODEL: str = "gpt-5.6-luna"

#: OpenAI's flex tier (development route only): cheaper, and it queues. Overridable per run; set
#: MIRA_MIMIC_SERVICE_TIER="" (empty) to use the default tier. Other providers ignore it (llm_compat).
_tier = os.getenv("MIRA_MIMIC_SERVICE_TIER")
SERVICE_TIER: str | None = (
    (_tier or None) if _tier is not None
    else ("flex" if LLM_PROVIDER == "openai" else None)
)

#: Effort on the planning call (OpenAI route only; llm_compat does not send it to other providers, so the
#: self-hosted model plans at its default effort).
REASONING_EFFORT_PLANNING: str = os.getenv("MIRA_MIMIC_PLANNING_EFFORT", "high")

#: Tier for the planning call on the OpenAI route: flex would not schedule the one high-effort request (two
#: development runs stalled 842 s and 931 s on it), so it runs on the default tier unless MIRA_MIMIC_PLANNING_TIER
#: says otherwise.
_ptier = os.getenv("MIRA_MIMIC_PLANNING_TIER")
PLANNING_SERVICE_TIER: str | None = (_ptier or None) if _ptier is not None else None
LLM_SEED: int | None = 42

#: Whether the bedside monitor is read (the waveform minute tables). On unless switched off for a check.
WAVEFORMS_ENABLED: bool = os.getenv("MIMIC3_WAVEFORMS", "1") not in {"0", "false", "False"}
