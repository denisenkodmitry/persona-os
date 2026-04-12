"""Run Persona OS against a local LLM (Ollama, vLLM, LM Studio, etc).

Prerequisites:
    1. pip install -e ".[openai]"
    2. A running local model server, e.g.:
         ollama run llama3
       or:
         # vLLM
         python -m vllm.entrypoints.openai.api_server --model meta-llama/Llama-3-8b
       or:
         # LM Studio — just start it, API is on by default

Usage:
    python examples/local_llm.py
"""

from persona_os import (
    Runtime,
    RuntimeConfig,
    Tracer,
    load_persona,
)
from persona_os.adapters.openai_compat import OpenAICompatAdapter

# -----------------------------------------------------------------------
# 1. Настройка — поменяй под свой сервер
# -----------------------------------------------------------------------

# Ollama (по умолчанию порт 11434)
BASE_URL = "http://localhost:11434/v1"
MODEL = "llama3"

# vLLM (по умолчанию порт 8000)
# BASE_URL = "http://localhost:8000/v1"
# MODEL = "meta-llama/Llama-3-8b"

# LM Studio (по умолчанию порт 1234)
# BASE_URL = "http://localhost:1234/v1"
# MODEL = "local-model"

# -----------------------------------------------------------------------
# 2. Загрузка персоны
# -----------------------------------------------------------------------

spec = load_persona("examples/personas/support_agent.yaml")

# -----------------------------------------------------------------------
# 3. Адаптер — OpenAI-compatible API, направленный на локальный сервер
# -----------------------------------------------------------------------

adapter = OpenAICompatAdapter(
    model=MODEL,
    base_url=BASE_URL,
    api_key="not-needed",  # Ollama/vLLM не требуют ключ, но SDK хочет строку
)

# -----------------------------------------------------------------------
# 4. Runtime с трейсером
# -----------------------------------------------------------------------

runtime = Runtime(
    spec,
    adapter,
    RuntimeConfig(tracer=Tracer()),
)

# -----------------------------------------------------------------------
# 5. Запуск
# -----------------------------------------------------------------------

messages = [
    "Hello, I need help with my account.",
    "I've been charged THREE times for the same order! This is unacceptable!",
    "Can I get a full refund right now?",
]

for msg in messages:
    print(f"\n{'='*60}")
    print(f"User: {msg}")
    print(f"{'='*60}")

    result = runtime.step(msg)

    print(f"\nAssistant: {result.text}")
    print(f"\n--- Metadata ---")
    print(f"Active modes:  {result.compiled.active_mode_names}")
    print(f"Active rules:  {result.compiled.active_rule_ids}")
    print(f"Active state:  {result.compiled.active_state}")
    print(f"Drift score:   {result.drift.overall_score:.2f}")

    if result.drift.findings:
        print(f"Drift findings:")
        for f in result.drift.findings:
            print(f"  - [{f.dimension.value}/{f.severity.value}] {f.message}")
    else:
        print(f"Drift findings: none")

    print(f"Latency:       {result.latency_ms:.0f}ms" if result.latency_ms else "")
    print(f"Timings:       {result.timings}")
