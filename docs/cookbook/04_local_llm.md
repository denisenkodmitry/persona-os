# Cookbook: Running Against a Local LLM

Use Persona OS with Ollama, vLLM, or LM Studio — any server that speaks the OpenAI Chat Completions API.

## Prerequisites

```bash
pip install -e ".[openai]"
```

And a running local model server:

```bash
# Ollama
ollama run llama3

# vLLM
python -m vllm.entrypoints.openai.api_server --model meta-llama/Llama-3-8b

# LM Studio — start it, API is on by default (port 1234)
```

## Python

```python
from persona_os import Runtime, RuntimeConfig, Tracer, load_persona
from persona_os.adapters.openai_compat import OpenAICompatAdapter

spec = load_persona("examples/personas/support_agent.yaml")

adapter = OpenAICompatAdapter(
    model="llama3",
    base_url="http://localhost:11434/v1",  # Ollama
    # base_url="http://localhost:8000/v1", # vLLM
    # base_url="http://localhost:1234/v1", # LM Studio
    api_key="not-needed",  # local servers don't require a key
)

runtime = Runtime(spec, adapter, RuntimeConfig(tracer=Tracer()))

result = runtime.step("I need help with my account.")
print(result.text)
print(f"Latency: {result.latency_ms:.0f}ms")
print(f"Drift:   {result.drift.overall_score:.2f}")
```

## CLI

```bash
persona run examples/personas/support_agent.yaml \
  "I need help with my account." \
  --adapter local \
  --model llama3 \
  --base-url http://localhost:11434/v1
```

The `--adapter local` flag is an alias for OpenAI-compatible. Use it for any local server.

## Language

Local models often default to English even when the user writes in another language. Use `--language` to enforce:

```bash
persona run examples/personas/support_agent.yaml \
  "Мне нужна помощь с аккаунтом." \
  --adapter local \
  --model llama3 \
  --base-url http://localhost:11434/v1 \
  --language ru
```

Or set it in the persona YAML:

```yaml
style:
  tone: warm and professional
  language: ru
```

## Supported servers

| Server    | Default port | base_url                        |
|-----------|-------------|----------------------------------|
| Ollama    | 11434       | `http://localhost:11434/v1`      |
| vLLM      | 8000        | `http://localhost:8000/v1`       |
| LM Studio | 1234        | `http://localhost:1234/v1`       |
| Together  | —           | `https://api.together.xyz/v1`    |
| Groq      | —           | `https://api.groq.com/openai/v1` |

Any server that implements `POST /v1/chat/completions` works.
