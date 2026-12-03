# Hugging Face Agents Course

A practical implementation of the Hugging Face Agents Course, exploring the fundamentals of Large Language Models (LLMs), AI agents, tool execution, chat templates, and agent orchestration.

This repository combines the original course exercises with additional experiments using a self-hosted inference backend powered by Ollama and Qwen3.

## Learning Objectives

- Understand the fundamental architecture of AI agents.
- Understand message roles, special tokens, and chat templates.
- Implement an AI agent from scratch in Python.
- Understand the Thought, Action, and Observation cycle.
- Identify and prevent hallucinated tool results.
- Execute tools and return observations to language models.
- Explore high-level and low-level LLM inference APIs.
- Work with self-hosted language models.
- Progress towards agent frameworks and autonomous agent orchestration.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Application runtime |
| uv | Dependency and environment management |
| Hugging Face Transformers | Tokenization and chat templates |
| Hugging Face Hub | Model and tokenizer access |
| Jinja2 | Chat template rendering |
| Ollama | Self-hosted inference |
| Qwen3:8b | Local language model |
| SmolLM2-1.7B-Instruct | Reference tokenizer |
| SSH | Secure remote inference access |

## Architecture

The project supports local development with inference executed on a remote, self-hosted Ollama server.

```
Local Development Environment
    |
    | Python / uv / Transformers
    |
    | Encrypted SSH Tunnel
    |
    v
Self-hosted Ollama Server
    |
    v
Qwen3:8b
```

The inference server is accessed through an SSH tunnel, avoiding the need to expose the Ollama API publicly.

## Project Structure

```
huggingface-agents-course/
├── main.py
├── dummy_agent.py
├── messages_to_prompt.py
├── messages_to_prompt_qwen.py
├── pyproject.toml
├── uv.lock
├── .python-version
├── .gitignore
└── README.md
```

## Implemented Exercises

### 1. LLM Inference

**File:** `main.py`

Establishes communication with a self-hosted language model using the Ollama Python SDK.

Implemented concepts:

- API client initialization
- Remote model inference
- Message-based communication
- Request timeouts
- Thinking mode configuration
- Response extraction

Status: Manually tested and verified.

### 2. Dummy Agent from Scratch

**File:** `dummy_agent.py`

Implements the Dummy Agent exercise from the Hugging Face Agents Course using the original course system prompt and a self-hosted inference backend.

Implemented concepts:

- System prompts and tool definitions
- JSON-based action descriptions
- ReAct agent pattern
- Thought, Action, and Observation
- Stop sequences
- Hallucinated tool result prevention in the demonstrated execution flow
- Python tool execution
- Observation injection
- Final answer generation

The exercise demonstrates the separation between the language model and the application runtime.

```
User Input
    |
    v
LLM: Thought and Action
    |
    v
Stop Sequence
    |
    v
Python Tool Execution
    |
    v
Observation
    |
    v
LLM: Final Answer
```

Current limitations:

- The weather function returns simulated data.
- Tool execution uses a hardcoded function call.
- Dynamic tool dispatch is not implemented.
- An autonomous agent loop is not implemented.

Status: Manually tested and verified.

### 3. Messages to Prompt

**File:** `messages_to_prompt.py`

Implements the original Messages to Prompt exercise from the Hugging Face Agents Course.

Uses the tokenizer from:

`HuggingFaceTB/SmolLM2-1.7B-Instruct`

Implemented concepts:

- System, user, and assistant message roles
- Model-specific special tokens
- Hugging Face AutoTokenizer
- Chat template rendering
- Generation prompt configuration

The exercise uses `apply_chat_template()` to convert structured messages into a model-specific prompt.

Status: Manually tested and verified.

### 4. Qwen3 Chat Templates and Raw Inference

**File:** `messages_to_prompt_qwen.py`

An additional experiment extending the original course material.

Uses the tokenizer from:

`Qwen/Qwen3-8B`

Implemented concepts:

- Qwen3-specific chat templates
- Thinking tokens
- Thinking mode configuration
- Manual prompt construction
- Raw inference through Ollama
- Direct submission of rendered prompts without additional server-side chat templating

This exercise demonstrates the difference between message-based inference and manually formatted prompt-based inference.

Status: Manually tested and verified.

## Installation

### Prerequisites

- Python 3.12
- uv
- Git
- Access to an Ollama server for inference exercises

Clone the repository and install dependencies:

```bash
git clone https://github.com/Dadogg80/huggingface-agents-course.git
cd huggingface-agents-course
uv sync
```

### Remote Inference

If Ollama is running on a remote server, establish an SSH tunnel:

```bash
ssh -N -L 127.0.0.1:11435:127.0.0.1:11434 user@your-server
```

Verify connectivity:

```bash
curl http://127.0.0.1:11435/api/tags
```

The inference examples expect the Ollama API to be available at:

```
http://127.0.0.1:11435
```

### Running the Exercises

```bash
uv run main.py
uv run dummy_agent.py
uv run messages_to_prompt.py
uv run messages_to_prompt_qwen.py
```

The tokenizer-only exercise does not require a running Ollama server.

PyTorch is not required for the implemented tokenizer exercises.

## Security

- Remote inference is accessed through an encrypted SSH tunnel.
- API tokens and credentials must not be committed.
- Private infrastructure details must remain outside the repository.
- Tool execution should remain explicitly controlled by the application runtime.

## Testing

All currently implemented exercises have been manually executed and verified.

Automated tests have not yet been introduced.

## References

- [Hugging Face Agents Course](https://huggingface.co/learn/agents-course)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Chat Templates](https://huggingface.co/docs/transformers/chat_templating)
- [Ollama](https://ollama.com)
- [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)
- [uv](https://docs.astral.sh/uv/)

## Project Status

Active learning project. The repository will be extended progressively as additional course units and practical experiments are completed.