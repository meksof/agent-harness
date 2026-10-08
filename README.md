# Agent Harness

A from-scratch agent harness, built over the course of nine chapters.

## Setup

1. Clone the repo and `cd` into it.
2. Create a virtual environment:
```
   python -m venv .venv
   source .venv/bin/activate   # macOS/Linux
   .venv\Scripts\activate      # Windows
```
3. Install dependencies:
```
   pip install -r requirements.txt
```
4. Ensure Ollama is running and the configured model is installed:
```
   ollama pull qwen3.5-0.8b:latest
```

## Running

Run the agent:
```
   python -m harness.agent
```

