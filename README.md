# ADYP AI Session

- `llm.py`: sets up a local LLM (`qwen3:0.6b`) through Ollama.
- `rag.py`: loads `resume.pdf`, splits it into chunks, embeds them and stores them in a Chroma database (`vector_db/`).

## Setup (Windows)

Create and activate a virtual environment:

```
python -m venv .venv
.venv\Scripts\activate
```

Install the packages:

```
pip install -r requirements.txt
```

Or install them one by one:

```
pip install langchain-ollama
pip install langchain-community pypdf
pip install langchain-text-splitters
pip install langchain-huggingface sentence-transformers
pip install langchain-chroma
pip install langchain-classic
pip install ddgs
pip install requests
pip install gradio
```

For `llm.py`, also install [Ollama](https://ollama.com/download) and download the model:

```
ollama pull qwen3:0.6b
```

## Run

Run these from the project folder, with the virtual environment activated.

RAG file (needs a `resume.pdf` in the project folder):

```
python -m rag
```

The first run downloads the embedding model, so it needs internet access. The script prints nothing; it saves its output to `vector_db/`. Each run adds the chunks again, so delete `vector_db/` before re-running to avoid duplicates.

LLM file (needs Ollama running):

```
python -m llm
```

To see a response, uncomment the `response = ...` and `print(response)` lines in `llm.py`.
