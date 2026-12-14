"""Gemini tool-calling study agent with session history and 4-round tool cap."""

from google import genai
from google.genai import types

import config
from llm import call_with_retry
from retrieval import (
    EmptyDatabaseError,
    RetrievedChunk,
    format_context,
    get_file_chunks,
    list_documents as fetch_documents,
    retrieve,
)

MAX_TOOL_ROUNDS = 4

AGENT_SYSTEM_PROMPT = (
    "You are a private study assistant. You have tools to search and inspect the "
    "user's indexed documents.\n"
    "- For greetings, thanks, or casual chitchat, reply directly WITHOUT calling tools.\n"
    "- For questions about the user's documents, call `search_docs`. Rewrite vague "
    "follow-up questions (e.g. 'what about the overlap?') into self-contained search "
    "queries using the conversation history.\n"
    "- Answer factual questions ONLY from tool outputs. Cite every factual claim inline "
    "using the exact tag shown in the excerpts, e.g. [filename p1].\n"
    "- If the documents do not contain the answer, say you don't know based on the "
    "provided documents. Never invent citations or use outside knowledge."
)


class StudyAgent:
    """Stateful Gemini agent maintaining session chat history and retrieved sources."""

    def __init__(self) -> None:
        if not config.GEMINI_API_KEY:
            raise RuntimeError(
                "GEMINI_API_KEY is missing. Copy `.env.example` to `.env` and add your key, "
                "or run with `--backend local`."
            )
        self.client = genai.Client(api_key=config.GEMINI_API_KEY)
        self.history: list[types.Content] = []
        self.last_chunks: list[RetrievedChunk] = []

    def _make_tools(self):
        """Create bound tool functions with docstrings/types for Gemini schema generation."""

        def search_docs(query: str, top_k: int = 5) -> str:
            """Search the indexed study documents for chunks matching a standalone query.

            Args:
                query: A self-contained semantic search query.
                top_k: Number of top chunks to retrieve (default 5).
            """
            chunks = retrieve(query, top_k=max(1, int(top_k)))
            self.last_chunks.extend(chunks)
            return format_context(chunks)

        def list_documents() -> str:
            """List all indexed filenames in the document store with their chunk counts."""
            docs = fetch_documents()
            return "\n".join(f"- {name} ({count} chunks)" for name, count in docs.items())

        def summarize_file(filename: str) -> str:
            """Fetch representative indexed excerpts from a specific file to summarize it.

            Args:
                filename: Exact or relative document filename (e.g. 'rag_notes.md').
            """
            source, chunks, total = get_file_chunks(filename)
            if not source:
                available = ", ".join(fetch_documents().keys())
                return f"File '{filename}' not found or ambiguous. Available: {available}"
            self.last_chunks.extend(chunks)
            note = f"(Showing {len(chunks)} of {total} chunks from {source})\n\n"
            return note + format_context(chunks)

        return [search_docs, list_documents, summarize_file]

    def ask(self, user_message: str) -> tuple[str, list[RetrievedChunk]]:
        """Run up to MAX_TOOL_ROUNDS of tool calling and return (answer, retrieved_chunks)."""
        self.last_chunks = []
        history_checkpoint = len(self.history)
        self.history.append(
            types.Content(role="user", parts=[types.Part.from_text(text=user_message)])
        )

        tools = self._make_tools()
        tool_map = {fn.__name__: fn for fn in tools}
        gen_config = types.GenerateContentConfig(
            system_instruction=AGENT_SYSTEM_PROMPT,
            tools=tools,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.2,
        )

        try:
            for _ in range(MAX_TOOL_ROUNDS):
                response = call_with_retry(
                    lambda: self.client.models.generate_content(
                        model=config.GEMINI_MODEL,
                        contents=self.history,
                        config=gen_config,
                    )
                )
                if response.candidates and response.candidates[0].content:
                    self.history.append(response.candidates[0].content)
                if not response.function_calls:
                    return (response.text or "", self.last_chunks)

                parts: list[types.Part] = []
                for fc in response.function_calls:
                    try:
                        out = tool_map[fc.name](**(fc.args or {}))
                        payload = {"result": out}
                    except EmptyDatabaseError as err:
                        payload = {"error": str(err)}
                    except Exception as err:
                        payload = {"error": f"Tool execution failed: {err}"}
                    parts.append(types.Part.from_function_response(name=fc.name, response=payload))
                self.history.append(types.Content(role="user", parts=parts))

            # Tool cap reached: ask for final synthesis without further tool calls
            final_resp = call_with_retry(
                lambda: self.client.models.generate_content(
                    model=config.GEMINI_MODEL,
                    contents=self.history,
                    config=types.GenerateContentConfig(
                        system_instruction=AGENT_SYSTEM_PROMPT,
                        temperature=0.2,
                    ),
                )
            )
            if final_resp.candidates and final_resp.candidates[0].content:
                self.history.append(final_resp.candidates[0].content)
            return (final_resp.text or "", self.last_chunks)
        except Exception:
            del self.history[history_checkpoint:]
            raise
