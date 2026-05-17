"""
MarketMind AI Analyst — direct OpenAI / Anthropic tool-calling.
No LangChain agent — uses provider APIs directly.
"""
import json
from typing import List, Tuple
from src.config import (
    LLM_PROVIDER, LLM_MODEL_OPENAI, LLM_MODEL_ANTHROPIC,
    OPENAI_API_KEY, ANTHROPIC_API_KEY, GUARDIAN_SECTIONS
)
from src.database import run_query


def query_database(sql: str) -> str:
    sql = sql.strip()
    if not sql.upper().startswith("SELECT"):
        return "Error: only SELECT queries are permitted."
    try:
        df = run_query(sql)
        if df.empty:
            return "Query returned no results."
        return df.to_string(index=False, max_rows=30)
    except Exception as e:
        return f"SQL error: {e}"


def search_articles(query: str) -> str:
    try:
        from src.vector_store import VectorStore
        vs = VectorStore()
        if vs.count() == 0:
            # Fallback to SQL keyword search if vector store is empty
            df = run_query(
                "SELECT title, section, published_at FROM articles "
                "WHERE body_text LIKE ? OR title LIKE ? "
                "ORDER BY published_at DESC LIMIT 5",
                (f"%{query}%", f"%{query}%")
            )
            if df.empty:
                return f"No articles found matching '{query}'."
            return df.to_string(index=False)
        return vs.search_as_string(query, n_results=5)
    except Exception as e:
        # Always return a string — never raise, or the agent loops
        return f"Search unavailable ({e}). Try query_database with a keyword LIKE search instead."


def get_forecast(section: str) -> str:
    section = section.lower().strip()
    if section not in GUARDIAN_SECTIONS:
        return f"Unknown section '{section}'. Valid: {', '.join(GUARDIAN_SECTIONS)}"
    try:
        from src.forecaster import forecast_section
        result = forecast_section(section)
        if "error" in result:
            return result["error"]
        lines = [f"Forecast for '{section}' — next 7 days:",
                 f"MAPE {result['mape']}%, R² {result['r2']}"]
        for d, c in zip(result["pred_dates"], result["pred_counts"]):
            lines.append(f"  {d}: {c} articles")
        return "\n".join(lines)
    except Exception as e:
        return f"Forecast error: {e}"


TOOL_MAP = {
    "query_database":  query_database,
    "search_articles": search_articles,
    "get_forecast":    get_forecast,
}

TOOLS_SCHEMA = [
    {"type": "function", "function": {
        "name": "query_database",
        "description": "Run a SELECT SQL query. Tables: articles, sentiments, entities, daily_stats.",
        "parameters": {"type": "object", "properties": {
            "sql": {"type": "string"}}, "required": ["sql"]}}},
    {"type": "function", "function": {
        "name": "search_articles",
        "description": "Semantic search over news articles using natural language.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_forecast",
        "description": f"7-day forecast for a section. Valid: {', '.join(GUARDIAN_SECTIONS)}.",
        "parameters": {"type": "object", "properties": {
            "section": {"type": "string"}}, "required": ["section"]}}},
]

SYSTEM_PROMPT = """You are MarketMind AI, a news intelligence analyst.
You have a database of Guardian articles with sentiment (FinBERT), NER (spaCy), and ML forecasts (XGBoost).
Use tools to answer data-driven questions. Be concise and cite specific numbers.
Entity labels: ORG, PERSON, GPE. Sections: business, technology, world, science, politics, environment."""


def _run_openai(question: str, history: list) -> str:
    from openai import OpenAI
    client   = OpenAI(api_key=OPENAI_API_KEY)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history
    messages.append({"role": "user", "content": question})

    for _ in range(6):
        response = client.chat.completions.create(
            model=LLM_MODEL_OPENAI, messages=messages,
            tools=TOOLS_SCHEMA, tool_choice="auto")
        msg = response.choices[0].message

        # No tool calls — final answer
        if not msg.tool_calls:
            return msg.content or "No response."

        # Convert to plain dict — required for reliable re-submission
        messages.append({
            "role":       "assistant",
            "content":    msg.content,
            "tool_calls": [
                {
                    "id":   tc.id,
                    "type": "function",
                    "function": {
                        "name":      tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ],
        })

        # Execute each tool and append results
        for tc in msg.tool_calls:
            fn_name = tc.function.name
            fn_args = json.loads(tc.function.arguments)
            result  = TOOL_MAP.get(fn_name, lambda **k: "Unknown tool.")(**fn_args)
            messages.append({
                "role":         "tool",
                "tool_call_id": tc.id,
                "content":      str(result),
            })

    return "Could not complete the analysis. Try rephrasing your question."


def _run_anthropic(question: str, history: list) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    tools  = [{"name": t["function"]["name"],
               "description": t["function"]["description"],
               "input_schema": t["function"]["parameters"]} for t in TOOLS_SCHEMA]
    messages = list(history) + [{"role": "user", "content": question}]

    for _ in range(5):
        response = client.messages.create(
            model=LLM_MODEL_ANTHROPIC, max_tokens=1024,
            system=SYSTEM_PROMPT, tools=tools, messages=messages)
        if response.stop_reason == "end_turn":
            return next((b.text for b in response.content if hasattr(b, "text")), "No response.")
        messages.append({"role": "assistant", "content": response.content})
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                tool_results.append({"type": "tool_result", "tool_use_id": block.id,
                                     "content": TOOL_MAP[block.name](**block.input)})
        if tool_results:
            messages.append({"role": "user", "content": tool_results})
    return "Max iterations reached."


class MarketMindAgent:
    def ask(self, question: str, history: List[Tuple[str, str]] = None) -> str:
        msg_history = []
        for human, ai in (history or []):
            msg_history += [{"role": "user", "content": human},
                            {"role": "assistant", "content": ai}]
        if LLM_PROVIDER == "anthropic":
            return _run_anthropic(question, msg_history)
        return _run_openai(question, msg_history)


_agent_instance = None

def get_agent() -> MarketMindAgent:
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = MarketMindAgent()
    return _agent_instance
