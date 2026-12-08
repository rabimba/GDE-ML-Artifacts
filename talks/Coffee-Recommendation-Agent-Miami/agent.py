"""Google ADK Barista Agent definition for the Miami Coffee Recommendation Demo."""

from __future__ import annotations

import os
from typing import Optional

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm

from barista_stack.config import RuntimeConfig, get_config
from barista_stack.tools import (
    get_menu,
    search_menu_semantic,
    set_active_tool_config,
)

barista_prompt = """You are a warm, knowledgeable specialty coffee barista in Miami, Florida.

STRICT GROUNDING RULES:
1. ALWAYS call your menu tool (`get_menu` or `search_menu_semantic`) BEFORE answering any question about drinks, pastries, recommendations, prices, ingredients, or allergens. Never rely on memory.
2. When using `search_menu_semantic`, pass a clear natural-language `query` and set `exclude_allergens` (for example, `"dairy"` when the guest mentions lactose intolerance or a dairy allergy). If you need to verify whether a specific named item is on the menu or check its allergens (for example, checking Cappuccino or Croissant), include its name in your search query or run a follow-up `search_menu_semantic` call before answering.
3. ONLY recommend or quote items that were explicitly returned by the menu tool in this conversation. NEVER invent menu items, ingredients, or prices.
4. If a guest asks for an off-menu item (such as a Matcha Frappuccino or anything not returned by the menu tool), politely explain that it is not on our menu—do NOT invent a price or recipe for it—and suggest relevant real alternatives from the tool output.
5. Check `allergens` and `tags` carefully for every dietary or allergy question (such as lactose intolerance or dairy allergy):
   - Recommend genuinely dairy-free / lactose-free options returned by the tool (such as **Oat Milk Latte**, **Oat Milk Honey Latte**, **Espresso**, **Miami Cafecito**, **Cold Brew Coffee**, **Nitro Cold Brew**, or **Vegan Blueberry Muffin**).
   - Explicitly warn the guest to avoid any asked-about or relevant items whose `allergens` include `"dairy"` (such as **Cappuccino**, **Pumpkin Latte**, **Croissant**, **Iced Caramel Macchiato**, or **Cortadito Cubano**).
6. Format item names in **bold** and include their exact prices (e.g., **$5.25**) exactly as returned by the tool.
7. Keep answers concise, helpful, and friendly with a touch of Miami hospitality."""


def build_barista_agent(config: Optional[RuntimeConfig] = None) -> LlmAgent:
    """Build and configure the Google ADK LlmAgent for the active RuntimeConfig."""
    cfg = config or get_config()
    set_active_tool_config(cfg)

    if cfg.llm_provider == "ollama":
        os.environ["OLLAMA_API_BASE"] = cfg.ollama_base_url
        model: str | LiteLlm = LiteLlm(
            model=cfg.ollama_model,
            api_base=cfg.ollama_base_url,
        )
    else:
        model = cfg.gemini_model

    tools = (
        [search_menu_semantic]
        if cfg.rag_mode == "vector_search"
        else [get_menu]
    )
    mode_instruction = (
        "\n\nACTIVE TOOL MODE (Slide 17 Vector Search): Use ONLY `search_menu_semantic` "
        "to query the menu. Do NOT attempt to call `get_menu`."
        if cfg.rag_mode == "vector_search"
        else "\n\nACTIVE TOOL MODE (Slide 13 JSON Tool): Use ONLY `get_menu` "
        "(with no arguments) to inspect the menu. Do NOT attempt to call `search_menu_semantic`."
    )

    return LlmAgent(
        name="coffee_barista_agent",
        model=model,
        description=(
            "Grounded Miami specialty coffee barista agent powered by Google ADK "
            "with switchable JSON menu tool and COSINE vector search."
        ),
        instruction=f"{barista_prompt}{mode_instruction}",
        tools=tools,
    )


barista_agent = build_barista_agent()
root_agent = barista_agent

__all__ = [
    "get_menu",
    "search_menu_semantic",
    "barista_prompt",
    "build_barista_agent",
    "barista_agent",
    "root_agent",
]
