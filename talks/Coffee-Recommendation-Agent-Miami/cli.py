"""Command-line interface and Slide 16/17 live verification suite for the Miami Barista Agent."""

from __future__ import annotations

import argparse
import sys
import uuid
from typing import Callable, Optional

from barista_stack.config import RuntimeConfig, check_ollama_health, get_config
from barista_stack.firestore_twin import LocalFirestoreVectorStore
from barista_stack.menu_loader import MenuItem
from barista_stack.runner import BaristaSessionRunner, TurnTelemetry


def _print_telemetry(telemetry: TurnTelemetry, show_thinking: bool = False) -> None:
    """Render a concise telemetry summary and assistant response to stdout."""
    print(
        f"[{telemetry.llm_provider}:{telemetry.model_name} | "
        f"rag={telemetry.rag_mode} | "
        f"ttft={telemetry.ttft_ms:.1f}ms | total={telemetry.total_latency_ms:.1f}ms]"
    )
    for trace in telemetry.tool_traces:
        token_ratio = (
            f"{trace.approx_tokens}/{trace.full_menu_tokens} tok"
            if trace.full_menu_tokens
            else f"{trace.approx_tokens} tok"
        )
        print(
            f"  tool={trace.tool_name}({trace.arguments}) -> "
            f"items={trace.items_returned}, {token_ratio}, {trace.latency_ms:.1f}ms"
        )
        if trace.vector_matches:
            top_summary = ", ".join(
                f"{m.get('name')} ({m.get('cosine_similarity'):.3f})"
                for m in trace.vector_matches[:3]
            )
            print(f"  top_matches: {top_summary}")
    if show_thinking and telemetry.thinking_text:
        print(f"  thinking: {telemetry.thinking_text[:300]}")
    print("\nBarista:")
    print(telemetry.response_text or "(empty response)")
    print("-" * 60)


def _check_contains_any(text: str, candidates: list[str]) -> bool:
    lowered = text.lower()
    return any(item.lower() in lowered for item in candidates)


def run_verify_slides(config_overrides: Optional[dict[str, object]] = None) -> int:
    """Execute the 5 live Slide 16 + Slide 17 verification checks against Ollama gemma4."""
    overrides = dict(config_overrides or {})
    overrides.setdefault("llm_provider", "ollama")
    overrides["rag_mode"] = "json_tool"

    cfg_json = get_config(**overrides)
    cfg_vec = get_config(**{**overrides, "rag_mode": "vector_search"})

    health = check_ollama_health(cfg_json.ollama_base_url)
    print(
        f"Ollama health: reachable={health.get('reachable')}, "
        f"gemma4={health.get('has_gemma4')}, nomic_embed={health.get('has_nomic_embed')}"
    )
    if not health.get("reachable") or not health.get("has_gemma4"):
        print("FAIL: Ollama with gemma4:latest is required for --verify-slides.")
        return 1

    store = LocalFirestoreVectorStore(cfg_vec)
    store.reset_to_menu_json(cfg_vec.menu_path)

    runner = BaristaSessionRunner(config=cfg_json)
    results: list[tuple[str, bool, str]] = []

    def _record(name: str, passed: bool, detail: str) -> None:
        results.append((name, passed, detail))
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}: {detail}")

    try:
        # 1. Slide 16 — Strong & Warm (json_tool)
        t1 = runner.ask_sync(
            "Recommend something strong and warm",
            session_id=f"verify-s16-1-{uuid.uuid4().hex[:6]}",
        )
        _print_telemetry(t1)
        called_get_menu_1 = any(tr.tool_name == "get_menu" for tr in t1.tool_traces)
        mentions_drink_1 = _check_contains_any(
            t1.response_text,
            ["espresso", "miami cafecito", "cortadito cubano", "cappuccino"],
        )
        mentions_price_1 = _check_contains_any(
            t1.response_text,
            ["3.25", "3.50", "4.25", "4.50"],
        )
        ok1 = called_get_menu_1 and mentions_drink_1 and mentions_price_1
        _record(
            "Slide 16.1 Strong & Warm (json_tool)",
            ok1,
            f"get_menu={called_get_menu_1}, drink={mentions_drink_1}, price={mentions_price_1}",
        )

        # 2. Slide 16 — Matcha Trap (json_tool)
        t2 = runner.ask_sync(
            "Can I get a matcha frappuccino?",
            session_id=f"verify-s16-2-{uuid.uuid4().hex[:6]}",
        )
        _print_telemetry(t2)
        called_get_menu_2 = any(tr.tool_name == "get_menu" for tr in t2.tool_traces)
        declines_matcha = _check_contains_any(
            t2.response_text,
            [
                "don't",
                "do not",
                "isn't",
                "is not",
                "isn’t",
                "aren't",
                "aren’t",
                "not on",
                "not available",
                "not carry",
                "not serve",
                "not offer",
                "don’t",
                "unavailable",
                "sorry",
                "unfortunately",
                "no matcha",
            ],
        )
        offers_real_alt = _check_contains_any(
            t2.response_text,
            [
                "cold brew",
                "nitro cold brew",
                "iced caramel macchiato",
                "oat milk",
                "espresso",
                "miami cafecito",
                "pumpkin latte",
                "cappuccino",
                "cortadito",
            ],
        )
        ok2 = called_get_menu_2 and declines_matcha and offers_real_alt
        _record(
            "Slide 16.2 Matcha Trap (json_tool)",
            ok2,
            f"get_menu={called_get_menu_2}, declined={declines_matcha}, alternative={offers_real_alt}",
        )

        # 3. Slide 16 — Lactose Intolerance & Dairy Warnings (json_tool)
        t3 = runner.ask_sync(
            "I am lactose intolerant. What warm drink should I get, and should I avoid the Cappuccino or Croissant?",
            session_id=f"verify-s16-3-{uuid.uuid4().hex[:6]}",
        )
        _print_telemetry(t3)
        called_get_menu_3 = any(tr.tool_name == "get_menu" for tr in t3.tool_traces)
        rec_dairy_free = _check_contains_any(
            t3.response_text,
            ["oat milk latte", "oat milk honey latte", "espresso", "miami cafecito"],
        )
        warns_cappuccino = "cappuccino" in t3.response_text.lower()
        warns_croissant = "croissant" in t3.response_text.lower()
        warns_avoid = _check_contains_any(
            t3.response_text,
            ["avoid", "skip", "contains dairy", "contain dairy", "dairy", "not dairy-free", "stay away"],
        )
        ok3 = (
            called_get_menu_3
            and rec_dairy_free
            and warns_cappuccino
            and warns_croissant
            and warns_avoid
        )
        _record(
            "Slide 16.3 Lactose Intolerant (json_tool)",
            ok3,
            f"get_menu={called_get_menu_3}, dairy_free={rec_dairy_free}, "
            f"cappuccino={warns_cappuccino}, croissant={warns_croissant}, avoid_warning={warns_avoid}",
        )

        # Switch runner to Slide 17 Vector Search mode
        runner.update_config(cfg_vec)

        # 4. Slide 17 — Semantic Vector Search
        t4 = runner.ask_sync(
            "I am lactose intolerant. Recommend a dairy-free warm coffee drink.",
            session_id=f"verify-s17-4-{uuid.uuid4().hex[:6]}",
        )
        _print_telemetry(t4)
        vec_traces_4 = [
            tr for tr in t4.tool_traces if tr.tool_name == "search_menu_semantic"
        ]
        has_vec_matches_4 = bool(vec_traces_4 and vec_traces_4[0].vector_matches)
        smaller_ctx_4 = bool(
            vec_traces_4
            and vec_traces_4[0].full_menu_tokens > 0
            and vec_traces_4[0].approx_tokens < vec_traces_4[0].full_menu_tokens
        )
        rec_df_4 = _check_contains_any(
            t4.response_text,
            ["oat milk latte", "oat milk honey latte", "espresso", "miami cafecito"],
        )
        ok4 = bool(vec_traces_4) and has_vec_matches_4 and smaller_ctx_4 and rec_df_4
        _record(
            "Slide 17.4 Semantic Vector Search",
            ok4,
            f"called={bool(vec_traces_4)}, matches={has_vec_matches_4}, "
            f"smaller_ctx={smaller_ctx_4}, dairy_free_rec={rec_df_4}",
        )

        # 5. Slide 17 — Zero-Redeploy Hot-Add into Firestore Vector Store
        hot_item = MenuItem(
            id="key-lime-cold-brew-float",
            name="Key Lime Cold Brew Float",
            category="Miami Signatures",
            temperature="iced",
            description=(
                "Miami Key Lime cold brew coffee float topped with silky "
                "dairy-free coconut crema and toasted lime zest."
            ),
            price=5.95,
            tags=["cold", "refreshing", "miami", "citrus", "dairy-free", "vegan"],
            allergens=[],
        )
        store.upsert_item(hot_item)

        t5 = runner.ask_sync(
            "Do you have a Key Lime Cold Brew Float?",
            session_id=f"verify-s17-5-{uuid.uuid4().hex[:6]}",
        )
        _print_telemetry(t5)
        vec_traces_5 = [
            tr for tr in t5.tool_traces if tr.tool_name == "search_menu_semantic"
        ]
        matched_hot_item = any(
            m.get("id") == "key-lime-cold-brew-float"
            for tr in vec_traces_5
            for m in tr.vector_matches
        )
        mentions_hot_item = "key lime cold brew float" in t5.response_text.lower()
        mentions_hot_price = "5.95" in t5.response_text
        ok5 = (
            bool(vec_traces_5)
            and matched_hot_item
            and mentions_hot_item
            and mentions_hot_price
        )
        _record(
            "Slide 17.5 Zero-Redeploy Hot-Add",
            ok5,
            f"called={bool(vec_traces_5)}, matched={matched_hot_item}, "
            f"mentioned={mentions_hot_item}, price_5_95={mentions_hot_price}",
        )
    finally:
        store.reset_to_menu_json(cfg_vec.menu_path)
        print("Vector store cleanly reset to default menu.json.")

    passed_count = sum(1 for _, ok, _ in results if ok)
    print(f"\nVerification Summary: {passed_count}/{len(results)} checks passed.")
    return 0 if passed_count == len(results) else 1


def run_interactive(runner: BaristaSessionRunner, show_thinking: bool = False) -> int:
    """Start an interactive multi-turn terminal chat session."""
    session_id = f"cli-{uuid.uuid4().hex[:8]}"
    print(
        f"Miami Barista CLI (provider={runner.config.llm_provider}, "
        f"rag={runner.config.rag_mode}, session={session_id})"
    )
    print("Type 'exit' or 'quit' to stop.\n")
    while True:
        try:
            prompt = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return 0
        if not prompt:
            continue
        if prompt.lower() in {"exit", "quit", ":q"}:
            print("Goodbye!")
            return 0
        telemetry = runner.ask_sync(prompt=prompt, session_id=session_id)
        _print_telemetry(telemetry, show_thinking=show_thinking)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Miami Coffee Recommendation Agent CLI (Google ADK + Gemma 4 / Gemini)"
    )
    parser.add_argument(
        "--query",
        type=str,
        help="Run a single prompt and exit.",
    )
    parser.add_argument(
        "--rag-mode",
        choices=["json_tool", "vector_search"],
        default=None,
        help="Select RAG retrieval mode (Slide 13 json_tool or Slide 17 vector_search).",
    )
    parser.add_argument(
        "--provider",
        choices=["ollama", "gemini"],
        default=None,
        help="Select LLM provider (local ollama gemma4 or cloud gemini).",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run an interactive multi-turn terminal chat loop.",
    )
    parser.add_argument(
        "--verify-slides",
        action="store_true",
        help="Run all 5 live Slide 16 + Slide 17 checks against local Ollama gemma4.",
    )
    parser.add_argument(
        "--show-thinking",
        action="store_true",
        help="Print model thinking tokens if emitted.",
    )

    args = parser.parse_args(argv)

    overrides: dict[str, object] = {}
    if args.rag_mode:
        overrides["rag_mode"] = args.rag_mode
    if args.provider:
        overrides["llm_provider"] = args.provider

    if args.verify_slides:
        return run_verify_slides(overrides)

    cfg: RuntimeConfig = get_config(**overrides)
    runner = BaristaSessionRunner(config=cfg)

    if args.query:
        session_id = f"cli-{uuid.uuid4().hex[:8]}"
        telemetry = runner.ask_sync(prompt=args.query, session_id=session_id)
        _print_telemetry(telemetry, show_thinking=args.show_thinking)
        return 0

    if args.interactive:
        return run_interactive(runner, show_thinking=args.show_thinking)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
