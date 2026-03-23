#!/usr/bin/env python3
"""
Web search powered by DashScope (Qwen) or Tavily.
Provider is selected via --provider flag or SEARCH_PROVIDER env var.

Usage:
  python3 web_search.py "query"                          # Quick search (default provider)
  python3 web_search.py --provider tavily "query"        # Use Tavily provider
  python3 web_search.py --deep "query"                   # Deep search (DashScope only)
  python3 web_search.py --agent "query"                  # Multi-round search (DashScope only)
  python3 web_search.py --think "query"                  # Deep thinking + search (DashScope only)
  python3 web_search.py --images "query"                 # Text + image mixed output (DashScope only)
  python3 web_search.py --fresh 7 "query"                # Only last N days (7/30/180/365)
  python3 web_search.py --sites "arxiv.org,github.com" "query"  # Restrict to sites
"""
import sys
import os
import argparse
import re

SEARCH_PROVIDER = os.environ.get("SEARCH_PROVIDER", "dashscope").lower()



def _require_dashscope_key():
    key = os.environ.get("DASHSCOPE_API_KEY")
    if not key:
        print("Error: DASHSCOPE_API_KEY not set.", file=sys.stderr)
        sys.exit(1)
    return key


def _require_tavily_key():
    key = os.environ.get("TAVILY_API_KEY")
    if not key:
        print("Error: TAVILY_API_KEY not set.", file=sys.stderr)
        sys.exit(1)
    return key


BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MODEL_DEFAULT = "qwen3.5-plus"
MODEL_IMAGES = "qwen-plus-latest"


def convert_html_images_to_markdown(text):
    """Convert HTML <img> tags to Markdown ![](url) format."""
    pattern = r'<img\s+src="([^"]+)"\s+alt="([^"]*)"[^>]*>'
    replacement = r'![\2](\1)'
    text = re.sub(pattern, replacement, text)
    text = re.sub(r'<p\s+align="center">\s*', '', text)
    text = re.sub(r'</p>', '', text)
    return text


def tavily_search(query, freshness=None, sites=None, max_results=10):
    """Search using Tavily API and return formatted markdown with citations."""
    from tavily import TavilyClient
    api_key = _require_tavily_key()
    client = TavilyClient(api_key=api_key)

    kwargs = {
        "query": query,
        "max_results": max_results,
        "search_depth": "advanced",
        "topic": "general",
    }

    if sites:
        kwargs["include_domains"] = sites

    freshness_map = {7: "week", 30: "month", 180: "month", 365: "year"}
    if freshness and freshness in freshness_map:
        kwargs["time_range"] = freshness_map[freshness]

    response = client.search(**kwargs)

    # Format results as markdown with citations matching existing output contract
    parts = []
    sources = []
    for i, result in enumerate(response.get("results", []), start=1):
        title = result.get("title", "")
        url = result.get("url", "")
        content = result.get("content", "")
        parts.append(f"**[{i}] {title}**\n{content}\n")
        sources.append(f"[{i}] {title}: {url}")

    body = "\n".join(parts)
    source_list = "\n".join(sources)
    return f"{body}\n---\n**Sources:**\n{source_list}"


def search(query, strategy="turbo", freshness=None, sites=None,
           think=False, images=False):
    from openai import OpenAI
    api_key = _require_dashscope_key()
    client = OpenAI(api_key=api_key, base_url=BASE_URL)

    model = MODEL_IMAGES if images else MODEL_DEFAULT
    extra_body = {}

    if images and not strategy == "turbo":
        extra_body["enable_text_image_mixed"] = True
        extra_body["enable_search"] = True
        extra_body["search_options"] = {
            "search_strategy": strategy,
            "forced_search": True,
            "enable_source": True,
            "enable_citation": True,
            "enable_search_extension": True,
        }
    elif images:
        extra_body["enable_text_image_mixed"] = True
        extra_body["enable_search"] = True
        extra_body["search_options"] = {
            "forced_search": True,
            "enable_source": True,
            "enable_citation": True,
            "enable_search_extension": True,
        }
        if freshness:
            extra_body["search_options"]["freshness"] = freshness
        if sites:
            extra_body["search_options"]["assigned_site_list"] = sites
    else:
        search_options = {
            "search_strategy": strategy,
            "forced_search": True,
            "enable_source": True,
            "enable_citation": True,
            "enable_search_extension": True,
        }
        if freshness and strategy == "turbo":
            search_options["freshness"] = freshness
        if sites and strategy == "turbo":
            search_options["assigned_site_list"] = sites
        extra_body["enable_search"] = True
        extra_body["search_options"] = search_options

    if think:
        extra_body["enable_thinking"] = True

    messages = [{"role": "user", "content": query}]

    if think:
        completion = client.chat.completions.create(
            model=model, messages=messages,
            extra_body=extra_body, stream=True,
            stream_options={"include_usage": True},
        )
        reasoning, answer = [], []
        for chunk in completion:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if hasattr(delta, "reasoning_content") and delta.reasoning_content:
                reasoning.append(delta.reasoning_content)
            elif delta.content:
                answer.append(delta.content)
        result = "".join(answer)
        if reasoning:
            result = "<thinking>\n" + "".join(reasoning) + "\n</thinking>\n\n" + result
        return result
    else:
        completion = client.chat.completions.create(
            model=model, messages=messages, extra_body=extra_body,
        )
        return completion.choices[0].message.content


def main():
    p = argparse.ArgumentParser(description="Web search via DashScope Qwen or Tavily")
    p.add_argument("query", nargs="+")
    p.add_argument("--provider", type=str, default=None,
                   choices=["dashscope", "tavily"],
                   help="Search provider (default: SEARCH_PROVIDER env or dashscope)")
    p.add_argument("--deep", action="store_true",
                   help="Max strategy — thorough (DashScope only)")
    p.add_argument("--agent", action="store_true",
                   help="Agent strategy — multi-round (DashScope only)")
    p.add_argument("--think", action="store_true",
                   help="Deep thinking before answer (DashScope only)")
    p.add_argument("--images", action="store_true",
                   help="Include images in response (DashScope only)")
    p.add_argument("--fresh", type=int, choices=[7, 30, 180, 365], default=None)
    p.add_argument("--sites", type=str, default=None)

    args = p.parse_args()
    query = " ".join(args.query)
    provider = args.provider or SEARCH_PROVIDER
    sites = [s.strip() for s in args.sites.split(",") if s.strip()] if args.sites else None

    try:
        if provider == "tavily":
            dashscope_only = []
            if args.deep:
                dashscope_only.append("--deep")
            if args.agent:
                dashscope_only.append("--agent")
            if args.think:
                dashscope_only.append("--think")
            if args.images:
                dashscope_only.append("--images")
            if dashscope_only:
                print(f"Warning: {', '.join(dashscope_only)} ignored "
                      f"(DashScope-only features)", file=sys.stderr)

            result = tavily_search(query, freshness=args.fresh, sites=sites)
        else:
            strategy = "max" if args.deep else "agent" if args.agent else "turbo"
            result = search(query, strategy=strategy, freshness=args.fresh,
                            sites=sites, think=args.think, images=args.images)
            if args.images:
                result = convert_html_images_to_markdown(result)
        print(result)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
