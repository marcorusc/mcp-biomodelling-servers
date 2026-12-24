"""Keep the size of what agents read from each server visible in review.

Agents pay for every tool description and schema in their context. This test
compares the published tool definitions of all four servers with the committed
baseline in ``tool_surface_baseline.json`` and fails when any server grows, so
growth must be accepted explicitly by refreshing the baseline in the same change:

    MPLBACKEND=Agg python -m tests.test_tool_surface_budget --write

Shrinking never fails; refresh the baseline to lock the gain in. Byte counts
allow TOLERANCE of drift, because older Python and pydantic releases write the
same schemas slightly larger (about 1.5% on Python 3.10 with pandas 2).
"""

import asyncio
import json
import sys
from pathlib import Path

from tests.test_cross_server_output_schemas import _list_all_tools

BASELINE = Path(__file__).with_name("tool_surface_baseline.json")
TOLERANCE = 0.025


def _size(value) -> int:
    return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False, sort_keys=True).encode())


def measure() -> dict[str, dict[str, int]]:
    tool_maps = asyncio.run(_list_all_tools())
    report = {}
    for server_name in sorted(tool_maps):
        tools = [tool_maps[server_name][name] for name in sorted(tool_maps[server_name])]
        report[server_name] = {
            "tool_count": len(tools),
            "input_definition_bytes": _size(
                [{"name": t.name, "description": t.description, "parameters": t.input_schema} for t in tools]
            ),
            "output_schema_bytes": _size([t.output_schema for t in tools]),
        }
    return report


def test_tool_surface_does_not_grow_past_baseline() -> None:
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    current = measure()
    assert set(current) == set(baseline)
    grown = [
        f"{server}.{metric}: {baseline[server][metric]} -> {value}"
        for server, metrics in current.items()
        for metric, value in metrics.items()
        if value > baseline[server].get(metric, 0) * (1 if metric == "tool_count" else 1 + TOLERANCE)
    ]
    assert not grown, (
        "Tool surface grew; if intended, refresh tests/tool_surface_baseline.json "
        "with `python -m tests.test_tool_surface_budget --write`:\n" + "\n".join(grown)
    )


if __name__ == "__main__":
    report = measure()
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if "--write" in sys.argv[1:]:
        BASELINE.write_text(text, encoding="utf-8")
    print(text, end="")
