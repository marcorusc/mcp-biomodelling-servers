"""Deterministic real MCP concurrency checks for Universe preparation."""

import asyncio
from threading import Event
from unittest.mock import patch

import pandas as pd
from neko import inputs

from NeKo.session_manager import session_manager


async def check_lifecycle(client, call):
    ready, release, retired = Event(), Event(), Event()
    other = session_manager.create_session()
    preparing = session_manager.create_session()
    frame = inputs.Universe(pd.DataFrame([{"source": "ID:A", "target": "ID:B", "effect": "+"}]))
    baseline = await call("create_universe", session_id=other, resource_text="source\ttarget\teffect\nID:A\tID:B\t+\n")

    def delayed_loader():
        ready.set()
        assert release.wait(timeout=10)
        return frame

    original_retire = session_manager._retire_session_unlocked

    def retire(session):
        original_retire(session)
        if session.session_id == preparing:
            retired.set()

    deletion = None
    with patch.object(inputs, "huri", side_effect=delayed_loader), patch.object(session_manager, "_retire_session_unlocked", side_effect=retire):
        creation = asyncio.create_task(call("create_universe", session_id=preparing, sources=[{"provider": "huri"}]))
        try:
            assert await asyncio.to_thread(ready.wait, 5)
            # Another session stays responsive while the provider is blocked.
            response = await asyncio.wait_for(client.call_tool("status", {"session_id": other}), timeout=5)
            assert not response.is_error
            inspected = await asyncio.wait_for(call("inspect_universe", session_id=other, universe_id=baseline["universe_id"]), timeout=5)
            assert inspected == baseline
            deletion = asyncio.create_task(client.call_tool("delete_session", {"session_id": preparing}))
            assert await asyncio.to_thread(retired.wait, 5)
            assert session_manager.get_session(preparing) is None
            assert not deletion.done()  # Deletion waits for the admitted creator.
            refused = await client.call_tool("inspect_universe", {"session_id": preparing, "universe_id": baseline["universe_id"]})
            assert refused.is_error
        finally:
            release.set()
            await creation
            if deletion is not None:
                assert not (await deletion).is_error
    assert session_manager.get_session(preparing) is None
    assert (await call("inspect_universe", session_id=other, universe_id=baseline["universe_id"])) == baseline
