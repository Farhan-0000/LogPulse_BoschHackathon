"""Seed attributed raw log slices into data/raw_slices/ and verify SQLite WAL indexing."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import settings
from src.ingest.parser import ParserAgent
from src.ingest.scenarios import materialize_all_scenarios
from src.ingest.store import LogPulseStore


def main() -> None:
    parser = ParserAgent()
    store = LogPulseStore(settings.sqlite_path)
    scenarios = materialize_all_scenarios(parser)
    total_events = 0
    for sid, scen in scenarios.items():
        store.index_scenario_events(sid, scen.events)
        total_events += len(scen.events)
        print(
            f"  [Scenario] {sid:<24} | windows={scen.meta.total_windows:02d} | "
            f"events={len(scen.events):4d} | source={scen.meta.dataset_source}"
        )
    print(f"[LogPulse Seed] Indexed {total_events} total structured log events into {settings.sqlite_path}")


if __name__ == "__main__":
    main()
