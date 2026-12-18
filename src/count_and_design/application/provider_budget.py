"""Crash-safe provider slots shared by all application processes/windows."""

import asyncio
from .recognition_queue import _Lease, queue_directory


class ProviderBudget:
    def __init__(self, name, limit):
        self.directory = queue_directory() / "providers" / name
        self.directory.mkdir(parents=True, exist_ok=True)
        self.limit, self.next_slot = limit, 0

    async def acquire(self):
        while True:
            for _ in range(self.limit):
                index = self.next_slot
                self.next_slot = (index + 1) % self.limit
                try:
                    return _Lease(self.directory / f"{index}.lease", create=True)
                except OSError:
                    continue
            await asyncio.sleep(.02)
