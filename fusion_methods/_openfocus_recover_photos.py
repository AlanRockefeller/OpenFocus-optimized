"""Photos for the detail recovery of OpenFocus B, which needs most of them twice.

A photo that has to be decoded and aligned again costs more than all that is worked out from
it, so photos are kept in between while there is memory to spare.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
from threading import Lock

from core.frame_storage import is_mapped_frame

AT_ONCE = 8                 # photos held together
KEPT_AT_ONCE = 24           # the same when they were kept since they were read before
AHEAD = 3, 6                # photos read ahead, at least and at most
HELD_BYTES = 1 << 30
KEPT_BYTES = 8 << 30        # most bytes of photos kept from the first time they are needed for the second


class PhotosTwice:
    """The photos that ``read(index)`` gives, first one after the other and then in groups.

    ``room`` is how many bytes of them may be kept in between, and ``readers`` how many are read at the
    same time, when more may be than in a render.
    """

    def __init__(self, read, count, workers, room=0, readers=None):
        self._read, self._count, self._workers, self._readers = read, count, workers, readers
        self._room, self._lock, self.kept = room, Lock(), {}

    def first(self, index):
        """A photo that is needed again later."""
        held = self._read(index)
        with self._lock:
            if held[0].nbytes <= self._room and not is_mapped_frame(held[0]):
                self._room -= held[0].nbytes
                self.kept[index] = held
        return held

    def again(self, index):
        """A photo that is not needed after this."""
        return self.kept.pop(index, None) or self._read(index)

    def in_turn(self, needed, frame_bytes, cancel, use):
        """``use(index, photo, how many)`` for the photos in ``needed``, for the first time.

        No photo is still being read when this ends, also when ``cancel`` or ``use`` raises.
        """
        ahead = self._readers
        if ahead is None:           # one photo keeps about four processors busy
            fit = min((os.cpu_count() or 1) // 4, HELD_BYTES // max(1, frame_bytes) - 2)
            ahead = min(self._workers, max(AHEAD[0], min(AHEAD[1], fit)))
        with ThreadPoolExecutor(ahead) as pool:
            waiting = deque(pool.submit(self.first, index) for index in needed[:ahead])
            for place, index in enumerate(needed):
                cancel()
                ready = waiting.popleft()
                waiting.extend(pool.submit(self.first, later) for later in needed[place + ahead:place + ahead + 1])
                use(index, ready.result(), place + 1)
                del ready

    def groups(self, first, frame_bytes, told=lambda index: None):
        """Photos from ``first`` to the far end, in groups with one more photo on either side; ``told`` gets the last one read."""
        size = max(1, min(AT_ONCE, HELD_BYTES // max(1, frame_bytes) - 2))
        held, stop, count = {}, first, self._count
        with ThreadPoolExecutor(self._readers or min(4, self._workers)) as pool:
            while stop < count:
                start, stop = stop, min(stop + size, count)
                while stop < min(start + KEPT_AT_ONCE, count) and (stop + 1 in self.kept or stop + 1 == count):
                    stop += 1
                wanted = range(max(0, start - 1), min(count, stop + 1))
                held = {index: held[index] for index in wanted if index in held}
                missing = [index for index in wanted if index not in held]
                for index, photo in zip(missing, pool.map(self.again, missing)):
                    held[index] = photo
                    told(index)
                yield range(start, stop), held
