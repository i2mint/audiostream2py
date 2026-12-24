"""Slices of an audio buffer by date, with open ends. No sound device is used."""

import threading

import pytest
from stream2py.utility.locked_sorted_deque import RWLockSortedDeque

from audiostream2py import AudioSegment, PaStatusFlags
from audiostream2py.reader import (
    AudioBufferReader,
    OverlapsFutureError,
    OverlapsPastError,
)

FRAMES = 5  # per segment, of one byte and 2 units of time each


def _buffer(first_date, n_segments=4):
    """A reader of ``n_segments`` contiguous segments; the bytes count the frames."""
    span = FRAMES * 2
    items = RWLockSortedDeque(key=lambda segment: segment.start_date, maxlen=10)
    with items.writer_lock() as writer:
        for i in range(n_segments):
            start = first_date + i * span
            waveform = bytes(range(i * FRAMES, (i + 1) * FRAMES))
            writer.append(
                AudioSegment(
                    start, start + span, waveform, FRAMES, PaStatusFlags.paNoError
                )
            )
    return AudioBufferReader(items, source_reader_info={}, stop_event=threading.Event())


@pytest.mark.parametrize("first", [100, 0, -20])
@pytest.mark.parametrize("start", [None, 0, 4, 10, 16, 38])
@pytest.mark.parametrize("stop", [None, 2, 10, 14, 20, 40])
def test_an_open_end_is_that_of_the_buffer(first, start, stop):
    if start is not None and stop is not None and start >= stop:
        pytest.skip("empty")
    of = slice(*(None if t is None else first + t for t in (start, stop)))
    got = _buffer(first)[of]
    begin, end = start or 0, 40 if stop is None else stop
    assert (got.start_date, got.end_date) == (first + begin, first + end)
    assert got.waveform == bytes(range(begin // 2, end // 2))


def test_an_open_slice_of_an_empty_buffer_is_empty():
    assert _buffer(0, n_segments=0)[:].is_empty()


def test_a_date_of_zero_is_checked_as_any_other():
    with pytest.raises(OverlapsPastError):
        _buffer(100)[0:]
    with pytest.raises(OverlapsFutureError):
        _buffer(-100)[:0]


def test_a_date_of_zero_inside_a_segment_trims_it():
    reader = _buffer(-4)
    assert reader[0:].waveform == bytes(range(2, 20))
    assert reader[:0].waveform == bytes(range(2))
