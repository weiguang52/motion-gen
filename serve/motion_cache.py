"""Bounded resident response cache for explicitly stateless backends only."""
from collections import OrderedDict
import hashlib
import json
import threading


class MotionResponseCache:
    def __init__(self, max_entries=64, max_bytes=256*1024*1024):
        if max_entries < 0 or max_bytes < 0:
            raise ValueError('Cache limits must be nonnegative')
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.entries = OrderedDict()
        self.size_bytes = 0
        self.lock = threading.Lock()

    @staticmethod
    def key(backend, request):
        # Preserve text exactly: lowercasing or whitespace folding changes encoding.
        data = dict(request)
        for name in ('use_cache', 'session_id', 'reset_session'):
            data.pop(name, None)
        raw = json.dumps([backend, data], sort_keys=True, ensure_ascii=False,
                         separators=(',', ':'), allow_nan=False)
        return hashlib.sha256(raw.encode()).hexdigest()

    def sample(self, backend, request, producer, enabled=False):
        if not enabled:
            return producer(request), 'BYPASS'
        key = self.key(backend, request)
        # Serialize misses: avoid duplicate expensive generation for concurrent hits.
        with self.lock:
            if key in self.entries:
                payload = self.entries.pop(key)
                self.entries[key] = payload
                return payload, 'HIT'
            payload = producer(request)
            if not isinstance(payload, bytes):
                raise TypeError('Motion cache accepts immutable NPY bytes only')
            if not self.max_entries or len(payload) > self.max_bytes:
                return payload, 'SKIP_CAPACITY'
            while self.entries and (len(self.entries) >= self.max_entries or
                                    self.size_bytes + len(payload) > self.max_bytes):
                _, old = self.entries.popitem(last=False)
                self.size_bytes -= len(old)
            self.entries[key] = payload
            self.size_bytes += len(payload)
            return payload, 'MISS'
