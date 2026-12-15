"""Versioned, consumption-independent random inputs for paired ABM experiments.

A draw is a pure function of protocol/seed/domain/semantic event key/distribution.
The caller owns event identity. This does not make state-dependent eligibility or
execution exogenous. NumPy distribution algorithms must be version-pinned for
bitwise replay. Neither Python hash() nor global random state is used here.
"""
from __future__ import annotations

import hashlib
import json
from numbers import Integral
from pathlib import Path

import numpy as np

PROTOCOLS = ('legacy', 'indexed_v1')


def validate_rng_protocol(protocol, trace):
    if protocol not in PROTOCOLS:
        raise ValueError('rng_protocol must be legacy or indexed_v1')
    if type(trace) is not bool:
        raise ValueError('rng_trace must be Boolean')
    if protocol == 'legacy' and trace:
        raise ValueError('rng_trace requires indexed_v1; legacy has no indexed-input certificate')


def _coordinate(value):
    if isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, str) and value:
        return value
    if isinstance(value, (tuple, list)):
        return [_coordinate(x) for x in value]
    raise ValueError('RNG coordinates must be non-Boolean integers, nonempty strings or nested sequences')


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


class IndexedRandomness:
    """On-demand indexed draws; trace memory is opt-in, receipts are O(domains).

    Domain hashes certify draw records in observed call order. Compare whole
    hashes only for domains whose event set AND invocation order are shared;
    compare keyed intersections of traces for conditional domains.
    """
    protocol = 'indexed_v1'

    def __init__(self, seed, *, trace=False):
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError('Indexed RNG seed must be a nonnegative integer')
        if type(trace) is not bool:
            raise ValueError('trace must be Boolean')
        self.seed, self.trace = int(seed), trace
        self.records = []
        self._hashes, self._counts = {}, {}

    def draw(self, domain, key, distribution, *args, **kwargs):
        """Draw once at an address; repeated calls return the same value.

        Distribution parameters do not enter the address: their values are
        recorded separately. Equal addresses are only comparable as equal
        inputs if effective distribution parameters agree.
        """
        if not isinstance(domain, str) or not domain:
            raise ValueError('RNG domain must be a nonempty string')
        if distribution not in ('normal', 'random', 'integers', 'poisson', 'geometric', 'lognormal', 'binomial'):
            raise ValueError('Unsupported indexed distribution')
        coordinates = _coordinate(key)
        address = _json([self.protocol, self.seed, domain, coordinates, distribution])
        digest = hashlib.sha256(address.encode()).digest()
        entropy = np.frombuffer(digest, dtype='<u4').tolist()
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))
        value = getattr(rng, distribution)(*args, **kwargs)
        row = {'domain': domain, 'key': coordinates, 'distribution': distribution,
               'args': list(args), 'kwargs': kwargs, 'value': np.asarray(value).tolist()}
        encoded = (_json(row)+'\n').encode()
        self._hashes.setdefault(domain, hashlib.sha256()).update(encoded)
        self._counts[domain] = self._counts.get(domain, 0)+1
        if self.trace:
            self.records.append(row)
        return value

    def ordered(self, items, domain, key, *, identity):
        """IID priorities per stable ID: common-event relative order survives subsets."""
        keyed = [(_json(_coordinate(identity(item))), item) for item in items]
        if len({k for k, _ in keyed}) != len(keyed):
            raise ValueError(f'Duplicate event identity in {domain}')
        ranked = []
        for name, item in sorted(keyed, key=lambda pair: pair[0]):
            priority = self.draw(domain, (*key, identity(item)), 'random')
            ranked.append((priority, name, item))
        return [item for _, _, item in sorted(ranked, key=lambda row: row[:2])]

    def receipt(self):
        return {'protocol': self.protocol, 'seed': self.seed,
                'address': ('SHA256(canonical JSON [protocol,seed,domain,key,distribution]); '
                            'little-endian u32 SeedSequence'),
                'bit_generator': 'PCG64', 'numpy_version': np.__version__,
                'domain_hash_definition': 'SHA256 newline-delimited canonical draw records, observed invocation order',
                'domains': {k: {'draws': self._counts[k], 'sha256': self._hashes[k].hexdigest()}
                            for k in sorted(self._counts)}}

    def publish(self, root, metadata):
        """Persist a unique receipt and optional full trace; never overwrite a run."""
        root = Path(root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        index = 0
        while True:
            path = root/f'rng_receipt_{index}.json'
            trace_path = root/f'rng_trace_{index}.jsonl'
            if not path.exists() and not trace_path.exists():
                break
            index += 1
        receipt = self.receipt() | metadata | {'receipt_path': str(path), 'trace_path': None, 'trace_sha256': None}
        if self.trace:
            raw = ''.join(_json(row)+'\n' for row in self.records).encode()
            with trace_path.open('xb') as handle:
                handle.write(raw)
            receipt.update(trace_path=str(trace_path), trace_sha256=hashlib.sha256(raw).hexdigest())
        with path.open('x') as handle:
            handle.write(json.dumps(receipt, indent=2, allow_nan=False)+'\n')
        return receipt
