"""Deterministic byte-level BPE with document-local merges."""

import csv
import hashlib
import heapq
import io
import json
from array import array
from collections import defaultdict
from itertools import islice
from pathlib import Path
from zipfile import ZipFile


class ByteBPE:
    BOS, EOS, PAD = 256, 257, 258
    BASE_SIZE = 259

    def __init__(self, merges=()):
        self.merges = [tuple(pair) for pair in merges]
        self.ranks = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for token, (left, right) in enumerate(self.merges, self.BASE_SIZE):
            if (left, right) in self.ranks:
                raise ValueError("Duplicate BPE merge")
            self.ranks[left, right] = token
            self.vocab[token] = self.vocab[left] + self.vocab[right]

    @property
    def vocab_size(self):
        return self.BASE_SIZE + len(self.merges)

    @classmethod
    def train(cls, documents, vocab_size, min_frequency=2):
        if vocab_size < cls.BASE_SIZE or min_frequency < 1:
            raise ValueError("Invalid target vocabulary or minimum frequency")
        tokens, previous, following = array('I'), array('i'), array('i')
        positions = defaultdict(set)
        for document in documents:
            raw = document.encode('utf-8')
            start = len(tokens)
            for offset, token in enumerate(raw):
                index = start + offset
                tokens.append(token)
                previous.append(index - 1 if offset else -1)
                following.append(index + 1 if offset + 1 < len(raw) else -1)
                if offset:
                    positions[raw[offset - 1], token].add(index - 1)

        # The heap orders by descending frequency, then ascending pair of IDs.
        def build_heap():
            entries = [(-len(indices), pair) for pair, indices in positions.items()
                       if len(indices) >= min_frequency]
            heapq.heapify(entries)
            return entries

        heap = build_heap()
        merges = []
        while heap and cls.BASE_SIZE + len(merges) < vocab_size:
            negative_count, pair = heapq.heappop(heap)
            if len(positions.get(pair, ())) != -negative_count:
                continue
            occurrences = sorted(positions[pair])
            merged = cls.BASE_SIZE + len(merges)
            merges.append(pair)
            changed = set()
            for left in occurrences:
                if left not in positions.get(pair, ()):
                    continue  # A previous merge consumed this overlapping occurrence.
                right = following[left]
                before, after = previous[left], following[right]
                for index in (before, left, right):
                    if index != -1 and following[index] != -1:
                        old = tokens[index], tokens[following[index]]
                        positions[old].remove(index)
                        if not positions[old]:
                            del positions[old]
                        changed.add(old)
                tokens[left], following[left] = merged, after
                if after != -1:
                    previous[after] = left
                for index in (before, left):
                    if index != -1 and following[index] != -1:
                        new = tokens[index], tokens[following[index]]
                        positions[new].add(index)
                        changed.add(new)
            for candidate in changed:
                count = len(positions.get(candidate, ()))
                if count >= min_frequency:
                    heapq.heappush(heap, (-count, candidate))
            if len(heap) > 4 * len(positions) + 1024:
                heap = build_heap()
        return cls(merges)

    def encode(self, text, *, bos=False, eos=False):
        tokens = list(text.encode('utf-8'))
        count = len(tokens)
        following = list(range(1, count + 1))
        previous = list(range(-1, count - 1))
        heap = []

        def offer(left):
            if left >= 0 and following[left] < count:
                right = following[left]
                rank = self.ranks.get((tokens[left], tokens[right]))
                if rank is not None:
                    heapq.heappush(heap, (rank, left, right))

        for index in range(count - 1):
            offer(index)
        while heap:
            rank, left, right = heapq.heappop(heap)
            if following[left] != right or self.ranks.get((tokens[left], tokens[right])) != rank:
                continue
            after = following[right]
            tokens[left], following[left], following[right] = rank, after, count
            if after < count:
                previous[after] = left
            offer(previous[left])
            offer(left)

        ids = [self.BOS] if bos else []
        index = 0
        while index < count:
            ids.append(tokens[index])
            index = following[index]
        if eos:
            ids.append(self.EOS)
        return ids

    def decode(self, ids):
        specials = {self.BOS, self.EOS, self.PAD}
        raw = b''.join(self.vocab[token] for token in ids if token not in specials)
        return raw.decode('utf-8', errors='replace')

    def _serialize(self):
        vocab = {str(token): raw.hex() for token, raw in self.vocab.items()}
        vocab.update({str(self.BOS): '<BOS>', str(self.EOS): '<EOS>', str(self.PAD): '<PAD>'})
        return json.dumps({'version': 1, 'merges': self.merges, 'vocab': vocab}, sort_keys=True)

    @property
    def fingerprint(self):
        return hashlib.sha256(self._serialize().encode('ascii')).hexdigest()

    def save(self, path):
        Path(path).write_text(self._serialize(), encoding='utf-8')

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding='utf-8'))
        tokenizer = cls(payload['merges'])
        if payload != json.loads(tokenizer._serialize()):
            raise ValueError("Inconsistent or unsupported tokenizer file")
        return tokenizer


def _tinystories_csv_documents(stream, limit):
    reader = csv.DictReader(stream)
    if 'text' not in (reader.fieldnames or ()):
        raise ValueError('TinyStories CSV must have a text column')
    documents = (row['text'] for row in reader if row['text'] and row['text'].strip())
    yield from islice(documents, limit)


def _tinystories_file_documents(data_dir, split, limit):
    path = Path(data_dir) / f'{split}.csv'
    with path.open(encoding='utf-8-sig', newline='') as stream:
        yield from _tinystories_csv_documents(stream, limit)


def _tinystories_zip_documents(archive_path, split, limit):
    member = f'{split}.csv'
    with ZipFile(archive_path) as archive:
        if member not in archive.namelist():
            raise ValueError(f'{archive_path} is missing {member}')
        with archive.open(member) as raw, io.TextIOWrapper(raw, encoding='utf-8-sig', newline='') as stream:
            yield from _tinystories_csv_documents(stream, limit)


def tinystories_splits(limit_train, limit_validation, *, archive_path=None, data_dir=None):
    limits = {'train': limit_train, 'validation': limit_validation}
    if data_dir is not None:
        if archive_path is not None:
            raise ValueError('Select either a TinyStories directory or a ZIP archive')
        return {split: _tinystories_file_documents(data_dir, split, limit)
                for split, limit in limits.items()}
    if archive_path is not None:
        return {split: _tinystories_zip_documents(archive_path, split, limit)
                for split, limit in limits.items()}

    from datasets import load_dataset

    splits = load_dataset('roneneldan/TinyStories', streaming=True)
    for split in limits:
        features = splits[split].features if split in splits else None
        if features is None or getattr(features.get('text'), 'dtype', None) != 'string':
            raise ValueError(f"Unexpected TinyStories schema for {split}: {features}")

    def documents(split, limit):
        rows = (row['text'] for row in splits[split] if row['text'].strip())
        return islice(rows, limit)

    return {split: documents(split, limit) for split, limit in limits.items()}


OFFLINE_TRAIN = (
    'Once upon a time, a tiny fox found a red leaf.',
    'The tiny fox ran home with the red leaf.',
    'A little bird saw the fox and sang a song.',
    'Mèo nhỏ ngồi bên cửa sổ.\nTrời mưa nhẹ 🌧️',
)
OFFLINE_VALIDATION = (
    'The little bird found a blue flower near the pond.',
    'Mèo nhỏ nhìn một chú chim bên cửa sổ.',
)
