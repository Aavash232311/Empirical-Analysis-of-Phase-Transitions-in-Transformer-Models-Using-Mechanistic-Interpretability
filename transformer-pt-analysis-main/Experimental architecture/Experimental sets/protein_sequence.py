"""Prepare Pfam seed domains for family-held-out next-residue prediction.

Run this file with Python to print split counts and verify a sample batch.
Import prepare_splits and make_loader to use the resulting data in PyTorch.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import pickle
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
PAD, BOS, EOS = range(3)
VOCAB = ("<PAD>", "<BOS>", "<EOS>", *AMINO_ACIDS)
RESIDUE_IDS = {aa: index for index, aa in enumerate(VOCAB) if index >= 3}
INVALID_RESIDUES = bytes(aa for aa in range(256) if chr(aa) not in AMINO_ACIDS)
SPLITS = ("train", "validation", "test")
DEFAULT_SOURCE = Path(__file__).parent / "Dataset" / "Pfam-A.seed"
DEFAULT_CACHE = Path(__file__).parent / "Dataset" / "Pfam-A.seed.splits.pkl"

# Pipeline for the dataloader and data cleaning in that text file.
@dataclass(frozen=True, slots=True)
class Protein:
    family: str
    identifier: str
    sequence: bytes


def read_stockholm(path, counts):
    """Yield cleaned domains while buffering at most one alignment."""
    family = None
    fragments = {}
    with Path(path).open("rb") as source:
        for line in source:
            line = line.strip()
            if line.startswith(b"#=GF AC"):
                family = line.split()[2].decode("ascii")
            elif line == b"//":
                if family is None:
                    raise ValueError("Stockholm alignment has no Pfam accession")
                for identifier, pieces in fragments.items():
                    counts["raw"] += 1
                    sequence = b"".join(pieces).upper().translate(None, b".-")
                    if not sequence or sequence.translate(None, INVALID_RESIDUES) != sequence:
                        counts["invalid_or_empty"] += 1
                        continue
                    yield Protein(family, identifier.decode("ascii"), sequence)
                family = None
                fragments.clear()
            elif line and not line.startswith(b"#"):
                identifier, aligned = line.split()
                fragments.setdefault(identifier, []).append(aligned)
    if family is not None or fragments:
        raise ValueError("Unterminated Stockholm alignment")


class SharedMotifIndex:
    """Compact Bloom filter for exact shared contiguous 16-residue motifs.

    False positives may drop additional held-out domains. A shared indexed
    motif always matches. This screen does not measure alignment identity.
    """

    motif_length = 16
    bit_count = 1 << 32

    def __init__(self):
        self.bits = np.zeros(self.bit_count // 8, dtype=np.uint8)

    @classmethod
    def probes(cls, sequence):
        if len(sequence) < cls.motif_length:
            return np.empty((4, 0), dtype=np.uint64)
        # Two adjacent eight-byte words represent each 16-residue motif.
        words = np.ndarray(len(sequence) - 7, dtype="<u8", buffer=sequence, strides=(1,))
        hashes = (words[:-8] * np.uint64(0x9E3779B185EBCA87)
                  ^ words[8:] * np.uint64(0xC2B2AE3D27D4EB4F))
        hashes ^= hashes >> 30
        hashes *= np.uint64(0xBF58476D1CE4E5B9)
        hashes ^= hashes >> 27
        hashes *= np.uint64(0x94D049BB133111EB)
        hashes ^= hashes >> 31
        step = (hashes >> 32) | 1
        return (hashes + np.arange(4, dtype=np.uint64)[:, None] * step) & (cls.bit_count - 1)

    def add(self, probes):
        np.bitwise_or.at(self.bits, probes >> 3, (1 << (probes & 7)).astype(np.uint8))

    def overlaps(self, probes):
        masks = (1 << (probes & 7)).astype(np.uint8)
        return bool(((self.bits[probes >> 3] & masks) != 0).all(axis=0).any())


def prepare_splits(path=DEFAULT_SOURCE, seed=0):
    """Assign families 80/10/10, then prioritize train, validation, and test.

    The ratios describe the family assignment before filtering. Families with
    no retained sequences are counted in assignments but absent from datasets.
    """
    counts = Counter()
    # Keep only compact, cleaned records after parsing each alignment.
    by_family = {}
    for protein in read_stockholm(path, counts):
        by_family.setdefault(protein.family, []).append(protein)
    families = sorted(by_family)
    random.Random(seed).shuffle(families)
    train_end = 8 * len(families) // 10
    validation_end = 9 * len(families) // 10
    assignments = (families[:train_end], families[train_end:validation_end],
                   families[validation_end:])
    result = {}
    seen = set()
    previous_splits = SharedMotifIndex()
    for split, assigned in zip(SPLITS, assignments):
        retained = []
        counts[f"{split}_assigned_families"] = len(assigned)
        for family in assigned:
            for protein in by_family.pop(family):
                if protein.sequence in seen:
                    counts[f"{split}_duplicate"] += 1
                    continue
                if split != "train" and previous_splits.overlaps(
                    previous_splits.probes(protein.sequence)
                ):
                    counts[f"{split}_shared_motif"] += 1
                    continue
                seen.add(protein.sequence)
                retained.append(protein)
        result[split] = retained
        # Add only after processing the whole split to preserve within-split diversity.
        if split != "test":
            for protein in retained:
                previous_splits.add(previous_splits.probes(protein.sequence))
    return result, counts


def load_or_prepare_splits(path=DEFAULT_SOURCE, seed=0, cache_path=DEFAULT_CACHE,
                           refresh=False):
    """Load cleaned family splits from cache, rebuilding when source/seed changes."""
    source = Path(path).resolve()
    cache = Path(cache_path)
    stat = source.stat()
    signature = {
        "source": str(source), "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns, "seed": int(seed),
        "format": 1,
    }
    if not refresh and cache.exists():
        try:
            with cache.open("rb") as handle:
                saved = pickle.load(handle)
            if saved.get("signature") == signature:
                print(f"Loaded processed splits from cache: {cache}", flush=True)
                return saved["splits"], Counter(saved["counts"])
        except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ValueError):
            print(f"Cache is unreadable, rebuilding: {cache}", flush=True)

    splits, counts = prepare_splits(source, seed)
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_name(cache.name + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump({"signature": signature, "splits": splits,
                     "counts": dict(counts)}, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
    temporary.replace(cache)
    print(f"Saved processed splits to cache: {cache}", flush=True)
    return splits, counts


def encode(sequence):
    return [BOS, *(RESIDUE_IDS[aa] for aa in sequence.decode("ascii")), EOS]


def decode(tokens):
    return "".join(VOCAB[int(token)] for token in tokens)


class ProteinDataset(Dataset):
    def __init__(self, proteins):
        self.proteins = proteins

    def __len__(self):
        return len(self.proteins)

    def __getitem__(self, index):
        tokens = torch.tensor(encode(self.proteins[index].sequence), dtype=torch.long)
        return tokens[:-1], tokens[1:]


def collate_proteins(samples):
    inputs, targets = zip(*samples)
    x = pad_sequence(inputs, batch_first=True, padding_value=PAD)
    y = pad_sequence(targets, batch_first=True, padding_value=PAD)
    # True denotes real input tokens. The model must also apply a causal mask.
    return x, y, x.ne(PAD)


def make_loader(proteins, batch_size=16, *, shuffle=False, seed=0, num_workers=0):
    return DataLoader(
        ProteinDataset(proteins), batch_size=batch_size, shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed), collate_fn=collate_proteins,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
    )


def masked_metrics(logits, targets):
    """Return mean next-token cross entropy and accuracy over non-PAD targets."""
    valid = targets.ne(PAD)
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), targets.flatten(), ignore_index=PAD,
    )
    accuracy = (logits.argmax(-1).eq(targets) & valid).sum() / valid.sum()
    return loss, accuracy


def verify_and_report(splits, counts, batch_size):
    print("Preprocessing counts:", dict(sorted(counts.items())))
    seen_families, seen_sequences = set(), set()
    for split, proteins in splits.items():
        families = {protein.family for protein in proteins}
        sequences = {protein.sequence for protein in proteins}
        if not proteins:
            raise ValueError(f"{split} is empty after filtering")
        assert seen_families.isdisjoint(families)
        assert seen_sequences.isdisjoint(sequences) and len(sequences) == len(proteins)
        seen_families.update(families)
        seen_sequences.update(sequences)
        lengths = np.fromiter((len(p.sequence) for p in proteins), dtype=np.int64)
        quantiles = np.percentile(lengths, [0, 25, 50, 75, 95, 100])
        print(f"{split}: {len(proteins):,} sequences, {len(families):,} families; "
              f"length min/p25/p50/p75/p95/max: {quantiles.tolist()}")
        x, y, mask = next(iter(make_loader(proteins, batch_size)))
        assert x.shape == y.shape == mask.shape
        assert torch.equal(mask, y.ne(PAD))
        assert torch.equal(x[:, 1:], y[:, :-1].masked_fill(x[:, 1:].eq(PAD), PAD))
        for row, length in enumerate(mask.sum(1).tolist()):
            sequence = proteins[row].sequence.decode("ascii")
            assert decode(x[row, 1:length]) == decode(y[row, :length - 1]) == sequence
            assert x[row, 0] == BOS and y[row, length - 1] == EOS
        sample = proteins[0]
        print(f"  {sample.family} {sample.identifier}: {sample.sequence[:48].decode()}")
        print(f"  x: {x[0, :16].tolist()} ({decode(x[0, :16])})")
        print(f"  y: {y[0, :16].tolist()} ({decode(y[0, :16])})")
        logits = torch.nn.functional.one_hot(y, len(VOCAB)).float()
        loss, accuracy = masked_metrics(logits, y)
        assert torch.isfinite(loss) and accuracy == 1
        print(f"  x/y/mask: {tuple(x.shape)}; example logits: {tuple(logits.shape)}")
    print("Verified zero cross-split family and identical-sequence overlap.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--refresh-cache", action="store_true")
    args = parser.parse_args()
    print(f"Source: {args.source} | split seed: {args.seed}", flush=True)
    splits, counts = load_or_prepare_splits(args.source, args.seed, args.cache,
                                            args.refresh_cache)
    verify_and_report(splits, counts, args.batch_size)
