"""Learn grounded text predicates from explicit contrastive evidence.

The encoder deliberately starts below the level of a language model.  It uses
stable word and character hashing followed by a small Siamese network trained
only on caller-provided positive and negative pairs.  PyTorch is optional;
when it cannot be imported, the same feature representation and a deterministic
CPU metric update remain available.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence, overload

try:
    import torch
    from torch import nn
    from torch.nn import functional as torch_functional
except (ImportError, OSError):  # PyTorch may be absent or have unusable binaries.
    torch = None
    nn = None
    torch_functional = None


__all__ = [
    "GroundedEncoder",
    "GroundedPredicate",
    "GroundedPredicateEncoder",
    "PredicateProposal",
    "TORCH_AVAILABLE",
]


TORCH_AVAILABLE = torch is not None
_FORMAT = "causal_machine.grounded_encoder"
_FORMAT_VERSION = 1
_WORD_RE = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)
_PREFIX_RE = re.compile(r"^[a-z][a-z0-9_-]*$")
_PREDICATE_STOPWORDS = frozenset(
    {
        "a",
        "after",
        "again",
        "an",
        "and",
        "at",
        "before",
        "currently",
        "during",
        "in",
        "is",
        "later",
        "next",
        "now",
        "of",
        "on",
        "remained",
        "remains",
        "still",
        "subsequently",
        "the",
        "then",
        "to",
        "was",
        "were",
    }
)


def _normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(_WORD_RE.findall(normalized))


def _add_hashed(values: list[float], feature: str, weight: float) -> None:
    digest = hashlib.blake2b(
        feature.encode("utf-8"), digest_size=8, person=b"grnd-enc"
    ).digest()
    index = int.from_bytes(digest[:4], "little") % len(values)
    sign = 1.0 if digest[4] & 1 else -1.0
    values[index] += sign * weight


def _unit(values: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in values))
    if norm <= 1e-12:
        return [0.0 for _ in values]
    return [value / norm for value in values]


def _hashed_features(text: str, dimension: int) -> list[float]:
    normalized = _normalize_text(text)
    tokens = normalized.split()
    word_values = [0.0] * dimension
    char_values = [0.0] * dimension

    if not tokens:
        _add_hashed(word_values, "word:<empty>", 1.0)
    for token in tokens:
        _add_hashed(word_values, f"word:{token}", 1.0)
    for left, right in zip(tokens, tokens[1:]):
        _add_hashed(word_values, f"bigram:{left}\x1f{right}", 0.8)

    bounded = f"^{normalized or '<empty>'}$"
    for size in (3, 4, 5):
        if len(bounded) < size:
            _add_hashed(char_values, f"char:{size}:{bounded}", 1.0)
            continue
        for index in range(len(bounded) - size + 1):
            _add_hashed(
                char_values,
                f"char:{size}:{bounded[index:index + size]}",
                1.0,
            )

    words = _unit(word_values)
    characters = _unit(char_values)
    return _unit(
        [0.68 * word + 0.32 * char for word, char in zip(words, characters)]
    )


def _initial_parameters(
    feature_dim: int,
    hidden_dim: int,
    embedding_dim: int,
    seed: int,
) -> dict[str, list[Any]]:
    generator = random.Random(seed)

    def matrix(rows: int, columns: int) -> list[list[float]]:
        bound = math.sqrt(6.0 / (rows + columns))
        return [
            [generator.uniform(-bound, bound) for _ in range(columns)]
            for _ in range(rows)
        ]

    return {
        "input_weight": matrix(hidden_dim, feature_dim),
        "input_bias": [0.0] * hidden_dim,
        "output_weight": matrix(embedding_dim, hidden_dim),
        "output_bias": [0.0] * embedding_dim,
    }


if nn is not None:

    class _ContrastiveNetwork(nn.Module):
        def __init__(
            self, feature_dim: int, hidden_dim: int, embedding_dim: int
        ) -> None:
            super().__init__()
            self.input_layer = nn.Linear(feature_dim, hidden_dim)
            self.output_layer = nn.Linear(hidden_dim, embedding_dim)

        def forward(self, values: Any) -> Any:
            hidden = torch.tanh(self.input_layer(values))
            projected = self.output_layer(hidden)
            return torch_functional.normalize(projected, p=2, dim=-1, eps=1e-12)


@dataclass(frozen=True)
class GroundedPredicate:
    """A candidate predicate grounded by a cohesive group of observations."""

    name: str
    representative: str
    examples: tuple[str, ...]
    centroid: tuple[float, ...]
    cohesion: float

    @property
    def support(self) -> int:
        return len(self.examples)

    @property
    def members(self) -> tuple[str, ...]:
        """Alias for callers that consume clustering terminology."""

        return self.examples

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "representative": self.representative,
            "examples": list(self.examples),
            "centroid": list(self.centroid),
            "cohesion": self.cohesion,
            "support": self.support,
        }


PredicateProposal = GroundedPredicate


class GroundedEncoder:
    """A deterministic, locally trained perceptual embedding layer.

    ``device="auto"`` selects CUDA when PyTorch reports it available.  Passing
    ``device="cpu"`` gives reproducible CPU training.  An unavailable CUDA
    request falls back to CPU instead of making the perception layer unusable.
    """

    def __init__(
        self,
        feature_dim: int = 256,
        hidden_dim: int = 48,
        embedding_dim: int = 24,
        *,
        seed: int = 0,
        device: str | None = "auto",
        learning_rate: float = 0.02,
        margin: float = 1.0,
    ) -> None:
        for name, value in (
            ("feature_dim", feature_dim),
            ("hidden_dim", hidden_dim),
            ("embedding_dim", embedding_dim),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 2:
                raise ValueError(f"{name} must be an integer of at least 2")
        if not math.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(margin) or not 0.0 < margin <= 2.0:
            raise ValueError("margin must be in (0, 2]")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")

        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim
        self.seed = seed
        self.learning_rate = float(learning_rate)
        self.margin = float(margin)
        self._requested_device = "auto" if device is None else str(device)
        self._device = self._resolve_device(self._requested_device)
        self._feature_scale = [1.0] * feature_dim
        self.training_steps = 0
        self.training_loss: float | None = None

        parameters = _initial_parameters(
            feature_dim, hidden_dim, embedding_dim, seed
        )
        self._model: Any | None = None
        self._fallback_parameters = parameters
        if torch is not None:
            # Linear constructors sample global RNG state; fork_rng restores it.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                self._model = _ContrastiveNetwork(
                    feature_dim, hidden_dim, embedding_dim
                )
            self._set_parameters(parameters)
            self._model.to(self._device)
            self._model.eval()

    @staticmethod
    def _resolve_device(requested: str) -> str:
        normalized = requested.strip().lower()
        if normalized in {"", "none"}:
            normalized = "auto"
        if torch is None:
            return "cpu"
        if normalized == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        try:
            candidate = torch.device(normalized)
        except (RuntimeError, ValueError) as error:
            raise ValueError(f"invalid device {requested!r}") from error
        if candidate.type not in {"cpu", "cuda"}:
            raise ValueError("device must be 'auto', 'cpu', or a CUDA device")
        if candidate.type == "cuda":
            index = candidate.index if candidate.index is not None else 0
            if not torch.cuda.is_available() or index >= torch.cuda.device_count():
                return "cpu"
        return str(candidate)

    @property
    def device(self) -> str:
        return self._device

    @property
    def backend(self) -> str:
        return "torch" if self._model is not None else "python"

    @property
    def uses_gpu(self) -> bool:
        return self._device.startswith("cuda")

    @staticmethod
    def _validated_pairs(
        pairs: Iterable[Sequence[str]], name: str
    ) -> list[tuple[str, str]]:
        result: list[tuple[str, str]] = []
        for index, pair in enumerate(pairs):
            if isinstance(pair, (str, bytes)):
                raise ValueError(f"{name}[{index}] must contain two strings")
            try:
                left, right = pair
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{name}[{index}] must contain exactly two strings"
                ) from error
            if not isinstance(left, str) or not isinstance(right, str):
                raise TypeError(f"{name}[{index}] values must be strings")
            result.append((left, right))
        if not result:
            raise ValueError(f"{name} must contain at least one pair")
        return result

    def _feature_rows(self, texts: Sequence[str]) -> list[list[float]]:
        cache: dict[str, list[float]] = {}
        rows: list[list[float]] = []
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("texts must contain only strings")
            if text not in cache:
                cache[text] = _hashed_features(text, self.feature_dim)
            rows.append(cache[text])
        return rows

    def fit(
        self,
        positive_pairs: Iterable[Sequence[str]],
        negative_pairs: Iterable[Sequence[str]],
        *,
        epochs: int = 80,
        learning_rate: float | None = None,
    ) -> GroundedEncoder:
        """Fit on same-entity/paraphrase pairs and explicitly negative pairs."""

        positives = self._validated_pairs(positive_pairs, "positive_pairs")
        negatives = self._validated_pairs(negative_pairs, "negative_pairs")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("epochs must be a positive integer")
        rate = self.learning_rate if learning_rate is None else float(learning_rate)
        if not math.isfinite(rate) or rate <= 0.0:
            raise ValueError("learning_rate must be finite and positive")

        if self._model is None:
            self._fit_python(positives, negatives, epochs)
        else:
            self._fit_torch(positives, negatives, epochs, rate)
        self.training_steps += epochs
        return self

    def train(
        self,
        positive_pairs: Iterable[Sequence[str]],
        negative_pairs: Iterable[Sequence[str]],
        *,
        epochs: int = 80,
        learning_rate: float | None = None,
    ) -> GroundedEncoder:
        """Alias for :meth:`fit` for training-loop oriented callers."""

        return self.fit(
            positive_pairs,
            negative_pairs,
            epochs=epochs,
            learning_rate=learning_rate,
        )

    learn = train

    def _fit_torch(
        self,
        positives: Sequence[tuple[str, str]],
        negatives: Sequence[tuple[str, str]],
        epochs: int,
        learning_rate: float,
    ) -> None:
        assert torch is not None and self._model is not None
        texts = [text for pair in (*positives, *negatives) for text in pair]
        unique_rows = {
            text: _hashed_features(text, self.feature_dim) for text in dict.fromkeys(texts)
        }

        def pair_tensor(
            pairs: Sequence[tuple[str, str]], side: int
        ) -> Any:
            return torch.tensor(
                [unique_rows[pair[side]] for pair in pairs],
                dtype=torch.float32,
                device=self._device,
            )

        positive_left = pair_tensor(positives, 0)
        positive_right = pair_tensor(positives, 1)
        negative_left = pair_tensor(negatives, 0)
        negative_right = pair_tensor(negatives, 1)
        scales = torch.tensor(
            self._feature_scale, dtype=torch.float32, device=self._device
        )
        optimizer = torch.optim.AdamW(
            self._model.parameters(), lr=learning_rate, weight_decay=1e-4
        )

        self._model.train()
        loss = None
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            positive_distance = torch_functional.pairwise_distance(
                self._model(positive_left * scales),
                self._model(positive_right * scales),
                eps=1e-8,
            )
            negative_distance = torch_functional.pairwise_distance(
                self._model(negative_left * scales),
                self._model(negative_right * scales),
                eps=1e-8,
            )
            positive_loss = positive_distance.square().mean()
            negative_loss = torch.relu(self.margin - negative_distance).square().mean()
            loss = positive_loss + negative_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self._model.parameters(), max_norm=5.0)
            optimizer.step()
        self._model.eval()
        assert loss is not None
        self.training_loss = float(loss.detach().cpu().item())

    def _fit_python(
        self,
        positives: Sequence[tuple[str, str]],
        negatives: Sequence[tuple[str, str]],
        epochs: int,
    ) -> None:
        """Learn a diagonal contrastive metric when PyTorch is unavailable."""

        positive_rows = [
            (_hashed_features(left, self.feature_dim), _hashed_features(right, self.feature_dim))
            for left, right in positives
        ]
        negative_rows = [
            (_hashed_features(left, self.feature_dim), _hashed_features(right, self.feature_dim))
            for left, right in negatives
        ]
        strength = min(24.0, 4.0 + math.log1p(epochs) * 4.0)
        updated: list[float] = []
        for index in range(self.feature_dim):
            positive_alignment = sum(
                left[index] * right[index] for left, right in positive_rows
            ) / len(positive_rows)
            negative_alignment = sum(
                left[index] * right[index] for left, right in negative_rows
            ) / len(negative_rows)
            signal = max(-2.0, min(2.0, strength * (positive_alignment - negative_alignment)))
            updated.append(max(0.05, min(20.0, self._feature_scale[index] * math.exp(signal))))
        mean_scale = sum(updated) / len(updated)
        self._feature_scale = [value / mean_scale for value in updated]
        positive_similarity = sum(
            self._raw_feature_similarity(left, right) for left, right in positives
        ) / len(positives)
        negative_similarity = sum(
            self._raw_feature_similarity(left, right) for left, right in negatives
        ) / len(negatives)
        self.training_loss = max(0.0, 1.0 - positive_similarity) + max(
            0.0, negative_similarity
        )

    def _raw_feature_similarity(self, left: str, right: str) -> float:
        left_values = _hashed_features(left, self.feature_dim)
        right_values = _hashed_features(right, self.feature_dim)
        scaled_left = _unit(
            [value * scale for value, scale in zip(left_values, self._feature_scale)]
        )
        scaled_right = _unit(
            [value * scale for value, scale in zip(right_values, self._feature_scale)]
        )
        return sum(a * b for a, b in zip(scaled_left, scaled_right))

    @overload
    def encode(self, texts: str) -> tuple[float, ...]: ...

    @overload
    def encode(self, texts: Iterable[str]) -> list[tuple[float, ...]]: ...

    def encode(
        self, texts: str | Iterable[str]
    ) -> tuple[float, ...] | list[tuple[float, ...]]:
        """Encode one string or an iterable of strings into unit vectors."""

        single = isinstance(texts, str)
        if single:
            items = [texts]
        else:
            if isinstance(texts, (bytes, bytearray)):
                raise TypeError("texts must be a string or an iterable of strings")
            items = list(texts)
        rows = self._feature_rows(items)
        if not rows:
            return []

        if self._model is not None:
            assert torch is not None
            values = torch.tensor(rows, dtype=torch.float32, device=self._device)
            scales = torch.tensor(
                self._feature_scale, dtype=torch.float32, device=self._device
            )
            self._model.eval()
            with torch.no_grad():
                encoded = self._model(values * scales).detach().cpu().tolist()
            result = [tuple(float(value) for value in row) for row in encoded]
        else:
            result = [self._forward_python(row) for row in rows]
        return result[0] if single else result

    def _forward_python(self, values: Sequence[float]) -> tuple[float, ...]:
        parameters = self._fallback_parameters
        scaled = [
            value * scale for value, scale in zip(values, self._feature_scale)
        ]
        hidden = [
            math.tanh(
                bias + sum(weight * value for weight, value in zip(row, scaled))
            )
            for row, bias in zip(
                parameters["input_weight"], parameters["input_bias"]
            )
        ]
        projected = [
            bias + sum(weight * value for weight, value in zip(row, hidden))
            for row, bias in zip(
                parameters["output_weight"], parameters["output_bias"]
            )
        ]
        return tuple(_unit(projected))

    def similarity(
        self,
        left: str | Sequence[float],
        right: str | Sequence[float],
    ) -> float:
        """Return cosine similarity for two texts or two encoded vectors."""

        left_vector = self.encode(left) if isinstance(left, str) else tuple(left)
        right_vector = self.encode(right) if isinstance(right, str) else tuple(right)
        if len(left_vector) != self.embedding_dim or len(right_vector) != self.embedding_dim:
            raise ValueError(
                f"encoded vectors must have dimension {self.embedding_dim}"
            )
        try:
            left_values = [float(value) for value in left_vector]
            right_values = [float(value) for value in right_vector]
        except (TypeError, ValueError) as error:
            raise TypeError("encoded vectors must contain real numbers") from error
        left_norm = math.sqrt(sum(value * value for value in left_values))
        right_norm = math.sqrt(sum(value * value for value in right_values))
        if left_norm <= 1e-12 or right_norm <= 1e-12:
            return 0.0
        cosine = sum(
            left_value * right_value
            for left_value, right_value in zip(left_values, right_values)
        ) / (left_norm * right_norm)
        return max(-1.0, min(1.0, cosine))

    def cluster(
        self,
        texts: Iterable[str],
        threshold: float = 0.72,
    ) -> list[list[str]]:
        """Group texts by deterministic single-link cosine connectivity."""

        if not math.isfinite(threshold) or not -1.0 <= threshold <= 1.0:
            raise ValueError("threshold must be finite and in [-1, 1]")
        items = list(texts)
        vectors = self.encode(items)
        if not items:
            return []
        assert isinstance(vectors, list)
        parent = list(range(len(items)))

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def union(left: int, right: int) -> None:
            left_root = find(left)
            right_root = find(right)
            if left_root != right_root:
                parent[max(left_root, right_root)] = min(left_root, right_root)

        for left in range(len(items)):
            for right in range(left + 1, len(items)):
                if self.similarity(vectors[left], vectors[right]) >= threshold:
                    union(left, right)

        grouped: dict[int, list[str]] = {}
        for index, text in enumerate(items):
            grouped.setdefault(find(index), []).append(text)
        return [grouped[root] for root in sorted(grouped)]

    def propose_predicates(
        self,
        texts: Iterable[str],
        threshold: float = 0.72,
        min_support: int = 2,
        *,
        prefix: str = "percept",
        min_cluster_size: int | None = None,
    ) -> list[GroundedPredicate]:
        """Turn cohesive clusters into stable, inspectable predicate proposals."""

        if min_cluster_size is not None:
            min_support = min_cluster_size
        if (
            isinstance(min_support, bool)
            or not isinstance(min_support, int)
            or min_support < 1
        ):
            raise ValueError("min_support must be a positive integer")
        if not _PREFIX_RE.fullmatch(prefix):
            raise ValueError("prefix must match [a-z][a-z0-9_-]*")

        proposals: list[GroundedPredicate] = []
        for examples in self.cluster(texts, threshold):
            if len(examples) < min_support:
                continue
            vectors = self.encode(examples)
            assert isinstance(vectors, list)
            centroid_values = _unit(
                [
                    sum(vector[index] for vector in vectors) / len(vectors)
                    for index in range(self.embedding_dim)
                ]
            )
            pair_scores = [
                self.similarity(vectors[left], vectors[right])
                for left in range(len(vectors))
                for right in range(left + 1, len(vectors))
            ]
            cohesion = sum(pair_scores) / len(pair_scores) if pair_scores else 1.0
            mean_scores = [
                sum(self.similarity(vector, other) for other in vectors) / len(vectors)
                for vector in vectors
            ]
            representative_index = max(
                range(len(examples)), key=lambda index: (mean_scores[index], -index)
            )
            digest_material = "\x1f".join(
                sorted(_normalize_text(example) for example in examples)
            )
            digest = hashlib.sha1(digest_material.encode("utf-8")).hexdigest()[:10]
            label = self._predicate_label(examples)
            proposals.append(
                GroundedPredicate(
                    name=f"{prefix}:{label}_{digest}",
                    representative=examples[representative_index],
                    examples=tuple(examples),
                    centroid=tuple(centroid_values),
                    cohesion=cohesion,
                )
            )
        return proposals

    @staticmethod
    def _predicate_label(examples: Sequence[str]) -> str:
        document_counts: dict[str, int] = {}
        total_counts: dict[str, int] = {}
        for example in examples:
            tokens = [
                token
                for token in _normalize_text(example).split()
                if token not in _PREDICATE_STOPWORDS and len(token) > 1
            ]
            for token in tokens:
                total_counts[token] = total_counts.get(token, 0) + 1
            for token in set(tokens):
                document_counts[token] = document_counts.get(token, 0) + 1
        ranked = sorted(
            document_counts,
            key=lambda token: (
                -document_counts[token],
                -total_counts[token],
                token,
            ),
        )
        selected = ranked[:2] or ["state"]
        label = "_".join(selected)
        label = re.sub(r"[^a-z0-9_-]+", "_", label).strip("_")
        return label[:40] or "state"

    def _parameters(self) -> dict[str, list[Any]]:
        if self._model is None:
            return self._fallback_parameters
        return {
            "input_weight": self._model.input_layer.weight.detach().cpu().tolist(),
            "input_bias": self._model.input_layer.bias.detach().cpu().tolist(),
            "output_weight": self._model.output_layer.weight.detach().cpu().tolist(),
            "output_bias": self._model.output_layer.bias.detach().cpu().tolist(),
        }

    def _set_parameters(self, parameters: dict[str, list[Any]]) -> None:
        self._validate_parameters(parameters)
        self._fallback_parameters = parameters
        if self._model is None:
            return
        assert torch is not None
        with torch.no_grad():
            self._model.input_layer.weight.copy_(
                torch.tensor(parameters["input_weight"], dtype=torch.float32)
            )
            self._model.input_layer.bias.copy_(
                torch.tensor(parameters["input_bias"], dtype=torch.float32)
            )
            self._model.output_layer.weight.copy_(
                torch.tensor(parameters["output_weight"], dtype=torch.float32)
            )
            self._model.output_layer.bias.copy_(
                torch.tensor(parameters["output_bias"], dtype=torch.float32)
            )

    def _validate_parameters(self, parameters: dict[str, list[Any]]) -> None:
        expected = {
            "input_weight": (self.hidden_dim, self.feature_dim),
            "input_bias": (self.hidden_dim,),
            "output_weight": (self.embedding_dim, self.hidden_dim),
            "output_bias": (self.embedding_dim,),
        }
        if set(parameters) != set(expected):
            raise ValueError("invalid encoder parameter names")
        for name, shape in expected.items():
            values = parameters[name]
            if len(shape) == 1:
                valid_shape = isinstance(values, list) and len(values) == shape[0]
                flat = values if valid_shape else []
            else:
                valid_shape = (
                    isinstance(values, list)
                    and len(values) == shape[0]
                    and all(
                        isinstance(row, list) and len(row) == shape[1]
                        for row in values
                    )
                )
                flat = [value for row in values for value in row] if valid_shape else []
            if not valid_shape or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                for value in flat
            ):
                raise ValueError(f"invalid shape or value for {name}")

    def save(self, path: str | Path) -> Path:
        """Persist configuration and learned parameters as versioned JSON."""

        destination = Path(path)
        payload = {
            "format": _FORMAT,
            "version": _FORMAT_VERSION,
            "config": {
                "feature_dim": self.feature_dim,
                "hidden_dim": self.hidden_dim,
                "embedding_dim": self.embedding_dim,
                "seed": self.seed,
                "device": self.device,
                "learning_rate": self.learning_rate,
                "margin": self.margin,
            },
            "state": {
                "feature_scale": self._feature_scale,
                "parameters": self._parameters(),
                "training_steps": self.training_steps,
                "training_loss": self.training_loss,
            },
        }
        destination.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        return destination

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        device: str | None = None,
    ) -> GroundedEncoder:
        """Load a saved encoder, optionally overriding its runtime device."""

        source = Path(path)
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
            if payload.get("format") != _FORMAT:
                raise ValueError("not a grounded encoder file")
            if payload.get("version") != _FORMAT_VERSION:
                raise ValueError("unsupported grounded encoder version")
            config = payload["config"]
            state = payload["state"]
            encoder = cls(
                feature_dim=config["feature_dim"],
                hidden_dim=config["hidden_dim"],
                embedding_dim=config["embedding_dim"],
                seed=config["seed"],
                device=config["device"] if device is None else device,
                learning_rate=config["learning_rate"],
                margin=config["margin"],
            )
            encoder._set_parameters(state["parameters"])
            scales = state["feature_scale"]
            if (
                not isinstance(scales, list)
                or len(scales) != encoder.feature_dim
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                    or float(value) <= 0.0
                    for value in scales
                )
            ):
                raise ValueError("invalid feature scale state")
            encoder._feature_scale = [float(value) for value in scales]
            steps = state["training_steps"]
            if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
                raise ValueError("invalid training step state")
            loss = state["training_loss"]
            if loss is not None and (
                isinstance(loss, bool)
                or not isinstance(loss, (int, float))
                or not math.isfinite(float(loss))
            ):
                raise ValueError("invalid training loss state")
            encoder.training_steps = steps
            encoder.training_loss = None if loss is None else float(loss)
            return encoder
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError("invalid grounded encoder file") from error


GroundedPredicateEncoder = GroundedEncoder
