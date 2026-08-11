"""Dependency-free tensor primitives for Silver."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True, slots=True)
class Tensor:
    data: tuple[float, ...]
    shape: tuple[int, ...]

    @classmethod
    def vector(cls, values: Iterable[float]) -> "Tensor":
        data = tuple(float(value) for value in values)
        return cls(data, (len(data),))

    @classmethod
    def matrix(cls, rows: Iterable[Iterable[float]]) -> "Tensor":
        matrix = [tuple(float(value) for value in row) for row in rows]
        if not matrix:
            return cls((), (0, 0))
        width = len(matrix[0])
        if any(len(row) != width for row in matrix):
            raise ValueError("matrix rows must have equal width")
        return cls(
            tuple(value for row in matrix for value in row), (len(matrix), width)
        )

    def row(self, index: int) -> tuple[float, ...]:
        if len(self.shape) != 2:
            raise ValueError("row requires a matrix")
        width = self.shape[1]
        start = index * width
        return self.data[start : start + width]


def matmul(left: Tensor, right: Tensor) -> Tensor:
    if len(left.shape) != 2 or len(right.shape) != 2:
        raise ValueError("matmul requires matrices")
    rows, shared = left.shape
    right_rows, cols = right.shape
    if shared != right_rows:
        raise ValueError("matmul shape mismatch")
    output = []
    for row in range(rows):
        left_row = left.row(row)
        for col in range(cols):
            total = 0.0
            for index in range(shared):
                total += left_row[index] * right.data[index * cols + col]
            output.append(total)
    return Tensor(tuple(output), (rows, cols))


def relu(tensor: Tensor) -> Tensor:
    return Tensor(tuple(max(0.0, value) for value in tensor.data), tensor.shape)


def softmax(values: Iterable[float]) -> tuple[float, ...]:
    items = tuple(float(value) for value in values)
    if not items:
        return ()
    pivot = max(items)
    exps = tuple(math.exp(value - pivot) for value in items)
    total = sum(exps)
    return tuple(value / total for value in exps)
