"""Neuroevolution (Feedforward Neural Network + Genetic Algorithm) using NumPy."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple
import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clipped = np.clip(x, -15.0, 15.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


class NeuralNetwork:
    def __init__(self, input_size: int = 12, hidden_size: int = 16, output_size: int = 3, rng: np.random.Generator | None = None):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.rng = rng or np.random.default_rng()

        self.w1 = self.rng.uniform(-1.0, 1.0, size=(hidden_size, input_size))
        self.b1 = self.rng.uniform(-1.0, 1.0, size=(hidden_size,))
        self.w2 = self.rng.uniform(-1.0, 1.0, size=(output_size, hidden_size))
        self.b2 = self.rng.uniform(-1.0, 1.0, size=(output_size,))

        self.last_inputs = np.zeros(input_size, dtype=np.float64)
        self.last_hidden = np.zeros(hidden_size, dtype=np.float64)
        self.last_outputs = np.zeros(output_size, dtype=np.float64)

    def predict(self, inputs: list[float] | np.ndarray) -> Tuple[bool, bool, bool]:
        x = np.asarray(inputs, dtype=np.float64)
        self.last_inputs = x
        self.last_hidden = np.tanh(self.w1 @ x + self.b1)
        self.last_outputs = _sigmoid(self.w2 @ self.last_hidden + self.b2)
        return (
            bool(self.last_outputs[0] > 0.5),
            bool(self.last_outputs[1] > 0.5),
            bool(self.last_outputs[2] > 0.5),
        )

    def clone(self) -> NeuralNetwork:
        copy = NeuralNetwork(self.input_size, self.hidden_size, self.output_size, self.rng)
        copy.w1 = self.w1.copy()
        copy.b1 = self.b1.copy()
        copy.w2 = self.w2.copy()
        copy.b2 = self.b2.copy()
        return copy

    @classmethod
    def crossover(cls, a: NeuralNetwork, b: NeuralNetwork) -> NeuralNetwork:
        child = cls(a.input_size, a.hidden_size, a.output_size, a.rng)
        rng = a.rng
        for attr in ("w1", "b1", "w2", "b2"):
            arr_a = getattr(a, attr)
            arr_b = getattr(b, attr)
            mask = rng.random(arr_a.shape) < 0.5
            setattr(child, attr, np.where(mask, arr_a, arr_b))
        return child

    def mutate(self, rate: float = 0.12, strength: float = 0.4) -> None:
        for attr in ("w1", "b1", "w2", "b2"):
            arr = getattr(self, attr)
            mut_mask = self.rng.random(arr.shape) < rate
            reset_mask = mut_mask & (self.rng.random(arr.shape) < 0.1)
            noise_mask = mut_mask & ~reset_mask

            arr[reset_mask] = self.rng.uniform(-1.0, 1.0, size=int(np.sum(reset_mask)))
            noise = self.rng.normal(0.0, strength, size=int(np.sum(noise_mask)))
            arr[noise_mask] = np.clip(arr[noise_mask] + noise, -3.0, 3.0)

    def save(self, path: str | Path) -> None:
        np.savez(path, w1=self.w1, b1=self.b1, w2=self.w2, b2=self.b2)

    @classmethod
    def load(cls, path: str | Path) -> NeuralNetwork:
        data = np.load(path)
        w1 = data["w1"]
        b1 = data["b1"]
        w2 = data["w2"]
        b2 = data["b2"]
        net = cls(w1.shape[1], w1.shape[0], w2.shape[0])
        net.w1, net.b1, net.w2, net.b2 = w1, b1, w2, b2
        return net


class Population:
    def __init__(self, size: int = 50, elitism: int = 4, seed: int | None = None):
        self.size = size
        self.elitism = elitism
        self.rng = np.random.default_rng(seed)
        self.generation = 1
        self.genomes: List[NeuralNetwork] = [NeuralNetwork(12, 16, 3, self.rng) for _ in range(size)]
        self.best_ever_fitness = 0.0
        self.best_ever_genome: NeuralNetwork | None = None

    def _tournament_select(self, scored: List[Tuple[NeuralNetwork, float]], k: int = 4) -> NeuralNetwork:
        indices = self.rng.choice(len(scored), size=min(k, len(scored)), replace=False)
        best_idx = max(indices, key=lambda idx: scored[idx][1])
        return scored[best_idx][0]

    def evolve(self, fitnesses: List[float]) -> Tuple[float, NeuralNetwork]:
        scored = sorted(zip(self.genomes, fitnesses), key=lambda pair: pair[1], reverse=True)
        top_genome, top_fit = scored[0]

        if top_fit > self.best_ever_fitness:
            self.best_ever_fitness = top_fit
            self.best_ever_genome = top_genome.clone()

        next_gen: List[NeuralNetwork] = []
        for i in range(min(self.elitism, len(scored))):
            next_gen.append(scored[i][0].clone())

        # Keep one fresh random explorer to avoid local optima
        if len(next_gen) < self.size:
            next_gen.append(NeuralNetwork(12, 16, 3, self.rng))

        while len(next_gen) < self.size:
            parent_a = self._tournament_select(scored)
            parent_b = self._tournament_select(scored)
            child = NeuralNetwork.crossover(parent_a, parent_b)
            child.mutate(rate=0.14, strength=0.45)
            next_gen.append(child)

        self.genomes = next_gen
        self.generation += 1
        return top_fit, top_genome
