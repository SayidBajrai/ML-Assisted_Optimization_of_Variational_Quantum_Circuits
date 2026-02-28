"""
ML-Assisted Optimizer for VQE: LSTM Meta-Optimizer.

Phase A: Collect trajectories from classical optimizers (quantum_core).
Phase B: Train LSTM on gradient histories to predict parameter updates.
Phase C: Benchmark ML optimizer vs COBYLA / SPSA / SLSQP.
"""

import os
import json
import numpy as np
from typing import List, Dict, Tuple, Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from quantum_core import (
    get_ising_hamiltonian,
    get_ansatz,
    evaluate_energy,
    finite_diff_gradient,
    spsa_gradient,
    run_optimizer_trajectory,
    exact_ground_state_energy,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WINDOW_SIZE = 5


# ---------------------------------------------------------------------------
# LSTM Meta-Optimizer Model
# ---------------------------------------------------------------------------

class LSTMMetaOptimizer(nn.Module):
    """
    LSTM that takes recent gradient + delta-energy history and predicts
    the next parameter update delta_theta.

    Input per timestep: [gradient (n_params) | delta_energy (1)]
    Output: delta_theta (n_params)
    """

    def __init__(self, n_params: int, hidden_size: int = 64, num_layers: int = 2):
        super().__init__()
        self.n_params = n_params
        self.input_size = n_params + 1
        self.lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, n_params),
        )
        self.scale = nn.Parameter(torch.tensor(0.05))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, n_params+1) -> delta_theta: (batch, n_params)"""
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        delta = self.fc(last_hidden)
        return delta * self.scale


# ---------------------------------------------------------------------------
# Dataset: windows from optimization trajectories
# ---------------------------------------------------------------------------

class TrajectoryDataset(Dataset):
    """
    From each trajectory, extract sliding windows of size W.
    Input: W consecutive (gradient, delta_energy) vectors.
    Target: the actual parameter update taken at step W.
    """

    def __init__(self, trajectories: List[List[Dict]], window: int = WINDOW_SIZE):
        self.samples = []
        for traj in trajectories:
            for i in range(window, len(traj) - 1):
                seq_input = []
                for k in range(i - window, i):
                    grad = traj[k]["gradient"]
                    de = traj[k + 1]["energy"] - traj[k]["energy"]
                    seq_input.append(np.concatenate([grad, [de]]))

                actual_update = traj[i + 1]["params"] - traj[i]["params"]
                self.samples.append((
                    np.array(seq_input, dtype=np.float32),
                    np.array(actual_update, dtype=np.float32),
                ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        return torch.from_numpy(x), torch.from_numpy(y)


# ---------------------------------------------------------------------------
# Phase A: Data Generation
# ---------------------------------------------------------------------------

def generate_phase_a_data(
    n_trajectories: int = 200,
    n_qubits: int = 4,
    h_field: float = 1.0,
    n_steps: int = 60,
    save_path: str = "training_data.json",
    progress_callback=None,
) -> List[List[Dict]]:
    """Run classical optimizer trajectories and save to disk."""
    all_trajs = []
    for i in range(n_trajectories):
        traj = run_optimizer_trajectory(
            n_qubits=n_qubits,
            h_field=h_field,
            n_steps=n_steps,
            optimizer_name="SPSA",
            seed=i * 42 + 7,
        )
        serializable = []
        for step in traj:
            serializable.append({
                "step": step["step"],
                "params": step["params"].tolist(),
                "gradient": step["gradient"].tolist(),
                "energy": step["energy"],
            })
        all_trajs.append(serializable)

        if progress_callback:
            progress_callback(i + 1, n_trajectories)

    if save_path:
        with open(save_path, "w") as f:
            json.dump(all_trajs, f)

    return all_trajs


def load_trajectories(path: str) -> List[List[Dict]]:
    """Load saved trajectories and convert lists back to numpy arrays."""
    with open(path) as f:
        raw = json.load(f)
    trajs = []
    for traj in raw:
        converted = []
        for step in traj:
            converted.append({
                "step": step["step"],
                "params": np.array(step["params"]),
                "gradient": np.array(step["gradient"]),
                "energy": step["energy"],
            })
        trajs.append(converted)
    return trajs


# ---------------------------------------------------------------------------
# Phase B: Training
# ---------------------------------------------------------------------------

def train_lstm(
    trajectories: List[List[Dict]],
    n_params: int,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 1e-3,
    progress_callback=None,
) -> Tuple[LSTMMetaOptimizer, List[float]]:
    """Train the LSTM meta-optimizer on collected trajectories."""
    dataset = TrajectoryDataset(trajectories, window=WINDOW_SIZE)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    model = LSTMMetaOptimizer(n_params=n_params).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    loss_history = []
    for epoch in range(epochs):
        epoch_loss = 0.0
        count = 0
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            pred = model(x_batch)
            loss = criterion(pred, y_batch)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item() * x_batch.size(0)
            count += x_batch.size(0)

        avg_loss = epoch_loss / max(count, 1)
        loss_history.append(avg_loss)

        if progress_callback:
            progress_callback(epoch + 1, epochs, avg_loss)

    return model, loss_history


def save_model(model: LSTMMetaOptimizer, path: str = "lstm_optimizer.pt"):
    torch.save(model.state_dict(), path)


def load_model(n_params: int, path: str = "lstm_optimizer.pt") -> LSTMMetaOptimizer:
    model = LSTMMetaOptimizer(n_params=n_params).to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Phase C: ML-Guided Optimization & Benchmark
# ---------------------------------------------------------------------------

def ml_optimize_trajectory(
    model: LSTMMetaOptimizer,
    n_qubits: int = 4,
    h_field: float = 1.0,
    n_steps: int = 60,
    seed: int = None,
    reps: int = 2,
) -> List[Dict]:
    """
    Run VQE with the trained LSTM predicting parameter updates.
    Falls back to SPSA gradient for the initial warm-up window.
    """
    if seed is not None:
        np.random.seed(seed)

    hamiltonian = get_ising_hamiltonian(n_qubits, j=1.0, h_field=h_field)
    ansatz = get_ansatz(n_qubits, reps=reps)
    n_params = ansatz.num_parameters
    params = np.random.uniform(-np.pi, np.pi, n_params)

    trajectory = []
    history_buffer = []

    model.eval()
    with torch.no_grad():
        for step in range(n_steps):
            energy = evaluate_energy(ansatz, hamiltonian, params)
            grad = spsa_gradient(ansatz, hamiltonian, params)

            trajectory.append({
                "step": step,
                "params": params.copy(),
                "gradient": grad.copy(),
                "energy": energy,
            })

            de = (trajectory[-1]["energy"] - trajectory[-2]["energy"]) if step > 0 else 0.0
            history_buffer.append(np.concatenate([grad, [de]]).astype(np.float32))

            if len(history_buffer) >= WINDOW_SIZE:
                window = np.array(history_buffer[-WINDOW_SIZE:])
                x = torch.from_numpy(window).unsqueeze(0).to(DEVICE)
                delta = model(x).cpu().numpy().flatten()
                params = params + delta
            else:
                lr = 0.05 / (1 + 0.01 * step)
                params = params - lr * grad

    final_energy = evaluate_energy(ansatz, hamiltonian, params)
    trajectory.append({
        "step": n_steps,
        "params": params.copy(),
        "gradient": np.zeros(n_params),
        "energy": final_energy,
    })
    return trajectory


def run_benchmark(
    model: LSTMMetaOptimizer,
    n_qubits: int = 4,
    h_field: float = 1.0,
    n_steps: int = 60,
    n_trials: int = 10,
    progress_callback=None,
) -> Dict:
    """
    Phase C tournament: compare ML optimizer vs SPSA / COBYLA-style on a new Hamiltonian.
    Returns dict with convergence curves and statistics per optimizer.
    """
    exact_e = exact_ground_state_energy(n_qubits, h_field)
    results = {}
    optimizers_to_test = ["ML-LSTM", "SPSA", "ADAM"]

    for opt_name in optimizers_to_test:
        trial_curves = []
        final_energies = []

        for trial in range(n_trials):
            if opt_name == "ML-LSTM":
                traj = ml_optimize_trajectory(
                    model, n_qubits, h_field, n_steps, seed=trial * 100
                )
            else:
                traj = run_optimizer_trajectory(
                    n_qubits, h_field, n_steps, opt_name, seed=trial * 100
                )

            energies = [s["energy"] for s in traj]
            trial_curves.append(energies)
            final_energies.append(energies[-1])

            if progress_callback:
                progress_callback(opt_name, trial + 1, n_trials)

        mean_curve = np.mean(trial_curves, axis=0).tolist()
        results[opt_name] = {
            "mean_curve": mean_curve,
            "final_mean": float(np.mean(final_energies)),
            "final_std": float(np.std(final_energies)),
            "exact_energy": exact_e,
            "accuracy": float(1.0 - abs(np.mean(final_energies) - exact_e) / abs(exact_e)),
        }

    return results
