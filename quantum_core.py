"""
Quantum simulation environment for ML-Assisted VQE.
Transverse Field Ising Model (TFIM) on 1D chain with RealAmplitudes ansatz.

Uses manual optimization loops for full trajectory control.
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit.library import RealAmplitudes
from qiskit.primitives import StatevectorEstimator
from scipy.sparse.linalg import eigsh


def get_ising_hamiltonian(n_qubits: int, j: float = 1.0, h_field: float = 1.0) -> SparsePauliOp:
    """
    Build 1D TFIM: H = -J sum_i Z_i Z_{i+1}  -  h sum_i X_i
    Qiskit Pauli strings are right-to-left (qubit 0 is rightmost).
    """
    terms = []
    for i in range(n_qubits - 1):
        label = ["I"] * n_qubits
        label[n_qubits - 1 - i] = "Z"
        label[n_qubits - 1 - (i + 1)] = "Z"
        terms.append(("".join(label), -j))

    for i in range(n_qubits):
        label = ["I"] * n_qubits
        label[n_qubits - 1 - i] = "X"
        terms.append(("".join(label), -h_field))

    return SparsePauliOp.from_list(terms).simplify()


def get_ansatz(n_qubits: int, reps: int = 2) -> RealAmplitudes:
    """RealAmplitudes ansatz: R_y rotations + CX entanglement layers."""
    return RealAmplitudes(num_qubits=n_qubits, reps=reps)


def evaluate_energy(ansatz, hamiltonian, params: np.ndarray, shots: int = 0) -> float:
    """Compute <psi(params)|H|psi(params)> via StatevectorEstimator."""
    estimator = StatevectorEstimator()
    pub = (ansatz, hamiltonian, params)
    result = estimator.run([pub]).result()
    return float(result[0].data.evs)


def finite_diff_gradient(ansatz, hamiltonian, params: np.ndarray, epsilon: float = 0.01) -> np.ndarray:
    """Central-difference gradient: dE/d(theta_i) ~ [E(theta+eps) - E(theta-eps)] / (2*eps)."""
    grad = np.zeros(len(params))
    for i in range(len(params)):
        shift_plus = params.copy()
        shift_minus = params.copy()
        shift_plus[i] += epsilon
        shift_minus[i] -= epsilon
        e_plus = evaluate_energy(ansatz, hamiltonian, shift_plus)
        e_minus = evaluate_energy(ansatz, hamiltonian, shift_minus)
        grad[i] = (e_plus - e_minus) / (2 * epsilon)
    return grad


def parameter_shift_gradient(ansatz, hamiltonian, params: np.ndarray) -> np.ndarray:
    """Exact parameter-shift gradient for R_y gates: shift = pi/2."""
    grad = np.zeros(len(params))
    for i in range(len(params)):
        shift_plus = params.copy()
        shift_minus = params.copy()
        shift_plus[i] += np.pi / 2
        shift_minus[i] -= np.pi / 2
        e_plus = evaluate_energy(ansatz, hamiltonian, shift_plus)
        e_minus = evaluate_energy(ansatz, hamiltonian, shift_minus)
        grad[i] = (e_plus - e_minus) / 2.0
    return grad


def spsa_gradient(ansatz, hamiltonian, params: np.ndarray, epsilon: float = 0.1) -> np.ndarray:
    """SPSA gradient estimate using a single random perturbation vector."""
    delta = np.random.choice([-1, 1], size=len(params))
    e_plus = evaluate_energy(ansatz, hamiltonian, params + epsilon * delta)
    e_minus = evaluate_energy(ansatz, hamiltonian, params - epsilon * delta)
    return (e_plus - e_minus) / (2 * epsilon * delta)


def run_optimizer_trajectory(
    n_qubits: int = 4,
    h_field: float = 1.0,
    n_steps: int = 60,
    optimizer_name: str = "SPSA",
    learning_rate: float = 0.05,
    seed: int = None,
    reps: int = 2,
) -> List[Dict]:
    """
    Run a manual VQE optimization loop recording every step.

    Returns list of step dicts:
        {"step": int, "params": ndarray, "gradient": ndarray, "energy": float}
    """
    if seed is not None:
        np.random.seed(seed)

    hamiltonian = get_ising_hamiltonian(n_qubits, j=1.0, h_field=h_field)
    ansatz = get_ansatz(n_qubits, reps=reps)
    n_params = ansatz.num_parameters
    params = np.random.uniform(-np.pi, np.pi, n_params)

    grad_fn = {
        "SPSA": lambda p: spsa_gradient(ansatz, hamiltonian, p),
        "ADAM": lambda p: finite_diff_gradient(ansatz, hamiltonian, p),
        "PARAM_SHIFT": lambda p: parameter_shift_gradient(ansatz, hamiltonian, p),
    }.get(optimizer_name, lambda p: spsa_gradient(ansatz, hamiltonian, p))

    # Adam state
    m = np.zeros(n_params)
    v = np.zeros(n_params)
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

    trajectory = []
    for step in range(n_steps):
        energy = evaluate_energy(ansatz, hamiltonian, params)
        grad = grad_fn(params)

        trajectory.append({
            "step": step,
            "params": params.copy(),
            "gradient": grad.copy(),
            "energy": energy,
        })

        if optimizer_name == "ADAM":
            m = beta1 * m + (1 - beta1) * grad
            v = beta2 * v + (1 - beta2) * grad ** 2
            m_hat = m / (1 - beta1 ** (step + 1))
            v_hat = v / (1 - beta2 ** (step + 1))
            params -= learning_rate * m_hat / (np.sqrt(v_hat) + eps_adam)
        else:
            lr = learning_rate / (1 + 0.01 * step)
            params -= lr * grad

    final_energy = evaluate_energy(ansatz, hamiltonian, params)
    trajectory.append({
        "step": n_steps,
        "params": params.copy(),
        "gradient": np.zeros(n_params),
        "energy": final_energy,
    })
    return trajectory


def exact_ground_state_energy(n_qubits: int, h_field: float) -> float:
    """Exact ground state energy via sparse diagonalization (small n)."""
    H = get_ising_hamiltonian(n_qubits, j=1.0, h_field=h_field)
    H_mat = H.to_matrix(sparse=True)
    evals, _ = eigsh(H_mat, k=1, which="SA")
    return float(evals[0])


def generate_training_data(
    n_trajectories: int = 200,
    n_qubits: int = 4,
    h_field: float = 1.0,
    n_steps: int = 60,
    optimizer_name: str = "SPSA",
) -> List[List[Dict]]:
    """Phase A: Generate training trajectories from classical optimizers."""
    all_trajectories = []
    for i in range(n_trajectories):
        traj = run_optimizer_trajectory(
            n_qubits=n_qubits,
            h_field=h_field,
            n_steps=n_steps,
            optimizer_name=optimizer_name,
            seed=i * 42,
        )
        all_trajectories.append(traj)
    return all_trajectories


def get_circuit_drawing(n_qubits: int = 4, reps: int = 2, output: str = "text") -> str:
    """Return circuit diagram as a string (for dashboard display)."""
    ansatz = get_ansatz(n_qubits, reps=reps)
    return ansatz.decompose().draw(output=output)
