"""
Flask backend for VQE ML-Optimizer Dashboard.
SSE streaming for real-time optimization progress, CSV export, circuit viz.
"""

import os
import io
import csv
import json
import time
import threading
import numpy as np
from flask import Flask, render_template, request, jsonify, Response, send_file

from quantum_core import (
    get_ising_hamiltonian,
    get_ansatz,
    evaluate_energy,
    spsa_gradient,
    run_optimizer_trajectory,
    exact_ground_state_energy,
    get_circuit_drawing,
)
from ml_engine import (
    LSTMMetaOptimizer,
    generate_phase_a_data,
    load_trajectories,
    train_lstm,
    save_model,
    load_model,
    ml_optimize_trajectory,
    run_benchmark,
    DEVICE,
)

app = Flask(__name__)

state = {
    "model": None,
    "n_params": None,
    "training_loss": [],
    "benchmark_results": None,
    "phase_a_progress": 0,
    "phase_b_progress": 0,
    "is_running": False,
    "current_task": None,
    "live_trajectory": [],
    "logs": [],
}


def log(msg: str):
    state["logs"].append({"time": time.time(), "msg": msg})


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


# ---------------------------------------------------------------------------
# API: System Info
# ---------------------------------------------------------------------------

@app.route("/api/status")
def api_status():
    return jsonify({
        "model_loaded": state["model"] is not None,
        "is_running": state["is_running"],
        "current_task": state["current_task"],
        "device": str(DEVICE),
    })


@app.route("/api/exact_energy")
def api_exact_energy():
    n = int(request.args.get("n_qubits", 4))
    h = float(request.args.get("h_field", 1.0))
    e = exact_ground_state_energy(n, h)
    return jsonify({"exact_energy": e, "n_qubits": n, "h_field": h})


@app.route("/api/circuit")
def api_circuit():
    n = int(request.args.get("n_qubits", 4))
    reps = int(request.args.get("reps", 2))
    drawing = str(get_circuit_drawing(n, reps, output="text"))
    return jsonify({"circuit": drawing})


# ---------------------------------------------------------------------------
# SSE: Server-Sent Events stream
# ---------------------------------------------------------------------------

clients = []


def sse_broadcast(event: str, data: dict):
    msg = f"event: {event}\ndata: {json.dumps(data)}\n\n"
    dead = []
    for q in clients:
        try:
            q.append(msg)
        except Exception:
            dead.append(q)
    for q in dead:
        clients.remove(q)


@app.route("/api/stream")
def sse_stream():
    q = []
    clients.append(q)

    def generate():
        yield "event: connected\ndata: {}\n\n"
        while True:
            while q:
                yield q.pop(0)
            time.sleep(0.1)

    return Response(generate(), mimetype="text/event-stream")


# ---------------------------------------------------------------------------
# Phase A: Generate Training Data
# ---------------------------------------------------------------------------

@app.route("/api/phase_a", methods=["POST"])
def api_phase_a():
    if state["is_running"]:
        return jsonify({"error": "A task is already running"}), 409

    body = request.json or {}
    n_traj = int(body.get("n_trajectories", 50))
    n_qubits = int(body.get("n_qubits", 4))
    h_field = float(body.get("h_field", 1.0))
    n_steps = int(body.get("n_steps", 60))

    def run():
        state["is_running"] = True
        state["current_task"] = "Phase A: Data Generation"
        log(f"Phase A started: {n_traj} trajectories, {n_qubits} qubits, h={h_field}")

        def on_progress(done, total):
            state["phase_a_progress"] = done / total
            sse_broadcast("phase_a", {"done": done, "total": total})

        generate_phase_a_data(
            n_trajectories=n_traj,
            n_qubits=n_qubits,
            h_field=h_field,
            n_steps=n_steps,
            save_path="training_data.json",
            progress_callback=on_progress,
        )
        log("Phase A complete.")
        sse_broadcast("phase_a_done", {"status": "ok"})
        state["is_running"] = False
        state["current_task"] = None

    threading.Thread(target=run, daemon=True).start()
    return jsonify({"status": "started"})


# ---------------------------------------------------------------------------
# Phase B: Train LSTM
# ---------------------------------------------------------------------------

@app.route("/api/phase_b", methods=["POST"])
def api_phase_b():
    if state["is_running"]:
        return jsonify({"error": "A task is already running"}), 409
    if not os.path.exists("training_data.json"):
        return jsonify({"error": "No training data. Run Phase A first."}), 400

    body = request.json or {}
    epochs = int(body.get("epochs", 50))
    batch_size = int(body.get("batch_size", 64))
    lr = float(body.get("lr", 1e-3))

    def run():
        state["is_running"] = True
        state["current_task"] = "Phase B: Training LSTM"
        log("Phase B started: loading trajectories...")

        trajs = load_trajectories("training_data.json")
        n_params = len(trajs[0][0]["params"])
        state["n_params"] = n_params

        def on_progress(epoch, total, loss):
            state["phase_b_progress"] = epoch / total
            state["training_loss"].append(loss)
            sse_broadcast("phase_b", {"epoch": epoch, "total": total, "loss": loss})

        model, loss_hist = train_lstm(
            trajs, n_params, epochs=epochs, batch_size=batch_size, lr=lr,
            progress_callback=on_progress,
        )
        state["model"] = model
        state["training_loss"] = loss_hist
        save_model(model, "lstm_optimizer.pt")

        log("Phase B complete. Model saved.")
        sse_broadcast("phase_b_done", {"status": "ok", "final_loss": loss_hist[-1]})
        state["is_running"] = False
        state["current_task"] = None

    threading.Thread(target=run, daemon=True).start()
    return jsonify({"status": "started"})


# ---------------------------------------------------------------------------
# Phase C: Benchmark
# ---------------------------------------------------------------------------

@app.route("/api/phase_c", methods=["POST"])
def api_phase_c():
    if state["is_running"]:
        return jsonify({"error": "A task is already running"}), 409
    if state["model"] is None:
        if os.path.exists("lstm_optimizer.pt") and state["n_params"]:
            state["model"] = load_model(state["n_params"])
        else:
            return jsonify({"error": "No trained model. Run Phase B first."}), 400

    body = request.json or {}
    n_qubits = int(body.get("n_qubits", 4))
    h_field = float(body.get("h_field", 1.5))
    n_steps = int(body.get("n_steps", 60))
    n_trials = int(body.get("n_trials", 10))

    def run():
        state["is_running"] = True
        state["current_task"] = "Phase C: Benchmark"
        log(f"Phase C started: h={h_field}, {n_trials} trials")

        def on_progress(opt, trial, total):
            sse_broadcast("phase_c", {"optimizer": opt, "trial": trial, "total": total})

        results = run_benchmark(
            state["model"], n_qubits, h_field, n_steps, n_trials,
            progress_callback=on_progress,
        )
        state["benchmark_results"] = results
        log("Phase C complete.")
        sse_broadcast("phase_c_done", {"results": results})
        state["is_running"] = False
        state["current_task"] = None

    threading.Thread(target=run, daemon=True).start()
    return jsonify({"status": "started"})


# ---------------------------------------------------------------------------
# Live single-run optimization (for dashboard real-time view)
# ---------------------------------------------------------------------------

@app.route("/api/run_live", methods=["POST"])
def api_run_live():
    if state["is_running"]:
        return jsonify({"error": "A task is already running"}), 409

    body = request.json or {}
    optimizer_name = body.get("optimizer", "SPSA")
    n_qubits = int(body.get("n_qubits", 4))
    h_field = float(body.get("h_field", 1.0))
    n_steps = int(body.get("n_steps", 60))
    use_ml = body.get("use_ml", False)

    def run():
        state["is_running"] = True
        state["current_task"] = f"Live Run: {optimizer_name}"
        state["live_trajectory"] = []

        hamiltonian = get_ising_hamiltonian(n_qubits, j=1.0, h_field=h_field)
        ansatz = get_ansatz(n_qubits)
        n_params = ansatz.num_parameters
        params = np.random.uniform(-np.pi, np.pi, n_params)
        history_buffer = []

        for step in range(n_steps):
            energy = evaluate_energy(ansatz, hamiltonian, params)
            grad = spsa_gradient(ansatz, hamiltonian, params)

            step_data = {"step": step, "energy": energy}
            state["live_trajectory"].append(step_data)
            sse_broadcast("live_step", step_data)

            if use_ml and state["model"] is not None:
                de = (state["live_trajectory"][-1]["energy"] - state["live_trajectory"][-2]["energy"]) if step > 0 else 0.0
                history_buffer.append(np.concatenate([grad, [de]]).astype(np.float32))
                if len(history_buffer) >= 5:
                    import torch
                    window = np.array(history_buffer[-5:])
                    x = torch.from_numpy(window).unsqueeze(0).to(DEVICE)
                    with torch.no_grad():
                        delta = state["model"](x).cpu().numpy().flatten()
                    params = params + delta
                else:
                    params = params - 0.05 * grad
            else:
                lr = 0.05 / (1 + 0.01 * step)
                params = params - lr * grad

        final_e = evaluate_energy(ansatz, hamiltonian, params)
        state["live_trajectory"].append({"step": n_steps, "energy": final_e})
        sse_broadcast("live_done", {"final_energy": final_e})

        state["is_running"] = False
        state["current_task"] = None

    threading.Thread(target=run, daemon=True).start()
    return jsonify({"status": "started"})


# ---------------------------------------------------------------------------
# Data export
# ---------------------------------------------------------------------------

@app.route("/api/export_csv")
def api_export_csv():
    traj = state.get("live_trajectory", [])
    if not traj:
        return jsonify({"error": "No data to export"}), 400

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=["step", "energy"])
    writer.writeheader()
    for row in traj:
        writer.writerow({"step": row["step"], "energy": row["energy"]})

    mem = io.BytesIO(output.getvalue().encode())
    return send_file(mem, mimetype="text/csv", as_attachment=True, download_name="vqe_optimization_log.csv")


@app.route("/api/export_benchmark_csv")
def api_export_benchmark_csv():
    results = state.get("benchmark_results")
    if not results:
        return jsonify({"error": "No benchmark data"}), 400

    output = io.StringIO()
    writer = csv.writer(output)
    max_len = max(len(r["mean_curve"]) for r in results.values())
    header = ["step"] + list(results.keys())
    writer.writerow(header)
    for i in range(max_len):
        row = [i]
        for opt in results:
            curve = results[opt]["mean_curve"]
            row.append(curve[i] if i < len(curve) else "")
        writer.writerow(row)

    mem = io.BytesIO(output.getvalue().encode())
    return send_file(mem, mimetype="text/csv", as_attachment=True, download_name="benchmark_results.csv")


@app.route("/api/training_loss")
def api_training_loss():
    return jsonify({"loss": state["training_loss"]})


@app.route("/api/benchmark_results")
def api_benchmark_results():
    return jsonify(state.get("benchmark_results") or {})


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if os.path.exists("lstm_optimizer.pt"):
        try:
            ansatz = get_ansatz(4)
            state["n_params"] = ansatz.num_parameters
            state["model"] = load_model(state["n_params"])
            log("Loaded pre-trained LSTM model.")
        except Exception:
            pass
    app.run(debug=True, port=5000, threaded=True)
