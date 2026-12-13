import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import shortest_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Multi-Beacon Drone Swarm Simulation & Baseline Comparison"
    )
    parser.add_argument("--n-drones", type=int, default=28, help="Number of drones (default: 28)")
    parser.add_argument("--steps", type=int, default=900, help="Total simulation steps (default: 900)")
    parser.add_argument("--radius", type=float, default=28.0, help="Communication radius in meters (default: 28.0)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--compare", action="store_true", help="Run quantitative comparison (Baseline vs Adaptive M_eff)")
    parser.add_argument("--save-gif", type=str, default="", help="Optional path to save animation as GIF")
    parser.add_argument("--out-fig", type=str, default="figures/drone_comparison.png", help="Comparison plot output path")
    parser.add_argument(
        "--mode",
        type=str,
        default="adaptive",
        choices=["adaptive", "baseline"],
        help="Simulation mode for animation: 'adaptive' or 'baseline' (default: adaptive)",
    )

    return parser.parse_args()


def line_intersects_rect(p1, p2, rect):
    xmin, ymin, xmax, ymax = rect
    if max(p1[0], p2[0]) < xmin or min(p1[0], p2[0]) > xmax:
        return False
    if max(p1[1], p2[1]) < ymin or min(p1[1], p2[1]) > ymax:
        return False

    ts = np.linspace(0.0, 1.0, 14)
    pts = p1[None, :] * (1.0 - ts[:, None]) + p2[None, :] * ts[:, None]
    inside = (pts[:, 0] >= xmin) & (pts[:, 0] <= xmax) & (pts[:, 1] >= ymin) & (pts[:, 1] <= ymax)
    return bool(np.any(inside))


def compute_los_adjacency(pos, radius, obstacles):
    n = len(pos)
    dist_mat = cdist(pos, pos)
    adj = (dist_mat < radius) & (dist_mat > 0)

    for i in range(n):
        for j in range(i + 1, n):
            if adj[i, j]:
                for rect in obstacles:
                    if line_intersects_rect(pos[i], pos[j], rect):
                        adj[i, j] = False
                        adj[j, i] = False
                        break
    return adj, dist_mat


class MultiBeaconDroneSim:
    def __init__(self, mode="adaptive", n_drones=28, radius=28.0, seed=42):
        """
        mode:
          - 'adaptive' : M_eff）
          - 'baseline' : M_eff = 1.0）
        """
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.n = n_drones
        self.radius = radius
        self.area = 100.0
        self.dt = 0.25

        self.base_pos = np.array([12.0, 12.0])
        self.base_radius = 8.5
        self.obstacles = [
            (32.0, 28.0, 46.0, 72.0),  
            (58.0, 15.0, 72.0, 52.0),  
        ]

        self.beacons = [
            {"id": 0, "start": 60,  "pos": np.array([84.0, 82.0]), "label": "Beacon A (North-East)"},
            {"id": 1, "start": 180, "pos": np.array([85.0, 22.0]), "label": "Beacon B (South-East)"},
        ]

        angles = self.rng.uniform(0, 2 * np.pi, self.n)
        radii = self.rng.uniform(1.0, 7.0, self.n)
        self.pos = self.base_pos + np.column_stack([np.cos(angles), np.sin(angles)]) * radii[:, None]
        self.vel = np.zeros((self.n, 2))
        self.battery = self.rng.uniform(0.75, 1.0, self.n)
        self.returning = np.zeros(self.n, dtype=bool)
        self.m_eff = np.ones(self.n)
        self.step_count = 0

        self.hist_link_ratio = []     
        self.hist_avg_bat = []       
        self.hist_ferry_returns = [] 
        self.total_returns = 0

    def step(self):
        self.step_count += 1

        all_pos = np.vstack([self.base_pos[None, :], self.pos])
        all_adj, all_dist = compute_los_adjacency(all_pos, self.radius, self.obstacles)
        adj = all_adj[1:, 1:]
        dist_mat = all_dist[1:, 1:]
        base_connected = all_adj[0, 1:]
        k_conn = np.sum(adj, axis=1).astype(float)

        neighbor_k_sum = adj @ k_conn + k_conn
        k_local_avg = neighbor_k_sum / (k_conn + 1.0)
        rel_degree = np.where(k_local_avg > 0, k_conn / k_local_avg, 0.0)

        active_beacons = [b for b in self.beacons if self.step_count >= b["start"]]
        n_active_b = len(active_beacons)
        s_matrix = np.zeros((self.n, len(self.beacons)))

        for b in active_beacons:
            m = b["id"]
            b_pos = b["pos"]
            d_b = np.linalg.norm(self.pos - b_pos, axis=1)
            s_val = np.exp(-(d_b ** 2) / (2.0 * 24.0 ** 2))
            for i in range(self.n):
                for rect in self.obstacles:
                    if line_intersects_rect(self.pos[i], b_pos, rect):
                        s_val[i] *= 0.20
            s_matrix[:, m] = s_val

        s_max = np.max(s_matrix, axis=1) if n_active_b > 0 else np.zeros(self.n)
        best_beacon_idx = np.argmax(s_matrix, axis=1) if n_active_b > 0 else np.zeros(self.n, dtype=int)

        d_base = np.linalg.norm(self.pos - self.base_pos, axis=1)
        in_base = d_base < self.base_radius

        drain = 0.00055 + 0.00025 * (k_conn / 5.0) + 0.00065 * s_max
        self.battery = np.where(
            in_base,
            np.minimum(1.0, self.battery + 0.018),
            np.maximum(0.05, self.battery - drain),
        )

        prev_returning = self.returning.copy()
        self.returning = np.where(self.battery < 0.28, True, self.returning)
        self.returning = np.where(self.battery > 0.95, False, self.returning)
        self.total_returns += int(np.sum(prev_returning & (~self.returning)))

        if self.mode == "adaptive":
            role_factor = np.where(self.returning, 0.25, 0.3 + 0.7 * (self.battery ** 1.5))
            self.m_eff = (1.0 + 4.5 * rel_degree + 48.0 * (s_max ** 2)) * role_factor
        else:
            self.m_eff = np.ones(self.n)

        forces = np.zeros((self.n, 2))

        for i in range(self.n):
            diff = self.pos[i] - self.pos
            d = dist_mat[i]
            mask = (d > 0) & (d < self.radius * 0.90)
            if np.any(mask):
                repel = diff[mask] / (d[mask][:, None] ** 2 + 1.0)
                forces[i] += np.sum(repel, axis=0) * 26.0

            if not self.returning[i]:
                angle_bias = -0.25 + 1.05 * (i / max(1, self.n - 1))  # -0.25 rad ~ +0.80 rad
                base_dir = np.array([np.cos(angle_bias), np.sin(angle_bias)])
                explore_dir = base_dir + self.rng.normal(0, 0.40, 2)
                forces[i] += explore_dir * (self.battery[i] ** 1.2) * 2.1

          if n_active_b > 0:
            for i in range(self.n):
                if not self.returning[i] and s_max[i] > 0.03:
                    target_b = self.beacons[best_beacon_idx[i]]["pos"]
                    to_b = target_b - self.pos[i]
                    d_b = np.linalg.norm(to_b) + 1e-5
                    forces[i] += (to_b / d_b) * (s_max[i] * 9.5)

        target_dist = self.radius * 0.78
        for i in range(self.n):
            neighbors = np.where(adj[i])[0]
            if len(neighbors) > 0:
                diff = self.pos[neighbors] - self.pos[i]
                d = dist_mat[i, neighbors]
                stretch = np.maximum(0.0, d - target_dist)
                spring = (diff / d[:, None]) * stretch[:, None] * 0.08
                forces[i] += np.sum(spring, axis=0)

        to_base = self.base_pos - self.pos
        d_base_col = np.linalg.norm(to_base, axis=1, keepdims=True) + 1e-5
        home_weight = np.where(self.returning, 6.2, 0.06)
        forces += (to_base / d_base_col) * home_weight[:, None]

        for i in range(self.n):
            margin = 4.0
            if self.pos[i, 0] < margin:
                forces[i, 0] += (margin - self.pos[i, 0]) * 2.5
            if self.pos[i, 0] > self.area - margin:
                forces[i, 0] -= (self.pos[i, 0] - (self.area - margin)) * 2.5
            if self.pos[i, 1] < margin:
                forces[i, 1] += (margin - self.pos[i, 1]) * 2.5
            if self.pos[i, 1] > self.area - margin:
                forces[i, 1] -= (self.pos[i, 1] - (self.area - margin)) * 2.5

            for xmin, ymin, xmax, ymax in self.obstacles:
                cx = np.clip(self.pos[i, 0], xmin, xmax)
                cy = np.clip(self.pos[i, 1], ymin, ymax)
                dx = self.pos[i, 0] - cx
                dy = self.pos[i, 1] - cy
                dist_obs = np.hypot(dx, dy)
                if dist_obs < 3.5:
                    push = np.array([dx, dy]) / (dist_obs + 1e-4)
                    forces[i] += push * (3.5 - dist_obs) * 5.5

        self.vel = 0.72 * self.vel + (forces / self.m_eff[:, None]) * self.dt
        speed = np.linalg.norm(self.vel, axis=1, keepdims=True)
        max_speed = 3.2
        self.vel = np.where(speed > max_speed, self.vel * (max_speed / speed), self.vel)
        self.pos = np.clip(self.pos + self.vel * self.dt, 1.5, self.area - 1.5)

        rescue_paths = {}
        if n_active_b > 0:
            dist_matrix, predecessors = shortest_path(
                csgraph=all_adj.astype(float), directed=False, indices=0, return_predecessors=True
            )
            for b in active_beacons:
                m = b["id"]
                receivers = np.where(s_matrix[:, m] > 0.25)[0]
                best_rec = None
                best_hops = np.inf
                for r in receivers:
                    hops = dist_matrix[r + 1]
                    if np.isfinite(hops) and hops < best_hops:
                        best_hops = hops
                        best_rec = r
                if best_rec is not None:
                    path = []
                    curr = best_rec + 1
                    while curr != 0 and curr != -9999:
                        path.append(curr - 1)
                        curr = predecessors[curr]
                    rescue_paths[m] = path

        link_ratio = (len(rescue_paths) / n_active_b * 100.0) if n_active_b > 0 else 0.0
        self.hist_link_ratio.append(link_ratio)
        self.hist_avg_bat.append(float(np.mean(self.battery) * 100.0))
        self.hist_ferry_returns.append(self.total_returns)
        return adj, base_connected, active_beacons, rescue_paths


def run_comparison_experiment(args):
    """Adaptive M_eff VS M_eff = 1.0ト"""
    print(f"Running Quantitative Comparison ({args.steps} steps, seed={args.seed})...")
    sim_base = MultiBeaconDroneSim(mode="baseline", n_drones=args.n_drones, radius=args.radius, seed=args.seed)
    sim_adap = MultiBeaconDroneSim(mode="adaptive", n_drones=args.n_drones, radius=args.radius, seed=args.seed)
    for _ in range(args.steps):
        sim_base.step()
        sim_adap.step()

    eval_start = 60
    mean_link_base = np.mean(sim_base.hist_link_ratio[eval_start:])
    mean_link_adap = np.mean(sim_adap.hist_link_ratio[eval_start:])

    def smooth(arr, w=25):
        return np.convolve(arr, np.ones(w) / w, mode="same")

    print("\n=== Quantitative Comparison Results (Post-Beacon Activation t >= 60) ===")
    print(f"1. Baseline (Fixed M_eff = 1.0)    : Avg Multi-Beacon Link Coverage = {mean_link_base:.1f}% | Ferry Cycles = {sim_base.total_returns}")
    print(f"2. Proposed (Adaptive M_eff)       : Avg Multi-Beacon Link Coverage = {mean_link_adap:.1f}% | Ferry Cycles = {sim_adap.total_returns}")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    steps_x = np.arange(1, args.steps + 1)

    ax = axes[0, 0]
    ax.set_title("Multi-Beacon Rescue Link Coverage (%) [Higher = Better]", fontsize=11, fontweight="bold")
    ax.plot(steps_x, smooth(sim_base.hist_link_ratio), color="royalblue", lw=2.0, alpha=0.85,
            label=f"Baseline (M=1.0) [Mean: {mean_link_base:.1f}%]")
    ax.plot(steps_x, smooth(sim_adap.hist_link_ratio), color="crimson", lw=2.5,
            label=f"Proposed Adaptive M_eff [Mean: {mean_link_adap:.1f}%]")
    ax.axvline(60, color="gray", linestyle="--", lw=1.1, label="Beacon A (t=60) / Beacon B (t=180)")
    ax.axvline(180, color="gray", linestyle="--", lw=1.1)
    ax.set_ylim(-5, 108)
    ax.set_ylabel("Active Beacons Linked (%)")
    ax.set_xlabel("Simulation Step")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.set_title("Cumulative Data-Ferry Recharge Cycles [Higher = Better]", fontsize=11, fontweight="bold")
    ax.plot(steps_x, sim_base.hist_ferry_returns, color="royalblue", lw=2.0, linestyle="--",
            label=f"Baseline (M=1.0) [Total: {sim_base.total_returns}]")
    ax.plot(steps_x, sim_adap.hist_ferry_returns, color="darkorange", lw=2.5,
            label=f"Proposed Adaptive M_eff [Total: {sim_adap.total_returns}]")
    ax.set_ylabel("Completed Ferry Cycles")
    ax.set_xlabel("Simulation Step")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)

    for idx, (sim_obj, title_str) in enumerate([
        (sim_base, f"Baseline (M=1.0) Final Topology at t={args.steps}"),
        (sim_adap, f"Proposed (Adaptive M_eff) Final Topology at t={args.steps}"),
    ]):
        ax_m = axes[1, idx]
        ax_m.set_title(title_str, fontsize=11, fontweight="bold")
        ax_m.set_xlim(0, 100)
        ax_m.set_ylim(0, 100)
        ax_m.set_aspect("equal")
        ax_m.grid(True, alpha=0.25)

        ax_m.add_patch(patches.Circle(sim_obj.base_pos, sim_obj.base_radius, color="dodgerblue", alpha=0.18))
        ax_m.scatter(*sim_obj.base_pos, c="dodgerblue", marker="s", s=130, edgecolors="black", zorder=4)
        for xmin, ymin, xmax, ymax in sim_obj.obstacles:
            ax_m.add_patch(patches.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, facecolor="dimgray", edgecolor="black", alpha=0.75, zorder=3))

        adj, base_conn, active_b, r_paths = sim_obj.step()
        for b in active_b:
            ax_m.scatter(*b["pos"], c="crimson", marker="*", s=200, edgecolors="black", zorder=5)
            if b["id"] in r_paths:
                pts = np.array([b["pos"]] + [sim_obj.pos[p] for p in r_paths[b["id"]]] + [sim_obj.base_pos])
                ax_m.plot(pts[:, 0], pts[:, 1], color="crimson", lw=2.5, alpha=0.85, zorder=4)

        for i in range(sim_obj.n):
            if base_conn[i]:
                ax_m.plot([sim_obj.base_pos[0], sim_obj.pos[i, 0]], [sim_obj.base_pos[1], sim_obj.pos[i, 1]], color="skyblue", lw=0.9, alpha=0.4)
            for j in range(i + 1, sim_obj.n):
                if adj[i, j]:
                    ax_m.plot([sim_obj.pos[i, 0], sim_obj.pos[j, 0]], [sim_obj.pos[i, 1], sim_obj.pos[j, 1]], color="gray", lw=0.8, alpha=0.3)

        sizes = np.clip(sim_obj.m_eff * 16.0 + 35.0, 35.0, 380.0)
        ax_m.scatter(sim_obj.pos[:, 0], sim_obj.pos[:, 1], c=sim_obj.battery * 100.0, cmap="RdYlGn", vmin=10, vmax=100, s=sizes, edgecolors="black", zorder=6)

    plt.tight_layout()
    out_path = Path(args.out_fig)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"Saved comparison figure to: {out_path}")
    plt.show()


def run_animation(args):
    """GIF"""
    sim = MultiBeaconDroneSim(mode=args.mode, n_drones=args.n_drones, radius=args.radius, seed=args.seed)
    fig, (ax_map, ax_stat) = plt.subplots(1, 2, figsize=(14, 6.5), gridspec_kw={"width_ratios": [1.35, 1.0]})
    plt.subplots_adjust(wspace=0.25)

    def update(frame):
        adj, base_conn, active_b, rescue_paths = sim.step()
        ax_map.clear()
        ax_map.set_xlim(0, 100)
        ax_map.set_ylim(0, 100)
        ax_map.set_aspect("equal")
        ax_map.grid(True, alpha=0.25)
        linked_cnt = len(rescue_paths)
        total_b = len(active_b)
        status_str = f"LINKED: {linked_cnt}/{total_b} BEACONS" if total_b > 0 else "AREA EXPLORATION"
        ax_map.set_title(f"[{args.mode.upper()}] Step {sim.step_count} | {status_str}", fontsize=11, fontweight="bold")


        ax_map.add_patch(patches.Circle(sim.base_pos, sim.base_radius, color="dodgerblue", alpha=0.18))
        ax_map.scatter(*sim.base_pos, c="dodgerblue", marker="s", s=160, edgecolors="black", zorder=4, label="Base Station")
        for xmin, ymin, xmax, ymax in sim.obstacles:
            ax_map.add_patch(patches.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, facecolor="dimgray", edgecolor="black", alpha=0.75, zorder=3))

        for idx, b in enumerate(active_b):
            ax_map.add_patch(patches.Circle(b["pos"], 22.0, color="crimson", alpha=0.07, linestyle="--"))
            pulse = 180 + 60 * np.sin(sim.step_count * 0.25 + idx)
            ax_map.scatter(*b["pos"], c="crimson", marker="*", s=pulse, edgecolors="black", zorder=5,
                           label="Distress Beacons" if idx == 0 else "")
            if b["id"] in rescue_paths:
                pts = np.array([b["pos"]] + [sim.pos[p] for p in rescue_paths[b["id"]]] + [sim.base_pos])
                ax_map.plot(pts[:, 0], pts[:, 1], color="crimson", lw=2.8, alpha=0.85, zorder=4,
                            label="Multi-hop Rescue Link" if idx == 0 else "")

        for i in range(sim.n):
            if base_conn[i]:
                ax_map.plot([sim.base_pos[0], sim.pos[i, 0]], [sim.base_pos[1], sim.pos[i, 1]], color="skyblue", lw=1.0, alpha=0.5, zorder=1)
            for j in range(i + 1, sim.n):
                if adj[i, j]:
                    ax_map.plot([sim.pos[i, 0], sim.pos[j, 0]], [sim.pos[i, 1], sim.pos[j, 1]], color="gray", lw=0.9, alpha=0.35, zorder=1)

        sizes = np.clip(sim.m_eff * 18.0 + 35.0, 35.0, 420.0)
        edge_cols = np.where(sim.returning, "blue", "black")
        lws = np.where(sim.returning, 1.8, 0.9)
        ax_map.scatter(sim.pos[:, 0], sim.pos[:, 1], c=sim.battery * 100.0, cmap="RdYlGn", vmin=10, vmax=100,
                       s=sizes, edgecolors=edge_cols, linewidths=lws, zorder=6)
        ax_map.scatter([], [], c="limegreen", s=260, edgecolors="black", label="Heavy Anchor (High M_eff)")
        ax_map.scatter([], [], c="orange", s=55, edgecolors="blue", linewidths=1.8, label="Light Ferry (Returning)")
        ax_map.legend(loc="upper left", fontsize=8.0, framealpha=0.9)

        ax_stat.clear()
        steps_x = np.arange(1, len(sim.hist_avg_bat) + 1)
        ax_stat.plot(steps_x, sim.hist_avg_bat, color="seagreen", lw=2.0, label="Avg Swarm Battery (%)")
        ax_stat.plot(steps_x, sim.hist_link_ratio, color="crimson", lw=1.5, alpha=0.85, label="Multi-Beacon Link Coverage (%)")
        if sim.step_count >= 60:
            ax_stat.axvline(60, color="gray", linestyle="--", lw=1.0)
        if sim.step_count >= 180:
            ax_stat.axvline(180, color="gray", linestyle="--", lw=1.0)

        ax_stat.set_xlim(0, max(250, sim.step_count + 20))
        ax_stat.set_ylim(-5, 108)
        ax_stat.set_title(f"Swarm Sustainability | Ferry Cycles: {sim.total_returns}", fontsize=11, fontweight="bold")
        ax_stat.set_xlabel("Simulation Step")
        ax_stat.set_ylabel("Percentage (%)")
        ax_stat.grid(True, alpha=0.3)
        ax_stat.legend(loc="lower left", fontsize=8.5)

    anim = FuncAnimation(fig, update, frames=args.steps, interval=30, repeat=False)
    if args.save_gif:
        print(f"Saving animation to {args.save_gif}...")
        anim.save(args.save_gif, writer="pillow", fps=25)
        print("Done!")
    else:
        plt.show()


def main():
    args = parse_args()
    if args.compare:
        run_comparison_experiment(args)
    else:
        run_animation(args)


if __name__ == "__main__":
    main()
