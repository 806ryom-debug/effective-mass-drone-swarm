# Effective Mass Drone Swarm

A decentralized, self-organizing disaster rescue drone swarm simulation framework driven by **Effective Mass (\(M_{\text{eff}}\))** dynamics—a physical concept from many-body particle systems applied to autonomous mobile agents in 2D space. Without centralized control or complex path planning, the swarm emergently accomplishes **distress beacon search, multi-hop relay network maintenance around Line-of-Sight (LoS) obstacles, and battery-aware return-to-base cycling (data ferrying)**.

> 🔗 **Related Project (Predecessor):** For the routing load-balancing model in static ad-hoc wireless networks, see [topological-effective-mass-routing](https://github.com).

---

## 🎬 Swarm Behavior Demo



| Proposed Method: Adaptive <i>M</i><sub>eff</sub> | Baseline: Fixed Mass (M = 1.0) |
| :---: | :---: |
| https://github.com/user-attachments/assets/298f6341-6d29-4f2b-8d85-54ed3ba203c5 | https://github.com/user-attachments/assets/0702497a-6b69-4fd6-acc0-d2026577c577 |
| **Emergent Y-Shaped Relay Bridge:** High-mass anchors (large circles) lock along the corridor while low-battery ferries (blue borders) cycle back to base. | **Frequent Link Dropouts:** Uniform inertia causes drones to drift away from bottlenecks, repeatedly severing the multi-hop rescue chain. |




---

## 📌 Background & Motivation

Autonomous drone swarm operations in obstacle-cluttered disaster zones face two fundamental trade-offs:

1. **The Exploration vs. Relay-Anchoring Dilemma:** Spreading widely to search unexplored areas pulls drones away from distress beacons and critical communication bottlenecks (bridges), causing frequent disconnections in the multi-hop relay network back to the base station.
2. **Vulnerability & Overhead of Centralized Control:** Explicitly assigning discrete roles ("Explorer," "Relay," "Ferry") from a central server creates a single point of failure and breaks down under severe communication blackouts typical of disaster environments.

### 💡 Proposed Approach: Role-Encapsulated Effective Mass Model (\(M_{\text{eff}}\))

In this framework, every drone experiences the exact same set of virtual physical forces (inter-drone repulsion & directional exploration bias, local beacon attraction, relay spring tension, return-to-base attraction, and wall/boundary repulsion), while **dynamically modulating only its inertial mass (effective mass \(M_{\text{eff}, i}\)) in the equation of motion** based on local state:

\[M_{\text{eff}, i} \frac{d\mathbf{v}_i}{dt} = \mathbf{F}_{\text{total}, i}\]

\[M_{\text{eff}, i} = \left( 1 + 4.5 \frac{k_i}{\langle k \rangle_{\text{local}, i}} + 48.0 \, S_{\max, i}^2 \right) \cdot \phi_{\text{role}}(B_i)\]

where the battery-dependent role factor \(\phi_{\text{role}}(B_i)\) transitions smoothly during normal operation and drops sharply upon entering return-to-base mode (\(B_i < 0.28\) until recharged above 0.95):

\[\phi_{\text{role}}(B_i) = \begin{cases} 0.25 & \text{(returning to base)} \\ 0.3 + 0.7 B_i^{1.5} & \text{(active mission)} \end{cases}\]

* **Emergent Heavy Anchors:** Drones acting as topological bridge hubs with more LoS links than their neighbors (high self-normalized degree \(k_i / \langle k \rangle_{\text{local}, i}\)) or receiving strong distress beacon signals (high \(S_{\max, i}\)) acquire a massive \(M_{\text{eff}}\). Resisting surrounding repulsive and diffusive forces, they naturally stabilize in place as stationary communication anchors.
* **Lightweight Data-Ferry Return:** When a drone's battery level \(B_i\) drops below **28%**, \(\phi_{\text{role}}\) drops to **0.25**, making the agent "lightweight." With low inertia and elevated return attraction, it slips past neighbor repulsion and relay spring tension to rapidly return to the base station for fast recharging.
* **Fully Decentralized Execution:** Each agent relies solely on its own battery level, local beacon signal strength, and Line-of-Sight (LoS) neighbor topology—requiring zero central coordination.

---

## 📊 Key Simulation Results

We conducted a 900-step quantitative benchmark (`seed=42`) with **28 drones** (`radius=28.0 m`) in a 100 × 100 arena featuring a base station at `(12, 12)`, two large LoS-blocking walls, and two staggered distress beacons (`Beacon A` at `(84, 82)` appearing at t=60, and `Beacon B` at `(85, 22)` appearing at t=180).

| Evaluation Metric (Post-Beacon t ≥ 60) | Baseline (Fixed Mass M=1.0) | Proposed (Adaptive \(M_{\text{eff}}\)) | Key Takeaway |
| :--- | :---: | :---: | :--- |
| **Multi-Beacon Rescue Link Coverage (Mean)** | 48.8% | **90.7%** | **+41.9 percentage points (~1.86× improvement)** |
| **Network Topology at Step 900** | Route to North-East beacon collapsed | **Stable Y-shaped bridge to both beacons** | Sustained obstacle-bypassing multi-hop relay |
| **Completed Data-Ferry Recharge Cycles** | 11 cycles | **5 cycles** | Lower unnecessary drift while preserving relay stability |

![Quantitative Comparison](figures/drone_comparison.png)

* **Baseline (Fixed Mass M=1.0):** Because all drones share uniform inertia, agents reaching relay positions are continuously pushed away by exploration forces and neighbor repulsion, causing frequent link dropouts (mean coverage: **48.8%**) and excessive battery-drain cycling (11 ferry cycles). By step 900, the multi-hop chain to the North-East beacon has completely broken down.
* **Proposed (Adaptive \(M_{\text{eff}}\)):** High-mass anchor drones (visualized as larger circles in the bottom-right plot; node colors indicate battery level from red to green) lock into a stable chain along the corridor to the right of the obstacles, forming a **Y-shaped multi-hop bridge** that connects both distress beacons back to the base station with near-100% continuity (mean coverage: **90.7%**).

---

## 🚀 Setup & Usage

### Prerequisites
* Python 3.8 or higher
* `numpy`, `scipy`, `matplotlib`, `pillow` (for GIF export)

```bash
pip install -r requirements.txt
```

### Running Simulations

#### 1. Run Quantitative Comparison (Generate Benchmark Plot)
Runs both the baseline (M=1.0) and proposed (Adaptive \(M_{\text{eff}}\)) models under the same random seed and saves the 4-panel comparison figure (`figures/drone_comparison.png`).

```bash
python multi_beacon_sim.py --compare
```

#### 2. Live Animation Playback
Visualizes autonomous exploration, anchor formation, and battery return cycling (returning drones are highlighted with blue borders) in real time.

```bash
# Play animation for the proposed method (Adaptive M_eff)
python multi_beacon_sim.py --mode adaptive

# Play animation for the baseline method (Fixed M=1.0)
python multi_beacon_sim.py --mode baseline
```

#### 3. Export GIF Animations
Use the `--save-gif` flag to export the simulation animation as a GIF file.

```bash
# Save GIF for the proposed method
python multi_beacon_sim.py --mode adaptive --save-gif figures/adaptive_swarm.gif

# Save GIF for the baseline method
python multi_beacon_sim.py --mode baseline --save-gif figures/baseline_swarm.gif
```

### Command-Line Arguments

| Argument | Default | Description |
| :--- | :---: | :--- |
| `--n-drones` | `28` | Total number of drones in the swarm |
| `--steps` | `900` | Total simulation steps |
| `--radius` | `28.0` | Maximum LoS communication radius between drones and the base station (m) |
| `--seed` | `42` | Random number generator seed |
| `--mode` | `adaptive` | Simulation mode for animation (`adaptive` or `baseline`) |
| `--compare` | `False` | Run quantitative benchmark comparison and save the output plot |
| `--save-gif` | `""` | File path to export the animation as a GIF |
| `--out-fig` | `figures/drone_comparison.png` | Output image path when running `--compare` |

---

## 📁 Repository Structure

```text
.
├── README.md                 # English documentation (this file)
├── README_JA.md              # Japanese documentation
├── requirements.txt          # Python dependencies
├── .gitignore                # Git ignore rules
├── drone_swarm_compare.py    # Multi-beacon simulation, quantitative benchmark & GIF export
└── figures/                  # Generated benchmark plots and mp4 animations
    ├── drone_comparison.png
    ├── adaptive_swarm.mp4
    └── baseline_swarm.mp4
```

---

## 🔮 Future Work

- [ ] **Seamless Anchor Handover:** Introduce gradual mass transfer logic when a relief drone approaches a low-battery anchor to prevent simultaneous relay dropouts during extended missions.
- [ ] **Dynamic Relay Reconfiguration for Moving Targets:** Evaluate tracking and multi-hop maintenance when distress beacons drift or move (e.g., castaways or mobile vehicles).
- [ ] **3D Extension & Wind Disturbance Modeling:** Extend dynamics to 3D space with altitude variations and test robustness against stochastic wind gusts.

---

## 📄 License

This project is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. See the `LICENSE` file for details.
