# Panda Imitation Learning

**Learning from Human Demonstrations and Hybrid Robotic Automation**

This project investigates how a Franka Emika Panda robot arm can acquire a manipulation skill from human demonstrations in simulation, improve through corrective human intervention, and apply the learned skill in a production cell. It is built on MuJoCo and robosuite.

![Autonomous production cell](docs/images/production_cell.gif)

*Production cell combining a learned grasping policy with deterministic control. Playback is accelerated.*

## 1. Project Scope

The project covers the following work:

- Physics-based simulation of the Franka Emika Panda robot arm.
- Keyboard teleoperation and recording of human demonstrations.
- Development of a robot control policy using Behavior Cloning.
- Performance improvements through action chunking and a relative state representation.
- Evaluation of learning performance as a function of the number of demonstrations.
- Corrective human intervention using a human-in-the-loop approach.
- Comparison of human control, the learned policy, and a classical controller.
- Development of a hybrid autonomous production cell.

## 2. Key Results

| Performance indicator | Result |
|---|---:|
| Human demonstrations recorded / used for training | 50 / 40 |
| Demonstration time | ~15 minutes |
| Success rate, standard workspace | 82% |
| Success rate, extended workspace | 44% |
| Corrective human interventions | 20 |
| Corrective intervention time | ~4 minutes |
| Success rate after correction, standard workspace | 93% |
| Success rate after correction, extended workspace | 65% |
| Parts processed in the production cell | 270 |
| Final placement success rate | 100% |
| First-attempt placement success rate | 94% |

All experiments were conducted in simulation. Results of the learned policy are averaged or pooled over three independent training runs. Each run uses a different random split of the demonstrations, so the runs differ in both initialisation and training data.

## 3. System Architecture

```text
         Human Demonstrations
                  │
                  ▼
   Teleoperation & Data Collection
                  │
                  ▼
          Dataset Processing
                  │
                  ▼
          Imitation Learning ◄──────────┐
                  │                     │
                  ▼                     │
        Learned Control Policy          │
                  │                     │
                  ▼                     │
         Autonomous Execution           │
                  │                     │
                  ├── Performance       │
                  │   Evaluation        │
                  │                     │
                  ├── Human ──► Corrective Data
                  │   Intervention   & Retraining
                  ▼
        Hybrid Production Cell
```

## 4. Technologies

| Technology | Purpose |
|---|---|
| Python | Software development |
| [PyTorch](https://pytorch.org/) | Model training |
| [MuJoCo](https://mujoco.org/) | Physics simulation |
| [robosuite](https://robosuite.ai/) | Robotic manipulation environments |
| Franka Emika Panda | 7-DOF robot manipulator |
| HDF5 | Storage of demonstrations and corrective data |
| uv | Dependency management |
| pytest | Automated testing |

## 5. Methodology and Experiments

### 5.1. Collection of Human Demonstrations

A keyboard teleoperation interface was developed to record the approach, alignment, grasping, and lifting motions. The 50 demonstrations used for training were collected in approximately 15 minutes by a single operator.

### 5.2. Baseline: Behavior Cloning

The baseline is a Behavior Cloning model that predicts the operator's action from the current state of the robot and the object. Each model was evaluated on 50 validation scenes.

| Demonstrations | Used for training | Task success rate |
|---:|---:|---:|
| 1 | 1 | 0% |
| 5 | 4 | 0% |
| 10 | 8 | 0% |

Although the training error decreased, none of the models completed the task autonomously. Likely causes are the accumulation of sequential action errors and states outside the training distribution.

### 5.3. Improved Learning Model

Nineteen configurations were evaluated using the same 10 demonstrations. The resulting approach has three main components:

- **Relative state representation:** the object position is expressed relative to the robot end effector.
- **Action chunking:** the policy predicts a sequence of 16 actions (0.8 s) instead of a single action.
- **Input noise injection:** controlled noise is added to the inputs during training to improve tolerance to small deviations.

Selected configurations are listed below.

| State representation | Predicted / executed steps | Input noise | Successes |
|---|---:|:---:|---:|
| Absolute position | 1 / 1 | No | 0/63 |
| Relative position | 1 / 1 | Yes | 1/63 |
| Absolute position | 16 / 8 | Yes | 0/63 |
| Relative position | 16 / 8 | No | 5/63 |
| Relative position | 16 / 8 | Yes | 19/63 |
| **Relative position** | **16 / 16** | **Yes** | **35/63** |
| Relative position | 32 / 16 | Yes | 30/63 |

Because these scenes were used for model selection, the 35/63 result is optimistic: re-running the same configuration with a different data split per training run solved 19/63. The results in the following sections were measured on separate test scenes.

| Baseline model, 10 demonstrations | Improved model, 50 demonstrations |
|---|---|
| ![Baseline model](docs/images/first_method.gif) | ![Improved model](docs/images/taught_robot.gif) |

### 5.4. Number of Demonstrations and Learning Performance

Models trained on different numbers of demonstrations were evaluated on the same 50 test scenes, with three training runs per condition.

![Learning curve](docs/images/learning_curve.png)

| Demonstrations | Used for training | Mean success rate |
|---:|---:|---:|
| 1 | 1 | 0% |
| 5 | 4 | 30% |
| 10 | 8 | 29% |
| 20 | 16 | 55% |
| 50 | 40 | 82% |

Performance generally improved with more demonstrations, although the results for 5 and 10 demonstrations are indistinguishable. Demonstration quality and the operator's increasing experience may also have influenced the results.

### 5.5. Human, Learned Policy, and Classical Control

The three control approaches were evaluated on the same 20 test scenes.

![Comparison of human, learned policy, and classical control](docs/images/human_robot_program.png)

| Metric | Human | Learned policy | Classical control |
|---|---:|---:|---:|
| Task success rate | 90% | 80% | 100% |
| Median completion time* | 9.6 s | 8.5 s | 2.8 s |
| Attempts with table contact | 20% | 48% | 0% |

*\* Simulated time, successful attempts only.*

The classical controller achieved the highest success rate and the shortest completion time on this structured task. Given the limited sample size, the difference between the human operator and the learned policy is not conclusive.

### 5.6. Generalization and Corrective Human Intervention

To assess generalization, the area in which the object is placed was extended from 6 × 6 cm to 44 × 44 cm. When the policy failed to make progress, the operator took over control and completed the task. Twenty corrective demonstrations were recorded in this way, and the model was retrained on the combined data.

| Before correction | After correction |
|---|---|
| ![Before correction](docs/images/before_corrections.gif) | ![After correction](docs/images/after_corrections.gif) |

![Effect of corrective demonstrations](docs/images/corrections.png)

| Workspace | Before | After | Improvement |
|---|---:|---:|---:|
| Standard, 6 × 6 cm | 82% | 93% | +11 pp |
| Extended, 44 × 44 cm | 44% | 65% | +21 pp |

*pp: percentage points.*

In the extended workspace, the three retrained models achieved success rates between 52% and 86%. The "after correction" animation shows the best-performing model. Corrective demonstrations were not compared with an equal number of additional standard demonstrations, so the improvement cannot be attributed specifically to the corrective format.

### 5.7. Hybrid Autonomous Production Cell

The learned grasping policy was integrated into a production cell consisting of a conveyor and two placement trays. The system completes three different work orders without retraining:

- Sorting parts by color.
- Preparing specified sets of parts.
- Completing a priority order.

![Production cell results](docs/images/cell_results.png)

| Metric | Hybrid system | Classical system |
|---|---:|---:|
| Parts tested | 270 | 90 |
| Final placement success rate | 100% | 100% |
| First-attempt success rate | 94% | 100% |
| Parts per minute (simulated) | 3.9 | 6.8 |

Each of the three independently trained models placed all 90 of its parts. Grasping is performed by the learned policy, while transport, tray selection, and placement are handled by deterministic algorithms. Up to three grasp attempts are allowed per part.

## 6. Installation

### System Requirements

- Python 3.11
- Git
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- A computer with a graphical display
- NVIDIA GPU (optional)

The project was tested on Ubuntu. Compatibility with Windows and macOS has not been verified.

```bash
git clone https://github.com/serhatbozoglu/panda-imitation-learning.git
cd panda-imitation-learning
uv sync
uv run pytest -q
```

On systems with ROS installed, use `./ll` instead of `uv run` (for example, `./ll pytest -q`) to prevent conflicts with the ROS Python packages.

## 7. Simulation

The following commands do not require a trained model:

```bash
# Basic object lifting task
uv run python scripts/showcase.py

# Production cell with classical control
uv run python scripts/cell.py --programmed

# Manual robot control
uv run python scripts/teleop.py
```

## 8. Model Training

```bash
# Record human demonstrations
uv run python scripts/teach.py

# Validate the dataset
uv run python scripts/dataset.py

# Train the model
uv run python scripts/train.py

# Run the trained policy autonomously
uv run python scripts/autonomous.py
```

At least 20 consistent demonstrations are recommended for initial training. Each demonstration should follow the same sequence: approach, align, descend, grasp, and lift.

### Teleoperation Controls

| Key | Function |
|---|---|
| W / A / S / D | Horizontal movement |
| R / F | Upward / downward movement |
| Q / E | End-effector rotation |
| Space | Open / close the gripper |
| Shift | Precision movement |
| Y / N | Save / discard the demonstration |
| Backspace | Reset the scene |
| Esc | Emergency stop |
| Mouse | Camera control |
| Arrow keys | Tilt the end effector |
| Enter | End the current attempt |
| Tab | Return control to the robot (correction mode) |
| H | Show / hide the help text |

### Training with Scripted Demonstrations

The training pipeline can also be run without recording human demonstrations:

```bash
uv run python scripts/record_scripted.py --demos 50
uv run python scripts/train.py --source scripted
```

## 9. Performance Evaluation

Replace `CHECKPOINT` with the path to the `policy.pt` file of the trained model.

```bash
# Standard evaluation
uv run python scripts/evaluate.py --split test --checkpoint CHECKPOINT

# Extended workspace
uv run python scripts/evaluate.py --split test --spread 0.22 --checkpoint CHECKPOINT

# Record corrective human interventions
uv run python scripts/correct.py --checkpoint CHECKPOINT

# Retrain with corrective data
uv run python scripts/train.py --demos 50 --corrections datasets/corrections/lift_spread22.hdf5 --seed 0

# Production cell with the learned policy
uv run python scripts/cell.py --checkpoint CHECKPOINT

# Train the Behavior Cloning baseline
uv run python scripts/train.py --config configs/train_bc.yaml
```

Production cell work orders can be configured in `configs/cell.yaml`.

Evaluation results are saved to `results/metrics/`, which contains the measurements reported in this document. Use the `--no-save` option of `evaluate.py` to avoid overwriting existing results.

## 10. Datasets and Trained Models

The human demonstrations, corrective demonstrations, and trained model weights are distributed through GitHub Releases.

**[Download datasets and pretrained models](https://github.com/serhatbozoglu/panda-imitation-learning/releases)**

Extract the archive in the project directory:

```bash
unzip panda-imitation-learning-data.zip
uv run python scripts/cell.py
```

Extract the archive before recording new demonstrations; otherwise, existing data files may be overwritten.

## 11. Project Structure

```text
panda-imitation-learning/
├── src/
│   └── panda_imitation_learning/
├── scripts/
├── configs/
├── tests/
├── results/
│   └── metrics/
└── docs/
    └── images/
```

| Directory | Contents |
|---|---|
| `src/` | Simulation, control, and learning modules |
| `scripts/` | Execution, training, and evaluation commands |
| `configs/` | System configuration files |
| `tests/` | Automated tests |
| `results/metrics/` | Raw experimental results |
| `docs/` | Technical documentation and images |

## 12. Technical Limitations

- The system has not been validated on a physical robot.
- Object positions are obtained directly from the simulator; camera-based perception is not used.
- All human demonstrations were collected by a single operator.
- The learned manipulation skill is limited to cube-shaped objects.
- Training was repeated three times per condition for the improved model and once for the baseline; small differences should not be considered conclusive.
- Corrective demonstrations were not compared with additional standard demonstrations.
- Grasping is the only learned operation in the production cell.
- MuJoCo is restricted to the 3.3 series for compatibility with robosuite 1.5.1.

## 13. Future Work

- RGB and RGB-D robotic perception.
- Vision-based imitation learning.
- Integration of ACT and Diffusion Policy.
- Generalization to different object geometries.
- Domain randomization and sim-to-real transfer.
- Multi-task robot learning.
- Experimental validation on a physical robot.

## 14. References

The action chunking and corrective learning approaches are inspired by the following studies. This project does not directly implement either algorithm.

- **ACT:** Zhao et al., [*Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*](https://arxiv.org/abs/2304.13705).
- **DAgger:** Ross et al., [*A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*](https://arxiv.org/abs/1011.0686).

## 15. License

This project is released under the [MIT License](LICENSE).
