# Fuzzy Logic-Based Robot Obstacle Avoidance with Metaheuristic Optimization and Neural System Identification

Course: AI312 Computational Intelligence

A mobile robot has to slow down as it gets closer to an obstacle. Task 1 defined a Mamdani fuzzy controller that maps the distance to an obstacle (cm) to a safe robot speed (cm/s). This repository holds the code for the two tasks built on top of it, and the submitted report of each of the three tasks in the `reports/` folder.

**Task 2, optimization.** The seven breakpoints of the distance membership functions are the design parameters. They were optimized with a Genetic Algorithm (GA), Particle Swarm Optimization (PSO) and Ant Colony Optimization (ACO), all three against the same cost function and within the same bounds, and their convergence was compared. The cost of the Task 1 design is 130.28, and all three methods bring it down to about 30.

**Task 3, system identification.** A multilayer perceptron (two hidden layers of 64 and 32 units, tanh, Adam) was trained on 1,000 distance/speed samples produced by the controller to reproduce its behaviour. On the held-out test set it reaches R² = 0.9974 with an RMSE of 0.68 cm/s.

## The controller

- Input: distance to the obstacle, 0 to 100 cm, three sets: Near (trapezoid), Medium (triangle), Far (trapezoid).
- Output: speed, 0 to 50 cm/s, three fixed sets: SLOW, MEDIUM, FAST.
- Rule base: Near gives SLOW, Medium gives MEDIUM, Far gives FAST.
- Mamdani inference with the minimum operator, aggregation by maximum, centroid defuzzification.

The seven parameters `[n1, n2, m1, m2, m3, f1, f2]` are the distance breakpoints. Task 1 values: `[15, 35, 20, 50, 80, 65, 85]`.

## Results

### Task 2: optimization of the membership-function parameters

10 independent runs per method, 60 iterations each, population/swarm/colony of 30:

| Method | Best | Mean | Std | Worst |
| --- | --- | --- | --- | --- |
| Task 1 design | 130.28 | | | |
| GA | 30.22 | 30.25 | 0.04 | 30.36 |
| PSO | 30.22 | 30.71 | 0.97 | 33.60 |
| ACO | 30.31 | 30.58 | 0.35 | 31.48 |

Best parameter vector per method:

| | n1 | n2 | m1 | m2 | m3 | f1 | f2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Task 1 | 15.00 | 35.00 | 20.00 | 50.00 | 80.00 | 65.00 | 85.00 |
| GA | 35.08 | 55.65 | 28.57 | 51.49 | 64.61 | 40.00 | 60.00 |
| PSO | 35.00 | 55.53 | 28.65 | 51.49 | 64.67 | 40.00 | 60.00 |
| ACO | 36.83 | 56.25 | 28.33 | 51.67 | 65.00 | 40.00 | 60.00 |

The cost function is the weighted mean squared error against a target safe-speed profile, where going faster than the target is penalized three times more than going slower.

![Convergence of GA, PSO and ACO](task2_convergence.png)

![Speed vs distance before and after optimization](task2_speed_curves.png)

![Distance membership functions before and after optimization](task2_membership_functions.png)

### Task 3: MLP learning the controller

| Metric | Value |
| --- | --- |
| Train R² | 0.99760 |
| Test R² | 0.99740 |
| Test RMSE | 0.6756 cm/s |
| Test MAE | 0.5454 cm/s |
| Max error | 1.383 cm/s |
| Baseline RMSE (always predicting the mean) | 13.3595 cm/s |
| Training stopped after | 404 iterations |

![Dataset: distance to speed from the fuzzy controller](task3_dataset.png)

![Learned mapping vs true controller mapping](task3_learned_vs_true.png)

![Training loss per iteration](task3_training_loss.png)

![Prediction error vs distance on the test set](task3_residuals.png)

## Files

| File | What it is |
| --- | --- |
| `fuzzy_controller.py` | The fuzzy controller from Task 1, shared by both tasks |
| `task2_optimization.ipynb` | Task 2 notebook: GA, PSO and ACO optimization and comparison |
| `task2_optimization.py` | The same Task 2 code as a plain Python script |
| `task3_mlp_system_identification.ipynb` | Task 3 notebook: MLP trained on the controller's input/output samples |
| `task3_mlp_system_identification.py` | The same Task 3 code as a plain Python script |
| `task2_*.png`, `task3_*.png` | Figures produced by the two scripts |
| `requirements.txt` | numpy, matplotlib, scikit-learn |
| `reports/` | The three task reports as submitted (PDF) |

## Running the code

```
pip install -r requirements.txt
python task2_optimization.py
python task3_mlp_system_identification.py
```

Both scripts run end to end and print the tables above. The Task 2 script takes about 15 seconds and the Task 3 script about 3 seconds.

The notebooks run unchanged in Google Colab:

- Task 2: https://colab.research.google.com/drive/16I5PLrjF5kKSbrzaa4n7r6xeR3PDsdHb?usp=sharing
- Task 3: https://colab.research.google.com/drive/1WZcLyvLcc4uniW-gydiGyI0kqfdKw3d7?usp=sharing
