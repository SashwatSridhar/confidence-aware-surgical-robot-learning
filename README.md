# Confidence Aware Learning from Surgical Video

Course project for EEE 598, Medical Robotics, at Arizona State University (Professor Shan Lin).
Team: Sashwat Sridhar and Jaya Chandra Akunuri.

![Robot tool tip following a route in the simulator](figures/01_simulator_routes.png)

## The idea in plain language

Surgical robots learn from examples. The best examples come from the robot itself, but they are hard to collect. Public surgical videos are everywhere, but they do not record the robot's movements, so the movements have to be estimated from the video. Some of those estimates are good and some are not. A recent method called SurgVIL trusts every estimate equally.

We asked one question: **how confident are we that a movement estimated from surgical video is correct?**

If the system says 92 percent, it means we expect about 92 out of 100 actions like it to be correct. "Correct" means the estimated movement ends within 1 millimeter of what the robot really did over one third of a second.

## How it works

![How it works](figures/02_how_it_works.png)

1. **Video in.** Stereo recordings of two surgical tools moving over animal tissue (SurgPose dataset).
2. **Movement out.** From the video alone, estimate the 3D position of the tool tip and how far it moved in 10 frames (333 milliseconds).
3. **Confidence score.** A logistic regression turns 12 video quality signals into a probability that the movement is correct. The robot's recorded movement is never an input. It is only used afterwards to check whether the confidence was justified.
4. **Train a robot policy.** Train small policies with the video movements weighted by confidence, and test them in a closed loop in the SurRoL surgical simulator.

## What we found

* **The score separates good estimates from bad ones.** On the recordings used for development, the estimates it trusted most were right about 90 percent of the time, and the ones it trusted least about 56 percent of the time.
* **The numbers are not exact on a new recording.** On a new scene, one of the two tools was overconfident (it said about 95 percent and was right 57 percent). See `figures/03_where_it_struggles.png`.
* **Adding video data helps a lot.** In the simulator, a stitch route miss of about 12.5 millimeters dropped to about 1.5 millimeters.
* **Weighting by confidence tied the standard method.** On the stitch route the average miss was 1.45 millimeters with confidence weighting and 1.66 with the fixed SurgVIL weight, but the difference is not statistically clear (p = 0.64). Dropping the least confident data (hard filter) did worse, at 3.29 millimeters, which is a hint and not a proven result.

![Simulator error along the route](figures/04_simulator_error.png)

The full write up, with the statistics and every limit, is in [`report/Medical_Robotics_Final_Report.pdf`](report/Medical_Robotics_Final_Report.pdf).

## Limits, stated plainly

* The keypoints are SurgPose annotations with added noise, not output from a detector we trained.
* Actions are 3D translation only. There is no wrist rotation and no gripper.
* The simulator task is simple point reaching. There is no tissue and no needle, and the policy takes numbers, not images.
* All five recordings use the same lab setup and camera calibration. Our 8 repeats reuse the same recordings, so they are not 8 independent experiments.
* A new recording still needs about 2 blocks of robot ground truth to calibrate depth. Without them the confidence is far too high.
* One shared confidence model is used for both tools. A separate model per tool is the likely fix for the overconfidence.

## What is in this repository

| Path | What it is |
|---|---|
| `Medical_Robotics_All_In_One.ipynb` | The whole pipeline in one notebook: data, labels, 12 signals, confidence model, policy training, simulator tests |
| `report/` | The final report (PDF) |
| `results/` | Result tables used in the report: confidence gap, which signals separate good from bad actions, stitch route distances, and every simulator episode |
| `figures/` | Figures and an example simulator clip |
| `scripts/` | Small helper scripts that make some of the figures (`good_vs_bad.py` needs the per action table from Part C of the notebook) |

## How to run it

The SurgPose data is **not** included, because it is a public dataset with its own license. Get it from the authors:

* SurgPose paper: https://arxiv.org/abs/2502.11534
* SurgPose project page: https://surgpose.github.io

The notebook is written for Google Colab. Parts 0 to D run in minutes on a CPU. Part E (the SurRoL simulator tests) needs Python 3.7 with PyBullet and takes about 1.5 hours. The first notebook cells explain where each recording folder goes and which files are needed (keypoints, robot Cartesian data, stereo calibration and the left video for each sequence).

Python libraries used include NumPy, pandas, SciPy, scikit-learn, OpenCV, matplotlib, PyYAML and imageio. The simulator is SurRoL (with PyBullet and Gym): https://github.com/med-air/SurRoL

## References

* Chen, X., et al. (2026). SurgVIL: Scaling Surgical Robot Imitation Learning with Open source Surgical Videos. arXiv:2608.16058.
* Wu, Z., et al. (2025). SurgPose: a dataset for articulated robotic surgical tool pose estimation and tracking. arXiv:2502.11534.
* Xu, J., et al. (2021). SurRoL: An open source reinforcement learning centered and dVRK compatible platform for surgical robot learning. IROS 2021.
* Zhao, T. Z., et al. (2023). Learning fine grained bimanual manipulation with low cost hardware. RSS 2023.
