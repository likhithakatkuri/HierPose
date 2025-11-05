{
 "cells": [
  {
   "cell_type": "markdown",
   "id": "90bac1f3",
   "metadata": {},
   "source": [
    "# HierPose: Hierarchical Geometric–Machine Learning for Interpretable Human Pose Classification\n",
    "\n",
    "HierPose is a deep-learning and machine-learning hybrid system for **interpretable human pose classification**.  \n",
    "It combines **MediaPipe-based 3D pose extraction** with **LightGBM / PyTorch** classifiers to accurately detect human activities such as *Jumping, Brushing Hair, Catching, Sitting, Running,* and more.\n",
    "\n",
    "---\n",
    "\n",
    "## 🚀 Features\n",
    "\n",
    "- 🎯 **Pose Extraction** using [MediaPipe Pose](https://developers.google.com/mediapipe/solutions/vision/pose)\n",
    "- 🧩 **Hierarchical Geometric Feature Learning**\n",
    "  - Extracts 3D keypoints (x, y, z, visibility)\n",
    "  - Computes geometric and temporal motion deltas\n",
    "- ⚡ **LightGBM / PyTorch Classifiers**\n",
    "  - Supports both traditional ML and deep learning inference\n",
    "- 🎥 **Video Pose Visualization**\n",
    "  - Displays pose skeleton with rainbow-colored keypoints\n",
    "  - Adds adaptive activity labels with confidence scores\n",
    "- 🌀 **Temporal Motion Enhancement**\n",
    "  - Uses frame-to-frame motion features to improve recognition of dynamic actions\n",
    "  - Accurately differentiates between similar poses like *Jump* vs *Brush Hair*\n",
    "\n",
    "---\n",
    "\n",
    "## 🧱 Project Structure\n",
    "\n"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "10e1eb61",
   "metadata": {},
   "source": [
    "## 🧩 Model Workflow\n",
    "\n",
    "1. **Frame Extraction:**  \n",
    "   Video clips are divided into frames stored in `data/interim/frames/`.\n",
    "\n",
    "2. **Pose Detection:**  \n",
    "   Uses MediaPipe Pose to detect 33 human landmarks per frame.\n",
    "\n",
    "3. **Feature Engineering:**  \n",
    "   - Extracts static keypoints (`x, y, z, visibility`)\n",
    "   - Computes motion deltas between consecutive frames for temporal awareness\n",
    "\n",
    "4. **Model Prediction:**  \n",
    "   - LightGBM predicts probabilities across 21 action classes  \n",
    "   - Predictions are smoothed with a moving average window\n",
    "\n",
    "5. **Visualization:**  \n",
    "   - Pose skeleton is drawn with rainbow gradient lines  \n",
    "   - Action labels are displayed on each frame with adaptive bounding boxes\n",
    "\n",
    "---\n",
    "\n",
    "## 🎥 Example Outputs\n",
    "\n",
    "| Example | Action Detected |\n",
    "|----------|-----------------|\n",
    "| ![brush_hair](docs/sample_brush_hair.png) | `Brush Hair (59.9%)` |\n",
    "| ![catch](docs/sample_catch.png) | `Catch (85.2%)` |\n",
    "| ![jump](docs/sample_jump.png) | `Jump (92.4%)` |\n",
    "\n",
    "---\n",
    "\n",
    "## 🧰 Requirements\n",
    "\n",
    "You can install all dependencies via:\n",
    "\n",
    "```bash\n",
    "pip install -r requirements.txt\n"
   ]
  }
 ],
 "metadata": {
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
