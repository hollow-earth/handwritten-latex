# handwritten-latex

## Overview

A machine learning project that converts handwritten mathematical expressions into raw LaTeX code. The application combines image processing with a convolutional neural network (CNN) to recognize handwritten symbols and reconstruct mathematical notation.

The project was created to help digitize handwritten notes without requiring manual transcription. While it generates valid LaTeX commands, document formatting is intentionally left to the user.

## Features

* Recognizes handwritten digits, letters, and mathematical symbols
* Image preprocessing using OpenCV
* Character segmentation using bounding boxes
* CNN-based symbol classification with TensorFlow
* Outputs raw LaTeX code for further editing

## Built With

* Python
* TensorFlow
* OpenCV
* NumPy
* Tkinter (GUI)

### Training Data

The model was trained using a combination of public datasets and custom handwritten samples to improve recognition of missing symbols.

Public datasets used:

* [MNIST](http://yann.lecun.com/exdb/mnist/)
* [Handwritten math symbols dataset](https://www.kaggle.com/xainano/handwrittenmathsymbols) by xainano
* [Handwritten Math Symbols](https://www.kaggle.com/sagyamthapa/handwritten-math-symbols) by sagyamthapa
* [Handwritten Math Symbol and Digit Dataset](https://www.kaggle.com/clarencezhao/handwritten-math-symbol-dataset) by clarencezhao
* [Handwritten Mathematical Expressions](https://www.kaggle.com/rtatman/handwritten-mathematical-expressions) by rtatman

My own handwritten samples used for training are also included in this repository.

## Building

Clone the repository and install the required Python packages:

```bash
git clone https://github.com/<username>/handwritten-latex.git
cd handwritten-latex
pip install cv2 numpy tkinter PIL matplotlib skimage.io mnist
```

Run the application:

```bash
python main.py
```

This project is no longer under active development. It remains available as a learning project documenting my introduction to machine learning and computer vision.

## What I Learned

This was my first large Python project and my introduction to machine learning. Building it taught me how to:

* Train and evaluate convolutional neural networks
* Build image processing pipelines with OpenCV
* Prepare and combine datasets for supervised learning
* Design a multi-stage application that integrates preprocessing, inference, and a graphical interface

Looking back, many implementation choices could be improved, but the project gave me a solid foundation in computer vision and machine learning.

## Future Work

* Improve the user interface
* Support scrolling and zooming on larger images
* Retrain the model using a larger and more balanced dataset
* Improve recognition accuracy for complex mathematical expressions
* Preserve equation layout instead of outputting only raw LaTeX

## Acknowledgements

Thanks to the creators of the public handwriting datasets used for training and testing. Their work made this project possible.
