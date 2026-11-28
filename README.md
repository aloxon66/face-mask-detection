# Face Mask Detection

Real-time face mask detection using **MobileNetV2 transfer learning** and an **OpenCV face detector**.
Includes a training script, a webcam script, and a small web demo (Gradio / Streamlit).

**[Live demo](https://face-mask-detection-apnqv4y7oxtapplfvscey9x.streamlit.app/)** (With free hosting, a "Wake up" button might appear if it hasn't been used for a few days.)

![demo](demo.png)

<!-- Replace demo.png with a screenshot or demo.gif. Use a photo you are comfortable making public. -->

## How it works

1. **Face detection:** OpenCV DNN (SSD, ResNet-10 backbone) finds faces in the frame.
2. **Classification:** each face crop (224x224) goes through a MobileNetV2 model with a custom head
   (AveragePooling → Dense(128) → Dropout(0.5) → Dense(2, softmax)) that predicts `Mask` / `No Mask`.
3. **Output:** a green or red box with the label and confidence is drawn on the image.

## Results

Trained for **XX epochs** on the [Face Mask Dataset (Kaggle)](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset)
(80/20 train/test split, data augmentation).

| Class        | Precision | Recall | F1-score | Support |
|--------------|-----------|--------|----------|---------|
| with_mask    | 0.979     | 0.990  | 0.984    | 383     |
| without_mask | 0.989     | 0.979  | 0.984    | 384     |

Test accuracy: **98.4%**


Confusion matrix (rows = true class, columns = predicted):

|                      | pred. with_mask | pred. without_mask |
|----------------------|-----------------|--------------------|
| **true with_mask**   | 379             | 4                  |
| **true without_mask**| 8               | 376                |

![confusion matrix](confusion_matrix.png)
Note: the test images come from the same dataset as the training images, so real-world accuracy
(different cameras, lighting, mask types) will likely be lower.



## Project structure

```
├── train_mask_detector.py   # train the classifier (needs the dataset)
├── detect_mask_video.py     # real-time detection from the webcam
├── detector.py              # shared detection logic for the web demos
├── app.py                   # Gradio demo
├── streamlit_app.py         # Streamlit demo
├── face_detector/           # pretrained OpenCV face detector
├── mask_detector.h5         # trained mask classifier
└── requirements.txt
```

## Setup

```bash
git clone https://github.com/aloxon66/face-mask-detection.git
cd face-mask-detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.10, TensorFlow 2.16, OpenCV 4.10 on macOS (Apple Silicon).
Note: OpenCV 5.x cannot read the Caffe face detector, so keep `opencv-python==4.10.0.84`.
For the webcam script install `opencv-python` instead of `opencv-python-headless`.

## Usage

**Web demo (photo from webcam or upload):**

```bash
python app.py                  # Gradio
streamlit run streamlit_app.py # Streamlit
```

**Real-time webcam:**

```bash
python detect_mask_video.py    # press q to quit
```

**Train your own model:** download the dataset, put it in `dataset/with_mask` and
`dataset/without_mask`, then run:

```bash
python train_mask_detector.py
```

## Limitations

- Accuracy drops with poor lighting, extreme angles, and partially covered faces.
- A hand over the mouth or a badly worn mask (nose exposed) may be misclassified.
- Trained on a limited dataset with two classes only (no "incorrectly worn mask" class).

## Credits

Based on [balajisrinivas/Face-Mask-Detection](https://github.com/balajisrinivas/Face-Mask-Detection).
My changes: retraining on Google Colab, compatibility fixes for current TensorFlow/Keras and macOS,
shared detection module, and the Gradio/Streamlit web demos.
