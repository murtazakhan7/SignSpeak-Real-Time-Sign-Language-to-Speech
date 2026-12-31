# SignSpeak: Real-Time Sign Language to Speech

A conversation between a sign language user and someone who does not know sign language usually needs an interpreter. SignSpeak is a webcam system that converts American Sign Language (ASL) letters and digits into speech. It uses a fine-tuned EfficientNetB3 classifier, MediaPipe for hand detection, and Streamlit for a real-time interface. The system detects signs from live webcam input or uploaded images, displays them on screen, and converts them into audible speech.

## Features

* **Real-Time Detection**: Detects hand signs from the webcam using MediaPipe hand tracking. To keep the output stable, the system speaks a sign only when its confidence is at least 60% and the prediction is the same for 3 frames.
* **Image Upload Support**: Classify signs from uploaded images.
* **Speech Output**: Converts predicted characters into audible speech with `pyttsx3` (offline).
* **Interactive UI**: Built with Streamlit for easy use and visualization.
* **Transfer Learning**: EfficientNetB3 fine-tuned on a custom dataset for sign language classification (36 classes: ASL letters A to Z and digits 0 to 9).

---

## Training: two-phase transfer learning

The dataset has 2,515 images, of which 20% (503 images) were held out for validation. All accuracy figures below are validation accuracy, not test accuracy.

**Phase 1 (warmup, 9.2 minutes)**
* The base model was frozen and only the new classification head was trained, using pre-trained ImageNet features.
* Validation accuracy at the end of the phase: 80.9%.

**Phase 2 (fine-tuning, 13 minutes)**
* The last 80 layers of the base model were unfrozen and trained with a learning rate of 5e-5, compared with 1e-3 in Phase 1.
* Validation accuracy rose from 80.9% to 97.8%, an improvement of 17 percentage points.

**Regularization**
* Label smoothing of 0.1, dropout, and data augmentation were used. Calibration was not measured.

**Other validation results**
* Top-3 accuracy: 100%. Top-5 accuracy: 100%.
* Training took 22.6 minutes in total for 45 epochs.

**Weak spots seen in the confusion matrix** (validation set; the counts are small)
* 'w' predicted as '6': 2 errors.
* 'n' predicted as 'm': 2 errors.
* 'z': 33% accuracy, confused with 'd' and '1'.

These are visually similar signs whose finger positions differ subtly.

## Tech Stack

* **Deep Learning**: TensorFlow, Keras (EfficientNetB3)
* **Computer Vision**: OpenCV, MediaPipe
* **Frontend**: Streamlit
* **Speech**: pyttsx3 (offline text-to-speech)
* **Language**: Python

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/murtazakhan7/SignSpeak-Real-Time-Sign-Language-to-Speech.git
cd SignSpeak-Real-Time-Sign-Language-to-Speech
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the App

```bash
streamlit run streamlit.py
```

## Usage

* **Webcam Mode**: Start the webcam and show a hand sign. After the prediction is stable for 3 frames, the character is added to the word, and the sentence can be spoken aloud.
* **Upload Mode**: Upload an image of a hand sign. The system predicts the sign and offers to add it to the word.

## Future Work

* Extend the model to recognize **word-level signs**.
* Add support for **"space"** and **"end"** gestures to form complete sentences.
* Integrate more natural text-to-speech.
