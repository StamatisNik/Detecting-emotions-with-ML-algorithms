import cv2
import numpy as np
from skimage.feature import hog
from collections import deque, Counter
import joblib  # for loading the trained SVM model
import dlib 
from pathlib import Path

# Load your trained SVM model
model = joblib.load("./models/svm_fer_model_HOG_Landmarks_clean_flip.pkl")
MARGIN      = 0.10   # extra context around the detected face box, tune by looking at the inset
SMOOTH_LEN  = 7  # number of recent frames to keep in history for emotion smoothing
# Importing dlib's landmark detector
# Dlib landmarks from: 
#   https://github.com/davisking/dlib-models/blob/master/shape_predictor_68_face_landmarks.dat.bz2
landmDet = dlib.shape_predictor("./faceAndLandmarkModels/shape_predictor_68_face_landmarks_GTX.dat")
#faceDetector = dlib.get_frontal_face_fetector()

FACE_BOX = dlib.rectangle(left=1, top=1, right=45, bottom=45)

def extractLandmarksFER(img48):
    la = landmDet(img48.astype(np.uint8), FACE_BOX)
    x1, y1, x2, y2 = FACE_BOX.left(), FACE_BOX.top(), FACE_BOX.right(), FACE_BOX.bottom()
    pts = np.array([[(p.x - 0.5 * (x2 - x1)) / (x2 - x1),
                     (p.y - 0.5 * (y2 - y1)) / (y2 - y1)] for p in la.parts()], dtype=np.float32)
    pts -= pts.mean(axis=0, keepdims=True)
    pts /= np.max(np.abs(pts), axis=0, keepdims=True)
    return pts.flatten()

def hog_single(img48):
    return hog(img48.astype(np.float32) / 255.0, orientations=9,
               pixels_per_cell=(8, 8), cells_per_block=(2, 2))

def extract_features(img48):
    return np.hstack([hog_single(img48), extractLandmarksFER(img48)]).reshape(1, -1)

def crop_face(gray, x, y, w, h, margin):
    dx, dy = int(w * margin), int(h * margin)
    x1, y1 = max(0, x - dx), max(0, y - dy)
    x2, y2 = min(gray.shape[1], x + w + dx), min(gray.shape[0], y + h + dy)
    return gray[y1:y2, x1:x2]

# Emotion labels (adjust if needed)
emotion_labels = [
    'Angry',
    'Disgust',
    'Fear',
    'Happy',
    'Sad',
    'Surprise',
    'Neutral']

# Initialize webcam
cap = cv2.VideoCapture(0)

# The students have to download the file haarcascade_frontalface_default.xml
# from Open CV. This is needed for the Haar cascade, which detects faces. This is a function built
# in Open CV (CascadeClassifier). However, it needs the XML file as input.
face_cascade = cv2.CascadeClassifier('faceAndLandmarkModels/haarcascade_frontalface_default.xml')

#initialize a double-ended queue to store past predictions for smoothing results over time
history = deque(maxlen=SMOOTH_LEN)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    # Detect faces
    if len(faces) == 0:
        history.clear()
    else:
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])        # largest face only
        face48 = cv2.resize(crop_face(gray, x, y, w, h, MARGIN), (48, 48), interpolation=cv2.INTER_AREA)

        pred = int(model.predict(extract_features(face48))[0])
        history.append(pred)
        label = emotion_labels[Counter(history).most_common(1)[0][0]]

        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(frame, label, (x, max(25, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # debug inset: the exact 48x48 image the model sees
        inset = cv2.resize(face48, (96, 96), interpolation=cv2.INTER_NEAREST)
        frame[0:96, 0:96] = cv2.cvtColor(inset, cv2.COLOR_GRAY2BGR)

    cv2.imshow("Emotion Recognition (press q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

