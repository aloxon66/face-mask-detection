# import the necessary packages
import os
import time
 
import cv2
import imutils
import numpy as np
from imutils.video import VideoStream
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
 
# paths are built relative to this file, so the script works from any folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
 
 
def detect_and_predict_mask(frame, faceNet, maskNet):
    # grab the dimensions of the frame and construct a blob from it
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300),
                                 (104.0, 177.0, 123.0))
 
    # pass the blob through the network and obtain the face detections
    faceNet.setInput(blob)
    detections = faceNet.forward()
 
    faces = []
    locs = []
    preds = []
 
    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
 
        # filter out weak detections
        if confidence > 0.5:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")
 
            # make sure the bounding boxes fall within the frame
            (startX, startY) = (max(0, startX), max(0, startY))
            (endX, endY) = (min(w - 1, endX), min(h - 1, endY))
 
            # extract the face ROI, convert BGR -> RGB, resize, preprocess
            face = frame[startY:endY, startX:endX]
            if face.size == 0:
                continue
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face = cv2.resize(face, (224, 224))
            face = img_to_array(face)
            face = preprocess_input(face)
 
            faces.append(face)
            locs.append((startX, startY, endX, endY))
 
    # only make predictions if at least one face was detected
    if len(faces) > 0:
        faces = np.array(faces, dtype="float32")
        preds = maskNet.predict(faces, batch_size=32, verbose=0)
 
    return (locs, preds)
 
 
# load our serialized face detector model from disk
prototxtPath = os.path.join(BASE_DIR, "face_detector", "deploy.prototxt")
weightsPath = os.path.join(BASE_DIR, "face_detector",
                           "res10_300x300_ssd_iter_140000.caffemodel")
faceNet = cv2.dnn.readNet(prototxtPath, weightsPath)
 
from tensorflow.keras.layers import Dense

class PatchedDense(Dense):
    # newer Keras (Colab) saves an extra `quantization_config` key
    def __init__(self, *args, quantization_config=None, **kwargs):
        super().__init__(*args, **kwargs)

maskNet = load_model(os.path.join(BASE_DIR, "mask_detector.h5"),
                     custom_objects={"Dense": PatchedDense},
                     compile=False)
 
# initialize the video stream
print("[INFO] starting video stream...")
vs = VideoStream(src=0).start()
time.sleep(2.0)  # let the camera warm up
 
# loop over the frames from the video stream
while True:
    # grab the frame and resize it to a maximum width of 400 pixels
    frame = vs.read()
    if frame is None:
        print("[ERROR] could not read from the camera")
        break
    frame = imutils.resize(frame, width=400)
 
    # detect faces and determine if they are wearing a mask or not
    (locs, preds) = detect_and_predict_mask(frame, faceNet, maskNet)
 
    for (box, pred) in zip(locs, preds):
        (startX, startY, endX, endY) = box
        (mask, withoutMask) = pred
 
        label = "Mask" if mask > withoutMask else "No Mask"
        color = (0, 255, 0) if label == "Mask" else (0, 0, 255)
        label = "{}: {:.2f}%".format(label, max(mask, withoutMask) * 100)
 
        cv2.putText(frame, label, (startX, max(startY - 10, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
        cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)
 
    # show the output frame
    cv2.imshow("Frame", frame)
    key = cv2.waitKey(1) & 0xFF
 
    # press `q` to quit
    if key == ord("q"):
        break
 
# cleanup
cv2.destroyAllWindows()
vs.stop()