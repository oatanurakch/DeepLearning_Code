from ultralytics import YOLO
import cv2 
import sys
from pathlib import Path
from datetime import datetime as dt
import os

from PyQt5 import QtWidgets
from PyQt5.QtWidgets import *
from PyQt5.QtGui import QPixmap, QImage

import supervision as sv

# Get the root path of the project
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0] # Path to the root folder of the project
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

ROOT = str(ROOT)

from ui.B6xxxxxx_ui import Ui_MainWindow
app = QtWidgets.QApplication(sys.argv)
MainWindow = QtWidgets.QMainWindow()

prepair_model = prepair_image = ready = False

circle_annotator = sv.CircleAnnotator()
label_annotator = sv.LabelAnnotator()

class myApp(Ui_MainWindow):
    def __init__(self):
        super().setupUi(MainWindow)
        self.modelDirectory = None
        self.model = None
        self.image = None
        # Initial button interaction
        self.initialSignal()

    def initialSignal(self):
        self.get_model_bt.clicked.connect(self.getDirmodel)
        self.pickImg_bt.clicked.connect(self.pickImage)
        self.predict_bt.clicked.connect(self.prepairPredict)
        self.saveresult_bt.clicked.connect(self.captureResult)

    def captureResult(self):
        if ready:
            now = dt.now()
            filename = now.strftime('B6xxxxxx_%d%m%Y_%H%M%S') + '.jpg'
            capture_save_dir = os.path.join(ROOT, 'results', filename)
            cv2.imwrite(capture_save_dir, cv2.cvtColor(self.annotated_frame, cv2.COLOR_BGR2RGB))
        else:
            print('Please start detection !')

    def prepairPredict(self):
        global ready
        if prepair_image and prepair_model:
            ready = True
        else:
            ready = False
            print('Please pick model and image before predict')
        if ready:
            self.predict()
        
    def predict(self):
        src_img = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)
        # .predict() ใช้ในกรณีที่ต้องการ Plot แบบไม่ใช้ Supervision
        # results = self.model.predict(source = src_img,
        #                              device = 0,
        #                              save = False,
        #                              conf = float(self.conf_slider.value() / 100),
        #                              imgsz = 640)
        
        # self.annotated_frame = results[0].plot()

        results = self.model(source = src_img, 
                             device = 0, 
                             save = False, 
                             conf = float(self.conf_slider.value() / 100),
                             imgsz = 640)[0]
        
        detections = sv.Detections.from_ultralytics(results)

        labels = [
                f'{class_id} | {class_name}: {float(confidence * 100):.2f} %'
                for class_id, class_name, confidence in zip(detections.class_id, detections['class_name'], detections.confidence)
                ] 
        
        # labels = []
        # for class_id, class_name, confidence in zip(detections.class_id, detections['class_name'], detections.confidence):
        #     label = f'{class_id} | {class_name}: {float(confidence * 100):.2f} %'
        #     labels.append(label)

        self.annotated_frame = circle_annotator.annotate(scene = src_img, 
                                                    detections = detections)
        self.annotated_frame = label_annotator.annotate(scene = self.annotated_frame, 
                                                   detections = detections, 
                                                   labels = labels)

        h, w, ch = self.annotated_frame.shape
        # Byte per line
        bytesperlines = ch * w
        # Set Pixmap
        qImg = QImage(self.annotated_frame.data, w, h, bytesperlines, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qImg)
        self.result_img.setScaledContents(True)
        # Set Pixamp to label
        self.result_img.setPixmap(pixmap)

    def pickImage(self):
        global prepair_image
        dialog = QFileDialog()
        pathImage = dialog.getOpenFileName(MainWindow, 
                                           'Selected image', 
                                           ROOT, 
                                           'Image (*.jpg *.jpeg)')[0]
        if pathImage != '':
            self.image = cv2.imread(pathImage)
            # get shape
            h, w, ch = self.image.shape
            # Byte per line
            bytesperlines = ch * w
            # Set Pixmap
            qImg = QImage(self.image.data, w, h, bytesperlines, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(qImg)
            self.based_img.setScaledContents(True)
            # Set Pixamp to label
            self.based_img.setPixmap(pixmap)
            prepair_image = True
        else:
            self.image = None
            prepair_image = False
            self.based_img.setText('Image')

    # Get the directory of the model
    def getDirmodel(self):
        global prepair_model
        dialog = QFileDialog()
        pathmodel = dialog.getOpenFileName(MainWindow, 'Selected weight file', ROOT, 'Weight file (*.pt)')[0]
        if pathmodel != '':
            # Store the directory of the model
            self.modelDirectory = pathmodel
            # Set Model
            self.model = YOLO(self.modelDirectory)
            prepair_model = True
        else:
            self.modelDirectory = None
            # Set model to None
            self.model = None
            prepair_model = False
        # Set the text of the label
        self.model_dir.setText(self.modelDirectory)

if __name__ == "__main__":
    obj = myApp()
    MainWindow.show()
    sys.exit(app.exec_())