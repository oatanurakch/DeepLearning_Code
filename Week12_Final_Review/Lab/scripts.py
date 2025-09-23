from ultralytics import YOLO
import cv2 
import os
import sys
from pathlib import Path
from datetime import datetime as dt

from PyQt5 import QtWidgets
from PyQt5.QtWidgets import *
from PyQt5.QtGui import QPixmap, QImage

import supervision as sv

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

ROOT = str(ROOT)

from ui.B6xxxxxx_ui import Ui_MainWindow
app = QtWidgets.QApplication(sys.argv)
MainWindow = QtWidgets.QMainWindow()

# image path
image_path = None

prepair_model = False

# Setup bounding box plot
color_annotator = sv.ColorAnnotator()
label_annotator = sv.LabelAnnotator(text_color = sv.Color.WHITE)

class myApp(Ui_MainWindow):

    def __init__(self):
        super().setupUi(MainWindow)
        # Model Directory
        self.modelDir = None
        # Image cv
        self.image = None
        # Signal initial
        self.initSignal()

    def initSignal(self):
        self.get_model_bt.clicked.connect(self.getDirmodel)
        self.pickImg_bt.clicked.connect(self.pickImage)
        self.saveresult_bt.clicked.connect(self.SavePredictResult)
        self.conf_slider.sliderReleased.connect(self.predict)
    
    def getDirmodel(self):
        global prepair_model
        dialog = QFileDialog()
        pathmodel = dialog.getOpenFileName(MainWindow, 'Selected weight file', ROOT, 'Weight file (*.pt)')[0]
        if pathmodel != '':
            # Store the directory of the model
            self.modelDirectory = pathmodel
            # Set Model
            self.model = YOLO(self.modelDirectory)
            # Change state for get model already
            prepair_model = True
        else:
            self.modelDirectory = None
            # Set model to None
            self.model = None
            # Change state for get model not ready
            prepair_model = False
        # Set the text of the label 
        self.model_dir.setText(self.modelDirectory)

    def pickImage(self):
        global image_path
        dialog = QFileDialog()
        image_path = dialog.getOpenFileName(MainWindow, 'Selected image', ROOT, 'Image file (*.jpg *.jpeg)')[0]
        if image_path != '':
            # Load the image
            self.image = cv2.imread(image_path)
            # Display the image
            pixmap = QPixmap(image_path)
            self.based_img.setScaledContents(True)
            self.based_img.setPixmap(pixmap)
            # Predict process
            self.predict()
        else:
            self.image = None

    def predict(self):

        if prepair_model and self.image is not None:
        
            # Convert color of
            src_img = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)

            # Predict process supervision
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

            detection_dict = {}
            for class_name in detections['class_name']:
                detection_dict[str(class_name)] = detection_dict.get(str(class_name), 0) + 1
                prepair_dict = {}
                prepair_dict[str(class_name)] = detection_dict.get(str(class_name), 0)

            txt_result = f'Image: {image_path.split('/')[-1]}\n' + ('-' * 30) + '\n'
            for key, val in detection_dict.items():
                txt_result += f'Found: {key} --> {val}\n'

            self.annotated_frame = color_annotator.annotate(scene = src_img,
                                                            detections = detections)
            
            self.annotated_frame = label_annotator.annotate(scene = self.annotated_frame, 
                                                            detections = detections, 
                                                            labels = labels)

            # Update to GUI
            self.updatetogui(annotated_frame = self.annotated_frame, txt_result = txt_result)

            # Check auto save
            if self.auto_save.isChecked():
                self.SavePredictResult()

        else:
            print('Please selected model and image before change slider !')

    def updatetogui(self, annotated_frame, txt_result):
        # get shape
        h, w, ch = annotated_frame.shape
        # Byte per line
        bytesperlines = ch * w
        # Set Pixmap
        qImg = QImage(annotated_frame.data, w, h, bytesperlines, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qImg)
        self.result_img.setScaledContents(True)
        # Set Pixamp to label
        self.result_img.setPixmap(pixmap)
        # Update txt result to PlainTextEdit
        self.log_result.setPlainText(txt_result)

    def SavePredictResult(self):
        if prepair_model:
            now = dt.now()
            filename = now.strftime('B6xxxxxx_%d%m%Y_%H%M%S') + '.jpg'
            capture_save_dir = os.path.join(ROOT, 'results', filename)
            cv2.imwrite(capture_save_dir, cv2.cvtColor(self.annotated_frame, cv2.COLOR_BGR2RGB))
            print(f'Save image to: {capture_save_dir}')
        elif not(prepair_model):
            print('Please pick model and image before predict')

if __name__ == '__main__':
    obj = myApp()
    MainWindow.show()
    sys.exit(app.exec_())