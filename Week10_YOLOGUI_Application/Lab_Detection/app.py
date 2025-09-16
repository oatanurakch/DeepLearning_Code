from ultralytics import YOLO
import cv2 
import numpy as np
import sys
from pathlib import Path
from time import sleep
from datetime import datetime as dt
import os

from PyQt5 import QtWidgets
from PyQt5.QtWidgets import *
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import QObject, QThread, pyqtSignal

import supervision as sv

# Get the root path of the project
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0] # Path to the root folder of the project
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

ROOT = str(ROOT)

from ui.yologui import Ui_MainWindow
app = QtWidgets.QApplication(sys.argv)
MainWindow = QtWidgets.QMainWindow()

# Source selected from GUI
source_data = 'webcam'

# Video Directory
video_path = None

# State running
staterunning = False

# image for save to capture
result_img = None

# QThread for update frame from camera
class UpdateFrameCV2(QObject):
    frameread = pyqtSignal(np.ndarray)

    def run(self):
         
        # Setup Video Capture
        if source_data == 'webcam':
            capHardware = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        elif source_data == 'video':
            capHardware = cv2.VideoCapture(video_path)

        try:
            while capHardware.isOpened() and staterunning:
                ret, frame = capHardware.read()
                if ret:
                    self.frameread.emit(frame)
                    sleep(0.1)
                else:
                    break
        finally:
            capHardware.release()

        
            
class myApp(Ui_MainWindow):
    def __init__(self):
        super().setupUi(MainWindow)
        # Selected model
        self.modelDirectory = None
        # initial conf
        self.conf = self.conf_slider.value() / 100
        # initial plot mode
        self.plotselect = int(self.plotmode.currentIndex())
        # Disable load video button
        self.loadvideo_bt.setEnabled(False)
        # initial save video
        self.is_save = False
        # Initial button interaction
        self.initialSignal()

    # Initial button interaction
    def initialSignal(self):
        # Load model button
        self.Loadmodelbt.clicked.connect(self.getDirmodel)
        # Start button
        self.startbt.clicked.connect(self.PrepairPredictProcess)
        # Confidence slider
        self.conf_slider.sliderReleased.connect(self.updateConfidence)
        # Stop button
        self.stopbt.clicked.connect(self.stopProcess)
        # Update plot mode
        self.plotmode.currentIndexChanged.connect(self.updatePlotMode)
        # Signal when update radio button
        self.webcam_bt.clicked.connect(self.sourceModeSelected)
        self.videofile_bt.clicked.connect(self.sourceModeSelected)
        # Load video from local
        self.loadvideo_bt.clicked.connect(self.getDirvideo)
        # Capture button
        self.capture_bt.clicked.connect(self.captureResult)
        # Record detection result bt
        self.record_bt.clicked.connect(self.savevideoState)

    # Chage state for save video to result video
    def savevideoState(self):
        if staterunning and result_img is not None:
            self.is_save = not(self.is_save)

        if self.is_save:
            # Variable for store video
            now = dt.now()
            filename = now.strftime('%d%m%Y_%H%M%S') + '.mp4'
            filename_dir = os.path.join(ROOT, 'runs', filename)
            self.cv2_writer = cv2.VideoWriter(filename_dir, cv2.VideoWriter_fourcc(*'MP4V'), 10, (result_img.shape[1], result_img.shape[0]))

    # Capture detection result
    def captureResult(self):
        if result_img is not None:
            now = dt.now()
            filename = now.strftime('%d%m%Y_%H%M%S') + '.jpg'
            capture_save_dir = os.path.join(ROOT, 'capture', filename)
            cv2.imwrite(capture_save_dir, cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
        else:
            print('Please start detection !')

    # Change source 
    def sourceModeSelected(self):
        global source_data
        if self.webcam_bt.isChecked():
            source_data = 'webcam'
            self.loadvideo_bt.setEnabled(False)
        elif self.videofile_bt.isChecked():
            source_data = 'video'
            self.loadvideo_bt.setEnabled(True)

    # Get the directory of the model
    def getDirmodel(self):
        global staterunning
        dialog = QFileDialog()
        pathmodel = dialog.getOpenFileName(MainWindow, 'Selected weight file', ROOT, 'Weight file (*.pt)')[0]
        if pathmodel != '':
            # Store the directory of the model
            self.modelDirectory = pathmodel
            # Set Model
            self.model = YOLO(self.modelDirectory)
            staterunning = True
        else:
            self.modelDirectory = None
            # Set model to None
            self.model = None
        # Set the text of the label
        self.dir_show.setText(self.modelDirectory)

    # Get video directory
    def getDirvideo(self):
        global video_path
        dialog = QFileDialog()
        pathVideo = dialog.getOpenFileName(MainWindow, 'Selected video file', ROOT, 'Video file (*.mp4 *.mkv)')[0]
        if pathVideo != '':
            # Store the directory of the model
            video_path = pathVideo
        else:
            video_path = None
        # Set the text to the directory in gui
        self.video_dir.setText(video_path)

    # Start detection
    def PrepairPredictProcess(self):
        if staterunning:
            # Set QThread
            self.threadUpdateFrame = QThread()
            self.workerThreadUpdate = UpdateFrameCV2()
            self.workerThreadUpdate.moveToThread(self.threadUpdateFrame)
            self.threadUpdateFrame.started.connect(self.workerThreadUpdate.run)
            self.workerThreadUpdate.frameread.connect(self.UpdatePredict)
            # Start detect
            self.threadUpdateFrame.start()
        else:
            print('Please select model first')

    # update confidence
    def updateConfidence(self): 
        self.conf = int(self.conf_slider.value()) / 100

    # Update plot mode
    def updatePlotMode(self):
        self.plotselect = int(self.plotmode.currentIndex())

    # Update predict
    def UpdatePredict(self, src_img):
        if staterunning:
            # Convert color
            src_img = cv2.cvtColor(src_img, cv2.COLOR_BGR2RGB)
            # Predict process
            results = self.model(source = src_img, 
                                device = 0, 
                                save = False, 
                                conf = self.conf,
                                imgsz = 640)[0]
            
            # Get detection result from supervision
            detections = sv.Detections.from_ultralytics(results)
            # Plot result
            self.BoundingBoxPlot(img = src_img, 
                                 detections = detections)
            # Append text detection result to QPlainTextEdit (resulttext)
            self.updateResultText(detections)

        else:
            self.resultdisplay.setText('Result Display')

    # Plot result bounding box following with plot mode selection
    def BoundingBoxPlot(self, img, detections):
            
            # Create object from BoxAnnotator and LabelAnnotator
            box_annotator = sv.BoxAnnotator()
            label_annotator = sv.LabelAnnotator()

            if self.plotselect == 0:
                annotated_image = box_annotator.annotate(scene = img, 
                                                        detections = detections)
                annotated_image = label_annotator.annotate(scene = annotated_image, 
                                                        detections = detections)
            elif self.plotselect == 1:
                # Extract label and confidence
                labels = [
                    f'{class_name}: {int(confidence * 100)} %'
                    for class_name, confidence in zip(detections['class_name'], detections.confidence)
                    ]   
                annotated_image = box_annotator.annotate(scene = img, 
                                                         detections = detections)
                annotated_image = label_annotator.annotate(scene = annotated_image, 
                                                           detections = detections, 
                                                           labels = labels)
            elif self.plotselect == 2:

                labels = [
                    f'{class_name}'
                    for class_name in detections['class_name']
                    ]   

                detection_dict = {}
                labels_list = []
                for class_name in detections['class_name']:
                    detection_dict[str(class_name)] = detection_dict.get(str(class_name), 0) + 1
                    prepair_dict = {}
                    prepair_dict[str(class_name)] = detection_dict.get(str(class_name), 0)
                    labels_list.append(prepair_dict)
                
                labels_plotting = []
                for idx in range(len(labels_list)):
                    labels_plotting.append(f'{labels[idx]}: {labels_list[idx].get(labels[idx], 0)}')

                annotated_image = box_annotator.annotate(scene = img, 
                                                         detections = detections)
                annotated_image = label_annotator.annotate(scene = annotated_image, 
                                                           detections = detections, 
                                                           labels = labels_plotting)
            # get shape
            h, w, ch = annotated_image.shape
            # Byte per line
            bytesperlines = ch * w
            # Set Pixmap
            qImg = QImage(annotated_image.data, w, h, bytesperlines, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(qImg)
            # Set Pixamp to label
            self.resultdisplay.setPixmap(pixmap)

            # Global image for save 
            global result_img
            result_img = annotated_image

            # Save video detection
            if self.is_save:
                self.cv2_writer.write(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))

    # Update text result
    def updateResultText(self, detections):
        # Clear text
        self.resulttext.clear()
        detection_dict = {}
        result_str = ''
        for class_name in detections['class_name']:
            detection_dict[str(class_name)] = detection_dict.get(class_name, 0) + 1
        for key, val in detection_dict.items():
            result_str += f'{key}: {val}\n'
        self.resulttext.setPlainText(result_str)

    # Stop detection process
    def stopProcess(self):
        global staterunning
        global video_path
        global result_img
        # if state is running
        if staterunning:
            # Stop thread
            self.threadUpdateFrame.quit()
            # Set state to False
            staterunning = False
            # Clear model
            self.model = None
            # Clear directory
            self.modelDirectory = None
            # Set text of label
            self.dir_show.setText(self.modelDirectory)
            # Reset result display
            self.resultdisplay.setText('Result Display')
            # Clear result text
            self.resulttext.clear()
            # Clear video directory
            video_path = None
            self.video_dir.setText('')
            # Reset result_img
            result_img = None
            # Reset is_save video
            self.is_save = False
            # Reset cv2_writer
            self.cv2_writer.release()
        else:
            print('Please start detection first')

if __name__ == '__main__':
    obj = myApp()
    MainWindow.show()
    sys.exit(app.exec_())