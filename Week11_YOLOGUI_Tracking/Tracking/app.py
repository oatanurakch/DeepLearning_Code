from ultralytics import YOLO
import cv2 
import numpy as np
import sys
from pathlib import Path
from time import sleep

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

# Path for stored video
video_path = None

# Variable for stored prepair_model
prepair_model = False

# Variable for stored prepair_video
prepair_video = False

# variable ready for state predict process
ready = False

# Initial trace tracking and annotator
tracker = sv.ByteTrack()
box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()
trace_annotator = sv.TraceAnnotator()

# Dictionary for stored previous position
previous_positions = {}

# Y for create line
line_y = 470

# Variable for counter
counter_in = 0
counter_out = 0

# QThread for reading video
class UpdateFrameCV2(QObject):
    frameread = pyqtSignal(np.ndarray)

    def run(self):
        
        cap = cv2.VideoCapture(video_path)

        try:
            while cap.isOpened() and ready:
                ret, frame = cap.read()
                if ret:
                    self.frameread.emit(frame)
                    sleep(0.05)
                else:
                    break
        finally:
            cap.release()

class myApp(Ui_MainWindow):

    def __init__(self):
        super().setupUi(MainWindow)
        # Selected model
        self.modelDirectory = None
        # Filter object id
        self.filter_class_detection = []
        # Initial button interaction
        self.initialSignal()
        
    # Initial button interaction
    def initialSignal(self):
        # Load model button
        self.Loadmodelbt.clicked.connect(self.getDirmodel)
        # Load video from local
        self.Loadvideo_bt.clicked.connect(self.getDirvideo)
        # Start button
        self.startbt.clicked.connect(self.PrepairPredictProcess)
        # Stop button
        self.stopbt.clicked.connect(self.stopProcess)
        # Checkbox signal
        self.car_cb.stateChanged.connect(lambda: self.filter_item_change('car'))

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
            # Change state for get model already
            prepair_model = True
        else:
            self.modelDirectory = None
            # Set model to None
            self.model = None
            # Change state for get model not ready
            prepair_model = False
        # Set the text of the label
        self.dir_show.setText(self.modelDirectory)

    # Get video directory
    def getDirvideo(self):
        global video_path
        global prepair_video
        dialog = QFileDialog()
        pathVideo = dialog.getOpenFileName(MainWindow, 'Selected video file', ROOT, 'Video file (*.mp4 *.mkv)')[0]
        if pathVideo != '':
            # Store the directory of the model
            video_path = pathVideo
            # Change state for check video already
            prepair_video = True
            # Set video information to GUI
            self.video_info_text.setText(str(sv.VideoInfo.from_video_path(video_path)))
        else:
            video_path = None
            # Change state for check video not ready
            prepair_video = False
        # Set the text to the directory in gui
        self.video_dir_show.setText(video_path)

    # Filter detection
    def filter_item_change(self, checkbox_item):

        if checkbox_item == 'car':
            if self.car_cb.isChecked():
                for key, val in self.model.names.items():
                    if val == self.car_cb.text().lower():
                        self.filter_class_detection.append(key)
            elif not(self.car_cb.isChecked()):
                for key, val in self.model.names.items():
                    if val == self.car_cb.text().lower():
                        self.filter_class_detection.remove(key)
        
    # Start detection
    def PrepairPredictProcess(self):
        global ready
        if prepair_video and prepair_model:
            ready = True
        else:
            ready = False
            print('Please picking model and video before start !')
        if ready:
            # Set QThread
            self.threadUpdateFrame = QThread()
            self.workerThreadUpdate = UpdateFrameCV2()
            self.workerThreadUpdate.moveToThread(self.threadUpdateFrame)
            self.threadUpdateFrame.started.connect(self.workerThreadUpdate.run)
            self.workerThreadUpdate.frameread.connect(self.UpdatePredict)
            # Start detect
            self.threadUpdateFrame.start()
    
    # Callback for tracking
    def callback(self, src_img, detections):

        global previous_positions
        global counter_in
        global counter_out

        detections = tracker.update_with_detections(detections)
        try:
            labels = [f"#{tracker_id} {class_name}"for class_name, tracker_id in zip(detections.data["class_name"], detections.tracker_id)]
        except:
            return src_img.copy()

        ## Loop for extract position of object
        for xyxy, track_id in zip(detections.xyxy, detections.tracker_id):
            x1, y1, x2, y2 = xyxy
            # Calculate centroid 
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            if track_id not in previous_positions:
                previous_positions[track_id] = cy
                continue
            # Get previous cy per track_id
            prev_cy = previous_positions[track_id]
            # Checking between current_cy and previous_cy
            if prev_cy < line_y and cy >= line_y:
                counter_in += 1
            elif prev_cy > line_y and cy <= line_y:
                counter_out += 1
            # Update current_cy per track_id
            previous_positions[track_id] = cy
        
        annotated_frame = src_img.copy()
        annotated_frame = trace_annotator.annotate(annotated_frame, detections = detections)
        annotated_frame = box_annotator.annotate(annotated_frame, detections = detections)
        annotated_frame = label_annotator.annotate(annotated_frame, detections = detections, labels = labels)
        return annotated_frame

    
    # Update predict process
    def UpdatePredict(self, src_img):

        # Convert color
        src_img = cv2.cvtColor(src_img, cv2.COLOR_BGR2RGB)
        # Predict process
        results = self.model(source = src_img, 
                            device = 0, 
                            save = False, 
                            conf = 0.6,
                            imgsz = 640)[0]
        
        # Get detection result from supervision
        detections = sv.Detections.from_ultralytics(results)

        # Draw line used for counting object crossing the line
        cv2.line(src_img, (0, line_y), (src_img.shape[1], line_y), (255, 255, 255), 2)

        # Add Filter 
        if self.filter_class_detection != []:
            detections = detections[detections.class_id == self.filter_class_detection[0]]
        
        # Callback function for tracking
        annotated_frame = self.callback(src_img = src_img, 
                                        detections = detections)
        
        # get shape
        h, w, ch = annotated_frame.shape
        # Byte per line
        bytesperlines = ch * w
        # Set Pixmap
        qImg = QImage(annotated_frame.data, w, h, bytesperlines, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qImg)
        self.resultdisplay.setScaledContents(True)
        # Set Pixamp to label
        self.resultdisplay.setPixmap(pixmap)
        # Update counter_in and counter_out to QDisplay
        self.in_lcd.display(int(counter_in))
        self.out_lcd.display(int(counter_out))

    # Stop detection process
    def stopProcess(self):
        global ready
        global prepair_model
        global prepair_video
        global video_path
        global previous_positions
        global counter_in
        global counter_out
        # if ready is running
        if ready:
            # Stop thread
            self.threadUpdateFrame.quit()
            # Set state to False
            ready = False
            # Reset prepair_video and prepair_model
            prepair_model = False
            prepair_video = False
            # Clear model
            self.model = None
            # Clear directory
            self.modelDirectory = None
            # Set text of label
            self.dir_show.setText(self.modelDirectory)
            # Reset result display
            self.resultdisplay.setText('Result Display')
            # Clear video directory
            video_path = None
            self.video_dir_show.setText('')
            # Reset counting display
            self.in_lcd.display(0)
            self.out_lcd.display(0)
            # Reset previous_cy
            previous_positions = {}
            # Reset counter
            counter_in = counter_out = 0
        else:
            print('Please start detection first')

if __name__ == '__main__':
    obj = myApp()
    MainWindow.show()
    sys.exit(app.exec_())