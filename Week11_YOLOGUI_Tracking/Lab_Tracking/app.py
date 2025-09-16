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
box_annotator = sv.BoxCornerAnnotator()
label_annotator = sv.LabelAnnotator()

# Dictionary for stored previous position
previous_positions = {}

# end of line pos
x1_line = y1_line = x2_line = y2_line = 0

# Variable for counter
count_product = 0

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

        global x1_line
        global x2_line
        global y1_line
        global y2_line

        super().setupUi(MainWindow)
        # Selected model
        self.modelDirectory = None
        # Filter object id
        self.filter_class_detection = []
        # Initial button interaction
        self.initialSignal()
        # initial x1, y1, x2 and y2 pos
        x1_line, y1_line, x2_line, y2_line = int(self.x1.text()), int(self.y1.text()), int(self.x2.text()), int(self.y2.text())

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
        # Update line button
        self.upd_line.clicked.connect(self.updateEndOfLine)

    # Update line of counting object
    def updateEndOfLine(self):
        global x1_line
        global x2_line
        global y1_line
        global y2_line
        x1_line, y1_line, x2_line, y2_line = int(self.x1.text()), int(self.y1.text()), int(self.x2.text()), int(self.y2.text())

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
        global count_product
        
        detections = tracker.update_with_detections(detections)

        try:
            labels = [
                f"#{tracker_id} {class_name}"
                for class_name, tracker_id in zip(detections.data["class_name"], detections.tracker_id)
                ]
        except:
            return src_img.copy()
        
        ## Loop for extract position of object
        for xyxy, track_id in zip(detections.xyxy, detections.tracker_id):

            x1, y1, x2, y2 = xyxy

            # Calculate centroid 
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

            if self.l_to_r.isChecked():
                if track_id not in previous_positions:
                    previous_positions[track_id] = cx
                    continue
        
                # Get previous cy per track_id
                prev_cx = previous_positions[track_id]
                if prev_cx < x1_line and cx >= x1_line:
                    count_product += 1

                # Update current_cx per track_id
                previous_positions[track_id] = cx

            elif self.t_to_b.isChecked():
                if track_id not in previous_positions:
                    previous_positions[track_id] = cy
                    continue
                # Get previous cy per track_id
                prev_cy = previous_positions[track_id]

                # Checking between current_cy and previous_cy
                if prev_cy < y1_line and cy >= y1_line and x1_line <=cx <= x2_line :
                    count_product += 1

                # Update current_cy per track_id
                previous_positions[track_id] = cy

        annotated_frame = src_img.copy()
        
        annotated_frame = box_annotator.annotate(annotated_frame, 
                                                 detections = detections)
        
        annotated_frame = label_annotator.annotate(annotated_frame, 
                                                   detections = detections, 
                                                   labels = labels)
        return annotated_frame
    
    # Update predict processdw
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
        cv2.line(src_img, (x1_line, y1_line), (x2_line, y2_line), (0, 255, 0), 4)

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
        # Update count_product and counter_out to QDisplay
        self.count_dp.display(int(count_product))

    # Stop detection process
    def stopProcess(self):
        global ready
        global prepair_model
        global prepair_video
        global video_path
        global previous_positions
        global count_product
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
            self.count_dp.display(0)
            # Reset previous_cy
            previous_positions = {}
            # Reset counter
            count_product = 0
        else:
            print('Please start detection first')

if __name__ == '__main__':
    obj = myApp()
    MainWindow.show()
    sys.exit(app.exec_())