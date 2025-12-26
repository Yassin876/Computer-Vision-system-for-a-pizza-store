import cv2
import json

cap=cv2.VideoCapture(r"C:\Users\ZBOOK\OneDrive\Desktop\pizza_scooper_project\test_data\Sah w b3dha ghalt_2.mp4")
ret,frame = cap.read()

if ret:
    roi=cv2.selectROI("select roi",frame,fromCenter=False,showCrosshair=True)
    x,y,w,h=roi
    protein_roi={'x1':x,'y1':y,'x2':x+w,'y2':y+h}
    print("ROI saved:",protein_roi)
    with open("C:/Users/ZBOOK/OneDrive/Desktop/pizza_scooper_project/rois/protein_roi.json","w") as f:
        json.dump({"protein_roi":protein_roi},f)
    cv2.destroyAllWindows()
    cap.release()
