"""Video decoding, temporal buffering, and annotation."""
from collections import deque
from pathlib import Path
import cv2
import pandas as pd
import numpy as np

COLUMNS = ['frame','time_seconds','status','pattern','positions','gap1','gap2','x1','y1','x2','y2','confidence','class_id']

def read_window(path, start=0):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened(): raise ValueError('The video could not be opened.')
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        frames = []
        for _ in range(9):
            ok, image = cap.read()
            if not ok: raise ValueError('The requested window requires nine decodable frames.')
            frames.append(image)
        return frames
    finally: cap.release()


def process_video(source, output, detector, confidence, progress=lambda *args: None, max_frames=None):
    cap = cv2.VideoCapture(str(source))
    writer = None
    records, window = [], deque(maxlen=10)
    count = 0
    try:
        if not cap.isOpened(): raise ValueError('The video could not be opened.')
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0: raise ValueError('The video has no valid frame rate.')
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames is not None:
            total = min(total,max_frames) if total > 0 else max_frames
        while max_frames is None or count < max_frames:
            ok, frame = cap.read()
            if not ok: break
            count += 1
            if writer is None:
                h,w = frame.shape[:2]
                writer = cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
                if not writer.isOpened(): raise RuntimeError('Unable to open MP4 output encoder.')
            window.append(frame.copy())
            base = {'frame':count,'time_seconds':(count-1)/fps}
            row = None
            if len(window) < 9:
                records.append({**base,'status':'warming_up'})
                cv2.putText(frame,'Buffering temporal window',(8,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,255),1)
            else:
                frames = list(window)
                boxes,row,_ = detector.predict(frames[-9:],confidence,frames[0] if len(frames)==10 else None)
                positions = row['offs']+1
                gaps = np.diff(positions)
                base.update(pattern=row['gap'],positions=','.join(map(str,positions)),gap1=int(gaps[0]),gap2=int(gaps[1]))
                if not len(boxes): records.append({**base,'status':'no_detection'})
                for x1,y1,x2,y2,conf,cls in boxes:
                    records.append({**base,'status':'detected','x1':x1,'y1':y1,'x2':x2,'y2':y2,'confidence':conf,'class_id':int(cls)})
                    cv2.rectangle(frame,(int(x1),int(y1)),(int(x2),int(y2)),(80,255,100),2)
                    cv2.putText(frame,f'UAV {conf:.2f}',(int(x1),max(14,int(y1)-4)),cv2.FONT_HERSHEY_SIMPLEX,.45,(80,255,100),1)
            writer.write(frame)
            progress(count,total,frame,row)
        if count < 9: raise ValueError('The video must contain at least nine decodable frames.')
        return pd.DataFrame.from_records(records,columns=COLUMNS)
    finally:
        cap.release()
        if writer is not None: writer.release()
