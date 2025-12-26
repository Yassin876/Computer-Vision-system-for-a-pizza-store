import cv2
import numpy as np
from scipy.spatial.distance import cosine, euclidean
from collections import deque

class KalmanTracker:
    """Kalman Filter للتنبؤ بموقع الإيد"""
    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0],
                                               [0, 1, 0, 0]], np.float32)
        self.kf.transitionMatrix = np.array([[1, 0, 1, 0],
                                              [0, 1, 0, 1],
                                              [0, 0, 1, 0],
                                              [0, 0, 0, 1]], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        self.initialized = False
    
    def update(self, center):
        """تحديث الـ Kalman بموقع جديد"""
        measurement = np.array([[np.float32(center[0])], [np.float32(center[1])]])
        
        if not self.initialized:
            self.kf.statePre = np.array([[np.float32(center[0])],
                                         [np.float32(center[1])],
                                         [0], [0]], np.float32)
            self.kf.statePost = np.array([[np.float32(center[0])],
                                          [np.float32(center[1])],
                                          [0], [0]], np.float32)
            self.initialized = True
        
        self.kf.correct(measurement)
    
    def predict(self):
        """التنبؤ بالموقع التالي"""
        prediction = self.kf.predict()
        return (int(prediction[0]), int(prediction[1]))


class HandReID:
    def __init__(self, max_lost_frames=50, distance_threshold=200, feature_threshold=0.3):
        """
        نظام Re-ID متقدم مع Kalman Filter و Aggressive Matching
        """
        self.stable_tracks = {}
        self.yolo_to_stable = {}
        self.next_stable_id = 1
        self.max_lost_frames = max_lost_frames
        self.distance_threshold = distance_threshold
        self.feature_threshold = feature_threshold
        self.feature_history_size = 5
        
    def extract_features(self, frame, box):
        """استخراج features محسّنة"""
        try:
            x1, y1, x2, y2 = map(int, box)
            
            h, w = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            if x2 <= x1 or y2 <= y1:
                return None
                
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                return None
            
            crop_resized = cv2.resize(crop, (64, 64))
            
            # Color histogram في HSV
            crop_hsv = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2HSV)
            hist_h = cv2.calcHist([crop_hsv], [0], None, [16], [0, 180])
            hist_s = cv2.calcHist([crop_hsv], [1], None, [16], [0, 256])
            hist_v = cv2.calcHist([crop_hsv], [2], None, [16], [0, 256])
            
            hist_h = cv2.normalize(hist_h, hist_h).flatten()
            hist_s = cv2.normalize(hist_s, hist_s).flatten()
            hist_v = cv2.normalize(hist_v, hist_v).flatten()
            
            # Texture features
            crop_gray = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2GRAY)
            texture_mean = np.mean(crop_gray)
            texture_std = np.std(crop_gray)
            
            # Edge features
            edges = cv2.Canny(crop_gray, 50, 150)
            edge_density = np.sum(edges > 0) / edges.size
            
            # Shape features
            aspect_ratio = (x2 - x1) / max(1, (y2 - y1))
            area = (x2 - x1) * (y2 - y1)
            normalized_area = area / (w * h)
            
            features = np.concatenate([
                hist_h,
                hist_s, 
                hist_v,
                [texture_mean / 255.0, texture_std / 255.0],
                [edge_density],
                [aspect_ratio, normalized_area]
            ])
            
            return features
            
        except Exception as e:
            return None
    
    def calculate_similarity(self, track_data, features, center):
        """حساب تشابه محسّن"""
        
        # Feature similarity
        feature_scores = []
        for old_features in track_data['feature_history']:
            if old_features is not None and features is not None:
                try:
                    sim = 1 - cosine(old_features, features)
                    feature_scores.append(sim)
                except:
                    pass
        
        if len(feature_scores) == 0:
            feature_sim = 0.0
        else:
            feature_sim = max(feature_scores)
        
        # Position similarity with Kalman
        predicted_pos = track_data['kalman'].predict()
        predicted_distance = euclidean(center, predicted_pos)
        last_distance = euclidean(center, track_data['last_pos'])
        distance = min(predicted_distance, last_distance)
        
        position_sim = max(0, 1 - (distance / self.distance_threshold))
        
        # Velocity consistency
        if len(track_data['position_history']) >= 2:
            last_pos = track_data['position_history'][-1]
            prev_pos = track_data['position_history'][-2]
            
            prev_velocity = (last_pos[0] - prev_pos[0], last_pos[1] - prev_pos[1])
            curr_velocity = (center[0] - last_pos[0], center[1] - last_pos[1])
            
            if np.linalg.norm(prev_velocity) > 0 and np.linalg.norm(curr_velocity) > 0:
                velocity_sim = np.dot(prev_velocity, curr_velocity) / (
                    np.linalg.norm(prev_velocity) * np.linalg.norm(curr_velocity)
                )
                velocity_sim = max(0, velocity_sim)
            else:
                velocity_sim = 0.5
        else:
            velocity_sim = 0.5
        
        # Combined score
        score = (feature_sim * 0.5 + 
                position_sim * 0.35 + 
                velocity_sim * 0.15)
        
        return score, {
            'feature_sim': feature_sim,
            'position_sim': position_sim,
            'velocity_sim': velocity_sim,
            'distance': distance
        }
    
    def update(self, frame, yolo_id, box, center):
        """تحديث مع AGGRESSIVE Re-ID - بيدور على matches في كل الـ tracks"""
        
        features = self.extract_features(frame, box)
        
        # لو YOLO ID معروف عندنا
        if yolo_id in self.yolo_to_stable:
            stable_id = self.yolo_to_stable[yolo_id]
            
            self.stable_tracks[stable_id]['kalman'].update(center)
            self.stable_tracks[stable_id]['feature_history'].append(features)
            self.stable_tracks[stable_id]['position_history'].append(center)
            
            self.stable_tracks[stable_id].update({
                'last_pos': center,
                'last_box': box,
                'frames_lost': 0,
                'last_yolo_id': yolo_id
            })
            
            return stable_id
        
        # AGGRESSIVE MODE: ابحث في كل الـ tracks (حتى النشطة!)
        best_match = None
        best_score = self.feature_threshold
        best_details = None
        
        for stable_id, track_data in self.stable_tracks.items():
            # تجاهل الـ tracks القديمة جداً فقط
            if track_data['frames_lost'] > self.max_lost_frames:
                continue
            
            # حساب التشابه
            score, details = self.calculate_similarity(track_data, features, center)
            
            # لو الـ track نشط حالياً (frames_lost == 0)
            # لازم يكون Score عالي جداً علشان نعتبره نفس الإيد
            if track_data['frames_lost'] == 0:
                # لازم Score أعلى من 0.7 علشان نقول دي نفس الإيد النشطة
                if score < 0.7:
                    continue
                # ولازم المسافة قريبة جداً (نفس الإيد مش ممكن تبقى بعيدة)
                if details['distance'] > 100:
                    continue
            
            if score > best_score:
                best_score = score
                best_match = stable_id
                best_details = details
        
        # لو لقينا match قوي
        if best_match is not None:
            stable_id = best_match
            
            # لو كان في YOLO ID تاني mapped لنفس الـ stable ID، امسحه
            old_yolo_ids = [k for k, v in self.yolo_to_stable.items() if v == stable_id]
            for old_yolo in old_yolo_ids:
                if old_yolo != yolo_id:
                    del self.yolo_to_stable[old_yolo]
            
            self.yolo_to_stable[yolo_id] = stable_id
            
            self.stable_tracks[stable_id]['kalman'].update(center)
            self.stable_tracks[stable_id]['feature_history'].append(features)
            self.stable_tracks[stable_id]['position_history'].append(center)
            
            self.stable_tracks[stable_id].update({
                'last_pos': center,
                'last_box': box,
                'frames_lost': 0,
                'last_yolo_id': yolo_id
            })
            
            print(f"MATCHED: Y{yolo_id}→S{stable_id} | Score:{best_score:.2f} | "
                  f"Feat:{best_details['feature_sim']:.2f} Pos:{best_details['position_sim']:.2f} "
                  f"Dist:{best_details['distance']:.0f}px | Lost:{self.stable_tracks[stable_id].get('was_lost', 0)}f")
            
            return stable_id
        
        # إنشاء stable ID جديد (فقط لو مفيش match)
        stable_id = self.next_stable_id
        self.next_stable_id += 1
        
        kalman = KalmanTracker()
        kalman.update(center)
        
        feature_history = deque(maxlen=self.feature_history_size)
        feature_history.append(features)
        
        position_history = deque(maxlen=10)
        position_history.append(center)
        
        self.yolo_to_stable[yolo_id] = stable_id
        self.stable_tracks[stable_id] = {
            'last_pos': center,
            'last_box': box,
            'frames_lost': 0,
            'was_lost': 0,
            'last_yolo_id': yolo_id,
            'kalman': kalman,
            'feature_history': feature_history,
            'position_history': position_history
        }
        
        print(f"NEW TRACK: S{stable_id} (Y{yolo_id}) at {center}")
        
        return stable_id
    
    def cleanup(self):
        """تنظيف محسّن مع tracking للـ lost frames"""
        current_yolo_ids = set(self.yolo_to_stable.keys())
        
        for stable_id in list(self.stable_tracks.keys()):
            track_data = self.stable_tracks[stable_id]
            last_yolo_id = track_data.get('last_yolo_id')
            
            if last_yolo_id not in current_yolo_ids:
                track_data['frames_lost'] += 1
                track_data['was_lost'] = track_data['frames_lost']
            else:
                track_data['was_lost'] = 0
            
            # حذف القديمة جداً فقط
            if track_data['frames_lost'] > self.max_lost_frames * 3:
                del self.stable_tracks[stable_id]
                self.yolo_to_stable = {
                    k: v for k, v in self.yolo_to_stable.items() 
                    if v != stable_id
                }
                print(f"DELETED: S{stable_id} (lost {track_data['frames_lost']}f)")