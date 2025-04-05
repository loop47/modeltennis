import torchvision
import cv2
import torch
from court_reference import CourtReference
from scipy import signal
import numpy as np
from scipy.spatial import distance
from tqdm import tqdm

class PersonDetector():
    def __init__(self, dtype=torch.FloatTensor):
        self.detection_model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights='FasterRCNN_ResNet50_FPN_Weights.COCO_V1')
        self.detection_model = self.detection_model.to(dtype)
        self.detection_model.eval()
        self.dtype = dtype
        self.court_ref = CourtReference()
        self.ref_top_court = self.court_ref.get_court_mask(2)
        self.ref_bottom_court = self.court_ref.get_court_mask(1)
        self.point_person_top = None
        self.point_person_bottom = None
        self.counter_top = 0
        self.counter_bottom = 0

        
    def detect(self, image, person_min_score=0.85): 
        PERSON_LABEL = 1
        frame_tensor = image.transpose((2, 0, 1)) / 255
        frame_tensor = torch.from_numpy(frame_tensor).unsqueeze(0).float().to(self.dtype)
        
        with torch.no_grad():
            preds = self.detection_model(frame_tensor)
            
        persons_boxes = []
        probs = []
        for box, label, score in zip(preds[0]['boxes'][:], preds[0]['labels'], preds[0]['scores']):
            if label == PERSON_LABEL and score > person_min_score:    
                persons_boxes.append(box.detach().cpu().numpy())
                probs.append(score.detach().cpu().numpy())
        return persons_boxes, probs
    
    def detect_top_and_bottom_players(self, image, inv_matrix, filter_players=False):
        matrix = cv2.invert(inv_matrix)[1]
        mask_top_court = cv2.warpPerspective(self.ref_top_court, matrix, image.shape[1::-1])
        mask_bottom_court = cv2.warpPerspective(self.ref_bottom_court, matrix, image.shape[1::-1])
        person_bboxes_top, person_bboxes_bottom = [], []

        bboxes, probs = self.detect(image, person_min_score=0.85)
        if len(bboxes) > 0:
            person_points = [[int((bbox[2] + bbox[0]) / 2), int(bbox[3])] for bbox in bboxes] #下侧包围框中心点
            person_bboxes = list(zip(bboxes, person_points))
  
            person_bboxes_top = [pt for pt in person_bboxes if mask_top_court[pt[1][1]-1, pt[1][0]] == 1]
            person_bboxes_bottom = [pt for pt in person_bboxes if mask_bottom_court[pt[1][1] - 1, pt[1][0]] == 1]

            if filter_players:
                person_bboxes_top, person_bboxes_bottom = self.filter_players(person_bboxes_top, person_bboxes_bottom,
                                                                              matrix)
            else: # 对网球不过滤，也不应该超过两人 To do
                pass
        return person_bboxes_top, person_bboxes_bottom

    def filter_players(self, person_bboxes_top, person_bboxes_bottom, matrix):
        """
        Leave one person at the top and bottom of the tennis court
        """
        refer_kps = np.array(self.court_ref.key_points[12:], dtype=np.float32).reshape((-1, 1, 2))
        trans_kps = cv2.perspectiveTransform(refer_kps, matrix)
        center_top_court = trans_kps[0][0]
        center_bottom_court = trans_kps[1][0]
        if len(person_bboxes_top) > 1:
            dists = [distance.euclidean(x[1], center_top_court) for x in person_bboxes_top]
            ind = dists.index(min(dists))
            person_bboxes_top = [person_bboxes_top[ind]]
        if len(person_bboxes_bottom) > 1:
            dists = [distance.euclidean(x[1], center_bottom_court) for x in person_bboxes_bottom]
            ind = dists.index(min(dists))
            person_bboxes_bottom = [person_bboxes_bottom[ind]]
        return person_bboxes_top, person_bboxes_bottom
    
    def track_players(self, frame, matrix, filter_players=False):
        if matrix is not None:
            person_top, person_bottom = self.detect_top_and_bottom_players(frame, matrix, filter_players)
        else:
            person_top, person_bottom = [], []
        return person_top, person_bottom    

    def shot_property(self, person_top, person_bottom, shot_x, shot_y):
        if person_bottom == [None] and person_top == [None]: #都为空，大概率球为插补得到的，此分还未开始
            return 3
        print('**'*20)
        print('person_top: ', person_top)
        print('person_bottom: ', person_bottom)
        print('shot_x, shot_y: ', shot_x, shot_y)
        
        dists_top, dists_bottom = [], []
        if person_top != [None]:
            dists_top = [distance.euclidean(x[1], (shot_x, shot_y)) for x in person_top]
        if person_bottom != [None]:
            dists_bottom = [distance.euclidean(x[1], (shot_x, shot_y)) for x in person_bottom]
        print('dists_top: ', dists_top)
        print('dists_bottom: ', dists_bottom)
        ind_top = dists_top.index(min(dists_top))
        ind_bottom = dists_bottom.index(min(dists_bottom))
        
        dist_top = dists_top[ind_top]
        dist_bottom = dists_bottom[ind_bottom]
        print('ind_top: ', ind_top)
        print('ind_bottom: ', ind_bottom)

        if dist_top <= dist_bottom:
            print('person_top[ind_top]: ', person_top[ind_top])
            print('person_top[ind_top][0]: ', person_top[ind_top][0])
            print('person_top[ind_top][0][2]: ', person_top[ind_top][0][2])

            if dist_top < person_top[ind_top][0][2] - person_top[ind_top][0][0]: #小于肩宽，认为是击球动作
                return 1 #上击球
            else:
                return 0 # 弹跳
        else:
            if dist_bottom < person_bottom[ind_bottom][0][2] - person_bottom[ind_bottom][0][0]: #小于肩宽，认为是击球动作
                return 2 #下击球
            else:
                return 0 # 弹跳
