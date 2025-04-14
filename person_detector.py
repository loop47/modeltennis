# -*- coding: utf-8 -*-
from court_reference import CourtReference
import cv2
import logging
import numpy as np
from scipy import signal
from scipy.spatial import distance
import torch
import torchvision
from tqdm import tqdm

# 获取与主模块相同的日志记录器
logger = logging.getLogger(__name__)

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
    def infer_model(self, image):
        bboxes, probs = [], []
        bboxes, probs = self.detect(image, person_min_score=0.85)
        return bboxes, probs
    
    def track_players_sub1(self, image, bboxes, probs, matrix, filter_players=False):
        if matrix is not None:
            person_top, person_bottom = self.detect_top_and_bottom_players_sub2(image, bboxes, probs, matrix, filter_players)
        else:
            person_top, person_bottom = [], []
        return person_top, person_bottom   
    
    def detect_top_and_bottom_players_sub2(self, image, bboxes, probs, inv_matrix, filter_players=False):
        matrix = cv2.invert(inv_matrix)[1]
        mask_top_court = cv2.warpPerspective(self.ref_top_court, matrix, image.shape[1::-1])
        mask_bottom_court = cv2.warpPerspective(self.ref_bottom_court, matrix, image.shape[1::-1])
        person_bboxes_top, person_bboxes_bottom = [], []

        # bboxes, probs = self.detect(image, person_min_score=0.85)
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

    def shot_property(self, persons_top, persons_bottom, shot_x, shot_y):
        
        logger.debug(f'shot_x: {shot_x}, shot_y: {shot_y}')
        # logger.debug(f'persons_top: {persons_top}')
        # logger.debug(f'persons_bottom: {persons_bottom}')

        top_shot, bottom_shot = 0,0

        for i_top in range(len(persons_top) - 1, -1, -1):
            if persons_top[i_top] != [None]:
                for x in persons_top[i_top]: # x0为长度为4的list，x1,y1,x2,y2 0,1,2,3
                    # print('persons_top: ', x)
                    human_width_half = (x[0][2] - x[0][0]) // 2 # 肩宽
                    # 检查点是否在外扩矩形内部
                    if (x[0][0] - human_width_half) <= shot_x <= (x[0][2] + human_width_half) and \
                        (x[0][1] - human_width_half) <= shot_y <= (x[0][3] + human_width_half//2):  # 上半场运动员是可能在身前击球的，这里对y有个操作
                        top_shot = 1  
                break #只检测最近一个不为None的人体位置
        for i_bottom in range(len(persons_bottom) - 1, -1, -1):
            if persons_bottom[i_bottom] != [None]:
                for x in persons_bottom[i_bottom]:  # x0为长度为4的list，x1,y1,x2,y2 0,1,2,3
                    human_width_half = (x[0][2] - x[0][0]) // 2 # 肩宽
                    # print('persons_bottom: ', x)
                    # 检查点是否在外扩矩形内部
                    # print('x-thres: ', (x[0][0] - human_width_half), (x[1][0] + human_width_half))
                    # print('y-thres: ', (x[0][1] - human_width_half), (x[1][1] + human_width_half//2))
                    if (x[0][0] - human_width_half) <= shot_x <= (x[0][2] + human_width_half) and \
                        (x[0][1] - human_width_half) <= shot_y <= (x[0][3] + human_width_half//2):  # 上半场运动员是可能在身前击球的，这里对y有个操作
                        bottom_shot = 1  
                break #只检测最近一个不为None的人体位置

        logger.debug(f'top_shot: {top_shot}, bottom_shot: {bottom_shot}')  
        if top_shot == 1 and bottom_shot == 0:
            return 1 #上击球
        elif top_shot == 0 and bottom_shot == 1:
            return 2 # 下击球
        elif top_shot == 0 and bottom_shot == 0:
            return 0 # 弹跳
        else: # top_shot == 1 and bottom_shot == 1
            return 3