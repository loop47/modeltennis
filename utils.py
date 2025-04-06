# -*- coding: utf-8 -*-
import cv2
import logging
import numpy as np

# 获取与主模块相同的日志记录器
logger = logging.getLogger(__name__)

def draw(frame, court_img, minimap_bounces_point_list, ball_track, homography_matrice, kps_court, person_top, person_bottom,
         draw_trace=False, trace=7):
    """
    :params
        frames: list of original images
        bounces: list of image numbers where ball touches the ground
        ball_track: list of (x,y) ball coordinates
        homography_matrices: list of homography matrices
        kps_court: list of 14 key points of tennis court
        persons_top: list of person bboxes located in the top of tennis court
        persons_bottom: list of person bboxes located in the bottom of tennis court
        draw_trace: whether to draw ball trace
        trace: the length of ball trace
    :return
        imgs_res: list of resulting images
    """

    width_minimap = 166
    height_minimap = 350
    minimap_bounces_point = None
    is_track = homography_matrice is not None  
    eps = 1e-15
    img_res = frame.copy()
    minimap = court_img.copy()
    inv_mat = homography_matrice
    # draw ball trajectory
    if draw_trace:
        draw_track = ball_track[-trace:]
        for i in range(0, len(draw_track)):
            if None in draw_track[i]: # 轨迹值为[None, None]
                pass
            else:
                draw_x = int(draw_track[i][0])
                draw_y = int(draw_track[i][1])
                img_res = cv2.circle(img_res, (draw_x, draw_y), radius=3, color=(0, 255, 0), thickness=2)

    # draw court keypoints
    if kps_court is not None:
        for j in range(len(kps_court)):
            img_res = cv2.circle(img_res, (int(kps_court[j][0, 0]), int(kps_court[j][0, 1])),
                                radius=0, color=(0, 0, 255), thickness=10)
    height, width, _ = img_res.shape
    # # draw last bounce in minimap
    logger.debug(f'minimap_bounces_point_list: {minimap_bounces_point_list}')
    if len(minimap_bounces_point_list) > 0:
        minimap = cv2.circle(minimap, (int(minimap_bounces_point_list[-1][0]), int(minimap_bounces_point_list[-1][1])),
                                        radius=0, color=(0, 255, 255), thickness=50)
    # draw persons
    persons = person_top + person_bottom                    
    for j, person in enumerate(persons):
        if len(person[0]) > 0:
            person_bbox = list(person[0])
            img_res = cv2.rectangle(img_res, (int(person_bbox[0]), int(person_bbox[1])),
                                    (int(person_bbox[2]), int(person_bbox[3])), [255, 0, 0], 2)
            # transmit person point to minimap
            if  inv_mat is not None:
                person_point = list(person[1])
                person_point = np.array(person_point, dtype=np.float32).reshape(1, 1, 2)
                person_point = cv2.perspectiveTransform(person_point, inv_mat)
                minimap = cv2.circle(minimap, (int(person_point[0, 0, 0]), int(person_point[0, 0, 1])),
                                                    radius=0, color=(255, 0, 0), thickness=80)
    minimap = cv2.resize(minimap, (width_minimap, height_minimap))
    img_res[30:(30 + height_minimap), (width - 30 - width_minimap):(width - 30), :] = minimap
    return img_res        


def cal_minimap_bounces_point(ball_track, homography_matrice):
    minimap_bounces_point = None
    inv_mat = homography_matrice
    if  inv_mat is not None and ball_track != [None, None]:
        ball_point = ball_track
        ball_point = np.array(ball_point, dtype=np.float32).reshape(1, 1, 2)
        ball_point = cv2.perspectiveTransform(ball_point, inv_mat)
        minimap_bounces_point = (int(ball_point[0, 0, 0]), int(ball_point[0, 0, 1]))

    return minimap_bounces_point     
