# -*- coding: utf-8 -*-
import argparse
import cv2
from datetime import datetime as dt
import logging
import numpy as np
import time
import threading

import torch

from ball_detector import BallDetector
from bounce_detector import BounceDetector
from court_detection_net import CourtDetectorNet
from court_reference import CourtReference
from match_const import MatchConstant
from person_detector import PersonDetector
from score_board import TennisScoreboard
from utils import draw, write

# 配置日志

date = dt.now().strftime('%Y%m%d')
logging.basicConfig(
    level=logging.DEBUG,  # 设置日志级别  CRITICAL, ERROR, WARNING, INFO, DEBUG, NOTSET,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',  # 设置日志格式
    handlers=[
        logging.FileHandler(f"log/{date}.log"),  # 将日志写入文件
        logging.StreamHandler(),  # 同时将日志输出到控制台
    ]
)

logger = logging.getLogger(__name__)  # 获取当前模块的日志记录器

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--path_ball_track_model', default = './models/TrackNet_model_best.pt', type=str, help='path to pretrained model for ball detection')
    parser.add_argument('--path_court_model', default = './models/model_tennis_court_det.pt',type=str, help='path to pretrained model for court detection')
    parser.add_argument('--path_bounce_model',default = './models/ctb_regr_bounce.cbm', type=str, help='path to pretrained model for bounce detection')
    parser.add_argument('--path_input_video', default= './DjokovicVSKorda_Miami2025_720p_19_35.mp4', type=str, help='path to input video')
    parser.add_argument('--path_output_video', default= './DjokovicVSKorda_Miami2025_720p_19_35_res.mp4', type=str, help='path to output video')
    args = parser.parse_args()
   
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # 涉及模型初始化
    ball_detector = BallDetector(args.path_ball_track_model, device)
    court_detector = CourtDetectorNet(args.path_court_model, device)
    person_detector = PersonDetector(device)
    bounce_detector = BounceDetector(args.path_bounce_model)
    # 获取视频帧率、分辨率等信息
    cap = cv2.VideoCapture(args.path_input_video)
    in_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))  
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    # 计分牌
    socre_board = TennisScoreboard()
    # 网球场地Mini_court
    court_ref = CourtReference()
    court = court_ref.build_court_reference()
    court = cv2.dilate(court, np.ones((10, 10), dtype=np.uint8))
    court_img = (np.stack((court, court, court), axis=2)*255).astype(np.uint8)
    # 计分使用到的常量
    match_const = MatchConstant(fps)

    # 是否保存结果视频
    if match_const.save_video:
        output = cv2.VideoWriter(args.path_output_video, cv2.VideoWriter_fourcc(*'XVID'), fps, (in_width * 2, in_height))
    
    # 读入视频流，开始处理
    while cap.isOpened():
        ret, frame = cap.read()
        if ret:
            frame = cv2.resize(frame, (1280, 720))
            match_const.frames.append(frame)
            match_const.frames_count += 1
            match_const.bounces_flag = False
            logger.info(f'///////Currently processing frame numbers: {match_const.frames_count}//////////')
            if len(match_const.frames) != 4:
                match_const.frames_check_res.append(0) # 此帧无效
            else: # 将图片列表维持在4张，因为弹跳计算要使用后三帧结果，也就意味着展示将延迟3帧（120ms）
                if match_const.time_statis:
                    s1 = time.perf_counter()
                # ball detection
                logger.debug('[ball detection]')
                match_const.ball_pred = ball_detector.infer_model(match_const.frames, match_const.ball_pred) # ball_detector需要三帧图片完成推理
                match_const.ball_track.append(match_const.ball_pred)
                if match_const.time_statis:
                    s2 = time.perf_counter()
                # court detection
                logger.debug('[court detection]')
                matrix_trans, points = court_detector.infer_model(match_const.frames[0])
                match_const.homography_matrices.append(matrix_trans)
                match_const.points_list.append(points)
                if match_const.time_statis:
                    s3 = time.perf_counter()
                
                match_const.ball_track = match_const.ball_track[-9:] # 三次函数插值要使用前面5帧的数据+当前4帧，保留9帧数据
                # 1. 球场关键点没检测到，表示非全景图片
                # 2. 判断是否所有值都为 None, 将嵌套列表转换为 NumPy 数组
                if points is None or np.all(np.array(match_const.ball_track) == None): 
                    match_const.frames_check_res.append(0) # 此帧无效
                    # 1. 由击球进入结束状态，1在无效帧后，2 视频结束，此处检测无效帧后是否回合结束
                    if match_const.round_status == 1 and sum(match_const.frames_check_res[-match_const.three_second_frame:]) < match_const.invalid_frame_thre:
                        match_const.round_status = 0
                        match_const.round_cnt += 1  # 由1变为0，表示有1分累计，回合数+1
                        ####进入计分判断
                        logger.debug(f'frames_check_res----------: {match_const.frames_check_res}')
                        logger.debug(f'round_cnt: {match_const.round_cnt}')
                        logger.info('***round stop***, enter determine_score')

                        socre_board.determine_score(match_const.singles, 
                                                    match_const.bounces_frame_list, 
                                                    match_const.zone_id_list_list, 
                                                    match_const.shot_frame_list, 
                                                    match_const.shot_frame_property)
                        match_const.round_clear()

                    img_res = match_const.frames[0].copy()
                    # 水平拼接原始图像和处理后的图像
                    socre_board.display_scores(img_res)
                    img_concat = np.hstack((match_const.frames[0], img_res))
                    if match_const.show_video:
                        cv2.imshow('res', img_concat)
                        # 根据video_debug判断视频是否会暂停
                        cv2.waitKey(0) if match_const.video_debug else cv2.waitKey(1)
                    if match_const.save_video:
                        output.write(img_concat)
                    match_const.frames.pop(0) # 移除第一帧图片
                    continue
                
                # 弹跳的计算要使用到后三帧的结果,对于使用9帧数据，也只取到了4帧的有效数据
                bounces = bounce_detector.predict(match_const.ball_track)  
                # Get Ball Hit Frames
                # bounces, ball_shot_frames, ball_track = bounce_detector.predict_and_hit(ball_track) 
                ball_shot_frames, shot_x, shot_y = bounce_detector.get_ball_hit_frames(match_const.ball_track)
                if int(len(match_const.ball_track) -4) in bounces: #判断当前帧是否弹跳，减3帧，然后序号再减1
                    bounces_point = match_const.ball_track[len(match_const.ball_track) -4]
                    match_const.bounces_frame_list.append(match_const.frames_count)
                    match_const.bounces_flag = True
                s4 = time.perf_counter()
                logger.debug(f'bounces: {bounces}')
                logger.debug(f'bounces_frame_list: {match_const.bounces_frame_list}')
                logger.info(f'person detection')
                person_top, person_bottom = person_detector.track_players(match_const.frames[0], matrix_trans, filter_players=False)
                if len(ball_shot_frames) == 1:
                    match_const.shot_frame_list.append(match_const.frames_count - 8 + ball_shot_frames[0]) ## 此帧为落地点或者击球点
                    ### 根据弹跳点和人的位置，添加属性；上击球-1，下击球-2， 弹跳-0
                    match_const.shot_frame_property.append(0)        


                logger.debug(f'ball_shot_frames: {ball_shot_frames}')
                logger.debug(f'shot_frame_list: {match_const.shot_frame_list}')

                s5 = time.perf_counter()
                img_res, minimap_bounces_point = draw(match_const.frames[0], court_img, match_const.bounces_flag, match_const.ball_track, matrix_trans, points, 
                               person_top, person_bottom, draw_trace=True)
                
                if match_const.bounces_flag:
                    logger.debug(f'minimap_bounces_point: {minimap_bounces_point}')
                    zone_id_list = court_ref.zoneid_corres_to_point(minimap_bounces_point)
                    logger.debug(f'zone_id: {zone_id_list}')
                    match_const.zone_id_list_list.append(zone_id_list)

                s6 = time.perf_counter()
                match_const.frames_check_res.append(1) # 此帧有效
                logger.debug(f'round_status: {match_const.round_status}, sum_check_res: {sum(match_const.frames_check_res[-match_const.two_second_frame:])} ')
                if match_const.round_status == 0 and \
                    sum(match_const.frames_check_res[-match_const.two_second_frame:]) > match_const.valid_frame_two:
                    match_const.round_status = 1
                    logger.info('***round start***' * 50)               
                
                socre_board.display_scores(img_res)  # Display scores on the frame
                img_concat = np.hstack((match_const.frames[0], img_res)) # 水平拼接原始图像和处理后的图像
                # img_concat = cv2.resize(img_concat, [1280, 360]) # 对图像进行缩放
                if match_const.show_video:
                    cv2.imshow('res', img_concat)
                    # 根据video_debug判断视频是否会暂停
                    cv2.waitKey(0) if match_const.video_debug else cv2.waitKey(1)
                if match_const.save_video:
                    output.write(img_concat)
                match_const.frames.pop(0) # 移除第一帧图片

                s7 = time.perf_counter()
                if match_const.time_statis:
                    logger.info(f'[time static]: \n \
                                BallDetector              {(s2 - s1)} s, \n \
                                CourtDetectorNet          {(s3 - s2)} s, \n \
                                BounceDetector            {(s4 - s3)} s, \n \
                                PersonDetector            {(s5 - s4)} s, \n \
                                draw                      {(s6 - s5)} s, \n \
                                ShowResult                {(s7 - s6)} s' )

            logger.debug(f'frames_check_res----------: {match_const.frames_check_res}')
            logger.debug(f'round_cnt: {match_const.round_cnt}')

        else:
            # 在视频播放完的时候，如果round_status==1,计算下得分,此部分只在测试短视频时会出现，一般情况不会出现
            logger.debug('ret----------------------------------1')
            logger.debug(f'round_status: {match_const.round_status}')

            if match_const.round_status == 1:
                match_const.round_cnt += 1  #由1变为0，表示有1分累计
                ####进入计分判断
                logger.info('***round stop***, enter determine_score')
                logger.debug(f'frames_check_res----------: {match_const.frames_check_res}')
                logger.debug(f'round_cnt: {match_const.round_cnt}')

                socre_board.determine_score(match_const.singles, 
                                            match_const.bounces_frame_list, 
                                            match_const.zone_id_list_list, 
                                            match_const.shot_frame_list, 
                                            match_const.shot_frame_property)
                match_const.round_clear()
                #这里也是虚拟了一个计分牌，
                final_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                socre_board.display_scores(final_frame)
                cv2.imshow('res', final_frame)
                # 这个记分牌就等用户按键后再结束
                cv2.waitKey(0)
            break    
    cap.release()
    if match_const.save_video:
        output.release()