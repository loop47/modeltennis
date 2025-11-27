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
from utils import draw, cal_minimap_bounces_point

# 配置日志

date = dt.now().strftime('%Y%m%d_%H%M%S')
logging.basicConfig(
    level=logging.INFO,  # 设置日志级别  CRITICAL, ERROR, WARNING, INFO, DEBUG, NOTSET,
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
    # parser.add_argument('--path_court_model', default = './models/model_tennis_court_det.pt',type=str, help='path to pretrained model for court detection')
    parser.add_argument('--path_court_model', default = './models/model_tennis_court_det_0413.pt',type=str, help='path to pretrained model for court detection')
    parser.add_argument('--path_bounce_model',default = './models/ctb_regr_bounce.cbm', type=str, help='path to pretrained model for bounce detection')
    parser.add_argument('--path_action_model',default = './models/action_model.h5', type=str, help='path to action recognition model')
    parser.add_argument('--path_input_video', default= './test_video_hd/04_17-06_17.mp4', type=str, help='path to input video')
    parser.add_argument('--path_output_video', default= './res_hd/04_17-06_17.mp4', type=str, help='path to output video')
    args = parser.parse_args()
   
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # 涉及模型初始化
    ball_detector = BallDetector(args.path_ball_track_model, device)
    court_detector = CourtDetectorNet(args.path_court_model, device)
    person_detector = PersonDetector(device)
    bounce_detector = BounceDetector(args.path_bounce_model)
    # 全局变量
    g_ball_pred = None
    g_matrix_trans, g_kp_points = None, None
    g_bboxes, g_probs = None, None

    def run_ball_detector(cal_frames, ball_pred):
        s11 = time.perf_counter() 
        global g_ball_pred
        g_ball_pred = ball_detector.infer_model(cal_frames, ball_pred)
        s12 = time.perf_counter() 
        logger.info(f'run_ball_detector, start: {s11}, end: {s12}, cost: {(s12 - s11)} s' )

    def run_court_detector(cal_frame):
        s21 = time.perf_counter() 
        global g_matrix_trans, g_kp_points
        g_matrix_trans, g_kp_points = court_detector.infer_model(cal_frame)
        s22 = time.perf_counter() 
        logger.info(f'run_court_detector, start: {s21}, end: {s22}, cost: {(s22 - s21)} s' )

    def run_person_detector(cal_frame):
        s31 = time.perf_counter() 
        global g_bboxes, g_probs
        g_bboxes, g_probs = person_detector.infer_model(cal_frame)
        s32 = time.perf_counter() 
        logger.info(f'run_court_detector, start: {s31}, end: {s32}, cost: {(s32 - s31)} s' )

    # 获取视频帧率、分辨率等信息
    cap = cv2.VideoCapture(args.path_input_video)
    in_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))  
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    logger.info('############# The program begins #############')
    logger.info(f'VIDEO INPUT: {args.path_input_video}')
    logger.info(f'VIDEO INFO: in-width: {in_width}, in-height: {in_height}, fps: {fps}')

    # 计分牌
    socre_board = TennisScoreboard(args.path_action_model)
    # 网球场地Mini_court
    court_ref = CourtReference()
    court = court_ref.build_court_reference()
    court = cv2.dilate(court, np.ones((10, 10), dtype=np.uint8))
    court_img = (np.stack((court, court, court), axis=2)*255).astype(np.uint8)
    # 计分使用到的常量
    match_const = MatchConstant(fps)
    match_const.set_show_video(False)  #是否展示视频
    # 是否保存结果视频
    if match_const.save_video:
         #程序内对图片进行了缩放，这里直接指定 - 1280 * 2, 720
        output = cv2.VideoWriter(args.path_output_video, cv2.VideoWriter_fourcc(*'XVID'), fps, (1280 * 2, 720))
    # 读入视频流，开始处理
    while cap.isOpened():
        ret, frame = cap.read()
        if ret:
            frame = cv2.resize(frame, (1280, 720))
            match_const.cal_frames.append(frame)
            # 处理完成，帧数加1
            match_const.all_frames_count += 1
            logger.info(f'///////Currently processing frame numbers_whole: {match_const.all_frames_count}//////////')
            logger.info(f'///////Currently processing frame numbers_round: {match_const.round_frames_cnt}//////////')
            print(f'///////Currently processing frame numbers_round: {match_const.round_frames_cnt}//////////')
            
            if len(match_const.cal_frames) != 3: # 球的检测使用的是连续3帧，未到3帧不能检测
                match_const.increase_with_invalid_frame()     
            else: # 将图片列表维持在3张，因为球检测需要连续3帧
                if match_const.time_statis:
                    s1 = time.perf_counter() 
                logger.info('[Step1: ball detection, ]')
                # 创建线程
                t1 = threading.Thread(target=run_ball_detector, args=(match_const.cal_frames, match_const.ball_pred))
                t2 = threading.Thread(target=run_court_detector, args=(match_const.cal_frames[-1],))
                t3 = threading.Thread(target=run_person_detector, args=(match_const.cal_frames[-1],))
                # 启动线程
                t1.start()
                t2.start()
                t3.start()
                # 等待所有线程完成
                t1.join()
                t2.join()
                t3.join()
                if match_const.time_statis:
                    s2 = time.perf_counter()
                logger.info('"All tasks completed!"')
                # ball detection
                logger.info('[Step1-1: ball detection]')
                match_const.ball_pred = g_ball_pred
                match_const.round_ball_track.append(match_const.ball_pred)
                logger.debug(f'match_const.round_ball_track-len: {len(match_const.round_ball_track)}')
                logger.debug(f'match_const.round_ball_track: {match_const.round_ball_track}')
                # if match_const.time_statis:
                #     s2 = time.perf_counter()
                # court detection
                logger.info('[Step1-2: court detection]')
                matrix_trans, kp_points = g_matrix_trans, g_kp_points
                match_const.round_homography_matrices.append(matrix_trans)
                match_const.round_kp_points_list.append(kp_points)

                # if match_const.time_statis:
                #     s3 = time.perf_counter()
                
                print('ball_pred: ', g_ball_pred)
                print('matrix_trans: ', g_matrix_trans)
                print('kp_points: ', g_kp_points)

                cal_ball_track = match_const.round_ball_track[-match_const.round_ball_track_cal_cnt:]
                cal_ball_track_len = len(cal_ball_track) #在初始阶段，list可能比这短
                logger.debug(f'cal_ball_track_len: {cal_ball_track_len}')
                logger.debug(f'cal_ball_track: {cal_ball_track}')
                # 1. 球场关键点没检测到，表示非全景图片
                # 2. 判断是否所有值都为 None, 将嵌套列表转换为 NumPy 数组
                if kp_points is None or np.all(np.array(cal_ball_track) == None): 
                    logger.debug(f'kp_points: {kp_points}, np.all(np.array(cal_ball_track) == None): {np.all(np.array(cal_ball_track) == None)}')
                    logger.info(f'No det result frame')
                    match_const.round_frames_check_res.append(0) # 此帧无效
                    match_const.round_persons_top.append([None])  # 把行人检测放在了后面，因此这里需要加上行人
                    match_const.round_persons_bottom.append([None])
                    # 1. 由击球进入结束状态，1在无效帧后，2 视频结束，此处检测无效帧后是否回合结束
                    if match_const.round_status == 1 and sum(match_const.round_frames_check_res[-match_const.two_second_frame:]) < match_const.invalid_frame_thre:
                        match_const.round_status = 0
                        match_const.round_cnt += 1  # 由1变为0，表示有1分累计，回合数+1
                        ####进入计分判断
                        logger.debug(f'frames_check_res----------: {match_const.round_frames_check_res}')
                        logger.debug(f'round_cnt: {match_const.round_cnt}')
                        logger.info(f'sum three_secode_frame valid: {sum(match_const.round_frames_check_res[-match_const.three_second_frame:])}')
                        logger.info('***round stop***, enter determine_score')
                        # 依据击打列表，对弹跳进行补充
                        tmp_check = socre_board.bounces_check(match_const.bounces_frame_list,  
                                                              match_const.round_shot_frame_list, 
                                                              match_const.round_shot_frame_property,
                                                              match_const.min_shot_frame_margin)
                        if tmp_check >= 0:
                            if match_const.round_ball_track[tmp_check] == [None, None] or\
                               match_const.round_homography_matrices[tmp_check] is None: #找不到映射点，此点为差值得到，不新增
                                pass
                            else:
                                minimap_bounces_point = cal_minimap_bounces_point(match_const.round_ball_track[tmp_check], 
                                                                                match_const.round_homography_matrices[tmp_check])
                                zone_id_list = court_ref.zoneid_corres_to_point(minimap_bounces_point)
                                logger.debug(f'zone_id: {zone_id_list}')
                                match_const.bounces_frame_list.append(match_const.round_shot_frame_list[tmp_check])
                                match_const.zone_id_list_list.append(zone_id_list)
                        socre_board.determine_score(match_const.singles, 
                                                    match_const.bounces_frame_list, 
                                                    match_const.zone_id_list_list, 
                                                    match_const.round_shot_frame_list, 
                                                    match_const.round_shot_frame_property,
                                                    match_const.round_persons_top_img,
                                                    match_const.round_persons_bottom_img)
                        match_const.round_clear()
                    img_res = match_const.cal_frames[-1].copy()
                    # 水平拼接原始图像和处理后的图像
                    socre_board.display_scores(img_res)
                    img_concat = np.hstack((match_const.cal_frames[-1], img_res))
                    if match_const.show_video:
                        cv2.imshow('res', img_concat)
                        # 无检出结果，不需要暂停
                        cv2.waitKey(1)
                    if match_const.save_video:
                        output.write(img_concat)
                    match_const.cal_frames.pop(0) # 移除第一帧图片
                    match_const.round_frames_cnt += 1
                    
                    if match_const.time_statis:
                        s7 = time.perf_counter()
                        logger.info(f'[time static]: \n \
                                    multi model thread cost   {(s2 - s1)} s, \n \
                                    All cost                  {(s7 - s1)} s' 
                                    )
                    continue
                logger.info('[step2: bounce detection]')
                bounces = bounce_detector.predict(cal_ball_track)  
                # Get Ball Hit Frames
                # bounces, ball_shot_idx_in_round, ball_track = bounce_detector.predict_and_hit(ball_track) 
                ball_shot_idx_in_round, shot_x, shot_y = bounce_detector.get_ball_hit_frames(cal_ball_track)
                
                logger.debug(f'ball_shot_idx_in_round: {ball_shot_idx_in_round}, shot_x: {shot_x}, shot_y: {shot_y}')
                logger.debug(f'round_status: {match_const.round_status}, bounces: {bounces}')

                if match_const.round_status == 1 and len(bounces) > 0 : # 进入回合，检测到弹跳
                    logger.info('--------in bounces check--------')                   

                    sorted_bounces = sorted(bounces)
                    middle_index = len(sorted_bounces) // 2
                    middle_element = sorted_bounces[middle_index]
                    # 轨迹列表的个数：match_const.round_ball_track_cal_cnt 中的第 middle_element 个
                    # 为其他序列的倒数：middle_element-match_const.round_ball_track_cal_cnt
                    ########### 下面是个负数 ############
                    # round_bounce_cnt = middle_element-match_const.round_ball_track_cal_cnt 
                    round_bounce_cnt = middle_element - cal_ball_track_len #实际长度
                    whole_bounce_cnt = match_const.all_frames_count + round_bounce_cnt
                    bounces_point = match_const.round_ball_track[round_bounce_cnt]
                    
                    logger.debug(f'middle_element: {middle_element}')                   
                    logger.debug(f'cal_ball_track_len: {cal_ball_track_len}')
                    logger.debug(f'round_bounce_cnt: {round_bounce_cnt}')
                    logger.debug(f'whole_bounce_cnt: {whole_bounce_cnt}')
                    logger.debug(f'bounces_point: {bounces_point}')

                    logger.debug(f'match_const.round_homography_matrices-len: {len(match_const.round_homography_matrices)}')
                    logger.debug(f'match_const.round_kp_points_list-len: {len(match_const.round_kp_points_list)}')
                    logger.debug(f'match_const.round_kp_points_list-round_bounce_cnt: {match_const.round_kp_points_list[round_bounce_cnt]}')



                    if bounces_point == [None, None] or match_const.round_homography_matrices[round_bounce_cnt] is None: #找不到映射点，此点为差值得到，不新增
                        pass
                    else:
                        minimap_bounces_point = cal_minimap_bounces_point(bounces_point, 
                                                                        match_const.round_homography_matrices[round_bounce_cnt]
                                                                        ) 
                        logger.debug(f'minimap_bounces_point: {minimap_bounces_point}')
                        zone_id_list = court_ref.zoneid_corres_to_point(minimap_bounces_point)
                        logger.info(f'Current bounces point: {minimap_bounces_point}')
                        logger.info(f'zone_id_list: {zone_id_list}')
                        
                        logger.info(f'round_bounces_point_list: {match_const.round_bounces_point_list}')
                        logger.info(f'bounces_frame_list: {match_const.bounces_frame_list}')
                        logger.info(f'zone_id_list_list: {match_const.zone_id_list_list}')
                        #如果存在接近的，以当前帧检测到的为准，将接近帧数据进行删除
                        if len(match_const.bounces_frame_list) > 0:
                            if (whole_bounce_cnt - match_const.bounces_frame_list[-1]) == 0:  #检测到的为同一帧
                                pass
                            # elif (whole_bounce_cnt - match_const.bounces_frame_list[-1]) < match_const.min_bounce_frame_margin: #已新检测到为准
                            ################不去重，以下elif要同步修改#########
                            elif (whole_bounce_cnt - match_const.bounces_frame_list[-1]) < 0: #去重效果并不好
                                logger.warning(f'POP last bounces point')
                                ############不能打印.pop()，这样将会导致误操作###########
                                # logger.warning(f'round_bounces_point-pop: {match_const.round_bounces_point_list.pop()}')
                                logger.warning(f'round_bounces_point-pop: {match_const.round_bounces_point_list[-1]}')
                                logger.warning(f'bounces_frame_list-pop: {match_const.bounces_frame_list[-1]}')
                                logger.warning(f'zone_id_list_list-pop: {match_const.zone_id_list_list[-1]}')
                                
                                match_const.round_bounces_point_list.pop()
                                match_const.bounces_frame_list.pop()
                                match_const.zone_id_list_list.pop()
                                match_const.minimap_bounces_point_list.pop()

                                match_const.minimap_bounces_point_list.append(minimap_bounces_point)
                                match_const.round_bounces_point_list.append(bounces_point)
                                match_const.bounces_frame_list.append(whole_bounce_cnt)
                                match_const.zone_id_list_list.append(zone_id_list)

                            # elif (whole_bounce_cnt - match_const.bounces_frame_list[-1]) >= match_const.min_bounce_frame_margin: #大于阈值，新增
                            ######### 同步修改################
                            elif (whole_bounce_cnt - match_const.bounces_frame_list[-1]) > 0: #大于阈值，新增
                                
                                match_const.minimap_bounces_point_list.append(minimap_bounces_point)
                                match_const.round_bounces_point_list.append(bounces_point)
                                match_const.bounces_frame_list.append(whole_bounce_cnt)
                                match_const.zone_id_list_list.append(zone_id_list)
                            else:
                                # logger.error('(whole_bounce_cnt - match_const.bounces_frame_list[-1]) < match_const.min_bounce_frame_margin')
                                logger.error('Enter wrong')

                        else:
                            match_const.minimap_bounces_point_list.append(minimap_bounces_point)
                            match_const.round_bounces_point_list.append(bounces_point)
                            match_const.bounces_frame_list.append(whole_bounce_cnt)
                            match_const.zone_id_list_list.append(zone_id_list)
                    logger.debug('After minimap_bounces_point check')

                logger.debug(f'round_bounces_point_list: {match_const.round_bounces_point_list}')
                logger.debug(f'bounces_frame_list: {match_const.bounces_frame_list}')
                logger.debug(f'zone_id_list_list: {match_const.zone_id_list_list}')
                if match_const.time_statis:                
                    s4 = time.perf_counter()
                logger.info(f'[step1-3: person detection]')
                person_top, person_bottom = person_detector.track_players_sub1(match_const.cal_frames[-1],
                                                                               g_bboxes, 
                                                                               g_probs, 
                                                                               matrix_trans, 
                                                                               filter_players=match_const.singles)
                #  person_top, person_bottom的数据格式
                #  [(array([695.63495, 103.11927, 719.6861 , 155.35022], dtype=float32), [707, 155])]
                #  左上，右下，下边中间点
                print('person_top: ', person_top)
                print('person_bottom: ', person_bottom)
                match_const.round_persons_top.append(person_top) 
                match_const.round_persons_bottom.append(person_bottom)
                # persons_top[i_top]
                blank_frames = np.empty((0, 135, 240, 3), dtype=np.float32)
                frame_date = dt.now().strftime('%Y%m%d_%H%M%S')

                ### 将打球人的区域截取保存，作为后续的击球动作判断
                if len(person_top) == 0: #没检测到，但需补充帧 
                    # print('Enter person_top NONEEEEEEEEEEEEE')
                    match_const.round_persons_top_img.append(blank_frames) 
                else:
                    point_list = person_top[0][0]
                    pt_width = point_list[2] - point_list[0]
                    pt_height = point_list[3] - point_list[1]
                    tx = int(max(0, point_list[0] - pt_width/2))
                    ty = int(max(0, point_list[1] - pt_height/2))
                    bx = int(min(1280, point_list[2] + pt_width/2))
                    by = int(min(720, point_list[3] + pt_height/2))
                    img_cut = match_const.cal_frames[-1][ty:by, tx:bx] #y1:y2, x1:x2
                    img_cut = cv2.resize(img_cut, (135, 240))
                    cv2.imwrite('./tmp/top' + frame_date + '.jpg', img_cut)
                    match_const.round_persons_top_img.append(img_cut) 
                    
                if len(person_bottom) == 0:  #没检测到，但需补充帧 
                    # print('Enter person_bottom NONEEEEEEEEEEEEE')
                    match_const.round_persons_bottom_img.append(blank_frames) 
                else:
                    point_list = person_bottom[0][0]

                    pt_width = point_list[2] - point_list[0]
                    pt_height = point_list[3] - point_list[1]
                    tx = int(max(0, point_list[0] - pt_width/2))
                    ty = int(max(0, point_list[1] - pt_height/2))
                    bx = int(min(1280, point_list[2] + pt_width/2))
                    by = int(min(720, point_list[3] + pt_height/2))
                    img_cut = match_const.cal_frames[-1][ty:by, tx:bx] #y1:y2, x1:x2
                    img_cut = cv2.resize(img_cut, (135, 240))
                    cv2.imwrite('./tmp/bottom' + frame_date + '.jpg', img_cut)
                    # cv2.imshow('person_bottom', img_cut)
                    # cv2.waitKey(3)
                    match_const.round_persons_bottom_img.append(img_cut) 
     
                if match_const.round_status == 1 and len(ball_shot_idx_in_round) > 0: #判断出击打
                    logger.info('--------in shot check--------')                   
                    ## 出现多个击打，取中间的
                    middle_index = len(ball_shot_idx_in_round) // 2
                    middle_element = ball_shot_idx_in_round[middle_index]
                    # 轨迹列表的个数：match_const.round_ball_track_cal_cnt 中的第 middle_element 个
                    # 为其他序列的倒数：middle_element-match_const.round_ball_track_cal_cnt
                    ########### 下面是个负数 ############
                    round_shot_cnt = middle_element - cal_ball_track_len #实际长度
                    whole_shot_cnt = match_const.all_frames_count + round_shot_cnt
                    
                    logger.debug(f'middle_element: {middle_element}')                   
                    logger.debug(f'cal_ball_track_len: {cal_ball_track_len}')
                    logger.debug(f'round_shot_cnt: {round_shot_cnt}')

                    logger.debug(f'match_const.round_ball_track[round_shot_cnt]: { match_const.round_ball_track[round_shot_cnt]}')

                    if match_const.round_ball_track[round_shot_cnt] != [None, None] and 4<= middle_element <=5: #不为0，且在中间位置的弹跳
                        if len(match_const.round_shot_frame_list) > 0:
                            if (whole_shot_cnt - match_const.round_shot_frame_list[-1]) == 0:  #检测到的为同一帧
                                pass
                            ##小于最小间隔，认为是同一次，已新检测到为准
                            elif (whole_shot_cnt - match_const.round_shot_frame_list[-1]) < match_const.min_shot_frame_margin: #小于阈值，以新帧为主
                            # elif whole_shot_cnt - match_const.round_shot_frame_list[-1] < 0: 
                                logger.warning(f'POP last shot point')
                                match_const.round_shot_frame_list.pop() 
                                match_const.round_shot_frame_property.pop()   
                                ### 根据弹跳点和人的位置，添加属性；上击球-1，下击球-2， 弹跳-0
                                # print('cal_ball_track_len: ', cal_ball_track_len)
                                # print('match_const.round_persons_top-len: ', len(match_const.round_persons_top))
                                # print('match_const.round_persons_top: ', match_const.round_persons_top)
                                ####################对于shot_property中对于人位置的使用##############################
                                # 使用当前位置更为合适，是在当前帧检测出，人跑过来时需要时间的，而击完球的瞬间，人一般是不动的
                                property = person_detector.shot_property(match_const.round_persons_top, 
                                                                        match_const.round_persons_bottom,
                                                                        shot_x[middle_index], shot_y[middle_index])# 这里的shot_x和shot_y为list，取0
                                match_const.round_shot_frame_list.append(whole_shot_cnt) 
                                match_const.round_shot_frame_property.append(property)      
                            elif (whole_shot_cnt - match_const.round_shot_frame_list[-1]) > match_const.min_shot_frame_margin: #大于阈值，直接添加
                                property = person_detector.shot_property(match_const.round_persons_top, 
                                                                        match_const.round_persons_bottom,
                                                                        shot_x[middle_index], shot_y[middle_index])# 这里的shot_x和shot_y为list，取0
                                match_const.round_shot_frame_list.append(whole_shot_cnt) 
                                match_const.round_shot_frame_property.append(property)  
                            else:
                                logger.error('(whole_shot_cnt - match_const.round_shot_frame_list[-1]) < match_const.min_shot_frame_margin')
                        else:
                            ### 根据弹跳点和人的位置，添加属性；上击球-1，下击球-2， 弹跳-0
                            # print('cal_ball_track_len: ', cal_ball_track_len)
                            # print('match_const.round_persons_top-len: ', len(match_const.round_persons_top))
                            # print('match_const.round_persons_top: ', match_const.round_persons_top)
                            property = person_detector.shot_property(match_const.round_persons_top, 
                                                                    match_const.round_persons_bottom,
                                                                    shot_x[middle_index], shot_y[middle_index])# 这里的shot_x和shot_y为list，取0    
                            
                            logger.debug(f'whole_shot_cnt: {whole_shot_cnt}')
                            logger.debug(f'property: {property}')
                            
                            match_const.round_shot_frame_list.append(whole_shot_cnt) 
                            match_const.round_shot_frame_property.append(property)  
                
                logger.debug(f'ball_shot_idx_in_round: {ball_shot_idx_in_round}')
                logger.debug(f'shot_frame_list: {match_const.round_shot_frame_list}')
                logger.debug(f'shot_frame_property: {match_const.round_shot_frame_property}')
                if match_const.time_statis:
                    s5 = time.perf_counter()
                img_res = draw(match_const.cal_frames[-1], 
                               court_img, 
                               match_const.minimap_bounces_point_list,  
                               cal_ball_track, 
                               matrix_trans, 
                               kp_points, 
                               person_top, 
                               person_bottom, 
                               draw_trace=True)
                if match_const.time_statis:
                    s6 = time.perf_counter()
                match_const.round_frames_check_res.append(1) # 此帧有效
                logger.debug(f'round_status: {match_const.round_status}, \
                               sum_check_res: {sum(match_const.round_frames_check_res[-match_const.two_second_frame:])} \
                               round_count: {match_const.round_cnt} ')
                if match_const.round_status == 0 and \
                    sum(match_const.round_frames_check_res[-match_const.two_second_frame:]) > match_const.valid_frame_two:
                    match_const.round_status_frame = match_const.round_frames_cnt
                    match_const.round_status = 1
                    if match_const.round_cnt == 0:# 在整场比赛中第一分回合，判断下是单打还是双打
                        if len(person_top) > 1 and len(person_bottom) > 1:
                            match_const.singles = False
                            match_const.singles_check = True
                        else:
                            match_const.singles = True
                            match_const.singles_check = True

                    logger.info('***round start***' * 50)               
                
                socre_board.display_scores(img_res)  # Display scores on the frame
                img_concat = np.hstack((match_const.cal_frames[-1], img_res)) # 水平拼接原始图像和处理后的图像
                # img_concat = cv2.resize(img_concat, [1280, 360]) # 对图像进行缩放
                if match_const.show_video:
                    cv2.imshow('res', img_concat)
                    # 根据video_debug判断视频是否会暂停
                    cv2.waitKey(0) if match_const.video_debug else cv2.waitKey(1)
                if match_const.save_video:               
                    output.write(img_concat)
                match_const.cal_frames.pop(0) # 移除第一帧图片
                match_const.round_frames_cnt += 1
                if match_const.time_statis:
                    s7 = time.perf_counter()
                    logger.info(f'[time static]: \n \
                                multi model thread cost   {(s2 - s1)} s, \n \
                                draw                      {(s6 - s5)} s, \n \
                                ShowResult                {(s7 - s6)} s, \n \
                                All cost                  {(s7 - s1)} s' 
                                )
            logger.debug(f'frames_check_res----------: {match_const.round_frames_check_res}')
            logger.debug(f'round_cnt: {match_const.round_cnt}')
        else:
            # 在视频播放完的时候，如果round_status==1,计算下得分,此部分只在测试短视频时会出现，一般情况不会出现
            logger.debug('ret----------------------------------1')
            logger.debug(f'round_status: {match_const.round_status}')

            if match_const.round_status == 1:
                match_const.round_cnt += 1  #由1变为0，表示有1分累计
                ####进入计分判断
                logger.info('***round stop***, enter determine_score')
                logger.debug(f'frames_check_res----------: {match_const.round_frames_check_res}')
                logger.debug(f'round_cnt: {match_const.round_cnt}')

                socre_board.determine_score(match_const.singles, 
                                            match_const.bounces_frame_list, 
                                            match_const.zone_id_list_list, 
                                            match_const.round_shot_frame_list, 
                                            match_const.round_shot_frame_property,
                                            match_const.round_persons_top_img,
                                            match_const.round_persons_bottom_img)
                match_const.round_clear()
                #这里也是虚拟了一个计分牌，
                final_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                socre_board.display_scores(final_frame)
                # cv2.imshow('res', final_frame)
                # # 这个记分牌就等用户按键后再结束
                # cv2.waitKey(0)
                if match_const.save_video:               
                    output.write(img_concat)
            break  
        # 按下 'q' 键退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    if match_const.save_video:
        output.release()
