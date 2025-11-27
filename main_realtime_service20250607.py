import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import cv2
from datetime import datetime as dt
from fastapi import FastAPI, HTTPException, Body
import json
import logging
import numpy as np
import os
import redis
import subprocess
import threading
import traceback
import tempfile
import av
import time
import torch
import uuid
from typing import List, Dict, Optional
from pydantic import BaseModel

from ball_detector import BallDetector
from bounce_detector import BounceDetector
from court_detection_net import CourtDetectorNet
from court_reference import CourtReference
from match_const import MatchConstant
from person_detector import PersonDetector
from score_board import TennisScoreboard
from utils import draw, cal_minimap_bounces_point

############20250607
import action_detection_classify


# Configure logging
date = dt.now().strftime('%Y%m%d_%H%M%S')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f"log/{date}.log"),
        logging.StreamHandler(),
    ]
)
logger = logging.getLogger(__name__)
########20250607
# 日志记录器回合
logger2 = logging.getLogger('ROUND')
logger2.setLevel(logging.INFO)
# 设置统一格式
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
# 添加文件和控制台处理器
file_handler = logging.FileHandler('log/logger_round.log', encoding='utf-8')
stream_handler = logging.StreamHandler()
# 设置格式
file_handler.setFormatter(formatter)
stream_handler.setFormatter(formatter)
# 添加处理器到记录器
logger2.addHandler(file_handler)
logger2.addHandler(stream_handler)



app = FastAPI()
r = redis.Redis(host='localhost', port=6379, db=0)
executor = ThreadPoolExecutor(max_workers=4)

class TaskResult(BaseModel):
    task_id: str
    results: List[Dict]
    scoreboard: Dict

class TennisDetectionSystem:
    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.initialize_models()
        self.tasks = {}  # Store task-specific data



    def initialize_models(self):
        args = argparse.Namespace(
            path_ball_track_model='./models/TrackNet_model_best.pt',
            path_court_model='./models/model_tennis_court_det_0413.pt',
            path_bounce_model='./models/ctb_regr_bounce.cbm',
            path_action_model='./models/action_model.h5',
            path_input_video='',
            path_output_video=''
        )
        
        self.ball_detector = BallDetector(args.path_ball_track_model, self.device)
        self.court_detector = CourtDetectorNet(args.path_court_model, self.device)
        self.person_detector = PersonDetector(self.device)
        self.bounce_detector = BounceDetector(args.path_bounce_model)
        self.action_det_cla_ = action_detection_classify.action_det_cla()
        self.output = cv2.VideoWriter('./res_hd_service/save.mp4', 
                                      cv2.VideoWriter_fourcc(*'XVID'), 
                                      30, 
                                      (1280 * 2, 720))
        
        self.court_ref = CourtReference()
        self.court = self.court_ref.build_court_reference()
        self.court = cv2.dilate(self.court, np.ones((10, 10), dtype=np.uint8))
        self.court_img = (np.stack((self.court, self.court, self.court), axis=2)*255).astype(np.uint8)
    
    def create_task_context(self, task_id, fps):
        """Create a new context for a task with match constants and state"""
        self.tasks[task_id] = {
            'match_const': MatchConstant(fps), 
            'scoreboard': TennisScoreboard('./models/action_model.h5'),
            'frames_processed': 0,
            'last_results': None
        }
        # Configure match constants
        self.tasks[task_id]['match_const'].set_show_video(False)
        return self.tasks[task_id]
    
    def process_frame(self, task_id: str, frame: np.ndarray):
        """Process a single frame for a specific task"""
        task_data = self.tasks.get(task_id)
        if not task_data:
            raise ValueError(f"No task context found for {task_id}")
            
        match_const = task_data['match_const']
        scoreboard = task_data['scoreboard']
        
        # Resize frame if needed
        frame = cv2.resize(frame, (1280, 720))
        match_const.cal_frames.append(frame)
        match_const.all_frames_count += 1
        match_const.frames_processed += 1
        
        logger.info(f'Processing frame {match_const.all_frames_count} for task {task_id}')
        print(f'Processing frame {match_const.all_frames_count} for task {task_id}')

        if len(match_const.cal_frames) != 3:
            match_const.increase_with_invalid_frame()
            return None
            
        # Run detection models in parallel
        ball_pred, matrix_trans, kp_points, bboxes, probs = self.run_detection_models(
            match_const.cal_frames, 
            match_const.ball_pred
        )

        print('ball_pred: ', ball_pred)
        print('matrix_trans: ', matrix_trans)
        print('kp_points: ', kp_points)
        print('bboxes: ', bboxes)
        print('probs: ', probs)

        # Update match constants with detection results
        match_const.ball_pred = ball_pred
        match_const.round_ball_track.append(ball_pred)
        match_const.round_homography_matrices.append(matrix_trans)
        match_const.round_kp_points_list.append(kp_points)
        
        # Process detections
        cal_ball_track = match_const.round_ball_track[-match_const.round_ball_track_cal_cnt:]
        
        if kp_points is None or np.all(np.array(cal_ball_track) == None):
            logger.info('No detection results for this frame')
            match_const.round_frames_check_res.append(0)
            match_const.round_action_check_res.append(0)
            match_const.round_persons_top.append([None])
            match_const.round_persons_bottom.append([None])
            
            if match_const.round_status == 1 and sum(match_const.round_frames_check_res[-match_const.two_second_frame:]) < match_const.invalid_frame_thre:
                logger2.info('检测到回合结束')
                self.handle_round_end(task_id)
                  
            img_res = match_const.cal_frames[-1].copy()
            # 水平拼接原始图像和处理后的图像
            scoreboard.display_scores(img_res)
            img_concat = np.hstack((match_const.cal_frames[-1], img_res))
            if match_const.show_video:
                cv2.imshow('res', img_concat)
                # 无检出结果，不需要暂停
                cv2.waitKey(1)
            if match_const.save_video:               
                self.output.write(img_concat)


            match_const.cal_frames.pop(0)
            return None
            
        # Bounce detection
        bounces = self.bounce_detector.predict(cal_ball_track)
        ball_shot_idx_in_round, shot_x, shot_y = self.bounce_detector.get_ball_hit_frames(cal_ball_track)
        
        if match_const.round_status == 1 and len(bounces) > 0:
            self.process_bounces(task_id, bounces, cal_ball_track)
            
        # Person detection
        person_top, person_bottom = self.person_detector.track_players_sub1(
            match_const.cal_frames[-1],
            bboxes, 
            probs, 
            matrix_trans, 
            filter_players=match_const.singles
        )
        
        match_const.round_persons_top.append(person_top)
        match_const.round_persons_bottom.append(person_bottom)
        self.store_person_images(task_id, person_top, person_bottom)
        
        if match_const.round_status == 1 and len(ball_shot_idx_in_round) > 0:
            self.process_shots(task_id, ball_shot_idx_in_round, shot_x, shot_y)
            
        # Prepare visualization
        img_res = draw(
            match_const.cal_frames[-1], 
            self.court_img, 
            match_const.minimap_bounces_point_list,  
            cal_ball_track, 
            matrix_trans, 
            kp_points, 
            person_top, 
            person_bottom, 
            draw_trace=True
        )
        
        scoreboard.display_scores(img_res)
        match_const.round_frames_check_res.append(1)
        count_ones,action_imgs = self.action_det_cla_.infer(match_const.cal_frames[-1], person_top, person_bottom)
        if count_ones >= 1:
            match_const.round_action_check_res.append(1)
            for img in action_imgs:
                cv2.imwrite('./action_imgs/'+str(len(match_const.round_action_check_res))+'.png',img)
        else:
            match_const.round_action_check_res.append(0)
        
        # Check for round start
        if match_const.round_status == 0 and sum(match_const.round_frames_check_res[-match_const.two_second_frame:]) > match_const.valid_frame_two and sum(match_const.round_action_check_res[-10:])>3:
            logger2.info('检测到发球动作，新回合开始')
            match_const.round_status_frame = match_const.round_frames_cnt
            match_const.round_status = 1
            logger.info(f'Round started for task {task_id}')
            
            # Check if singles or doubles
            if match_const.round_cnt == 0:
                if len(person_top) > 1 and len(person_bottom) > 1:
                    match_const.singles = False
                    match_const.singles_check = True
                else:
                    match_const.singles = True
                    match_const.singles_check = True
        
        img_concat = np.hstack((match_const.cal_frames[-1], img_res)) # 水平拼接原始图像和处理后的图像
        if match_const.show_video:
            cv2.imshow('res', img_concat)
            # 根据video_debug判断视频是否会暂停
            cv2.waitKey(0) if match_const.video_debug else cv2.waitKey(1)
        if match_const.save_video:               
            self.output.write(img_concat)

        match_const.cal_frames.pop(0)
        return img_res
    
    def run_detection_models(self, cal_frames, ball_pred):
        """Run all detection models in parallel"""
        ball_pred_result = None
        matrix_trans_result = None
        kp_points_result = None
        bboxes_result = None
        probs_result = None
        
        def run_ball_detector():
            nonlocal ball_pred_result
            ball_pred_result = self.ball_detector.infer_model(cal_frames, ball_pred)
            
        def run_court_detector():
            nonlocal matrix_trans_result, kp_points_result
            matrix_trans_result, kp_points_result = self.court_detector.infer_model(cal_frames[-1])
            
        def run_person_detector():
            nonlocal bboxes_result, probs_result
            bboxes_result, probs_result = self.person_detector.infer_model(cal_frames[-1])
            
        threads = [
            threading.Thread(target=run_ball_detector),
            threading.Thread(target=run_court_detector),
            threading.Thread(target=run_person_detector)
        ]
        
        for t in threads:
            t.start()
        for t in threads:
            t.join()
            
        return ball_pred_result, matrix_trans_result, kp_points_result, bboxes_result, probs_result

    def process_bounces(self, task_id, bounces, cal_ball_track):
        """Process detected bounces"""
        task_data = self.tasks[task_id]
        match_const = task_data['match_const']
        
        sorted_bounces = sorted(bounces)
        middle_index = len(sorted_bounces) // 2
        middle_element = sorted_bounces[middle_index]
        round_bounce_cnt = middle_element - len(cal_ball_track)
        whole_bounce_cnt = match_const.all_frames_count + round_bounce_cnt
        bounces_point = match_const.round_ball_track[round_bounce_cnt]
        
        if bounces_point == [None, None] or match_const.round_homography_matrices[round_bounce_cnt] is None:
            return
            
        minimap_bounces_point = cal_minimap_bounces_point(
            bounces_point, 
            match_const.round_homography_matrices[round_bounce_cnt]
        )
        zone_id_list = self.court_ref.zoneid_corres_to_point(minimap_bounces_point)
        
        # Handle bounce tracking
        if len(match_const.bounces_frame_list) > 0:
            if (whole_bounce_cnt - match_const.bounces_frame_list[-1]) == 0:
                pass
            elif (whole_bounce_cnt - match_const.bounces_frame_list[-1]) < 0:
                logger.warning('Removing last bounce point due to overlap')
                match_const.round_bounces_point_list.pop()
                match_const.bounces_frame_list.pop()
                match_const.zone_id_list_list.pop()
                match_const.minimap_bounces_point_list.pop()
                
                match_const.minimap_bounces_point_list.append(minimap_bounces_point)
                match_const.round_bounces_point_list.append(bounces_point)
                match_const.bounces_frame_list.append(whole_bounce_cnt)
                match_const.zone_id_list_list.append(zone_id_list)
            elif (whole_bounce_cnt - match_const.bounces_frame_list[-1]) > 0:
                match_const.minimap_bounces_point_list.append(minimap_bounces_point)
                match_const.round_bounces_point_list.append(bounces_point)
                match_const.bounces_frame_list.append(whole_bounce_cnt)
                match_const.zone_id_list_list.append(zone_id_list)
        else:
            match_const.minimap_bounces_point_list.append(minimap_bounces_point)
            match_const.round_bounces_point_list.append(bounces_point)
            match_const.bounces_frame_list.append(whole_bounce_cnt)
            match_const.zone_id_list_list.append(zone_id_list)
            
    def process_shots(self, task_id, ball_shot_idx_in_round, shot_x, shot_y):
        """Process detected shots"""
        task_data = self.tasks[task_id]
        match_const = task_data['match_const']
        
        middle_index = len(ball_shot_idx_in_round) // 2
        middle_element = ball_shot_idx_in_round[middle_index]
        round_shot_cnt = middle_element - match_const.round_ball_track_cal_cnt
        whole_shot_cnt = match_const.all_frames_count + round_shot_cnt
        
        if match_const.round_ball_track[round_shot_cnt] != [None, None] and 4 <= middle_element <= 5:
            if len(match_const.round_shot_frame_list) > 0:
                if (whole_shot_cnt - match_const.round_shot_frame_list[-1]) == 0:
                    pass
                elif (whole_shot_cnt - match_const.round_shot_frame_list[-1]) < match_const.min_shot_frame_margin:
                    logger.warning('Removing last shot point due to overlap')
                    match_const.round_shot_frame_list.pop()
                    match_const.round_shot_frame_property.pop()
                    
                    property = self.person_detector.shot_property(
                        match_const.round_persons_top,
                        match_const.round_persons_bottom,
                        shot_x[middle_index], 
                        shot_y[middle_index]
                    )
                    match_const.round_shot_frame_list.append(whole_shot_cnt)
                    match_const.round_shot_frame_property.append(property)
                elif (whole_shot_cnt - match_const.round_shot_frame_list[-1]) > match_const.min_shot_frame_margin:
                    property = self.person_detector.shot_property(
                        match_const.round_persons_top,
                        match_const.round_persons_bottom,
                        shot_x[middle_index], 
                        shot_y[middle_index]
                    )
                    match_const.round_shot_frame_list.append(whole_shot_cnt)
                    match_const.round_shot_frame_property.append(property)
            else:
                property = self.person_detector.shot_property(
                    match_const.round_persons_top,
                    match_const.round_persons_bottom,
                    shot_x[middle_index], 
                    shot_y[middle_index]
                )
                match_const.round_shot_frame_list.append(whole_shot_cnt)
                match_const.round_shot_frame_property.append(property)
                
    def store_person_images(self, task_id, person_top, person_bottom):
        """Store cropped images of detected players"""
        task_data = self.tasks[task_id]
        match_const = task_data['match_const']
        frame_date = dt.now().strftime('%Y%m%d_%H%M%S')
        blank_frames = np.empty((0, 135, 240, 3), dtype=np.float32)
        
        # Process top player
        if len(person_top) == 0:
            match_const.round_persons_top_img.append(blank_frames)
        else:
            point_list = person_top[0][0]
            pt_width = point_list[2] - point_list[0]
            pt_height = point_list[3] - point_list[1]
            tx = int(max(0, point_list[0] - pt_width/2))
            ty = int(max(0, point_list[1] - pt_height/2))
            bx = int(min(1280, point_list[2] + pt_width/2))
            by = int(min(720, point_list[3] + pt_height/2))
            img_cut = match_const.cal_frames[-1][ty:by, tx:bx]
            img_cut = cv2.resize(img_cut, (135, 240))
            cv2.imwrite(f'./tmp/top_{task_id}_{frame_date}.jpg', img_cut)
            match_const.round_persons_top_img.append(img_cut)
            
        # Process bottom player
        if len(person_bottom) == 0:
            match_const.round_persons_bottom_img.append(blank_frames)
        else:
            point_list = person_bottom[0][0]
            pt_width = point_list[2] - point_list[0]
            pt_height = point_list[3] - point_list[1]
            tx = int(max(0, point_list[0] - pt_width/2))
            ty = int(max(0, point_list[1] - pt_height/2))
            bx = int(min(1280, point_list[2] + pt_width/2))
            by = int(min(720, point_list[3] + pt_height/2))
            img_cut = match_const.cal_frames[-1][ty:by, tx:bx]
            img_cut = cv2.resize(img_cut, (135, 240))
            cv2.imwrite(f'./tmp/bottom_{task_id}_{frame_date}.jpg', img_cut)
            match_const.round_persons_bottom_img.append(img_cut)
            
    def handle_round_end(self, task_id):
        """Handle the end of a round and calculate scores"""
        task_data = self.tasks[task_id]
        match_const = task_data['match_const']
        scoreboard = task_data['scoreboard']
        
        match_const.round_status = 0
        match_const.round_cnt += 1
        
        # Check if we need to add any inferred bounces
        tmp_check = scoreboard.bounces_check(
            match_const.bounces_frame_list,
            match_const.round_shot_frame_list,
            match_const.round_shot_frame_property,
            match_const.min_shot_frame_margin
        )
        
        if tmp_check >= 0:
            if match_const.round_ball_track[tmp_check] != [None, None] and \
               match_const.round_homography_matrices[tmp_check] is not None:
                minimap_bounces_point = cal_minimap_bounces_point(
                    match_const.round_ball_track[tmp_check],
                    match_const.round_homography_matrices[tmp_check]
                )
                zone_id_list = self.court_ref.zoneid_corres_to_point(minimap_bounces_point)
                match_const.bounces_frame_list.append(match_const.round_shot_frame_list[tmp_check])
                match_const.zone_id_list_list.append(zone_id_list)
        
        # Determine the score
        scoreboard.determine_score(
            match_const.singles,
            match_const.bounces_frame_list,
            match_const.zone_id_list_list,
            match_const.round_shot_frame_list,
            match_const.round_shot_frame_property,
            match_const.round_persons_top_img,
            match_const.round_persons_bottom_img
        )
        
        # Clear round-specific data
        match_const.round_clear()
        
    def get_task_results(self, task_id):
        """Get current results for a task"""
        task_data = self.tasks.get(task_id)
        if not task_data:
            return None
            
        scoreboard = task_data['scoreboard']
        return {
            'scoreboard': {
                'player1_match': scoreboard.matches[1],  #Matches(p1-p2):  {self.matches[1]} - {self.matches[2]}
                'player2_match': scoreboard.matches[2],
                'player1_set': scoreboard.sets[1],  #Sets(p1-p2)   :  {self.sets[1]} - {self.sets[2]}
                'player2_set': scoreboard.sets[2],
                'player1_point': scoreboard.scores[1],    #Points(p1-p2) :  {self.scores[1]} - {self.scores[2]}
                'player2_point': scoreboard.scores[2],
                # 'current_server': scoreboard.current_server,
                # 'game_status': scoreboard.game_status
            },
            'frames_processed': task_data['frames_processed']
        }
    
    # def encode_image(self, image: np.ndarray) -> Optional[str]:
    #     """Encode image to base64 string"""
    #     try:
    #         _, buffer = cv2.imencode('.jpg', image)
    #         return base64.b64encode(buffer).decode('utf-8')
    #     except Exception as e:
    #         logger.error(f"Error encoding image: {str(e)}")
    #         return None

# Initialize the tennis detection system
tennis_system = TennisDetectionSystem()

def frames_processing_worker():
    """Background worker that processes frames from the queue"""
    logger.info("Starting frames processing worker")
    while True:
        try:
            # Get all active task queues
            for task_key in r.scan_iter("*_queue"):
                task_id = task_key.decode().replace("_queue", "")
                
                # Check if task is still active
                # if not r.exists(task_id):
                #     tennis_system.cleanup_task(task_id)
                #     continue
                
                # Process frames from the queue
                while True:
                    frame_data = r.lpop(task_key)
                    if not frame_data:
                        break
                    
                    try:
                        # Decode the frame
                        frame = cv2.imdecode(np.frombuffer(frame_data, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if frame is None:
                            logger.warning(f"Failed to decode frame for task {task_id}")
                            continue
                        
                        # Process the frame
                        tennis_system.process_frame(task_id, frame)
                        
                    except Exception as e:
                        logger.error(f"Error processing frame for task {task_id}: {str(e)}")
                        continue
            
            # Sleep briefly to prevent busy waiting
            time.sleep(0.1)
            
        except Exception as e:
            logger.error(f"Error in frames processing worker: {str(e)}")
            time.sleep(1)

# API Endpoints
@app.post("/start")
async def start_task(fps: int = Body(..., embed=True, title="FPS", description="视频帧率")):
    task_id = str(uuid.uuid4())
    tennis_system.create_task_context(task_id, fps=fps)
    r.hset(task_id, "status", "running")
    return {"task_id": task_id}

@app.post("/submit/{task_id}")
async def submit_frame(task_id: str, video_chunk: bytes = Body(...)):
    """Submit a frame for processing"""
    if not r.exists(task_id):
        raise HTTPException(status_code=404, detail="Task not found")
    
    # Decode frame (this is fast and can be done in the API thread)
    try:
        print('before decode_h265')
        frames = decode_h265_to_images(video_chunk)
        count = 0
        print('before cv2.imencode')
        # Encode and push to processing queue
        for frame in frames:
            _, encoded = cv2.imencode('.jpg', frame)
            r.rpush(f"{task_id}_queue", encoded.tobytes())
            count = count + 1
        if count == 0:
            raise HTTPException(status_code=400, detail="Frame decoding failed")

        return {"status": "frame queued", "count": count}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/end/{task_id}")
async def end_task(task_id: str) -> TaskResult:
    """Finalize a task and get results"""
    if not r.exists(task_id):
        raise HTTPException(status_code=404, detail="Task not found")
    
    # Mark task as completed
    r.hset(task_id, "status", "completed")
    
    # Wait for queue to empty
    start_time = time.time()
    while r.llen(f"{task_id}_queue") > 0:
        if time.time() - start_time > 30:  # 30 second timeout
            raise HTTPException(status_code=408, detail="Timeout waiting for queue to empty")
        await asyncio.sleep(0.5)
    
    # Collect results
    results = []
    while r.llen(f"{task_id}_results") > 0:
        result_data = r.lpop(f"{task_id}_results")
        try:
            results.append(json.loads(result_data.decode()))
        except json.JSONDecodeError:
            continue
    
    # Get final task status
    processed_frames = int(r.hget(task_id, "processed_frames") or 0)
    task_data = tennis_system.tasks.get(task_id)

    if tennis_system.tasks[task_id]['match_const'].save_video:
        tennis_system.output.release()
    
    if not task_data:
        raise HTTPException(status_code=404, detail="Task data not found")
    print('task_data: ', task_data)
    
    scoreboard = {
        'player1_matches': task_data['scoreboard'].matches[1],  #Matches(p1-p2):  {self.matches[1]} - {self.matches[2]
        'player2_matches': task_data['scoreboard'].matches[2],
        'player1_sets': task_data['scoreboard'].sets[1],   #Sets(p1-p2)   :  {self.sets[1]} - {self.sets[2]}
        'player2_sets': task_data['scoreboard'].sets[2],
        'player1_score': task_data['scoreboard'].scores[1],     #Points(p1-p2) :  {self.scores[1]} - {self.scores[2]}
        'player2_score': task_data['scoreboard'].scores[2],
        # 'current_server': task_data['scoreboard'].current_server,
        # 'game_status': task_data['scoreboard'].game_status
    }
    print('scoreboard: ', scoreboard)
    

    # Clean up
    for key in [f"{task_id}_processed", f"{task_id}_results", task_id]:
        r.delete(key)
    tennis_system.tasks.pop(task_id, None)
    print('taskResult: ', TaskResult(
        task_id=task_id,
        results=results,
        scoreboard=scoreboard
    ))
    
    return TaskResult(
        task_id=task_id,
        results=results,
        scoreboard=scoreboard
    )

@app.get("/status/{task_id}")
async def get_task_status(task_id: str):
    """Check the status of a task"""
    if not r.exists(task_id):
        raise HTTPException(status_code=404, detail="Task not found")
    
    status = r.hget(task_id, "status").decode()
    processed_frames = int(r.hget(task_id, "processed_frames") or 0)
    queue_size = r.llen(f"{task_id}_queue")
    
    return {
        "task_id": task_id,
        "status": status,
        "processed_frames": processed_frames,
        "queued_frames": queue_size
    }

def decode_h265_to_image(data: bytes) -> np.ndarray:
    """Decode H.265 video chunk to image frame"""
    print('enter decode_h265_to_image')
    cmd = [
        "ffmpeg",
        "-f", "hevc",
        "-i", "pipe:0",
        "-f", "image2pipe",
        "-pix_fmt", "bgr24",
        "-vcodec", "mjpeg",
        "pipe:1"
    ]
    
    process = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    print('before communicat')
    out, err = process.communicate(data)
    print('after process.communicate')
    if process.returncode != 0:
        logger.error(f"FFmpeg decode error: {err.decode()}")
        return None
    print('before cv2.imdecode')
    frame = cv2.imdecode(np.frombuffer(out, dtype=np.uint8), cv2.IMREAD_COLOR)
    return frame

def decode_h265_to_images(h265_bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
        tmp_file.write(h265_bytes)
        temp_path = tmp_file.name
    cmd = [
        "ffmpeg",
        "-i", temp_path,
        "-f", "image2pipe",
        "-pix_fmt", "bgr24",
        "-vcodec", "rawvideo", "-"
    ]
    width, height = get_video_resolution(temp_path)
    print(width, height)
    pipe = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10**8)
    try:
        while True:
            raw_data = pipe.stdout.read(width * height * 3)
            if not raw_data:
                break
            frame = np.frombuffer(raw_data, dtype='uint8').reshape((height, width, 3))
            yield frame
    finally:
        try:
            os.remove(temp_path)
        except PermissionError:
            pass

def get_video_resolution(video_path):
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=s=x:p=0",
        video_path
    ]
    output = subprocess.check_output(cmd).decode().strip()
    width, height = map(int, output.split('x'))
    return (width, height)

@app.on_event("startup")
async def startup_event():
    """Start background processing thread on startup"""
    thread = threading.Thread(target=frames_processing_worker, daemon=True)
    thread.start()
    logger.info("Started frames processing worker thread")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
