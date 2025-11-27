import os
import numpy as np
class MatchConstant:
    def __init__(self,fps):

        self.three_second_frame = 3*fps
        self.two_second_frame = 2*fps

        self.invalid_frame_thre = 15              # 3s内有效帧小于此数，判断回合结束，更适合非剪辑视频
        self.invalid_frame_two = 15               # 2s内有效帧小于此数，判断回合结束，适合剪辑视频

        self.valid_frame_two = int(2*0.5*fps)      # 2s内大于此数，判断回合开始
        self.min_shot_frame_margin = int(fps*0.4)
        self.min_bounce_frame_margin = int(fps*0.4)
        # 针对于整场比赛
        self.all_frames_count = -1         # 为了后续的计数方便，这里直接从-1开始算起
        self.cal_frames = []               # 维持3张图片，用于计算
        self.frames_processed = 0
        self.round_ball_track_cal_cnt = 10 # 使用几个轨迹用于计算弹跳

        self.round_status = 0              # 0-回合终止， 1 回合开始
        self.round_cnt = 0       

        self.singles = False #单打、双打  默认为双打，在第一回合中核查
        self.singles_check = False
    
        self.show_video = True
        self.video_debug = False #False 播放不暂停；True 播放暂停
        self.save_video = True
        self.time_statis = True
        
        # 回合内的计数,回合结束后清零即开始记录，并非从回合开始才开始计数
        self.round_status_frame = -1
        self.round_frames_cnt = 0
        self.round_frames_check_res = []
        self.round_action_check_res = []
        
        self.ball_pred = [None, None]  #这个在每回合要重新初始化******************
        self.round_ball_track = []

        self.round_bounces_point_list = []
        self.bounces_frame_list = []
        self.zone_id_list_list = []
        self.minimap_bounces_point_list = []

        self.round_kp_points_list = []
        self.round_homography_matrices = []

        self.round_shot_frame_list = []
        self.round_shot_frame_property = [] # 0, 击打 1，落地
        
        self.round_persons_top = [] 
        self.round_persons_bottom = []

        self.round_persons_top_img = [] 
        self.round_persons_bottom_img = [] 

        self.check_cons()
        
    def check_cons(self):
        self.video_debug = False if not self.show_video else self.video_debug # 如果self.show_video为false则video_debug也为false
    
    def set_show_video(self, video_flag):
        self.show_video = video_flag


    def round_clear(self):
        ## 1分计分完成，相应数据清空
        self.round_status_frame = -1
        self.round_frames_cnt = 0
        self.round_frames_check_res.clear()

        self.ball_pred = [None, None]
        self.round_ball_track.clear()
        
        self.round_bounces_point_list.clear()
        self.bounces_frame_list.clear()
        self.zone_id_list_list.clear()
        self.minimap_bounces_point_list = []

        self.round_kp_points_list.clear()
        self.round_homography_matrices.clear()

        self.round_shot_frame_list.clear()
        self.round_shot_frame_property.clear()

        self.round_persons_top.clear() 
        self.round_persons_bottom.clear()

        self.round_persons_top_img = [] 
        self.round_persons_bottom_img = [] 

    def increase_with_invalid_frame(self):
        # 遇到无效帧时的数据自增操作
        self.round_frames_cnt += 1
        self.round_frames_check_res.append(0) 
        self.round_ball_track.append([None, None])
        self.round_homography_matrices.append([None])
        self.round_kp_points_list.append([None])
        self.round_persons_top.append([None]) 
        self.round_persons_bottom.append([None])
        # 无效帧不需要对img进行自增操作
        # blank_frames = np.empty((0, 135, 240, 3), dtype=np.float32)
        # self.round_persons_top_img.append(blank_frames) 
        # self.round_persons_bottom_img.append(blank_frames) 

if __name__ == '__main__':
    pass