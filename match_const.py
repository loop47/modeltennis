import os

class MatchConstant:
    def __init__(self,fps):

        self.three_second_frame = 3*fps
        self.invalid_frame_thre = 10  ## 3s内有效帧小于此数，判断回合结束
        self.two_second_frame = 2*fps
        self.valid_frame_two = int(2*fps*0.8) ## 2s内大于此数，判断回合开始
        self.round_status = 0 # 0-回合终止， 1 回合开始
        self.round_cnt = 0

        self.ball_track = []
        self.ball_pred = [None, None]
        self.homography_matrices = []
        self.points_list = []
        self.persons_top, self.persons_bottom = [], []

        self.frames = []
        self.frames_count = 0
        self.frames_check_res = []
        
        self.bounces_frame_list = []
        self.zone_id_list_list = []
        self.shot_frame_list = []
        self.shot_frame_property = [] # 0, 击打 1，落地
        self.frames_check_res = []

        self.singles = True #单打、双打
        self.singles_check = False
    
        self.bounces_flag = False
        self.bounces_count = 0
        self.bounces_point = None
        self.shot_flag = False
        self.show_video = True
        self.video_debug = True
        self.save_video = True
        self.time_statis = True

        self.check_cons()
    def check_cons(self):
        self.video_debug = False if not self.show_video else self.video_debug # 如果self.show_video为false则video_debug也为false

    def round_clear(self):
        ## 1分计分完成，相应数据清空
        self.bounces_frame_list.clear()
        self.zone_id_list_list.clear
        self.shot_frame_list.clear()
        self.shot_frame_property.clear()
        self.frames_check_res.clear()

if __name__ == '__main__':
    pass