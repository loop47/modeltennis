# -*- coding: utf-8 -*-

import os
import logging
import numpy as np
import cv2
# from keras.models import load_model

# from MoveNet import run_inference

# 获取与主模块相同的日志记录器
logger = logging.getLogger(__name__)

class TennisScoreboard:
    def __init__(self, action_model_path = None):
        # 网球场地竖直，1为远端球员，即屏幕上方球员；2为近端球员，即屏幕下方球员
        self.scores = {1: 0, 2: 0}       # 分
        self.scores_show = {1: 0, 2: 0}  # 显示得分
        self.sets = {1: 0, 2: 0}         # 局
        self.matches = {1: 0, 2: 0}      # 盘
        self.current_set = 1
        self.tie_break = False      # 抢七
        self.tie_break_score = {1: 0, 2: 0}
        self.batting = [0, 0]
        #The target for now is 6 but can be changed in the future
        self.target_games = 6

        if action_model_path == None:
            self.action_model = None
        else:
            # self.action_model = load_model(action_model_path, compile=False)
            self.action_model = None
        ## 四分类模型
        self.movement_mapping = {0: 'backhand', 1: 'forehand', 2: 'serve', 3: 'smash'}
        self.HEIGHT, self.WEIGHT =  135, 240

    def add_point(self, player):
        """
        Add a point to the specified player (1 or 2)
        """
        logger.info(f'[player:{player} add 1 point]' )
        if self.tie_break:
            self.tie_break_score[player] += 1
            self.check_tie_break_winner(player)
        else:
            self.scores[player] += 1
            self.check_game_winner(player)

    def check_game_winner(self, player):
        """
        Check if the current player has won the game
        """
        opponent = 2 if player == 1 else 1
        if self.scores[player] >= 4 and self.scores[player] - self.scores[opponent] >= 2:
            self.sets[player] += 1
            self.reset_game_scores()
            self.check_set_winner(player)

    def check_set_winner(self, player):
        """
        Check if the current player has won the set
        """
        opponent = 2 if player == 1 else 1
        if self.sets[player] >= 6 and self.sets[player] - self.sets[opponent] >= 2:
            self.matches[player] += 1
            self.reset_set_scores()
            self.check_match_winner(player)
        elif self.sets[player] == 6 and self.sets[opponent] == 6:
            self.start_tie_break()

    def check_match_winner(self, player):
        """
        Check if the current player has won the match
        """
        if self.matches[player] >= 3:
            print(f"Player {player} wins the match!")
            self.reset_match_scores()

    def start_tie_break(self):
        """
        Start a tie-break
        """
        self.tie_break = True
        print("Tie-break started")

    def check_tie_break_winner(self, player):
        """
        Check if the current player has won the tie-break
        """
        opponent = 2 if player == 1 else 1
        if self.tie_break_score[player] >= 7 and self.tie_break_score[player] - self.tie_break_score[opponent] >= 2:
            self.sets[player] += 1
            self.reset_tie_break_scores()
            self.check_set_winner(player)

    def reset_game_scores(self):
        """
        Reset game scores
        """
        self.scores = {1: 0, 2: 0}

    def reset_set_scores(self):
        """
        Reset set scores
        """
        self.sets = {1: 0, 2: 0}

    def reset_tie_break_scores(self):
        """
        Reset tie-break scores
        """
        self.tie_break_score = {1: 0, 2: 0}
        self.tie_break = False

    def reset_match_scores(self):
        """
        Reset match scores
        """
        self.matches = {1: 0, 2: 0}
        self.reset_set_scores()

    def display_scores(self):
        """
        Display current scores
        """
        print(f"Player 1: {self.scores[1]} - Player 2: {self.scores[2]}")
        print(f"sets: Player 1: {self.sets[1]} - Player 2: {self.sets[2]}")
        print(f"matches: Player 1: {self.matches[1]} - Player 2: {self.matches[2]}")
        if self.tie_break:
            print(f"Tie-break: Player 1: {self.tie_break_score[1]} - Player 2: {self.tie_break_score[2]}")
    
    def display_scores(self, frame):
        """
        Display current scores on the frame
        """
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8
        color = (255, 255, 255)  # White color
        thickness = 2
        # Display scores
        cv2.putText(frame, f"Matches(p1-p2):  {self.matches[1]} - {self.matches[2]}", (10, 30), font, font_scale, color, thickness)
        cv2.putText(frame, f"Sets(p1-p2)   :  {self.sets[1]} - {self.sets[2]}", (10, 60), font, font_scale, color, thickness)
        cv2.putText(frame, f"Points(p1-p2) :  {self.scores[1]} - {self.scores[2]}", (10, 90), font, font_scale, color, thickness)
    
        if self.tie_break:
            cv2.putText(frame, f"Tie-break: Player 1: {self.tie_break_score[1]} - Player 2: {self.tie_break_score[2]}", (10, 150), font, font_scale, color, thickness)
    
    def bounces_check(self, bounces_frame_list, shot_frame_list, shot_frame_property, margin):
        print('Enter bounces_check')
        logger.debug('Enter bounces_check')
        logger.debug(f'bounces_frame_list, {bounces_frame_list}')
        logger.debug(f'shot_frame_list, {shot_frame_list}')
        logger.debug(f'shot_frame_property, {shot_frame_property}')

        for i in range(len(shot_frame_property) - 1, -1, -1):
            if shot_frame_property[i] == 0:  ##查找最后一个为0的索引，倾向于非击打（在地面上的弹跳）
                if len(bounces_frame_list)==0 or (shot_frame_list[i] - bounces_frame_list[-1] > margin):
                    return i
        return -1
    
    # 准备加入动作识别模型进行判断的
    def action_recognition(self, round_persons_top_img, round_persons_bottom_img):
        if round_persons_top_img == None:
            return 0
        # frame_numbers = [2, 4, 6, 8, 10, 12, 14, 16, 17, 19, 20, 22, 23, 25, 26, 28,
        #                 29, 31, 32, 34, 35, 37, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56]
        # for frame_number in frame_numbers:
            
        #     frame = round_persons_top_img[frame_number - 1]
        #     frame = run_inference(self.HEIGHT, self.WEIGHT, frame)
        #     # cv2.imshow('skel', frame)
        #     # cv2.waitKey(3)
        #     frame = np.array(frame).astype(np.float32)
        #     frame = frame / 255.0
        #     selected_frames = np.append(selected_frames, np.array([frame]), axis=0)
        # predictions = self.model.predict(np.expand_dims(selected_frames, axis=0))
        # print('predictions: ', predictions)
        # predicted_class = np.argmax(predictions)
        # return predicted_class

    def determine_score(self, singles, 
                        bounces_frame_list, 
                        zone_id_list_list, 
                        shot_frame_list, 
                        shot_frame_property,
                        round_persons_top_img = None,
                        round_persons_bottom_img = None
                        ):
        logger.debug('//////in determine_score//////')
        logger.debug(f'bounces_frame_list: {bounces_frame_list}')
        logger.debug(f'zone_id_list_list: {zone_id_list_list}')

        # 初始化变量
        previous_id = None # 4-上半场，5-下半场
        group_index = 0
        groups = []
        current_group = []

        for zone_id_list in zone_id_list_list:
            if zone_id_list == []: ###之后要判断为什么为空
                pass
            if int(4) in zone_id_list: # 落在上半场
                current_id = int(4)
                if current_id != previous_id:
                    # 如果当前值与前一个值不同，保存当前组并开始新组
                    if current_group:
                        groups.append(current_group)
                        current_group = []
                    group_index += 1
                current_group.append(zone_id_list)
                previous_id = current_id
            elif int(5) in zone_id_list: # 落在下半场
                current_id = int(5)
                if current_id != previous_id:
                    # 如果当前值与前一个值不同，保存当前组并开始新组
                    if current_group:
                        groups.append(current_group)
                        current_group = []
                    group_index += 1
                current_group.append(zone_id_list)
                previous_id = current_id
            else:
                pass
        # 添加最后一组
        if current_group:
            groups.append(current_group)

        logger.debug(f'groups: {groups}')
        if len(groups) == 0: # 无区域，基本不会出现
            pass
        elif len(groups) == 1: # 只有一次弹跳，需要判断是发球失误还是发球得分
            ret = self.action_recognition(round_persons_top_img, round_persons_bottom_img)
            if ret == 2: # 表示发球，则此回合判分
                flag = 0
                if int(4) in groups[-1][0]: ## 最后一个落在上半场
                    for x in groups[-1]:
                        if int(8) in x: #落在单人上半场
                            self.add_point(2) # 下半场选手得分
                            flag = 1
                            break
                    if flag == 0:
                        self.add_point(1) #上半场选手得分

                elif int(5) in groups[-1][0]: ## 最后一个落在下半场
                    for x in groups[-1]:
                        if int(9) in x: #落在单人下半场
                            self.add_point(1) # 上半场选手得分
                            flag = 1
                            break
                    if flag == 0:
                        self.add_point(2)
            else: #，否则为传递球,不判分
                pass
        else: # 有多次弹跳
            # groups[-1] 
            # ### method1：看最后一组的第一个值落在哪；如此判断，会导致提前的误识别，可能导致判断出界
            # if int(4) in groups[-1][0]: ## 落在上半场
            #     if int(8) in groups[-1][0]: #落在单人上半场
            #         self.add_point(2)
            #     else:
            #         self.add_point(1)
            
            # if int(5) in groups[-1][0]: ## 落在下半场
            #     if int(9) in groups[-1][0]: #落在单人下半场
            #         self.add_point(1)
            #     else:
            #         self.add_point(2)

            # ### method2：看最后一组的是否有值落在对应区域内
            flag = 0
            if int(4) in groups[-1][0]: ## 最后一个落在上半场
                ### 判断上一个球是否在界内
                if int(5) in groups[-2][0]: ## 最后第二个落在下半场
                    for x in groups[-2]:
                        if int(9) in x: # 落在单人下半场，倒数第二个未出界，按原有逻辑判断
                            pass
                        else:  #倒数第二个球出界，认为是对方出界后把球打了过来
                            self.add_point(1) #上半场选手得分
                            break
                for x in groups[-1]:
                    if int(8) in x: #落在单人上半场
                        self.add_point(2) # 下半场选手得分
                        flag = 1
                        break
                if flag == 0:
                    self.add_point(1) #上半场选手得分

            elif int(5) in groups[-1][0]: ## 最后一个落在下半场
                ### 判断上一个球是否在界内
                if int(4) in groups[-2][0]: ## 最后第二个落在上半场
                    for x in groups[-2]:
                        if int(8) in x: #落在单人上半场
                            pass
                        else: #倒数第二个球出界，认为是对方出界后把球打了过来
                            self.add_point(2) # 下半场选手得分
                            break

                for x in groups[-1]:
                    if int(9) in x: #落在单人下半场
                        self.add_point(1) # 上半场选手得分
                        flag = 1
                        break
                if flag == 0:
                    self.add_point(2)
            else:
                print('error')

if __name__ == '__main__':
    # Create a blank image
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    scoreboard = TennisScoreboard()
    # scoreboard.add_point(1)
    # scoreboard.add_point(1)
    # scoreboard.add_point(1)
    # scoreboard.add_point(1)
    zone_id_list_list = [[4, 6, 8], [4], [5, 7, 9], [4, 6, 8], [5, 7, 9], [4, 6, 8], [5, 7, 9, 12], [4, 6, 8], [5, 7, 9], [4], [5, 7, 9, 12], [4, 6, 8], [], [4]]
    bounces_frame_list = [150, 165, 179, 209, 245, 273, 302, 335, 369, 401, 427, 462, 483, 513]
    zone_id_list_list = [[4, 6, 8], [4], [5, 7, 9], [4, 6, 8], [5, 7, 9], [4, 6, 8], [5, 7, 9, 12], [4, 6, 8], [5, 7, 9], [4], [5, 7, 9, 12], [4, 6, 8], [], [4]]
    shot_frame_list = [39, 39, 39, 39, 54, 54, 74, 74, 84, 84, 84, 84, 90, 147, 147, 147, 160, 160, 177, 187, 187, 187, 187, 187, 207, 233, 245, 245, 245, 249, 249, 249, 303, 303, 314, 313, 313, 313, 331, 333, 344, 367, 375, 375, 375, 375, 375, 429, 439, 439, 439, 438, 446, 459, 461]
    shot_frame_property = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    scoreboard.determine_score(False, bounces_frame_list, zone_id_list_list, shot_frame_list, shot_frame_property)

    # Display scores on the frame
    scoreboard.display_scores(frame)

    # Show the frame
    cv2.imshow('Tennis Scoreboard', frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()