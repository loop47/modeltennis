import catboost as ctb
import pandas as pd
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import distance

class BounceDetector:
    def __init__(self, path_model=None):
        self.model = ctb.CatBoostRegressor()
        self.threshold = 0.45
        if path_model:
            self.load_model(path_model)
        
    def load_model(self, path_model):
        self.model.load_model(path_model)
    
    def prepare_features(self, x_ball, y_ball):
        labels = pd.DataFrame({'frame': range(len(x_ball)), 'x-coordinate': x_ball, 'y-coordinate': y_ball})
        # print('lables: \n', labels)
        num = 3
        eps = 1e-15
        for i in range(1, num):    # 使用前后3帧来计算
            labels['x_lag_{}'.format(i)] = labels['x-coordinate'].shift(i)                # 滞后值
            labels['x_lag_inv_{}'.format(i)] = labels['x-coordinate'].shift(-i)           # 逆滞后值
            labels['y_lag_{}'.format(i)] = labels['y-coordinate'].shift(i)
            labels['y_lag_inv_{}'.format(i)] = labels['y-coordinate'].shift(-i) 
            labels['x_diff_{}'.format(i)] = abs(labels['x_lag_{}'.format(i)] - labels['x-coordinate'])        # 差分值（diff）
            labels['y_diff_{}'.format(i)] = labels['y_lag_{}'.format(i)] - labels['y-coordinate']
            labels['x_diff_inv_{}'.format(i)] = abs(labels['x_lag_inv_{}'.format(i)] - labels['x-coordinate']) # 逆差分值（diff_inv）
            labels['y_diff_inv_{}'.format(i)] = labels['y_lag_inv_{}'.format(i)] - labels['y-coordinate']
            labels['x_div_{}'.format(i)] = abs(labels['x_diff_{}'.format(i)]/(labels['x_diff_inv_{}'.format(i)] + eps)) # 比率值（div）
            labels['y_div_{}'.format(i)] = labels['y_diff_{}'.format(i)]/(labels['y_diff_inv_{}'.format(i)] + eps)
        
        # print('lables2: \n', labels)

        for i in range(1, num):
            labels = labels[labels['x_lag_{}'.format(i)].notna()]
            labels = labels[labels['x_lag_inv_{}'.format(i)].notna()]
        labels = labels[labels['x-coordinate'].notna()] 
        
        colnames_x = ['x_diff_{}'.format(i) for i in range(1, num)] + \
                     ['x_diff_inv_{}'.format(i) for i in range(1, num)] + \
                     ['x_div_{}'.format(i) for i in range(1, num)]
        colnames_y = ['y_diff_{}'.format(i) for i in range(1, num)] + \
                     ['y_diff_inv_{}'.format(i) for i in range(1, num)] + \
                     ['y_div_{}'.format(i) for i in range(1, num)]
        colnames = colnames_x + colnames_y
        # print('lables3: \n', labels)

        features = labels[colnames]
        return features, list(labels['frame'])
    
    def predict(self, ball_track, smooth=True):
        # bounce detection
        x_ball = [x[0] for x in ball_track]
        y_ball = [x[1] for x in ball_track]
        if smooth:
            # x_ball, y_ball = self.smooth_predictions(x_ball, y_ball) # 为三次函数差值, 三次差值效果并不理想
            x_ball, y_ball = self.interpolate_ball_positions(x_ball, y_ball)  #双线性差值
        features, num_frames = self.prepare_features(x_ball, y_ball)
        preds = self.model.predict(features)
        ind_bounce = np.where(preds > self.threshold)[0]
        if len(ind_bounce) > 0:
            ind_bounce = self.postprocess(ind_bounce, preds)
        frames_bounce = [num_frames[x] for x in ind_bounce]
        return set(frames_bounce)

    def predict_and_hit(self, ball_track, smooth=True):
        x_ball = [x[0] for x in ball_track]
        y_ball = [x[1] for x in ball_track]
        if smooth:
            # x_ball, y_ball = self.smooth_predictions(x_ball, y_ball) # 为三次函数差值
            x_ball, y_ball = self.interpolate_ball_positions(x_ball, y_ball)  #双线性差值
            ball_track = list(zip(x_ball, y_ball))
        features, num_frames = self.prepare_features(x_ball, y_ball)
        preds = self.model.predict(features)
        ind_bounce = np.where(preds > self.threshold)[0]
        if len(ind_bounce) > 0:
            ind_bounce = self.postprocess(ind_bounce, preds)
        frames_bounce = [num_frames[x] for x in ind_bounce]


        features['ball_hit'] = 0       
        # print('features: \n', features)
        # print('len-features: ', len(features))
        for i in range(1, len(features)-1):
            negative_position_change = (features['y_diff_inv_1'].iloc[i] >= 0 > features['y_diff_inv_1'].iloc[i + 1]) or \
                                        (features['y_diff_inv_1'].iloc[i] > 0 >= features['y_diff_inv_1'].iloc[i + 1])
            positive_position_change = (features['y_diff_inv_1'].iloc[i] <= 0 < features['y_diff_inv_1'].iloc[i + 1]) or \
                                        (features['y_diff_inv_1'].iloc[i] < 0 <= features['y_diff_inv_1'].iloc[i + 1])

            if negative_position_change or positive_position_change: #前后有值的变化
                features.loc[features.index[i], 'ball_hit'] = 1
        # print('afrer features: \n', features)

        frame_nums_with_ball_hits = features[features['ball_hit'] == 1].index.tolist()

        return set(frames_bounce), frame_nums_with_ball_hits, ball_track

    def get_ball_hit_frames(self, ball_track):
        x_ball = [x[0] for x in ball_track]
        y_ball = [x[1] for x in ball_track]
        # 将 x_ball 和 y_ball 组合成一个 DataFrame
        df_ball_track = pd.DataFrame({'x': x_ball, 'y': y_ball})
        # 插值处理缺失值
        df_ball_track = df_ball_track.interpolate(method='linear')
        # # 向前填充第一行的缺失值      ###不需要填补最前和最后的，因为是动态更新的
        # df_ball_track = df_ball_track.ffill()
        # # 向后填充最后一行的缺失值（如果需要）
        # df_ball_track = df_ball_track.bfill()
        # 从 DataFrame 中提取 x 和 y 列，并转换为列表
        # x_ball_interpolated = df_ball_track['x'].tolist()
        # y_ball_interpolated = df_ball_track['y'].tolist()

        df_ball_track['ball_hit'] = 0
        # print('df_ball_track: \n', df_ball_track)

        ### 滑动平均
        df_ball_track['y_rolling_mean'] = df_ball_track['y'].rolling(window=5, min_periods=1,center=False).mean()
        df_ball_track['delta_y'] = df_ball_track['y_rolling_mean'].diff()
        df_ball_track['x_rolling_mean'] = df_ball_track['x'].rolling(window=5, min_periods=1,center=False).mean()
        df_ball_track['delta_x'] = df_ball_track['x_rolling_mean'].diff()
        # 非滑动平均
        df_ball_track['delta_y'] = df_ball_track['y'].diff()
        df_ball_track['delta_x'] = df_ball_track['y'].diff()


        df_ball_track['delta_l'] = df_ball_track['delta_x'] * df_ball_track['delta_x'] + df_ball_track['delta_y'] * df_ball_track['delta_y']

        # minimum_change_frames_for_hit = 25
        # 如下所示比较，当出现0值时一下子会报出3个
        for i in range(1, len(df_ball_track) - 1):
            negative_position_change = (df_ball_track['delta_y'].iloc[i] >= 0 > df_ball_track['delta_y'].iloc[i + 1]) or \
                                        (df_ball_track['delta_y'].iloc[i] > 0 >= df_ball_track['delta_y'].iloc[i + 1])
            
            positive_position_change = (df_ball_track['delta_y'].iloc[i] <= 0 < df_ball_track['delta_y'].iloc[i + 1]) or \
                                        (df_ball_track['delta_y'].iloc[i] < 0 <= df_ball_track['delta_y'].iloc[i + 1])
            
            negative_position_change_x = (df_ball_track['delta_x'].iloc[i] >= 0 > df_ball_track['delta_x'].iloc[i + 1]) or \
                                        (df_ball_track['delta_x'].iloc[i] > 0 >= df_ball_track['delta_x'].iloc[i + 1])
            positive_position_change_x = (df_ball_track['delta_x'].iloc[i] <= 0 < df_ball_track['delta_x'].iloc[i + 1]) or \
                                        (df_ball_track['delta_x'].iloc[i] < 0 <= df_ball_track['delta_x'].iloc[i + 1])
            if negative_position_change or positive_position_change or negative_position_change_x or positive_position_change_x: #前后有值的变化
                max_value = df_ball_track['delta_l'].max()
                # min_value = df_ball_track['delta_l'].min()
                # max_value_x = df_ball_track['delta_x'].max()
                # min_value_x = df_ball_track['delta_x'].min()
                if max_value < 100 :## 认为中间阶段的抛物线下落，而非击球
                    # print('///////The parabola falls/////////')
                    pass
                else:
                    df_ball_track.loc[df_ball_track.index[i], 'ball_hit'] = 1

        frame_nums_with_ball_hits = df_ball_track[df_ball_track['ball_hit'] == 1].index.tolist()
        # print('after df_ball_track: \n', df_ball_track)
        x = df_ball_track['x'].iloc[frame_nums_with_ball_hits].tolist()
        y = df_ball_track['y'].iloc[frame_nums_with_ball_hits].tolist()
        return frame_nums_with_ball_hits, x, y
    
    def smooth_predictions(self, x_ball, y_ball):
        is_none = [int(x is None) for x in x_ball]
        interp = 5    # 插值窗口
        counter = 0   # 插补次数
        for num in range(interp, len(x_ball)-1):
            if not x_ball[num] and sum(is_none[num-interp:num]) == 0 and counter < 3:
                x_ext, y_ext = self.extrapolate(x_ball[num-interp:num], y_ball[num-interp:num])
                x_ball[num] = x_ext
                y_ball[num] = y_ext
                is_none[num] = 0
                if x_ball[num+1]:
                    dist = distance.euclidean((x_ext, y_ext), (x_ball[num+1], y_ball[num+1]))
                    if dist > 80:
                        x_ball[num+1], y_ball[num+1], is_none[num+1] = None, None, 1
                counter += 1
            else:
                counter = 0  
        return x_ball, y_ball
    
    def interpolate_ball_positions(self, x_ball, y_ball):
        # 将 x_ball 和 y_ball 组合成一个 DataFrame
        df_ball_track = pd.DataFrame({'x': x_ball, 'y': y_ball})
        # 插值处理缺失值
        df_ball_track = df_ball_track.interpolate(method='linear')
        # # 向前填充第一行的缺失值      ###不需要填补最前和最后的，因为是动态更新的
        # df_ball_track = df_ball_track.ffill()
        # # 向后填充最后一行的缺失值（如果需要）
        # df_ball_track = df_ball_track.bfill()
        # 从 DataFrame 中提取 x 和 y 列，并转换为列表
        x_ball_interpolated = df_ball_track['x'].tolist()
        y_ball_interpolated = df_ball_track['y'].tolist()

        return x_ball_interpolated, y_ball_interpolated
    
    def extrapolate(self, x_coords, y_coords):
        xs = list(range(len(x_coords)))
        func_x = CubicSpline(xs, x_coords, bc_type='natural')
        x_ext = func_x(len(x_coords))
        func_y = CubicSpline(xs, y_coords, bc_type='natural')
        y_ext = func_y(len(x_coords))
        return float(x_ext), float(y_ext)    

    def postprocess(self, ind_bounce, preds):
        ind_bounce_filtered = [ind_bounce[0]]
        for i in range(1, len(ind_bounce)):
            if (ind_bounce[i] - ind_bounce[i-1]) != 1:
                cur_ind = ind_bounce[i]
                ind_bounce_filtered.append(cur_ind)
            elif preds[ind_bounce[i]] > preds[ind_bounce[i-1]]:
                ind_bounce_filtered[-1] = ind_bounce[i]
        return ind_bounce_filtered


