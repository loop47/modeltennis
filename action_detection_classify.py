import cv2
import numpy as np
import torch
from torch import nn
from ultralytics import YOLO

def calculate_distance(kp1, kp2):
    return np.sqrt((kp1[0] - kp2[0]) ** 2 + (kp1[1] - kp2[1]) ** 2)

class ComplexModel(nn.Module):
    def __init__(self, input_dim):
        super(ComplexModel, self).__init__()
        # 增加隐藏层的神经元数量
        self.fc1 = nn.Linear(input_dim, 128)  # 第一层 128 个神经元
        self.fc2 = nn.Linear(128, 64)  # 第二层 64 个神经元
        self.fc3 = nn.Linear(64, 32)  # 第三层 32 个神经元
        self.fc4 = nn.Linear(32, 2)  # 输出层，2个类别
        self.relu = nn.ReLU()  # ReLU 激活函数
        self.dropout = nn.Dropout(0.5)  # Dropout 防止过拟合

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)  # 激活
        x = self.fc2(x)
        x = self.relu(x)  # 激活
        x = self.fc3(x)
        x = self.relu(x)  # 激活
        x = self.dropout(x)  # Dropout
        x = self.fc4(x)  # 输出层
        return x


class action_det_cla:
    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.action_detection_model = YOLO("./models/yolo11n-pose.pt")
        self.action_classify_model = ComplexModel(187)
        self.action_classify_model.load_state_dict(torch.load('./models/SVM_MODEL.pth'))
        self.action_classify_model.to(self.device)
        self.action_classify_model.eval()
        print('加载动作识别模型')

    def infer(self,frame,person_top,person_bottom):
        action_class_list = []
        action_imgs = []
        #  persons
        persons = person_top + person_bottom
        for j, person in enumerate(persons):
            if len(person[0]) > 0:
                person_bbox = list(person[0])
                # 获取人的区域
                x1, y1, x2, y2 = int(person_bbox[0]), int(person_bbox[1]), int(person_bbox[2]), int(person_bbox[3])
                person_region = frame[y1:y2, x1:x2]  # 裁剪图像
                person_region = cv2.resize(person_region, (320, 640), interpolation=cv2.INTER_LANCZOS4)
                results = self.action_detection_model(person_region)
                for result in results:
                    img_draw = result.plot()
                    action_imgs.append(img_draw)
                    xyn = result.keypoints.xyn.tolist()[0]  # normalized
                    kpts = result.keypoints.data.tolist()[0]  # x, y, visibility (if available)
                    for i in range(len(kpts)):
                        kpts[i][0] = xyn[i][0]  # 替换 kpts 的 x 为 xyn 的 x
                        kpts[i][1] = xyn[i][1]  # 替换 kpts 的 y 为 xyn 的 y
                    kpts = np.array(kpts)
                    flattened_features = kpts.flatten()
                    if len(flattened_features) == 51:
                        distances = []
                        for i in range(len(xyn)):
                            for j in range(i + 1, len(xyn)):
                                dist = calculate_distance(xyn[i], xyn[j])
                                distances.append(dist)
                        features_with_distances = np.concatenate((flattened_features, distances))
                        # 进行推理
                        with torch.no_grad():  # 关闭梯度计算以节省内存
                            X_input = torch.tensor(features_with_distances, dtype=torch.float32).to(self.device)
                            output = self.action_classify_model(X_input)
                            _, predicted = torch.max(output.data, 0)
                            action_class_list.append(predicted)
        count_ones = sum(tensor.item() == 1 for tensor in action_class_list)
        return count_ones,action_imgs
