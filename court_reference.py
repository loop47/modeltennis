import cv2
import numpy as np
import matplotlib.pyplot as plt


class CourtReference:
    """
    Court reference model
    """
    def __init__(self):
        self.baseline_top = ((286, 561), (1379, 561))
        self.baseline_bottom = ((286, 2935), (1379, 2935))    # 场地的底线
        self.net = ((286, 1748), (1379, 1748))
        self.left_court_line = ((286, 561), (286, 2935))      #左右边界线，双打
        self.right_court_line = ((1379, 561), (1379, 2935))
        self.left_inner_line = ((423, 561), (423, 2935))      #左右内侧线，单打
        self.right_inner_line = ((1242, 561), (1242, 2935))
        self.middle_line = ((832, 1110), (832, 2386))
        self.top_inner_line = ((423, 1110), (1242, 1110))     # 场地的上下内侧线
        self.bottom_inner_line = ((423, 2386), (1242, 2386))
        self.top_extra_part = (832.5, 580)
        self.bottom_extra_part = (832.5, 2910)
        
        self.key_points = [*self.baseline_top, *self.baseline_bottom, 
                          *self.left_inner_line, *self.right_inner_line,
                          *self.top_inner_line, *self.bottom_inner_line,
                          *self.middle_line]
        
        self.border_points = [*self.baseline_top, *self.baseline_bottom[::-1]]

        self.court_conf = {1: [*self.baseline_top, *self.baseline_bottom],                                   # 双打全场地 
                           2: [self.left_inner_line[0], self.right_inner_line[0], self.left_inner_line[1],
                               self.right_inner_line[1]],                                                    # 单打全场地
                           3: [self.left_inner_line[0], self.right_court_line[0], self.left_inner_line[1],
                               self.right_court_line[1]],
                           4: [self.left_court_line[0], self.right_inner_line[0], self.left_court_line[1],
                               self.right_inner_line[1]],
                           5: [*self.top_inner_line, *self.bottom_inner_line],                               # 场地的上下内侧线区，有效发球区
                           6: [*self.top_inner_line, self.left_inner_line[1], self.right_inner_line[1]],
                           7: [self.left_inner_line[0], self.right_inner_line[0], *self.bottom_inner_line],
                           8: [self.right_inner_line[0], self.right_court_line[0], self.right_inner_line[1], # 右侧双打相对单打超出区
                               self.right_court_line[1]],
                           9: [self.left_court_line[0], self.left_inner_line[0], self.left_court_line[1],    # 左侧双打相对单打超出区
                               self.left_inner_line[1]],
                           10: [self.top_inner_line[0], self.middle_line[0], self.bottom_inner_line[0],      
                                self.middle_line[1]],
                           11: [self.middle_line[0], self.top_inner_line[1], self.middle_line[1],
                                self.bottom_inner_line[1]],
                           12: [*self.bottom_inner_line, self.left_inner_line[1], self.right_inner_line[1]]} # 单打下侧区域
        # 定义场地区域的边界
        self.court_boundaries = {
                            # 1: [(0,0), (1665,0),(1665, 3496), (0, 3496) ],                                   # entire_court
                            # 2: [*self.baseline_top, self.baseline_bottom[1], self.baseline_bottom[0]],         # doubles_court
                            # 3: [self.left_inner_line[0], self.right_inner_line[0],                             # singles_court
                            #    self.right_inner_line[1], self.left_inner_line[1]],  
                            # 4: [(0,0), (1665,0),(1665, self.net[1][1]),(0, self.net[1][1])],                 # top entire_court
                            4: [(-1000,-1000), (2665,-1000),(2665, self.net[1][1]),(-1000, self.net[1][1])],   # enlarge top entire_court
                            # 5: [(0, self.net[1][1]),(1665, self.net[1][1]),(1665, 3496), (0, 3496)],         # bottom entire_court
                            5: [(-1000, self.net[1][1]),(2665, self.net[1][1]),(2665, 4496), (-1000, 4496)],   # enlarge bottom entire_court
                            6: [*self.baseline_top, self.net[1], self.net[0]],                               # top doubles_court
                            7: [*self.net, self.baseline_bottom[1], self.baseline_bottom[0]],                # bottom doubles_court
                            8: [self.left_inner_line[0], self.right_inner_line[0],                                             # top singles_court
                                (self.right_inner_line[0][0], self.net[0][1]), (self.left_inner_line[0][0], self.net[0][1])], 
                            9: [(self.left_inner_line[0][0], self.net[0][1]), (self.right_inner_line[0][0], self.net[0][1]),   # bottom singles_court
                                self.right_inner_line[1], self.left_inner_line[1]],   
                            
                            10: [self.top_inner_line[0], self.middle_line[0],                                                  # top - left_service_box
                                 (self.bottom_inner_line[0][0], self.net[0][1]), (self.middle_line[1][0], self.net[0][1]) ],   
                            11: [self.middle_line[0], self.top_inner_line[1],                                                  # top - right_service_box
                                 (self.top_inner_line[1][0], self.net[0][1]), (self.middle_line[1][0], self.net[0][1]) ],     
                            12: [(self.middle_line[1][0], self.net[0][1]), (self.bottom_inner_line[0][0], self.net[0][1]),    # bottom - left_service_box
                                  self.middle_line[1], self.bottom_inner_line[0]],
                            13: [(self.middle_line[1][0], self.net[0][1]), (self.top_inner_line[1][0], self.net[0][1]),       # bottom - right_service_box
                                  self.bottom_inner_line[1], self.middle_line[1]],
                        }

        
        
        self.line_width = 1
        self.court_width = 1117
        self.court_height = 2408
        self.top_bottom_border = 549
        self.right_left_border = 274
        self.court_total_width = self.court_width + self.right_left_border * 2
        self.court_total_height = self.court_height + self.top_bottom_border * 2
        self.court = self.build_court_reference()

        # self.court = cv2.cvtColor(cv2.imread('court_configurations/court_reference.png'), cv2.COLOR_BGR2GRAY)

    def build_court_reference(self):
        """
        Create court reference image using the lines positions
        """
        court = np.zeros((self.court_height + 2 * self.top_bottom_border, self.court_width + 2 * self.right_left_border), dtype=np.uint8)
        cv2.line(court, *self.baseline_top, 1, self.line_width)
        cv2.line(court, *self.baseline_bottom, 1, self.line_width)
        cv2.line(court, *self.net, 1, self.line_width)
        cv2.line(court, *self.top_inner_line, 1, self.line_width)
        cv2.line(court, *self.bottom_inner_line, 1, self.line_width)
        cv2.line(court, *self.left_court_line, 1, self.line_width)
        cv2.line(court, *self.right_court_line, 1, self.line_width)
        cv2.line(court, *self.left_inner_line, 1, self.line_width)
        cv2.line(court, *self.right_inner_line, 1, self.line_width)
        cv2.line(court, *self.middle_line, 1, self.line_width)
        court = cv2.dilate(court, np.ones((5, 5), dtype=np.uint8))
        # court = cv2.dilate(court, np.ones((7, 7), dtype=np.uint8))
        # plt.imsave('court_configurations/court_reference.png', court, cmap='gray')
        # self.court = court
        return court

    def get_important_lines(self):
        """
        Returns all lines of the court
        """
        lines = [*self.baseline_top, *self.baseline_bottom, *self.net, *self.left_court_line, *self.right_court_line,
                 *self.left_inner_line, *self.right_inner_line, *self.middle_line,
                 *self.top_inner_line, *self.bottom_inner_line]
        return lines

    def get_extra_parts(self):
        parts = [self.top_extra_part, self.bottom_extra_part]
        return parts

    def save_all_court_configurations(self):
        """
        Create all configurations of 4 points on court reference
        """
        # for i, conf in self.court_conf.items():
        #     c = cv2.cvtColor(255 - self.court, cv2.COLOR_GRAY2BGR)
        #     for p in conf:
        #         c = cv2.circle(c, p, 15, (0, 0, 255), 30)
        #     cv2.imwrite(f'court_configurations/court_conf_{i}.png', c)
        
        for i, conf in self.court_boundaries.items():
            c = cv2.cvtColor(255 - self.court, cv2.COLOR_GRAY2BGR)
            for p in conf:
                c = cv2.circle(c, p, 15, (0, 0, 255), 30)
            cv2.imwrite(f'court_configurations/court_boundaries_box_{i}.png', c)

    def get_court_mask(self, mask_type=0):
        """
        Get mask of the court
        """
        mask = np.ones_like(self.court)
        if mask_type == 1:  # Bottom half court
            # mask[:self.net[0][1] - 1000, :] = 0
            mask[:self.net[0][1], :] = 0
        elif mask_type == 2:  # Top half court
            mask[self.net[0][1]:, :] = 0
        elif mask_type == 3: # court without margins
            mask[:self.baseline_top[0][1], :] = 0
            mask[self.baseline_bottom[0][1]:, :] = 0
            mask[:, :self.left_court_line[0][0]] = 0
            mask[:, self.right_court_line[0][0]:] = 0
        return mask
    
    def zoneid_corres_to_point(self, point):
        """
        Check if a point is in any of the zones defined in court_conf
        """
        zone_id_list = []
        for zone_id, zone_points in self.court_boundaries.items():
            # Convert the list of points to a NumPy array
            polygon = np.array(zone_points, dtype=np.int32)
            # Use cv2.pointPolygonTest to check if the point is inside the polygon
            print('point: ', point)
            print('polygon: ', polygon)
            result = cv2.pointPolygonTest(polygon, point, False)
            print('result: ', result)
            if result >= 0:  # Point is inside or on the boundary of the polygon
                print(f"Point {point} is in zone {zone_id}")
                zone_id_list.append(zone_id)
                # return zone_id
        print('zone_id_list: ', zone_id_list)
        return zone_id_list

if __name__ == '__main__':
    c = CourtReference()
    c.build_court_reference()
    c.save_all_court_configurations()
    #  (1171, 794)
    c.zoneid_corres_to_point( (1171, 794))
