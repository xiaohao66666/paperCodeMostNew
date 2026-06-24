# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler  # 归一化、标准化工具用于数据预处理
import Util
import matplotlib.pyplot as plt

# 与TrainModel2.py文件配套使用 基于BusDataHandle.py进行了小修改
class BusDataLoader:
    def __init__(self, bus_id, train_num=12, pre_num=1):
        self.min_max_sc = MinMaxScaler()  #归一化
        self.standard_sc = StandardScaler()  #标准化
        self.train_num = train_num  # 根据前num个点的位置来预测下一个点的位置
        self.pre_num = pre_num
        self.test_ratio = 0.2   # 测试集数据占比
        self.bus_id = bus_id

    def getBusData(self, time_constraint=True, start_time="2020/6/1 08:00", end_time="2020/6/6 18:30",
                   drop_location_duplicates=True):  #得到符合要求的经度和纬度
        """
        通过巴士id获取数据
        :param time_constraint: 是否需要时间限制
        :param drop_location_duplicates: 是否去除位置静止数据
        :param start_time: 开始时间
        :param end_time: 截止时间
        :return: 符合条件的经纬度数据
        """
        temp = pd.DataFrame(pd.read_csv("./data/data_bus130/{}.csv".format(self.bus_id)))
        # print("bus id : [", self.bus_id, "]\n")
        # temp = pd.DataFrame(pd.read_csv("./data/data_bus100/{}.csv".format(self.bus_id)))
        
        """
        # 需要将longitude和latitude的顺序换一下 和第一份数据集对齐
        # 好像又不用 pd.DataFrame(temp, columns=["pos_longitude", "pos_latitude"]) 就能调整顺序了
        cols = temp.columns.to_list()
        lng_idx, lat_idx = cols.index("pos_longitude"), cols.index("pos_latitude")
        # len(cols)
        idx_list = []
        for i in range(len(cols)):
            if i == lng_idx:
                idx_list.append(lat_idx)
            elif i == lat_idx:
                idx_list.append(lng_idx)
            else:
                idx_list.append(i)
        cols = temp.columns[idx_list]
        temp = temp[cols]
        # 将结果保存下 免得每次都要交换顺序
        temp.to_csv("./data/data_bus100/{}.csv".format(self.bus_id)) 
        """

        # 筛选满足时间条件的数据
        if time_constraint:
            start, end = 0, 0
            start_flag, end_flag = False, False
            for index, row in temp.iterrows():
                if not start_flag:  # 若还没找到开始索引
                    if Util.timeCompare(row["local_time"], start_time, 0):  # 找到开始索引
                        start = index
                        start_flag = True
                if not end_flag and start_flag:  # 若找到了开始索引但还没找到结束索引
                    if Util.timeCompare(row["local_time"], end_time, 0):
                        end = index
                        break
            temp = temp.loc[start:end]  #符合条件的记录放到temp中
        # print("temp", temp)

        temp.drop_duplicates(subset="local_time", keep="first", inplace=True)  # 根据pos_time去重，并在原df上修改

        # 去掉静止数据
        if drop_location_duplicates:
            bool_list = []  # 标记当前记录是否需要删除
            last_location = (0, 0)
            last_speed = -1
            # print("temp:", temp)
            for index, row in temp.iterrows():
                result = Util.locationCompare(last_location, (row["pos_longitude"], row["pos_latitude"]), error=0.0005,
                                              last_speed=last_speed, cur_speed=row["move_speed"])
                bool_list.append(result)
                if result == "False":   # result==false表示该记录可以保留 返回true时不用修改last_xxx变量 避免每次都一点点挪动而没被检测出来
                    last_speed = row["move_speed"]
                    last_location = (row["pos_longitude"], row["pos_latitude"])

            temp = pd.DataFrame(temp)
            temp["flag"] = bool_list
            # 保留flag==flase的行数据
            temp = temp.loc[temp["flag"] == "False"]
            # 只要pos_longitude, pos_latitide两列数据 
            # 先pos_longitude再pos_latitide
            temp = pd.DataFrame(temp, columns=["pos_longitude", "pos_latitude"])
            # print(temp)
            return temp.values
            # return temp.iloc[:, [2, 3]].values
            # return temp.iloc[:, [12, 13]].values
            # return temp.iloc[:, ["pos_longitude", "pos_latitude"]].values
        # 只返回经纬度部分
        else:
            temp = pd.DataFrame(temp, columns=["pos_longitude", "pos_latitude"])
            return temp.values
            # return temp.iloc[:, [12, 13]].values  # df转numpy数组

    def create_dataset(self, normalization=True, drop_location_duplicates=True):  #将数据分为数据集合测试集
        # 生成数据集
        data = self.getBusData(time_constraint=False, drop_location_duplicates=drop_location_duplicates)
        if len(data) == 0:
            return [], [], [], []
        # 归一化
        if normalization:
            data = self.min_max_sc.fit_transform(data)

        # 生成数据集   np.array是数组的数组
        x = np.array([data[i: i + self.train_num]
                      for i in range(len(data) - self.train_num)])
        y = np.array([data[i + self.train_num]
                      for i in range(len(data) - self.train_num)])

        # 根据比例划分训练集和测试集
        if self.test_ratio == 0:
            return x, y, 0, 0
        train_size = int((x.shape[0] * (1.0 - self.test_ratio)))
        train_X, test_X = x[:train_size], x[train_size:]
        train_Y, test_Y = y[:train_size], y[train_size:]

        return train_X, train_Y, test_X, test_Y



    def get_long_lat_range(self):
        """
        :return: [max1, max2, ...], [min1, min2, ...]
        """
        if self.min_max_sc.data_min_[0] == 0: #这个是在干嘛   xzh
            print("data_min_ == 0, bus id : ", self.bus_id)
        return self.min_max_sc.data_max_, self.min_max_sc.data_min_

    def FNormalizeMult(self, data):
        # 反归一化
        return self.min_max_sc.inverse_transform(data)



"""
def drawTrips(bus_id_list=None, drop_location_duplicates=True):
    #  画下整个轨迹图
    if bus_id_list is None:
        bus_id_list = [100666839, 100666837, 100666753, 100666841, 100666799,
                       100667048, 100666733, 100666772, 100667046, 100667009]
    # bus_id_list = [100666839]

    # 画布设置
    colors = ["rx", "bx", "gx", "kx", "yx", "ro", "bo", "go", "ko", "yo"]  # 颜色
    min_x, min_y = -0.2, -0.2
    max_x, max_y = 1.2, 1.2
    range_x = round(1.4, 2) * 2000
    range_y = round(1.4, 2) * 2000

    plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
    fig = plt.figure(figsize=(range_x, range_y))  # 绘制画布
    plt.xlim(min_x, max_x)  # 设定X轴的区间
    plt.ylim(min_y, max_y)  # 设定y轴的区间

    # 获取各车数据并合并至一个数组中，同时记录下各车记录数
    length_list, trips = [], []
    for index, bus_id in enumerate(bus_id_list):
        trip = self.getBusDataById(bus_id=bus_id, drop_location_duplicates=drop_location_duplicates)
        if len(trips) == 0:
            trips = trip
        else:
            trips = np.vstack((trips, trip))
        length_list.append(len(trip))

    # 数组归一化
    trips = self.min_max_sc.fit_transform(trips)
    # 数组标准化
    # trips = self.standard_sc.fit_transform(trips)
    # 根据记录数 将各车记录分离
    trip_list = []
    cur_index = 0
    for index, length in enumerate(length_list):
        trip_list.append(trips[cur_index: cur_index + length])
        cur_index += length

    # 绘制
    for index, trip in enumerate(trip_list):
        for x, y in trip:
            plt.plot(x, y, colors[index % 10])
    plt.show()
"""
