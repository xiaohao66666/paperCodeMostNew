from decimal import Decimal
from BusDataHandle2 import BusDataLoader
import Util


class Bus:
    def __init__(self, bus_id, model_mode="D_RNN", model_num=9, bt_ize=64):
        self.id = bus_id
        self.cur_index = 0  # 当前位置在路径数组中的下标
        self.pre_index = 0  # 预测轨迹数组所在下标，表示上一个预测位置 xzh
        self.loader = BusDataLoader(bus_id=bus_id)
        self.container_list = []
        self.container_dependency_list = []

        # 计算临时负载均衡时，会创建tmp_bus(即bus的拷贝)，此时不需要再调用create_dataset了，因为计算负载均衡时不需要轨迹数据，只需要container_list
        self.train_X, self.train_Y, self.test_X, self.test_Y \
            = self.loader.create_dataset()  # train用于训练,test用于模拟未知数据   \表示连接到下一行

        if len(self.train_X) == 0:
            # print("长度为0")
            return
        self.pre_trajectory = Util.get_trajectory(self.id) #预测轨迹

        self.privacy=Util.get_random("privacy")


    def get_current_location(self, inverse=True): #训练时需要归一化数据，预测时需要原始数据  xzh
        # 获取当前位置
        if inverse:
            return self.loader.FNormalizeMult(self.train_Y[self.cur_index].reshape(1, -1))   #返回原始数据 xzh
        return self.train_Y[self.cur_index].reshape(1, -1)    #返回归一化的数据 xzh

    def get_next_location(self, inverse=True):
        # 获取下一个真实位置
        if inverse:
            return self.loader.FNormalizeMult(self.train_Y[self.cur_index + 1].reshape(1, -1))
        return self.train_Y[self.cur_index + 1].reshape(1, -1)

    def get_last_location(self, inverse=True):
        # 获取上一个真实位置
        if inverse:
            return self.loader.FNormalizeMult(self.train_Y[self.cur_index - 1].reshape(1, -1))
        return self.train_Y[self.cur_index + 1].reshape(1, -1)     #这里应该是减一吧 xzh

    def get_pre_location(self, inverse=True):
        # 获取预测的位置
        if inverse:
            return self.loader.FNormalizeMult(self.pre_trajectory[self.pre_index + 1].reshape(1, -1))
        return self.pre_trajectory[self.pre_index + 1].reshape(1, -1)

    def get_last_pre_location(self, inverse=True):
        # 获取上个预测的位置
        if inverse:
            return self.loader.FNormalizeMult(self.pre_trajectory[self.pre_index].reshape(1, -1))
        return self.pre_trajectory[self.pre_index].reshape(1, -1)

    def get_lng_lat_range(self):
        # 返回经纬度范围 格式为[max_lng, max_lat], [min_lng, min_lat]

        return self.loader.get_long_lat_range()

    def get_id(self):
        return self.id
    def get_privacy(self):
        return self.privacy

    def update(self):
        # 更新位置情况
        if self.cur_index <= len(self.train_Y) - 2:
            self.cur_index += 1
            self.pre_index += 1
        else:
            print("车辆{}没有更多的位置信息".format(self.id))

    def set_dependency_list(self, task_dependency_list):
        self.container_dependency_list = task_dependency_list

    def set_container_list(self, container_list):
        self.container_list = container_list

    def get_dependency_list(self):
        return self.container_dependency_list

    def get_container_list(self,):
        return self.container_list

    def get_container_num(self,):
        return len(self.container_list)

    def get_pre_trajectory(self):
        return self.loader.FNormalizeMult(self.pre_trajectory)

    def get_testY(self):
        return self.loader.FNormalizeMult(self.train_Y)
    def get_current_location_with_perturbation(self,x,y):
        return self.loader.FNormalizeMult(self.train_Y[self.cur_index].reshape(1, -1))
