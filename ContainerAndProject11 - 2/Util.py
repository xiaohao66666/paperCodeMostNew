from datetime import datetime
from math import radians,sin,cos,asin,sqrt
import  math
from numpy import fabs
from decimal import Decimal
import setting
import numpy as np
import pandas as pd

from Log import logFrame


def get_next_value_CPU():
    """每次调用返回一个格式匹配的数据"""
    value = int(np.clip(np.random.normal(10000, 4000), 3000, 18000))

    return value

def get_next_value_memory():
    """每次调用返回一个格式匹配的数据（300-1000范围）"""
    # 生成300-1000之间的整数，使用正态分布
    mean = 650  # 平均值
    std = 200  # 标准差
    value = int(np.clip(np.random.normal(mean, std), 300, 1000))
    return value
def get_next_value_data_size():
    """每次调用返回一个格式匹配的数据（100-150范围）"""
    # 生成100-150之间的整数，使用正态分布
    mean = 125  # 平均值
    std = 15  # 标准差
    value = int(np.clip(np.random.normal(mean, std), 100, 150))

    # 转换为科学计数法格式：1.xxxxxxxxxxxxxxxe+02
    # 注意：所有值都是 1.xx 的形式

    return value
def get_next_value_storage():
    """每次调用返回一个格式匹配的数据（1.0-3.0范围浮点数）"""
    # 生成1.0-3.0之间的浮点数，使用正态分布
    mean = 2.0  # 平均值
    std = 0.5  # 标准差
    value = float(np.clip(np.random.normal(mean, std), 1.0, 3.0))

    # 转换为科学计数法格式：x.xxxxxxxxxxxxxxxe+00
    # 保留15位小数
    return value
def get_random(type):
    # 返回对应的资源值
    # 返回对应的资源值
    if type == "CPU":
        RESOURCE_INDEX[CPU_INDEX] += 1  # global变量为list时 无需声明。因为其创建和修改语句不同，不会产生歧义
        return CPU_LIST[(RESOURCE_INDEX[CPU_INDEX])%1200]
    elif type == "memory":
        RESOURCE_INDEX[MEMORY_INDEX] += 1
        return MEMORY_LIST[(RESOURCE_INDEX[MEMORY_INDEX])%1200]
    elif type == "data_size":
        RESOURCE_INDEX[TASK_SIZE_INDEX] += 1
        return TASK_SIZE_LIST[(RESOURCE_INDEX[TASK_SIZE_INDEX])%800]
    elif type == "storage":
        RESOURCE_INDEX[STORAGE_INDEX] += 1
        return STORAGE_LIST[(RESOURCE_INDEX[STORAGE_INDEX])%1200]
    elif type =="privacy":
        RESOURCE_INDEX[privacy_INDEX] += 1  # global变量为list时 无需声明。因为其创建和修改语句不同，不会产生歧义
        return PRIVACY_LIST[(RESOURCE_INDEX[privacy_INDEX])%10]
    else:
        print("未知的type类型")
        exit(0)

def locationCompare(last_location, cur_location, error, last_speed, cur_speed):
    """
    比较位置间的距离是否小于指定误差以及speed都为0
    :param cur_speed:
    :param last_speed:
    :param last_location:
    :param cur_location:
    :param error: 误差
    :return:
    """
    if (last_speed == cur_speed) or \
            ((abs(last_location[0] - cur_location[0]) < error) and (abs(last_location[1] - cur_location[1]) < error)):
        return "True"
    return "False"
def timeCompare(time1, time2, minutes, days=0):
    """
    计算时间差是否满足条件
    :param days: 要比较的天数
    :param minutes: 要比较的时间差
    :param time1:   %Y/%m/%d %H:%M形式的时间字符串
    :param time2:   %Y/%m/%d %H:%M形式的时间字符串
    :return: 若time1,time2相差分钟数小于等于minutes且相差天数小于0，则返回True
    """
    if minutes < 0:
        print("minutes 不能为负数")
        return

    time1 = time1.replace('-', '/')
    if time1.count(':') == 1:
        time1 = time1 + ':00'
    time2 = time2.replace('-', '/')
    if time2.count(':') == 1:
        time2 = time2 + ':00'

    datetime_object1 = datetime.datetime.strptime(time1, '%Y/%m/%d %H:%M:%S')
    datetime_object2 = datetime.datetime.strptime(time2, '%Y/%m/%d %H:%M:%S')
    # datetime_object3 = datetime_object2 - datetime_object1
    return datetime_object1 > datetime_object2 + datetime.timedelta(minutes = minutes, days = days)
# 获取bus_list中所有车辆的活动范围
# expand 是否对范围进行扩大
def get_bus_list_range(bus_list, ratio=1, expand=False):
    max_longitude, max_latitude, min_longitude, min_latitude = 0, 0, float("inf"), float("inf")
    for bus in bus_list:
        [tmp_max_lng, tmp_max_lat], [tmp_min_lng, tmp_min_lat] = bus.get_lng_lat_range()
        # logger.info("id : {} [max_lng : {}, max_lat : {}], [min_lng : {}, min_lat : {}]".format(bus.get_id(), tmp_max_lng, tmp_max_lat, tmp_min_lng, tmp_min_lat))
        max_longitude, max_latitude, min_longitude, min_latitude = max(max_longitude, tmp_max_lng), \
                                                                   max(max_latitude, tmp_max_lat), \
                                                                   min(min_longitude, tmp_min_lng), \
                                                                   min(min_latitude, tmp_min_lat)

    if not expand:
        return max_longitude, max_latitude, min_longitude, min_latitude

    # 对轨迹范围进行扩大
    # 目前是扩大了10%
    lng_range, lat_range = max_longitude - min_longitude, max_latitude - min_latitude
    max_longitude, max_latitude, min_longitude, min_latitude = max_longitude + lng_range * 0.05, max_latitude + lat_range * 0.05, \
                                                               min_longitude - lng_range * 0.05, min_latitude - lat_range * 0.05
    lng_range, lat_range = max_longitude - min_longitude, max_latitude - min_latitude
    return max_longitude, max_latitude, min_longitude, min_latitude

# path默认路径为轨迹数据所在文件夹 因为有多少轨迹数据就有多少车    按照车辆改变服务器数量大小来排列
def get_bus_id_list(num=0, sort_idx_list=[], fileName="./data/predict_acc/predict_acc_4x4.csv"):
    idx_dict = {"bus_id": 1, "es_change_num": 1, "predict_right": 1, "predict_right_change": 1,
                "predict_right_acc_change": 1}

    if len(sort_idx_list) == 0:
        sort_idx_list = ["es_change_num", "predict_right_change", ]

    for sort_idx in sort_idx_list:
        if not idx_dict.get(sort_idx):
            util_logger.error("不支持的sort_idx : [{}]".format(sort_idx))
            exit(0)
    df = pd.DataFrame(pd.read_csv(fileName))
    df.sort_values(by=sort_idx_list, inplace=True, ascending=[False, False])
    values = df["bus_id"]

    if num > len(values) or num == 0:
        num = len(values)

    return values[:num]



# 在服务器不同的部署情况下 各模型的预测准确率不同
# 因此会将各模型的预测情况按照降序写入不同的csv文件中

def get_trajectory(bus_id):
    # 读取指定车辆的轨迹数据
    # test_y, pre_trajectory = np.loadtxt("./data/trajectory/real_{}.txt".format(bus_id)),\
    #                          np.loadtxt("./data/trajectory/predict_{}.txt".format(bus_id))
    return np.loadtxt("./data/trajectory130/predict_{}.txt".format(bus_id))

def handle_decision(x):
    # 离散化卸载决策
    for i in range(len(x)):
        if x[i] > 0.5:
            x[i] = 1
        else:
            x[i] = 0
    return x

def get_item_and_index_by_id(uid, tmp_list):
    # 在列表中找到指定id的元素以及对应下标并返回：
    for index, item in enumerate(tmp_list):
        if item.get_uid() == uid:
            return item, index
def getEsByID(es_id, es_list):
    # 在es列表中找到指定id的es并返回
    for es in es_list:
        if es_id == es.get_id():
            return es
def get_transmission_rate(distance, type):
    # 计算数据发送速率
    # 距离单位为m, rate单位为MB/s
    if distance == 0:
        return 0.0
    power = 0
    if type == "VEHICLE":
        power = P_VEHICLE
    elif type == "BS":
        power = P_BS
    snr = power * math.pow(distance, PLE) * math.pow(H, 2) / NOISE
    tra_rate = W * math.log(1 + snr, 2)
    return tra_rate / (8 * 1024 * 1024)

def get_hop_array_helper(s, e, flag):
    if flag:
        return max(abs(s[0] - e[0]), abs(s[1] - e[1]))  # 可斜着跳
    return abs(s[0] - e[0]) + abs(s[1] - e[1])  # 不可斜着跳
def get_hop_array(es_num, flag):
    res = []
    for i in range(es_num * es_num):
        cur = []
        for j in range(es_num * es_num):
            start = (i // es_num, i % es_num)
            end = (j // es_num, j % es_num)
            hop = get_hop_array_helper(start, end, flag)
            cur.append(hop)
        res.append(cur)
    return res
def hav(theta):
    s = sin(theta / 2)
    return s * s

def get_distance_hav(lng0, lat0, lng1, lat1):
    # 用haversine公式计算球面两点间的距离
    # 经纬度转换成弧度
    lat0 = radians(lat0)
    lat1 = radians(lat1)
    lng0 = radians(lng0)
    lng1 = radians(lng1)

    dlng = fabs(lng0 - lng1)
    dlat = fabs(lat0 - lat1)
    h = hav(dlat) + cos(lat0) * cos(lat1) * hav(dlng)
    distance = 2 * EARTH_RADIUS * asin(sqrt(h))
    return distance



def get_edge_value_u_to_c(candidate, container,candidate_es,u_to_c=True):

    location1, location2, distance = -1, -1, -1   #location1为容器所在的位置，location2为车辆所在的位置
    transmission_delay = 0
    relay_delay = 0
    location2 = candidate.get_current_location()[0]
    container_es = container.get_es()  # 容器所在服务器
    location1 = container_es.get_location()
    distance = get_distance_hav(location1[0], location1[1], location2[0], location2[1])
    if u_to_c:
        transmission_rate = get_transmission_rate(distance * 1000, "VEHICLE")
    else:
        transmission_rate = 0
    if transmission_rate!=0:
        transmission_delay = (Decimal(str(USER_DATA_SIZE)) / Decimal(str(transmission_rate)))
        hop = HOP[container_es.get_id()][candidate_es.get_id()]
        relay_delay = hop * Decimal(str(USER_DATA_SIZE)) / Decimal(str(B))
    process_delay = 0
    if not u_to_c:  # 用户给容器发送数据为什么会没有处理时延？
        # process_delay = Decimal(str(container.get_cpu())) / Decimal(str(F))
        cycle_need = container.get_input_data_size() * 1024 * 1024 * CYCLE_PB  # 需要的CPU Cycle
        process_delay = (Decimal(str(cycle_need)) / Decimal(str(F)))  # 单位为s


    return Decimal(transmission_delay + process_delay + relay_delay).quantize(Decimal('0.0000'))

def get_edge_value_u_to_c1(candidate, container,candidate_es,u_to_c=True,x=None,y=None):
    location1, location2, distance = -1, -1, -1  # location1为容器所在的位置，location2为车辆所在的位置
    transmission_delay = 0
    relay_delay = 0
    location2 = candidate.get_current_location()[0]
    container_es = container.get_es()  # 容器所在服务器
    location1 = container_es.get_location()
    distance = get_distance_hav(location1[0], location1[1], location2[0]+x, location2[1]+y)
    if u_to_c:
        transmission_rate = get_transmission_rate(distance * 1000, "VEHICLE")
    else:
        transmission_rate = 0
    if transmission_rate != 0:
        transmission_delay = (Decimal(str(USER_DATA_SIZE)) / Decimal(str(transmission_rate)))
        hop = HOP[container_es.get_id()][candidate_es.get_id()]
        relay_delay = hop * Decimal(str(USER_DATA_SIZE)) / Decimal(str(B))
    process_delay = 0
    if not u_to_c:  # 用户给容器发送数据为什么会没有处理时延？
        # process_delay = Decimal(str(container.get_cpu())) / Decimal(str(F))
        cycle_need = container.get_input_data_size() * 1024 * 1024 * CYCLE_PB  # 需要的CPU Cycle
        process_delay = (Decimal(str(cycle_need)) / Decimal(str(F)))  # 单位为s

    return Decimal(transmission_delay + process_delay + relay_delay).quantize(Decimal('0.0000'))
def get_edge_value_c_to_c(start_container, end_container):
    # 获取AOE网中 容器与容器节点间边的权值
    location1, location2 = -1, -1
    propagation_delay = 0  # 传播时延
    transmission_delay = 0  # 发送时延
    location1 =start_container.get_es().get_location()
    start_es_id = start_container.get_es().get_id()
    location2 =end_container.get_es().get_location()
    end_es_id = end_container.get_es().get_id()

    distance = get_distance_hav(location1[0], location1[1], location2[0], location2[1])

    # 发送时延
    transmission_rate = get_transmission_rate(distance * 1000, "BS")    # 单位由km转为m
    if transmission_rate != 0:
        hop = HOP[start_es_id][end_es_id]
        #transmission_delay=start_container.get_data_size()/transmission_rate   这个才是发送时延 xzh
        transmission_delay = hop * (Decimal(str(start_container.get_data_size())) / Decimal(str(B)))   # 单位为s  这应该是传播时延 xzh
        # 注解写法为无线通信写法 后来服务器之间的通信改为有线了 使用固定带宽B
        # transmission_delay = (Decimal(str(start_container.get_data_size())) / Decimal(str(transmission_rate)))   # 单位为s

    # 处理时延 只有c to c才需要计算
    cycle_need = start_container.get_input_data_size() * 1024 * 1024 * CYCLE_PB     # 需要的CPU Cycle
    process_delay = (Decimal(str(cycle_need)) / Decimal(str(F)))  # 单位为


    return Decimal(propagation_delay + transmission_delay + process_delay).quantize(Decimal('0.0000'))  #精确到小数点后四位 xzh

EARTH_RADIUS = 6371  # 地球平均半径，6371km
HOP = get_hop_array(setting.es_num, False)  # 跳数 flase--不可斜着跳
USER_DATA_SIZE = 300  # MB 用户传输的初始数据大小
B = 50  # MB/s
P_VEHICLE = 1.3   # 车载单元发射功率 W
P_BS = 20   # 基站发射功率 W
PLE = -2   # Path loss exponent
H = 1.05  # Rayleigh channel coefficient
NOISE = 1e-13   # W 即-100dbm
W = 20*1e6     # Hz
CYCLE_PB = 300     # CPU cycle of per bit
F = 20*1e9  # 20GHz
util_logger = logFrame().logg("util_error.txt")

RESOURCE_INDEX = [-1, -1, -1, -1, -1]   # CPU, Memory, Storage, task_size的指针
CPU_INDEX = 0
MEMORY_INDEX = 1
STORAGE_INDEX = 2
TASK_SIZE_INDEX = 3
privacy_INDEX = 4
CPU_LIST = np.loadtxt("./data/rand_CPU.txt")
MEMORY_LIST = np.loadtxt("./data/rand_memory.txt")
STORAGE_LIST = np.loadtxt("./data/rand_storage.txt")
TASK_SIZE_LIST = np.loadtxt("./data/rand_task_size.txt")
PRIVACY_LIST = np.loadtxt("./data/rand_privacy.txt")

if __name__ == '__main__':
    a = 0
    transmission_rate = get_transmission_rate(5 * 1000, "VEHICLE")
    a = (Decimal(str(USER_DATA_SIZE)) / Decimal(str(transmission_rate)))
    print(a)
