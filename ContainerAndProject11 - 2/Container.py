# -*- coding: utf-8 -*-
from Util import get_random
import math
from decimal import Decimal

CYCLE_PB = 300  # 跟Util.py手动同步


class Container:
    def __init__(self, uid, vehicle_id=0, w1=0.4, w2=0.6, w3=0.4):
        self.uid = uid  # 格式为J+所属编号 单个用户中的所有容器uid不会相同，但不同用户所属的容器的uid可能相同
        self.owner_id = vehicle_id  # 所属车辆ID
        self.CPU = get_random("CPU")
        self.memory = get_random("memory")
        self.storage = get_random("storage")
        self.data_size = get_random("data_size")  # 输出的数据大小
        self.input_data_size = 0    # 要处理的数据大小
        self.es_id = -1  # 所属服务器ID
        self.es = -1
        self.w1 = w1  #CPU的比例系数
        self.w2 = w2  #内存的比例系数
        self.w3 = w3

    def get_uid(self):
        return self.uid

    def get_data_size(self):
        return self.data_size

    def set_es_id(self, es_id):
        self.es_id = es_id

    def get_es_id(self):
        return self.es_id

    def set_es(self, es):
        self.es = es
        self.set_es_id(es.get_id())

    def get_es(self):
        return self.es

    def get_load(self):
        # 获取单个容器的负载情况
        load = self.w1 * self.CPU + self.w2 * (self.memory/1024)
        return Decimal(load).quantize(Decimal('0.00'))

    def set_input_data_size(self, size):
        self.input_data_size = size
        self.CPU = size / 1024   # 直接缩放了 反正CPU本来就跟size正相关    大概取值范围为0.5~2
        # print("size:",size)
        # self.set_cpu()

    def get_input_data_size(self):
        return self.input_data_size

    def get_cpu(self):
        return self.CPU
