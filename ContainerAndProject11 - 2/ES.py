# -*- coding: utf-8 -*-
from Util import get_distance_hav
from decimal import Decimal


class ES:
    def __init__(self, location, ES_id=0, CPU_capacity=0, memory_capacity=0, radius=1, mode="square"):
        self.id = ES_id
        self.location = location  # 二维坐标(lng, lat)
        self.CPU_capacity = CPU_capacity
        self.CPU_utilization = 0
        self.memory_capacity = memory_capacity
        self.memory_utilization = 0
        self.radius = radius  # 服务半径 单位为km
        self.mode = mode  # square表示es服务范围为正方形，此时radius为半边长。 circle表示服务范围为圆形
        self.container_list = []

    def add_container(self, container):
        self.container_list.append(container)

    def remove_container(self, container):
        self.container_list.remove(container)

    def get_location(self):
        return self.location

    def get_radius(self):
        return self.radius

    def get_id(self):
        return self.id

    def is_in_range(self, location):
        # 判断是否在服务范围内
        if self.mode == "square":
            if abs(self.location[0] - location[0]) <= self.radius and abs(self.location[1] - location[1]) <= self.radius:   # 直接看经纬度。。。 不转换了
                return True
            return False
        elif self.mode == "circle":
            return get_distance_hav(self.location[0], self.location[1], location[0], location[1]) <= self.radius
        else:
            print("服务器工作模式出现未知错误")
            exit(0)

        """
        if self.mode == "square":
            if get_distance_hav(self.location[0], self.location[1], self.location[0], location[1] <= self.radius) and \
                    get_distance_hav(self.location[0], self.location[1], location[0], self.location[1]) <= self.radius:
                return True
            return False
        elif self.mode == "circle":
            return get_distance_hav(self.location[0], self.location[1], location[0], location[1]) <= self.radius
        else:
            print("服务器工作模式出现未知错误")
            exit(0)
        """

    def get_load(self):# 在该服务器上所有负载的总和
        # 获取单个容器的负载情况
        load = Decimal('0.00')

        for container in self.container_list:
            load += container.get_load()
        return load
