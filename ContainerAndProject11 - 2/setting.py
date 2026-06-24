# -*- coding: utf-8 -*-
from decimal import Decimal

time_count = 64
w1 = Decimal('1')  # 时延系数
w2 = Decimal('2')  # 负载均衡系数
w3 = Decimal('10')
activate_constraint = False  # 求考虑活跃状态的服务器
model_num = 8#负载均衡时，是否只
model_mode = "D_LSTM"
es_num = 4
variance = True  # True---方差 False---平均差
result_path = "evaluation/data"
epoch = 1
pop = 50
AOA_epoch_expand_ratio=2.0
AOA_pop_expand_ratio=1.5
