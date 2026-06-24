import pandas as pd

from Container import Container

USER_DATA_SIZE = 100  # MB 用户传输的初始数据大小

class TaskDataLoader:
    def __init__(self):
        # self.rawData = pd.read_csv("./data/task.csv")
        self.rawData = pd.read_csv("./data/task_selected.csv")
        self.jobIndex = 3  # 当前job索引
        # print(self.rawData)
        # self.getContainers()

    def getContainers(self):    # 首先获取任务及其依赖再将任务分给对应的容器，容器在根据依赖进行判断输入的数据大小。 #得到工作中的所有子任务和依赖，并设置了容器的输入执行数据大小
        # 获取所有属于当前jobindex的任务
        data = []
        task_name_list = []
        task_dependency_list = []
        len_flag = False    # 控制容器数的最大上限
        while not len_flag:
            flag = False  # 控制任务数非零
            while not flag:
                data = self.rawData.loc[self.rawData["job_name"] == "j_{}".format(self.jobIndex)].values  #找jobindex的数据存入data中
                # print(data)
                if data.shape[0] != 0:
                    flag = True
                self.jobIndex += 1
            # 获取所有依赖关系
            task_dependency_list = [task[0] for task in data]  #将task中的第一条数据存入集合中也就是将依赖存入集合中
            # 根据依赖关系获取所有任务名
            task_name_list = sorted(set(["{}{}".format(dependency[0], num) for dependency in task_dependency_list
                                         for num in dependency[1:].split("_")]))

            # 对容器数进行限制
            # if 6 > len(task_name_list) > 3:
            #     len_flag = True

            # 不对容器数进行限制
            len_flag = True

        # print("task_name_list's length : ", len(task_name_list))
        container_list = []    #task_name形如M4
        for task_name in task_name_list:
            tmp_c = Container(uid=task_name)
            container_list.append(tmp_c)
            # print(tmp_c.get_uid())

        """
        5.4注 ： 用不上了，CPU cycle直接根据随机序列设置
        # 根据依赖关系 设置容器要处理的数据大小
        """

        for dependency in task_dependency_list:
            if len(dependency) <= 3:    # 如M3, R12
                continue
            prefix = dependency[0]  # 前缀，即字母
            uid_list = dependency[1:].split("_")   # 取得依赖关系中的所有uid
            # print(uid_list)
            # 计算输入数据之和
            input_data_size = 0
            for i in range(len(uid_list)-1, -1, -1):  # 关系中第一个id为被输入的容器
                uid = prefix + uid_list[i]
                for j in range(len(container_list)):
                    if container_list[j].get_uid() == uid:
                        if i == 0:  # 遍历到第一个时，设置其被输入的数据大小(即要处理的数据总和)
                            container_list[j].set_input_data_size(input_data_size)
                        else:
                            input_data_size += container_list[j].get_data_size()
                            break

        # 上面的循环中，没设置input_data_size属性的，说明其数据来源于用户直接输入，在此进行设置
        for i in range(len(container_list)):
            if container_list[i].get_input_data_size() == 0:
                container_list[i].set_input_data_size(USER_DATA_SIZE)

        # for c in container_list:
        #     print("容器ID : ", c.get_uid(), " 输入的任务大小 : ", c.get_input_data_size())
        # print(task_dependency_list)
        # exit()
        return container_list, task_dependency_list