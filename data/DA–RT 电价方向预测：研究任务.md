# DA–RT 电价方向预测：研究任务

## 1. 研究目标

研究中国电力现货市场中：

> **在日前决策阶段，仅利用当时能够获得的信息，预测次日各时段实时电价（RT）与日前电价（DA）谁更高。**

定义：

[\
y\_t=\
\begin{cases}\
1,& RT\_t>DA\_t\\\
0,& RT\_t\le DA\_t\
\end{cases}\
]

目标不是精确预测电价，而是完成一个**二分类问题**。

---

## 2. 严格的数据约束

预测目标日 D 时，只允许使用日前已经能够获得的信息。

### 目标日禁止作为输入

- 日前电价
- 实时电价
- 新能源实时出力
- 风电实时出力
- 光伏实时出力
- 联络线实际
- 实际固定出力计划
- 系统实际负荷
- 日内实际市场空间
- 日内煤机/燃机空间
- 日内煤机/燃机出清台数
- 其他只有目标日运行后才能知道的数据

DA、RT 价格只能用于生成：

[\
y=\mathbb 1(RT>DA)\
]

以及最终评价，不能作为目标日输入特征。

**原则：任何特征必须在实际日前交易决策时已经可获得，严禁数据泄漏。**

---

# 3. 思路一：日前供需基本面预测 DA–RT 方向【主线】

使用目标日已经发布的日前预测数据：

- 总负荷预测
- 新能源预测
- 风电预测
- 光伏预测
- 外来电负荷预测
- 市场装机容量
- 煤电可用容量
- 燃机可用容量
- 是否节假日
- timestamp 提取的 hour / weekday / month

`市场空间`、`固定出力计划`等字段，需要先确认其发布时间；只有在日前交易决策前已经可知才能使用。

### 构造少量供需特征

**净负荷：**

[\
NetLoad=\
LoadForecast-WindForecast-SolarForecast\
]

**可用火电容量：**

[\
AvailableThermal=\
CoalAvailable+GasAvailable\
]

**供需裕度：**

[\
ReserveMargin=\
AvailableThermal-NetLoad\
]

研究问题：

> **日前预测得到的系统供需紧张程度，是否能够预测次日 RT > DA？**

---

# 4. 思路二：历史 Forecast Error【主要扩展】

目标日实际值不能使用，但是过去已经发生的实际数据可以使用。

例如：

[\
LoadError\_d=\
ActualLoad\_d-ForecastLoad\_d\
]

[\
WindError\_d=\
ActualWind\_d-ForecastWind\_d\
]

[\
SolarError\_d=\
ActualSolar\_d-ForecastSolar\_d\
]

预测 D 日时，只允许使用：

[\
d\<D\
]

的历史误差。

第一版只构造简单特征：

- 前一天 Error
- 过去 7 天 Mean Error

如果工作量允许，再加入过去7天 Error Std。

研究问题：

> **历史负荷、风电和光伏预测偏差是否能够为次日 DA–RT 方向提供额外预测信息？**

已有研究发现负荷和新能源的日前预测误差与 DA–RT 价格偏离有关，因此该思路具有文献和市场机制依据。但本研究不能使用目标日真实 Forecast Error，而是研究**历史 Forecast Error 是否具有日前预测价值**。

---

# 5. 模型

控制工作量，只比较：

### Random Forest（RF）

作为固定机器学习模型。

### Adaptive Random Forest（ARF）

作为在线学习模型，在新数据到来后持续更新。

主要比较：

[\
RF\quad vs.\quad ARF\
]

研究在线学习是否能够更好适应电力市场随时间变化的规律。

如果实现成本不高，可以额外加入 Logistic Regression 作为简单 baseline，但不是必须。

---

# 6. 实验设计

只做三组实验：

### M1：基础日前信息（已完成，不用做）

[\
M1=Raw\ DA\ Fundamentals\
]

### M2：供需特征

[\
M2：NetLoad+AvailableThermal+ReserveMargin\
]

### M3：加入历史 Forecast Error

[\
M3=M2+HistoricalForecastError\
]

比较：

[\
M1\rightarrow M2\rightarrow M3\
]

重点回答：

1. 日前基本面本身能否预测 RT/DA 方向？
2. 显式构造供需紧张度是否有效？
3. 历史 Forecast Error 是否提供额外预测价值？
4. ARF 是否优于固定 RF？

---

# 7. 数据划分

**禁止随机 train/test split。**

必须按照时间顺序：

[\
Past\rightarrow Future\
]

例如：

- 前 70%：Train
- 中间 15%：Validation
- 最后 15%：Test

ARF 按时间顺序逐条/逐批更新。

必须保证所有 rolling / historical error 特征只使用预测时点以前的数据。

---

# 8. 评价指标

第一版只需要：

- Accuracy
- F1
- ROC-AUC

同时报告多数类 baseline，避免类别不平衡导致 Accuracy 虚高。

如果时间允许，再增加 Balanced Accuracy。

---

# 9. 论文核心逻辑

论文不要强调“提出了一个新算法”，而强调：

> **在严格日前信息约束下，研究日前供需基本面是否能够预测 DA–RT 价格方向，并进一步研究历史基本面预测误差是否具有增量预测价值，同时比较固定 RF 与在线 ARF 的表现。**

核心流程：

[\
\text{日前基本面}\
\rightarrow\
\text{供需特征}\
\rightarrow\
\text{历史 Forecast Error}\
\rightarrow\
RF/ARF\
\rightarrow\
P(RT>DA)\
]

---

#
